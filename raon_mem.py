"""Axolotl plugin for Raon's PyTorch chunked RDA and memory controls.

Configure this plugin with:
    plugins:
      - raon_mem.RaonMem

Runtime options are read when this module is imported:
    RAON_RDA=1|0
    RAON_CKPT=1|0
    RAON_PLE=1|0
    RAON_CHUNK=16
    RAON_PROFILE=1|0
    RAON_MMFIX=1|0|all   (contiguous gradients for the RDA q/k/v projections, or every Linear)
"""

import logging
import math
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from axolotl.integrations.base import BasePlugin
from raon_fast_rda import chunk_rda, contiguous_grad_forward_hook


LOG = logging.getLogger("axolotl.plugins.raon_mem")
_THREAD_DIAGNOSTICS_LOGGED = False


def _log_cpu_thread_diagnostics() -> None:
    """Report the thread limits visible inside the actual Axolotl worker process."""
    global _THREAD_DIAGNOSTICS_LOGGED
    if _THREAD_DIAGNOSTICS_LOGGED:
        return

    try:
        affinity_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_cpus = os.cpu_count()

    LOG.info(
        "CPU thread diagnostics: torch_intraop=%d torch_interop=%d "
        "affinity_cpus=%s OMP_NUM_THREADS=%s MKL_NUM_THREADS=%s",
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
        affinity_cpus,
        os.environ.get("OMP_NUM_THREADS", "unset"),
        os.environ.get("MKL_NUM_THREADS", "unset"),
    )
    _THREAD_DIAGNOSTICS_LOGGED = True
def _profile_range(label: str):
    """Add named operator ranges only during an explicitly requested profile run."""
    if os.environ.get("RAON_PROFILE") == "1":
        return torch.profiler.record_function(label)
    return nullcontext()


FAST_RDA = os.environ.get("RAON_RDA", "1") == "1"
CKPT = os.environ.get("RAON_CKPT", "1") == "1"
PLE_CPU = os.environ.get("RAON_PLE", "1") == "1"
CHUNK = int(os.environ.get("RAON_CHUNK", "16"))
MMFIX = os.environ.get("RAON_MMFIX", "1")
if MMFIX not in ("0", "1", "all"):
    raise ValueError(f"RAON_MMFIX must be 0, 1 or all; got {MMFIX!r}")
if CHUNK < 1:
    raise ValueError(f"RAON_CHUNK must be a positive integer; got {CHUNK}")


def _fast_rda(mod):
    if getattr(mod, "_fast_rda", False):
        return

    original_core = mod._core

    def core(q, k, v, log_alpha, beta, state):
        if not getattr(mod, "_fast_rda_first_call_logged", False):
            LOG.info(
                "First PyTorch chunked RDA call: q=%s dtype=%s chunk=%d device=%s",
                tuple(q.shape),
                q.dtype,
                CHUNK,
                q.device,
            )
            mod._fast_rda_first_call_logged = True
        with _profile_range("Raon::RDA::PyTorchChunked"):
            return chunk_rda(q, k, v, log_alpha, beta, state, chunk=CHUNK)

    mod._original_core_before_raon_plugin = original_core
    mod._core = core
    mod._fast_rda = True


def _mmfix(module) -> int:
    """Install the contiguous-gradient hook once; returns 1 if a hook was added."""
    if getattr(module, "_raon_mmfix", False):
        return 0
    module.register_forward_hook(contiguous_grad_forward_hook)
    module._raon_mmfix = True
    return 1


def _wrap_layer(layer):
    if getattr(layer, "_ckpt", False):
        return
    original_forward = layer.forward

    def checkpointed_forward(*args, **kwargs):
        if torch.is_grad_enabled() and layer.training:
            with _profile_range("Raon::DecoderLayer::Checkpoint"):
                return checkpoint(
                    original_forward,
                    *args,
                    use_reentrant=False,
                    **kwargs,
                )
        with _profile_range("Raon::DecoderLayer"):
            return original_forward(*args, **kwargs)

    layer.forward = checkpointed_forward
    layer._original_forward_before_raon_checkpoint = original_forward
    layer._ckpt = True


def _offload_ple(mod):
    if getattr(mod, "_ple_off", False):
        return

    table = mod.table.data.to("cpu")
    mod.table.requires_grad_(False)
    mod.table.data = torch.empty(0, dtype=table.dtype, device="cpu")

    def forward(input_ids, embeddings):
        with _profile_range("Raon::PLE::CPUOffload"):
            layers = (*embeddings.shape[:2], mod.num_layers, mod.width)
            projected = mod.projection_norm(
                F.linear(embeddings, mod.embedding_projection).reshape(layers)
            )
            rows = F.embedding(input_ids.cpu(), table).to(embeddings.device).reshape(layers)
            rows = rows * math.sqrt(mod.width)
            return (projected + rows) * (1.0 / math.sqrt(2.0))

    mod.forward = forward
    mod._raon_ple_cpu_table = table
    mod._ple_off = True
    LOG.info(
        "Raon PLE table offloaded to CPU: shape=%s dtype=%s size=%.3f GiB",
        tuple(table.shape),
        table.dtype,
        table.numel() * table.element_size() / (1024**3),
    )


def apply(model):
    _log_cpu_thread_diagnostics()
    counts = {
        "rda_found": 0,
        "rda_pytorch_chunked": 0,
        "decoder_found": 0,
        "decoder_checkpointed": 0,
        "ple_found": 0,
        "ple_cpu_offloaded": 0,
        "mmfix_hooks": 0,
    }

    for module in model.modules():
        name = type(module).__name__
        if name == "Raon1NanoRDA":
            counts["rda_found"] += 1
            if MMFIX != "0":
                for attribute in ("q_proj", "k_proj", "v_proj"):
                    projection = getattr(module, attribute, None)
                    if projection is not None:
                        counts["mmfix_hooks"] += _mmfix(projection)
            if FAST_RDA:
                _fast_rda(module)
                counts["rda_pytorch_chunked"] += int(
                    getattr(module, "_fast_rda", False)
                )
        elif name == "Raon1NanoDecoderLayer":
            counts["decoder_found"] += 1
            if CKPT:
                _wrap_layer(module)
                counts["decoder_checkpointed"] += int(
                    getattr(module, "_ckpt", False)
                )
        elif name == "Raon1NanoPerLayerInputs":
            counts["ple_found"] += 1
            if PLE_CPU:
                _offload_ple(module)
                counts["ple_cpu_offloaded"] += int(
                    getattr(module, "_ple_off", False)
                )

    if MMFIX == "all":
        for module in model.modules():
            if type(module).__name__ == "Linear":
                counts["mmfix_hooks"] += _mmfix(module)

    LOG.info(
        "RaonMem loaded: RAON_RDA=%s RAON_CKPT=%s RAON_PLE=%s RAON_CHUNK=%d RAON_MMFIX=%s",
        FAST_RDA,
        CKPT,
        PLE_CPU,
        CHUNK,
        MMFIX,
    )
    LOG.info("RaonMem module scan: %s", counts)
    rda_backend = (
        "PyTorch chunked RDA override enabled"
        if FAST_RDA
        else "cache-patched RDA core retained; GFX900 FLA/Triton adapter expected"
    )
    LOG.info("Raon RDA backend selected: %s", rda_backend)

    if counts["rda_found"] == 0:
        LOG.warning("RaonMem found no Raon1NanoRDA modules; RDA patch is inactive")
    if CKPT and counts["decoder_found"] == 0:
        LOG.warning("RAON_CKPT=1 but no Raon1NanoDecoderLayer modules were found")
    if PLE_CPU and counts["ple_found"] == 0:
        LOG.warning("RAON_PLE=1 but no Raon1NanoPerLayerInputs module was found")
    return counts


class RaonMem(BasePlugin):
    def post_model_load(self, cfg, model):
        apply(model)

    def post_lora_load(self, cfg, model):
        apply(model)
