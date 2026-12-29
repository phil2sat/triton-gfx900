#!/usr/bin/env python3
"""BF16 chunked Raon Delta Attention adapter for GFX900."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import nullcontext

import torch

_LOG = logging.getLogger("axolotl")
_LOGGED = False
CHUNK_SIZE = 64
FLA_REPOSITORY = "https://github.com/fla-org/flash-linear-attention.git"
FLA_COMMIT = "de713d5bfddf1d7835258d259e63f75c19059f89"


def _gfx900_arch(tensor: torch.Tensor) -> str | None:
    """Return the active ROCm architecture when the tensor is on GFX900."""
    if torch.version.hip is None or tensor.device.type != "cuda" or not tensor.is_cuda:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        properties = torch.cuda.get_device_properties(tensor.device)
        architecture = str(getattr(properties, "gcnArchName", ""))
        return architecture.split(":", maxsplit=1)[0].lower()
    except Exception:
        return None


def _profile_range(label: str):
    """Add profiler ranges only when the dedicated profile runner enables them."""
    if os.environ.get("RAON_PROFILE") == "1":
        return torch.profiler.record_function(label)
    return nullcontext()


def chunked_rda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
    reference_fn: Callable,
):
    """Run Raon RDA through FLA's chunked KDA kernels on GFX900.

    Raon's q is already L2-normalized and scaled, k is already L2-normalized,
    log_alpha is the FP32 per-key-dimension log decay, and beta is already
    sigmoid-activated. FLA's KDA operation uses exactly these inputs with
    scale=1.0. Its Triton kernels accumulate recurrent state in FP32, retain
    BF16 chunk-boundary states in backward recomputation, and provide a fused
    custom backward instead of a Python autograd graph for every token.
    """
    global _LOGGED

    arch = _gfx900_arch(q)
    if arch != "gfx900":
        return reference_fn(q, k, v, log_alpha, beta, state)

    if state is not None:
        # Cached decode keeps Raon's original FP32 recurrent-state semantics.
        return reference_fn(q, k, v, log_alpha, beta, state)

    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise RuntimeError(
            "GFX900 Raon RDA requires BF16 Q/K/V tensors. "
            f"Received q={q.dtype}, k={k.dtype}, v={v.dtype}."
        )
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("Raon RDA expects matching [batch, sequence, heads, head_dim] Q/K/V tensors.")
    if log_alpha.shape != q.shape or beta.shape != q.shape[:3]:
        raise ValueError("Raon RDA received incompatible log_alpha or beta tensor shapes.")
    if not all(tensor.device == q.device for tensor in (k, v, log_alpha, beta)):
        raise ValueError("Raon RDA inputs must share one device.")

    # GFX900 has no BF16 tensor-matrix units. FLA's triangular solve must use
    # the IEEE path; its dot operations are lowered by the installed GFX900
    # Triton backend. This setting is read when the FLA kernels are imported.
    os.environ["FLA_TRIL_PRECISION"] = "ieee"

    from fla.ops.kda import chunk_kda

    q_arg = q if q.is_contiguous() else q.contiguous()
    k_arg = k if k.is_contiguous() else k.contiguous()
    v_arg = v if v.is_contiguous() else v.contiguous()
    decay_arg = log_alpha if log_alpha.is_contiguous() else log_alpha.contiguous()
    beta_arg = beta if beta.is_contiguous() else beta.contiguous()

    with _profile_range("Raon::RDA::FLAChunkKDA::Forward"):
        output, final_state = chunk_kda(
            q=q_arg,
            k=k_arg,
            v=v_arg,
            g=decay_arg,
            beta=beta_arg,
            scale=1.0,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False,
            safe_gate=False,
            disable_recompute=False,
            return_intermediate_states=False,
            state_v_first=True,
            chunk_size=CHUNK_SIZE,
        )

    if output.dtype != torch.bfloat16 or output.shape != v.shape:
        raise RuntimeError(
            "The chunked GFX900 RDA kernel returned an unexpected output: "
            f"shape={tuple(output.shape)}, dtype={output.dtype}."
        )
    if final_state is not None:
        raise RuntimeError("Training RDA unexpectedly allocated a persistent final state.")

    if not _LOGGED:
        _LOG.info(
            "Raon GFX900 RDA kernel: FLA chunk_kda, BF16 Q/K/V, "
            "FP32 kernel accumulators, BF16 chunk-boundary recomputation, "
            "chunk_size=%d, state_v_first=True, FLA_TRIL_PRECISION=ieee.",
            CHUNK_SIZE,
        )
        _LOGGED = True

    return output, None
