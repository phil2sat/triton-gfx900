#!/usr/bin/env python3
"""Activation-checkpointed Raon Delta Attention for GFX900 training."""

from __future__ import annotations

import logging
import os
from typing import Callable

import torch

_LOG = logging.getLogger("axolotl")
_LOGGED = False


def _is_gfx900(tensor: torch.Tensor) -> bool:
    """Return whether the tensor is on a ROCm GFX900 device."""
    if torch.version.hip is None or tensor.device.type != "cuda" or not tensor.is_cuda:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        properties = torch.cuda.get_device_properties(tensor.device)
        architecture = str(getattr(properties, "gcnArchName", ""))
        return architecture.split(":", maxsplit=1)[0].lower() == "gfx900"
    except Exception:
        return False


class _RecomputedRDA(torch.autograd.Function):
    """Run the recurrent reference without retaining its per-token autograd graph."""

    @staticmethod
    def forward(ctx, q, k, v, log_alpha, beta, reference_fn):
        ctx.reference_fn = reference_fn
        ctx.set_materialize_grads(False)
        ctx.input_needs_grad = ctx.needs_input_grad[:5]
        ctx.save_for_backward(q, k, v, log_alpha, beta)

        # Custom autograd forward runs without recording the recurrent token loop.
        output, final_state = reference_fn(q, k, v, log_alpha, beta, None)
        return output, final_state

    @staticmethod
    def backward(ctx, grad_output, grad_final_state):
        if grad_final_state is not None:
            raise RuntimeError(
                "The GFX900 Raon RDA checkpoint supports output gradients only; "
                "training must run with use_cache=false."
            )
        if grad_output is None:
            return None, None, None, None, None, None

        saved = ctx.saved_tensors
        needs_grad = ctx.input_needs_grad
        with torch.enable_grad():
            recomputed = [
                value.detach().requires_grad_(need)
                for value, need in zip(saved, needs_grad)
            ]
            output, _ = ctx.reference_fn(
                recomputed[0],
                recomputed[1],
                recomputed[2],
                recomputed[3],
                recomputed[4],
                None,
            )
            targets = [
                value for value, need in zip(recomputed, needs_grad) if need
            ]
            computed = torch.autograd.grad(
                output,
                targets,
                grad_outputs=grad_output.contiguous(),
                allow_unused=True,
                retain_graph=False,
                create_graph=False,
            ) if targets else ()

        iterator = iter(computed)
        gradients = [
            next(iterator) if need else None
            for need in needs_grad
        ]
        return (*gradients, None)


def _chunk_size() -> int:
    """Tokens per recompute chunk (THEROCK_RDA_CHUNK, 0 disables chunking)."""
    try:
        return max(0, int(os.environ.get("THEROCK_RDA_CHUNK", "128")))
    except ValueError:
        return 128


def _chunked_rda(q, k, v, log_alpha, beta, reference_fn, chunk):
    """Run the recurrence in token chunks, each one activation-checkpointed.

    Only the recurrent state at chunk boundaries is kept (T/chunk states) and
    backward rebuilds the autograd graph of a single chunk (chunk states)
    instead of all T per-token states of a layer.
    """
    from torch.utils.checkpoint import checkpoint

    def run(qc, kc, vc, lac, bc, state):
        return reference_fn(qc, kc, vc, lac, bc, state)

    outputs = []
    state = None
    for start in range(0, q.shape[1], chunk):
        end = min(start + chunk, q.shape[1])
        out, state = checkpoint(
            run,
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            log_alpha[:, start:end],
            beta[:, start:end],
            state,
            use_reentrant=False,
        )
        outputs.append(out)
    return torch.cat(outputs, dim=1), state


def checkpointed_rda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    reference_fn: Callable,
):
    """Checkpoint GFX900 RDA activations and recompute one layer during backward.

    This preserves the model's exact PyTorch recurrence and FP32 state math. It
    removes the autograd graph for every serial token update from the forward
    pass, then reconstructs that graph for one RDA layer at a time in backward.
    """
    global _LOGGED

    if not torch.is_grad_enabled() or not any(
        tensor.requires_grad for tensor in (q, k, v, log_alpha, beta)
    ):
        return reference_fn(q, k, v, log_alpha, beta, None)

    if not _is_gfx900(q):
        return reference_fn(q, k, v, log_alpha, beta, None)

    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("GFX900 Raon RDA expects matching [batch, sequence, heads, dim] Q/K/V")
    if log_alpha.shape != q.shape or beta.shape != q.shape[:3]:
        raise ValueError("GFX900 Raon RDA received incompatible decay or write-gate shapes")
    if q.dtype != k.dtype or k.dtype != v.dtype:
        raise ValueError("GFX900 Raon RDA requires matching Q/K/V dtypes")
    if not all(tensor.device == q.device for tensor in (k, v, log_alpha, beta)):
        raise ValueError("GFX900 Raon RDA inputs must share one device")

    if not _LOGGED:
        _LOG.info(
            "TheRock GFX900 RDA activation checkpoint enabled; "
            "the reference recurrence will be recomputed one layer at a time in backward."
        )
        _LOGGED = True

    chunk = _chunk_size()
    if chunk > 0 and q.shape[1] > chunk:
        return _chunked_rda(q, k, v, log_alpha, beta, reference_fn, chunk)

    return _RecomputedRDA.apply(q, k, v, log_alpha, beta, reference_fn)
