#!/usr/bin/env python3
"""Raon-1 Nano SwiGLU activation and Axolotl fused LoRA MLP integration."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _raon_swiglu_forward_kernel(
    gate_ptr,
    up_ptr,
    output_ptr,
    num_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0).to(tl.float32)
    # Raon keeps the complete gated activation in FP32 and rounds only at the output.
    output = (gate * tl.sigmoid(gate)) * up
    tl.store(output_ptr + offsets, output, mask=mask)


@triton.jit
def _raon_swiglu_backward_kernel(
    grad_ptr,
    gate_ptr,
    up_ptr,
    output_ptr,
    grad_gate_ptr,
    grad_up_ptr,
    num_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0).to(tl.float32)

    sigmoid = tl.sigmoid(gate)
    activated = gate * sigmoid
    output = activated * up
    grad_gate = (grad * up) * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    grad_up = grad * activated

    tl.store(output_ptr + offsets, output, mask=mask)
    tl.store(grad_gate_ptr + offsets, grad_gate, mask=mask)
    tl.store(grad_up_ptr + offsets, grad_up, mask=mask)


def _validate_inputs(gate: torch.Tensor, up: torch.Tensor) -> None:
    if gate.shape != up.shape:
        raise ValueError(f"Raon SwiGLU expects equal shapes; got {gate.shape} and {up.shape}.")
    if gate.device != up.device:
        raise ValueError(f"Raon SwiGLU expects one device; got {gate.device} and {up.device}.")
    if gate.dtype != up.dtype:
        raise ValueError(f"Raon SwiGLU expects matching dtypes; got {gate.dtype} and {up.dtype}.")
    if not gate.is_floating_point():
        raise TypeError(f"Raon SwiGLU expects floating-point tensors; got {gate.dtype}.")


def raon_swiglu_forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute Raon's FP32 SwiGLU and round once to the projection dtype."""
    _validate_inputs(gate, up)
    gate = gate.contiguous()
    up = up.contiguous()
    if gate.numel() == 0:
        return torch.empty_like(gate)
    if not gate.is_cuda:
        return (F.silu(gate.float()) * up.float()).to(gate.dtype)

    output = torch.empty_like(gate)
    num_elements = gate.numel()
    _raon_swiglu_forward_kernel[(triton.cdiv(num_elements, 1024),)](
        gate, up, output, num_elements, BLOCK_SIZE=1024
    )
    return output


def raon_swiglu_backward(
    grad_output: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return output and activation gradients in the format expected by Axolotl LoRA_MLP."""
    _validate_inputs(gate, up)
    if grad_output.shape != gate.shape or grad_output.device != gate.device:
        raise ValueError("Raon SwiGLU gradient must match the activation shape and device.")

    gate = gate.contiguous()
    up = up.contiguous()
    grad_output = grad_output.contiguous()
    if gate.numel() == 0:
        empty = torch.empty_like(gate)
        return empty, empty.clone(), empty.clone()

    if not gate.is_cuda:
        gate_fp32 = gate.float()
        up_fp32 = up.float()
        grad_fp32 = grad_output.float()
        sigmoid = torch.sigmoid(gate_fp32)
        activated = gate_fp32 * sigmoid
        output = activated * up_fp32
        grad_gate = (grad_fp32 * up_fp32) * sigmoid * (1.0 + gate_fp32 * (1.0 - sigmoid))
        grad_up = grad_fp32 * activated
        return output.to(gate.dtype), grad_gate.to(gate.dtype), grad_up.to(up.dtype)

    output = torch.empty_like(gate)
    grad_gate = torch.empty_like(gate)
    grad_up = torch.empty_like(up)
    num_elements = gate.numel()
    _raon_swiglu_backward_kernel[(triton.cdiv(num_elements, 1024),)](
        grad_output,
        gate,
        up,
        output,
        grad_gate,
        grad_up,
        num_elements,
        BLOCK_SIZE=1024,
    )
    return output, grad_gate, grad_up


def _lora_mlp_projection_args(parameters: tuple) -> tuple:
    """Drop the per-projection dropout object from Axolotl's parameter tuple.

    get_lora_parameters() returns (weight, bias, quant, A, B, scale,
    lora_bias, dropout, magnitude). LoRA_MLP.forward() receives dropout
    separately as one shared input tensor, so each projection contributes
    the other eight values only.
    """
    if len(parameters) != 9:
        raise ValueError(
            "Axolotl get_lora_parameters() must return exactly nine values; "
            f"received {len(parameters)}."
        )
    return (*parameters[:7], parameters[8])


def apply_raon_lora_mlp(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run Axolotl's fused LoRA MLP with Raon's exact FP32 activation semantics."""
    from axolotl.kernels.lora import LoRA_MLP, _apply_dropout, get_lora_parameters

    gate = get_lora_parameters(self.gate_proj)
    up = get_lora_parameters(self.up_proj)
    down = get_lora_parameters(self.down_proj)
    input_dropout = _apply_dropout(gate[7], hidden_states, self.training)

    return LoRA_MLP.apply(
        hidden_states,
        input_dropout,
        *_lora_mlp_projection_args(gate),
        *_lora_mlp_projection_args(up),
        *_lora_mlp_projection_args(down),
        raon_swiglu_forward,
        raon_swiglu_backward,
        True,
    )


def _patched_raon_mlp_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    return apply_raon_lora_mlp(self, hidden_states)


def patch_raon_mlp_modules(model: nn.Module) -> int:
    """Install the Raon-specific fused forward on each Raon1NanoMLP instance."""
    import types

    patched = 0
    for module in model.modules():
        if type(module).__name__ != "Raon1NanoMLP":
            continue
        if not all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")):
            raise RuntimeError("A Raon1NanoMLP module has an unexpected projection layout.")
        if getattr(module, "_axolotl_raon1_nano_mlp_patched", False):
            continue
        module.forward = types.MethodType(_patched_raon_mlp_forward, module)
        module._axolotl_raon1_nano_mlp_patched = True
        patched += 1
    return patched
