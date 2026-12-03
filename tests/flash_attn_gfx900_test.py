#!/usr/bin/env python3
"""Exercise the installed FlashAttention GFX900 backend on the real GPU."""

from __future__ import annotations

import math
import sys

import torch

from flash_attn import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from flash_attn.flash_attn_interface import USE_GFX900
from flash_attn.gfx900_backend import get_last_backend


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """Build a simple FP32 reference with FlashAttention's bottom-right causal alignment."""
    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).float()
    vf = v.transpose(1, 2).float()
    if q.shape[2] != k.shape[2]:
        factor = q.shape[2] // k.shape[2]
        kf = kf.repeat_interleave(factor, dim=1)
        vf = vf.repeat_interleave(factor, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        qpos = torch.arange(q.shape[1], device=q.device) + (k.shape[1] - q.shape[1])
        kpos = torch.arange(k.shape[1], device=q.device)
        mask = kpos[None, :] <= qpos[:, None]
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        empty = ~mask.any(dim=-1)
        if empty.any():
            scores[:, :, empty, :] = 0.0
    return torch.matmul(torch.softmax(scores, dim=-1), vf).transpose(1, 2).to(q.dtype)


def assert_gfx900_tensor(name: str, tensor: torch.Tensor) -> None:
    """Fail if a test result or input has left the GFX900 GPU."""
    if tensor.device.type != "cuda" or not tensor.is_cuda:
        raise RuntimeError(f"{name} unexpectedly ran on {tensor.device}; CPU execution is forbidden")


def run_fused_mla_test(device: torch.device, dtype: torch.dtype) -> None:
    """Validate the tiled Raon MLA kernel, including its custom backward pass."""
    torch.manual_seed(20261203)
    batch, seqlen, heads = 1, 64, 2
    q = torch.randn(
        (batch, seqlen, heads, 192),
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(
        (batch, seqlen, heads, 128),
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    output = flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=192 ** -0.5,
        causal=True,
    )
    assert_gfx900_tensor("fused MLA output", output)
    torch.cuda.synchronize()
    if get_last_backend() != "triton-gfx900-mla":
        raise RuntimeError(
            f"Raon MLA did not use the fused kernel: {get_last_backend()}"
        )

    ref_q = q.detach().clone().requires_grad_(True)
    ref_k = k.detach().clone().requires_grad_(True)
    ref_v = v.detach().clone().requires_grad_(True)
    expected = reference(ref_q, ref_k, ref_v, causal=True)
    torch.testing.assert_close(output, expected, atol=3e-2, rtol=3e-2)

    grad_output = torch.randn_like(output)
    output.backward(grad_output)
    expected.backward(grad_output)

    for name, actual, reference_gradient in (
        ("dQ", q.grad, ref_q.grad),
        ("dK", k.grad, ref_k.grad),
        ("dV", v.grad, ref_v.grad),
    ):
        if actual is None or reference_gradient is None:
            raise RuntimeError(f"Fused MLA backward did not produce {name}")
        if not torch.isfinite(actual).all():
            raise RuntimeError(f"Fused MLA backward produced non-finite {name}")
        torch.testing.assert_close(
            actual,
            reference_gradient,
            atol=8e-2,
            rtol=8e-2,
            msg=f"Fused MLA {name} differs from the FP32 reference",
        )

    torch.cuda.synchronize()
    dtype_name = "BF16" if dtype == torch.bfloat16 else "FP16"
    print(f"GFX900 fused MLA QK192/V128 {dtype_name} forward/backward: PASS")


def main() -> int:
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("A working ROCm GPU is required for this test")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    if str(arch).split(":", maxsplit=1)[0].lower() != "gfx900":
        raise RuntimeError(f"Expected gfx900, detected {arch}")
    if not USE_GFX900:
        raise RuntimeError("flash_attn_interface did not select its GFX900 backend")

    # CPU tensors must be rejected explicitly; all supported attention work is GPU-only.
    cpu_q = torch.zeros((1, 2, 1, 64), dtype=torch.float16, device="cpu")
    try:
        flash_attn_func(cpu_q, cpu_q, cpu_q)
    except RuntimeError as exc:
        if "GPU-only" not in str(exc):
            raise
    else:
        raise RuntimeError("FlashAttention unexpectedly accepted CPU tensors")

    torch.manual_seed(1234)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    dtype = torch.float16
    print(f"FlashAttention test device: {device} ({arch})")
    batch, seqlen, heads, dim = 1, 128, 2, 64

    q = torch.randn((batch, seqlen, heads, dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    assert_gfx900_tensor("Q", q)
    assert_gfx900_tensor("K", k)
    assert_gfx900_tensor("V", v)
    out = flash_attn_func(q, k, v)
    assert_gfx900_tensor("MHA output", out)
    torch.cuda.synchronize()
    print(f"FlashAttention execution backend: {get_last_backend()}")
    if get_last_backend() != "pytorch-fp32-gpu":
        raise RuntimeError(
            f"Expected GFX900 GPU execution, used {get_last_backend()}"
        )
    expected = reference(q.detach(), k.detach(), v.detach())
    assert_gfx900_tensor("reference output", expected)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)

    grad = torch.randn_like(out)
    out.backward(grad)
    if q.grad is None or k.grad is None or v.grad is None:
        raise RuntimeError("The GPU FlashAttention backward did not produce all gradients")
    if not all(torch.isfinite(x).all() for x in (q.grad, k.grad, v.grad)):
        raise RuntimeError("The GPU FlashAttention backward produced non-finite gradients")
    torch.cuda.synchronize()
    print("GFX900 GPU FlashAttention MHA forward/backward: PASS")

    # Raon-1 nano uses Q/K head dimension 192 and V head dimension 128.
    run_fused_mla_test(device, torch.float16)
    run_fused_mla_test(device, torch.bfloat16)

    # Grouped KV heads are expanded by the GPU PyTorch fallback and gradients
    # are reduced back into the original KV head tensors by autograd.
    q_grouped = torch.randn((1, 64, 4, dim), device=device, dtype=dtype, requires_grad=True)
    k_grouped = torch.randn((1, 64, 2, dim), device=device, dtype=dtype, requires_grad=True)
    v_grouped = torch.randn_like(k_grouped, requires_grad=True)
    out_grouped = flash_attn_func(q_grouped, k_grouped, v_grouped, causal=True)
    assert_gfx900_tensor("GQA output", out_grouped)
    torch.cuda.synchronize()
    if get_last_backend() != "pytorch-fp32-gpu":
        raise RuntimeError(f"Expected GQA GPU fallback, used {get_last_backend()}")
    torch.testing.assert_close(
        out_grouped,
        reference(q_grouped.detach(), k_grouped.detach(), v_grouped.detach(), causal=True),
        atol=3e-2,
        rtol=3e-2,
    )
    out_grouped.float().mean().backward()
    if any(x.grad is None or not torch.isfinite(x.grad).all() for x in (q_grouped, k_grouped, v_grouped)):
        raise RuntimeError("GPU GQA backward did not produce finite gradients")
    print("GFX900 GPU GQA forward/backward: PASS")

    # GQA with softcap also uses the correctness-first GPU FP32 fallback.
    qg = torch.randn((1, 23, 4, dim), device=device, dtype=dtype, requires_grad=True)
    kg = torch.randn((1, 31, 2, dim), device=device, dtype=dtype, requires_grad=True)
    vg = torch.randn_like(kg, requires_grad=True)
    out_gqa = flash_attn_func(qg, kg, vg, causal=True, softcap=20.0)
    assert_gfx900_tensor("GQA fallback output", out_gqa)
    if get_last_backend() != "pytorch-fp32-gpu":
        raise RuntimeError("GQA/softcap must use the GFX900 FP32 fallback")
    out_gqa.float().square().mean().backward()
    if qg.grad is None or kg.grad is None or vg.grad is None:
        raise RuntimeError("GQA fallback backward did not produce all gradients")
    print("GFX900 GQA/causal/softcap fallback: PASS")

    packed = torch.randn((1, 16, 3, 2, dim), device=device, dtype=dtype, requires_grad=True)
    packed_out = flash_attn_qkvpacked_func(packed)
    assert_gfx900_tensor("packed QKV output", packed_out)
    packed_out.float().mean().backward()
    if packed.grad is None:
        raise RuntimeError("Packed QKV API failed to propagate gradients")
    print("GFX900 packed QKV API: PASS")

    qkv = torch.randn((1, 12, 2, dim), device=device, dtype=dtype)
    kvpacked = torch.randn((1, 20, 2, 2, dim), device=device, dtype=dtype)
    kvout = flash_attn_kvpacked_func(qkv, kvpacked, causal=True)
    assert_gfx900_tensor("packed KV output", kvout)
    if kvout.shape != qkv.shape:
        raise RuntimeError(f"Unexpected packed KV output shape: {tuple(kvout.shape)}")
    print("GFX900 packed KV API: PASS")

    q_var = torch.randn((9, 2, dim), device=device, dtype=dtype)
    k_var = torch.randn((13, 2, dim), device=device, dtype=dtype)
    v_var = torch.randn_like(k_var)
    cu_q = torch.tensor([0, 4, 9], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 5, 13], device=device, dtype=torch.int32)
    var_out = flash_attn_varlen_func(q_var, k_var, v_var, cu_q, cu_k, 5, 8)
    assert_gfx900_tensor("variable-length output", var_out)
    if var_out.shape != q_var.shape:
        raise RuntimeError(f"Unexpected varlen output shape: {tuple(var_out.shape)}")
    print("GFX900 variable-length API: PASS")

    cache_k = torch.zeros((1, 32, 2, dim), device=device, dtype=dtype)
    cache_v = torch.zeros_like(cache_k)
    cache_add_k = torch.randn((1, 7, 2, dim), device=device, dtype=dtype)
    cache_add_v = torch.randn_like(cache_add_k)
    q_decode = torch.randn((1, 1, 4, dim), device=device, dtype=dtype)
    cache_out = flash_attn_with_kvcache(
        q_decode,
        cache_k,
        cache_v,
        k=cache_add_k,
        v=cache_add_v,
        cache_seqlens=0,
        causal=True,
    )
    assert_gfx900_tensor("KV-cache output", cache_out)
    if cache_out.shape != q_decode.shape:
        raise RuntimeError(f"Unexpected KV-cache output shape: {tuple(cache_out.shape)}")
    torch.cuda.synchronize()
    print("GFX900 KV-cache API: PASS")

    # Identity rotary tables verify the rotary-cache path without changing attention values.
    rotary_cos = torch.ones((32, dim // 2), device=device, dtype=torch.float32)
    rotary_sin = torch.zeros_like(rotary_cos)
    rotary_cache_k = torch.zeros_like(cache_k)
    rotary_cache_v = torch.zeros_like(cache_v)
    rotary_out = flash_attn_with_kvcache(
        q_decode,
        rotary_cache_k,
        rotary_cache_v,
        k=cache_add_k,
        v=cache_add_v,
        cache_seqlens=0,
        causal=True,
        rotary_cos=rotary_cos,
        rotary_sin=rotary_sin,
    )
    assert_gfx900_tensor("rotary KV-cache output", rotary_out)
    torch.testing.assert_close(rotary_out, cache_out, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(rotary_cache_k[:, :7], cache_add_k)
    print("GFX900 rotary KV-cache API: PASS")

    print(f"GPU: {props.name} ({arch})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
