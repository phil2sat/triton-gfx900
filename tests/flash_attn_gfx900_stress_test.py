#!/usr/bin/env python3
"""Stress the GFX900 FlashAttention backend: value range, memory, and long sequences.

This complements flash_attn_gfx900_test.py (small shapes, correctness only) and is
intentionally NOT part of the mandatory install run because it allocates real memory
and runs long sequences. Run it by hand in the base environment:

    FLASH_ATTENTION_GFX900_ENABLE=TRUE python tests/flash_attn_gfx900_stress_test.py
    python tests/flash_attn_gfx900_stress_test.py --seqlen 8192 --heads 4

What it checks (BF16 inputs, FP32 reference):

1. Range: Q/K are scaled so the raw QK^T dot products exceed the FP16 maximum of
   65504 while the scaled scores stay moderate. Any FP16 accumulation or an FP16
   score buffer overflows here; a correct BF16 -> FP32 kernel stays finite and
   matches the FP32 reference, forward and backward.
2. Memory: forward + backward at a long sequence must stay far below one FP32
   seqlen x seqlen score matrix. The O(N^2) fallback needs several of them.
3. Long sequence correctness: the last query rows of a long run are compared with
   a chunk-sized FP32 reference (a full reference would need the N^2 matrix).
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import torch

from flash_attn import flash_attn_func
from flash_attn.flash_attn_interface import USE_GFX900
from flash_attn.gfx900_backend import get_last_backend

FP16_MAX = 65504.0
MLA_BACKEND = "triton-gfx900-mla"
FALLBACK_BACKEND = "pytorch-fp32-gpu"


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.float()
    expected = expected.float()
    denominator = expected.norm().item()
    if denominator == 0.0:
        return actual.norm().item()
    return ((actual - expected).norm() / denominator).item()


def gradient_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Relative L2 error, or an absolute-size ratio when the reference gradient is ~0.

    With very large scores the softmax is almost one-hot, so dQ/dK are numerically
    close to zero in both implementations and a relative error is meaningless.
    In that case the error is how large the kernel gradient is compared with the
    larger of the reference gradient and a small floor (0 means identical-ish).
    """
    expected_f = expected.float()
    floor = 1e-3 * math.sqrt(expected_f.numel())
    if expected_f.norm().item() > floor:
        return relative_l2(actual, expected_f)
    excess = actual.float().abs().max().item() - (1e-2 + 5.0 * expected_f.abs().max().item())
    return max(0.0, excess)


def reference_attention(q, k, v, scale, causal=True):
    """Exact FP32 attention with FlashAttention's bottom-right causal alignment."""
    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).float()
    vf = v.transpose(1, 2).float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if causal:
        seqlen_q, seqlen_k = q.shape[1], k.shape[1]
        q_pos = torch.arange(seqlen_q, device=q.device) + (seqlen_k - seqlen_q)
        k_pos = torch.arange(seqlen_k, device=q.device)
        allowed = k_pos[None, :] <= q_pos[:, None]
        scores = scores.masked_fill(~allowed[None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).transpose(1, 2)


def reference_last_rows(q, k, v, scale, rows):
    """FP32 reference for only the last `rows` queries of a causal run (memory-cheap)."""
    seqlen = k.shape[1]
    q_tail = q[:, seqlen - rows :]
    return reference_attention(q_tail, k, v, scale, causal=True)


def make_inputs(batch, seqlen, heads, dim_qk, dim_v, qk_std, device, dtype=torch.bfloat16):
    q = (torch.randn((batch, seqlen, heads, dim_qk), device=device) * qk_std).to(dtype)
    k = (torch.randn((batch, seqlen, heads, dim_qk), device=device) * qk_std).to(dtype)
    v = torch.randn((batch, seqlen, heads, dim_v), device=device).to(dtype)
    return q, k, v


def require_gfx900() -> torch.device:
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("A working ROCm GPU is required for this test")
    props = torch.cuda.get_device_properties(0)
    arch = str(getattr(props, "gcnArchName", "")).split(":", maxsplit=1)[0].lower()
    if arch != "gfx900":
        raise RuntimeError(f"Expected gfx900, detected {arch}")
    if not USE_GFX900:
        raise RuntimeError(
            "flash_attn_interface did not select its GFX900 backend "
            "(set FLASH_ATTENTION_GFX900_ENABLE=TRUE)"
        )
    return torch.device("cuda", 0)


def run_range_case(device, *, dim_qk, dim_v, heads, qk_std, expected_backend, seqlen, target_score_std=None):
    """One range stress case; returns diagnostics and raises on non-finite results."""
    torch.manual_seed(20261205)
    batch = 1
    if target_score_std is None:
        scale = dim_qk ** -0.5
    else:
        # Choose the softmax scale so the *scaled* scores keep a moderate spread even though
        # the raw QK^T is huge. Raw dot std is qk_std^2 * sqrt(dim_qk). This is the case where
        # the softmax is NOT saturated, so the gradients are non-trivial and any FP16
        # accumulation of the raw dot product would show up as Inf/NaN or a large error.
        scale = target_score_std / (qk_std * qk_std * math.sqrt(dim_qk))
    q, k, v = make_inputs(batch, seqlen, heads, dim_qk, dim_v, qk_std, device)

    # Raw (unscaled) QK^T magnitude, measured in FP32 on a sample of rows.
    raw = torch.matmul(q[:, :16].transpose(1, 2).float(), k.transpose(1, 2).float().transpose(-2, -1))
    raw_max = raw.abs().max().item()
    del raw

    q_gpu = q.clone().requires_grad_(True)
    k_gpu = k.clone().requires_grad_(True)
    v_gpu = v.clone().requires_grad_(True)
    out = flash_attn_func(q_gpu, k_gpu, v_gpu, softmax_scale=scale, causal=True)
    torch.cuda.synchronize()
    backend = get_last_backend()
    if backend != expected_backend:
        raise RuntimeError(f"Expected backend {expected_backend}, used {backend}")
    if not torch.isfinite(out).all():
        raise RuntimeError(
            f"Non-finite forward output (qk_std={qk_std}, raw |QK| max={raw_max:.3g})"
        )

    q_ref = q.clone().requires_grad_(True)
    k_ref = k.clone().requires_grad_(True)
    v_ref = v.clone().requires_grad_(True)
    expected = reference_attention(q_ref, k_ref, v_ref, scale, causal=True)
    forward_error = relative_l2(out, expected)

    grad_output = torch.randn_like(out)
    out.backward(grad_output)
    expected.backward(grad_output.float())
    torch.cuda.synchronize()

    gradient_errors = {}
    for name, actual, wanted in (
        ("dQ", q_gpu.grad, q_ref.grad),
        ("dK", k_gpu.grad, k_ref.grad),
        ("dV", v_gpu.grad, v_ref.grad),
    ):
        if actual is None:
            raise RuntimeError(f"Backward did not produce {name}")
        if not torch.isfinite(actual).all():
            raise RuntimeError(f"Non-finite {name} (qk_std={qk_std}, raw |QK| max={raw_max:.3g})")
        gradient_errors[name] = gradient_error(actual, wanted)

    return {
        "raw_max": raw_max,
        "scale": scale,
        "scaled_max": raw_max * scale,
        "forward_error": forward_error,
        "gradient_errors": gradient_errors,
        "backend": backend,
    }


def run_range_tests(device, seqlen) -> None:
    print("\n=== Range stress (BF16 inputs, FP32 reference) ===")
    print(f"FP16 maximum is {FP16_MAX:.0f}; 'raw' is max |Q.K| before the softmax scale.")
    cases = (
        # (label, qk_std, forward tolerance, gradient tolerance, scaled-score std or None)
        ("std=1 (normal)", 1.0, 3e-2, 1e-1, None),
        ("std=4 (sharp softmax)", 4.0, 3e-2, 1e-1, None),
        ("std=30 (saturated)", 30.0, 3e-2, 1e-1, None),
        ("std=100 (raw >FP16 max)", 100.0, 3e-2, 1.5e-1, None),
        ("std=300 (raw >>FP16 max)", 300.0, 3e-2, 1.5e-1, None),
        # Huge raw dot products but a tiny softmax scale: non-saturated softmax, real gradients.
        ("std=100, scores std~2", 100.0, 3e-2, 1e-1, 2.0),
        ("std=300, scores std~2", 300.0, 3e-2, 1e-1, 2.0),
    )
    for dim_qk, dim_v, heads, expected_backend, title in (
        (192, 128, 2, MLA_BACKEND, "fused MLA QK192/V128"),
        (64, 64, 2, FALLBACK_BACKEND, "generic MHA D64 (fallback path)"),
    ):
        for label, qk_std, forward_tolerance, gradient_tolerance, score_std in cases:
            result = run_range_case(
                device,
                dim_qk=dim_qk,
                dim_v=dim_v,
                heads=heads,
                qk_std=qk_std,
                expected_backend=expected_backend,
                seqlen=seqlen,
                target_score_std=score_std,
            )
            exceeds = result["raw_max"] > FP16_MAX
            print(
                f"{title:34s} {label:28s} raw={result['raw_max']:.3g}"
                f"{' (>FP16 max)' if exceeds else ''} fwd_err={result['forward_error']:.4g} "
                + " ".join(f"{n}={e:.4g}" for n, e in result["gradient_errors"].items())
            )
            if result["forward_error"] > forward_tolerance:
                raise RuntimeError(
                    f"{title} / {label}: forward error {result['forward_error']:.4g} "
                    f"exceeds {forward_tolerance}"
                )
            for name, error in result["gradient_errors"].items():
                if error > gradient_tolerance:
                    raise RuntimeError(
                        f"{title} / {label}: {name} error {error:.4g} exceeds {gradient_tolerance}"
                    )
    print("GFX900 FlashAttention range stress: PASS")


def run_long_sequence_test(device, seqlen, heads, tail_rows) -> None:
    print(f"\n=== Long sequence: seqlen={seqlen}, heads={heads}, fused MLA QK192/V128 ===")
    torch.manual_seed(20261206)
    batch, dim_qk, dim_v = 1, 192, 128
    scale = dim_qk ** -0.5
    q, k, v = make_inputs(batch, seqlen, heads, dim_qk, dim_v, 1.0, device)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)

    score_matrix_bytes = batch * heads * seqlen * seqlen * 4

    # Warm-up with the same shapes so Triton JIT compilation is not part of the timing.
    warmup = flash_attn_func(q, k, v, softmax_scale=scale, causal=True)
    warmup.backward(torch.randn_like(warmup))
    q.grad = k.grad = v.grad = None
    del warmup
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out = flash_attn_func(q, k, v, softmax_scale=scale, causal=True)
    out.backward(torch.randn_like(out))
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)

    backend = get_last_backend()
    if backend != MLA_BACKEND:
        raise RuntimeError(f"Long-sequence run used {backend}, expected {MLA_BACKEND}")
    peak_extra = torch.cuda.max_memory_allocated() - baseline
    limit = score_matrix_bytes // 2
    # Causal FLOPs: forward 2*N^2/2*(Dqk+Dv) per head; backward ~2.5x forward.
    forward_flops = 2.0 * batch * heads * (seqlen * seqlen / 2.0) * (dim_qk + dim_v)
    tflops = 3.5 * forward_flops / (elapsed_ms * 1e-3) / 1e12
    print(f"throughput (warm, causal-counted): ~{tflops:.2f} TFLOP/s")
    print(
        f"forward+backward: {elapsed_ms:.0f} ms, extra peak memory {peak_extra / 2**20:.0f} MiB, "
        f"one FP32 score matrix would be {score_matrix_bytes / 2**20:.0f} MiB"
    )
    if peak_extra > limit:
        raise RuntimeError(
            f"Peak memory {peak_extra / 2**20:.0f} MiB exceeds half of one "
            f"FP32 score matrix ({limit / 2**20:.0f} MiB); the kernel is not memory-efficient"
        )
    for name, tensor in (("output", out), ("dQ", q.grad), ("dK", k.grad), ("dV", v.grad)):
        if tensor is None or not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite or missing {name} at seqlen {seqlen}")

    rows = min(tail_rows, seqlen)
    with torch.no_grad():
        expected_tail = reference_last_rows(q.detach(), k.detach(), v.detach(), scale, rows)
        error = relative_l2(out[:, seqlen - rows :].detach(), expected_tail)
    print(f"last {rows} query rows vs FP32 reference: relative_L2_error={error:.4g}")
    if error > 3e-2:
        raise RuntimeError(f"Long-sequence tail error {error:.4g} exceeds 0.03")
    print("GFX900 FlashAttention long-sequence memory/correctness: PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--range-seqlen", type=int, default=256, help="sequence length for the range cases")
    parser.add_argument("--seqlen", type=int, default=4096, help="sequence length for the long run")
    parser.add_argument("--heads", type=int, default=4, help="heads for the long run")
    parser.add_argument("--tail-rows", type=int, default=64, help="query rows compared in the long run")
    parser.add_argument("--skip-range", action="store_true")
    parser.add_argument("--skip-long", action="store_true")
    args = parser.parse_args()

    device = require_gfx900()
    started = time.time()
    if not args.skip_range:
        run_range_tests(device, args.range_seqlen)
    if not args.skip_long:
        run_long_sequence_test(device, args.seqlen, args.heads, args.tail_rows)
    props = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {props.name} ({getattr(props, 'gcnArchName', '')}), total {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
