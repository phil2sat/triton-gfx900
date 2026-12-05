#!/usr/bin/env python3
"""Find the fastest tile sizes / warp count for the GFX900 MLA attention kernels.

Sweeps BLOCK_M, BLOCK_N and NUM_WARPS on the installed flash_attn.gfx900_kernel with the
Raon shapes (Q/K 192, V 128, causal, BF16). Every configuration is checked against the
current default configuration (same math, different tiling) before it is timed, and each
timing is the median of several forward+backward runs.

    python tools/tune_mla_blocks.py
    python tools/tune_mla_blocks.py --seqlen 2048 --block-m 16,32 --block-n 32,64 --warps 4

The best result is printed as an environment variable; the kernel reads it at import time:

    export FLASH_ATTENTION_GFX900_MLA_BLOCKS="32,32,4"

Run it at the power limit you actually train with: the best tiling can change with the clock.
Configurations that fail to compile or run out of resources are skipped, not fatal.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import sys

import torch

from flash_attn import gfx900_kernel as kernel

DIM_QK = 192
DIM_V = 128
TOLERANCE = 5e-3  # relative L2; outputs are BF16 and the tilings sum in a different order


def parse_int_list(text):
    return [int(part) for part in text.split(",") if part.strip()]


def relative_l2(actual, expected):
    actual = actual.float()
    expected = expected.float()
    denominator = expected.norm().item()
    if denominator == 0.0:
        return actual.norm().item()
    return ((actual - expected).norm() / denominator).item()


def require_gfx900():
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("A working ROCm GPU is required")
    arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""))
    if arch.split(":", maxsplit=1)[0].lower() != "gfx900":
        raise RuntimeError(f"Expected gfx900, detected {arch}")
    return torch.device("cuda", 0)


def set_config(block_m, block_n, num_warps):
    kernel.MLA_BLOCK_M = block_m
    kernel.MLA_BLOCK_N = block_n
    kernel.MLA_NUM_WARPS = num_warps


def run_once(q, k, v, grad_output, scale):
    q.grad = k.grad = v.grad = None
    output = kernel.flash_attn_gfx900_mla(q, k, v, scale)
    output.backward(grad_output)
    return output.detach(), q.grad, k.grad, v.grad


def time_config(q, k, v, grad_output, scale, reps):
    run_once(q, k, v, grad_output, scale)  # one extra warm run after compilation
    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run_once(q, k, v, grad_output, scale)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples), max(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seqlen", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--reps", type=int, default=5, help="timed runs per configuration")
    parser.add_argument("--block-m", type=parse_int_list, default=[16, 32, 64])
    parser.add_argument("--block-n", type=parse_int_list, default=[16, 32, 64])
    parser.add_argument("--warps", type=parse_int_list, default=[2, 4, 8])
    args = parser.parse_args()

    device = require_gfx900()
    torch.manual_seed(20261205)
    batch, seqlen, heads = 1, args.seqlen, args.heads
    scale = DIM_QK ** -0.5
    q = torch.randn((batch, seqlen, heads, DIM_QK), device=device).bfloat16().requires_grad_(True)
    k = torch.randn_like(q).requires_grad_(True)
    v = torch.randn((batch, seqlen, heads, DIM_V), device=device).bfloat16().requires_grad_(True)
    grad_output = torch.randn((batch, seqlen, heads, DIM_V), device=device).bfloat16()

    default = (kernel.MLA_BLOCK_M, kernel.MLA_BLOCK_N, kernel.MLA_NUM_WARPS)
    print(f"GPU: {torch.cuda.get_device_properties(0).name}, seqlen={seqlen}, heads={heads}")
    print(f"Reference/default configuration: BLOCK_M={default[0]} BLOCK_N={default[1]} NUM_WARPS={default[2]}")

    set_config(*default)
    reference = [t.float().clone() for t in run_once(q, k, v, grad_output, scale)]
    baseline_start = time_config(q, k, v, grad_output, scale, args.reps)
    print(f"default: median {baseline_start[0]:.0f} ms (min {baseline_start[1]:.0f}, max {baseline_start[2]:.0f})\n")

    results = []
    configs = list(itertools.product(args.block_m, args.block_n, args.warps))
    for index, (block_m, block_n, warps) in enumerate(configs, start=1):
        label = f"BLOCK_M={block_m:<3d} BLOCK_N={block_n:<3d} NUM_WARPS={warps}"
        if (block_m, block_n, warps) == default:
            continue
        try:
            kernel.parse_block_override(f"{block_m},{block_n},{warps}")
            set_config(block_m, block_n, warps)
            outputs = run_once(q, k, v, grad_output, scale)  # compiles this configuration
            torch.cuda.synchronize()
            errors = [relative_l2(actual, wanted) for actual, wanted in zip(outputs, reference)]
            if not all(torch.isfinite(t).all().item() for t in outputs) or max(errors) > TOLERANCE:
                print(f"[{index}/{len(configs)}] {label}: INVALID (max rel error {max(errors):.3g}) - skipped")
                continue
            median, low, high = time_config(q, k, v, grad_output, scale, args.reps)
        except Exception as exc:  # compile failures / out of resources are expected for big tiles
            message = str(exc).strip().splitlines()[0][:100] if str(exc).strip() else ""
            print(f"[{index}/{len(configs)}] {label}: skipped ({type(exc).__name__}: {message})")
            continue
        results.append((median, low, high, block_m, block_n, warps))
        print(f"[{index}/{len(configs)}] {label}: median {median:.0f} ms (min {low:.0f}, max {high:.0f})")

    set_config(*default)
    baseline_end = time_config(q, k, v, grad_output, scale, args.reps)
    drift = abs(baseline_end[0] - baseline_start[0]) / baseline_start[0]
    print(f"\ndefault again at the end: median {baseline_end[0]:.0f} ms (drift {drift * 100:.0f}%)")
    if drift > 0.10:
        print("WARNING: the default timing drifted by more than 10% during the sweep "
              "(power/thermal throttling); treat close results with care and rerun.")

    if not results:
        print("No other valid configuration was found.")
        return 0

    results.sort()
    print("\nBest configurations (median ms, forward+backward):")
    for median, low, high, block_m, block_n, warps in results[:5]:
        gain = baseline_start[0] / median
        print(f"  {block_m},{block_n},{warps}: {median:.0f} ms ({gain:.2f}x vs default {baseline_start[0]:.0f} ms)")
    median, _, _, block_m, block_n, warps = results[0]
    if median < baseline_start[0] * 0.97:
        print(f'\nUse it with:\n  export FLASH_ATTENTION_GFX900_MLA_BLOCKS="{block_m},{block_n},{warps}"')
    else:
        print("\nNo configuration is clearly faster than the default (less than 3% gain).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
