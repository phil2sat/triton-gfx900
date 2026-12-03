#!/usr/bin/env python3
"""Run a real Triton kernel on an AMD GFX900 device."""

from __future__ import annotations

import importlib.metadata
import sys

import torch
import triton
import triton.language as tl


EXPECTED_TORCH = "2.15.0+rocm10.2.0a20261022"
EXPECTED_TRITON = "3.9.0+gitaad2a60d.rocm10.2.0a20261022"


@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    element_count,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def main() -> int:
    installed_torch = torch.__version__
    installed_triton = importlib.metadata.version("triton")

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {installed_torch}")
    print(f"PyTorch HIP: {torch.version.hip}")
    print(f"Triton: {installed_triton}")

    if installed_torch != EXPECTED_TORCH:
        raise RuntimeError(
            f"Expected PyTorch {EXPECTED_TORCH}, found {installed_torch}"
        )
    if installed_triton != EXPECTED_TRITON:
        raise RuntimeError(
            f"Expected Triton {EXPECTED_TRITON}, found {installed_triton}"
        )
    if torch.version.hip is None:
        raise RuntimeError("The installed PyTorch build does not use HIP")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access an AMD GPU")

    properties = torch.cuda.get_device_properties(0)
    arch = getattr(properties, "gcnArchName", "")
    print(f"GPU: {properties.name}")
    print(f"GPU architecture: {arch}")
    print(f"GPU memory: {properties.total_memory // (1024 * 1024)} MiB")

    if arch.split(":", maxsplit=1)[0] != "gfx900":
        raise RuntimeError(f"Expected a gfx900 GPU, detected {arch!r}")

    element_count = 1 << 16
    block_size = 256
    x = torch.randn(element_count, device="cuda", dtype=torch.float32)
    y = torch.randn(element_count, device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)

    vector_add_kernel[(triton.cdiv(element_count, block_size),)](
        x,
        y,
        output,
        element_count,
        block_size,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(output, x + y, rtol=1e-5, atol=1e-6)
    print("GFX900 Triton vector-add: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
