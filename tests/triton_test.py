#!/usr/bin/env python3
"""Compile and execute a minimal patched Triton kernel on a GFX900 HIP device."""

from __future__ import annotations

from importlib.metadata import version as package_version

import torch
import triton
import triton.language as tl

EXPECTED_TORCH = "2.15.0+rocm10.2.0a20261022"
EXPECTED_TRITON = "3.9.0+gitaad2a60d.rocm10.2.0a20261022"


@triton.jit
def vector_add_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    size: tl.constexpr,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < size
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, a + b, mask=mask)


def main() -> int:
    if torch.__version__ != EXPECTED_TORCH:
        raise RuntimeError(f"Expected PyTorch {EXPECTED_TORCH}, found {torch.__version__}")
    installed_triton_version = package_version("triton")
    if installed_triton_version != EXPECTED_TRITON:
        raise RuntimeError(
            f"Expected Triton package metadata {EXPECTED_TRITON}, found {installed_triton_version}"
        )
    if triton.__version__ != EXPECTED_TRITON:
        raise RuntimeError(f"Expected patched Triton {EXPECTED_TRITON}, found {triton.__version__}")
    if torch.version.hip is None:
        raise RuntimeError("The active PyTorch package is not a HIP build")
    if not torch.cuda.is_available():
        raise RuntimeError("No HIP device is available to Triton")

    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "hip":
        raise RuntimeError(f"Expected the HIP backend, detected {target}")
    if str(target.arch).split(":", maxsplit=1)[0] != "gfx900":
        raise RuntimeError(f"Expected the gfx900 target, detected {target.arch}")

    size = 1 << 16
    a = torch.rand((size,), device="cuda", dtype=torch.float32)
    b = torch.rand((size,), device="cuda", dtype=torch.float32)
    output = torch.empty_like(a)

    block_size = 256
    grid = (triton.cdiv(size, block_size),)
    vector_add_kernel[grid](a, b, output, size, block_size)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, a + b)

    print(f"PyTorch version: {torch.__version__}")
    print(f"Triton version: {triton.__version__}")
    print(f"Triton backend target: {target}")
    print(f"Vector-add output elements: {size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
