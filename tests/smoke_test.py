#!/usr/bin/env python3
"""Validate the pinned PyTorch and patched Triton stack on a GFX900 GPU."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import version as package_version
from pathlib import Path

EXPECTED_TORCH = "2.15.0+rocm10.2.0a20261022"
EXPECTED_TRITON = "3.9.0+gitaad2a60d.rocm10.2.0a20261022"


def main() -> int:
    try:
        import torch
    except Exception as exc:
        print(f"ERROR: importing torch failed: {exc}", file=sys.stderr)
        return 1

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch HIP runtime: {torch.version.hip}")

    try:
        installed_triton_version = package_version("triton")
    except Exception as exc:
        print(f"ERROR: reading Triton package metadata failed: {exc}", file=sys.stderr)
        return 1
    print(f"Triton package metadata: {installed_triton_version}")
    if installed_triton_version != EXPECTED_TRITON:
        print(
            f"ERROR: expected Triton package {EXPECTED_TRITON}, found {installed_triton_version}.",
            file=sys.stderr,
        )
        return 1

    if torch.__version__ != EXPECTED_TORCH:
        print(
            f"ERROR: expected PyTorch {EXPECTED_TORCH}, found {torch.__version__}.",
            file=sys.stderr,
        )
        return 1
    if torch.version.hip is None:
        print("ERROR: this PyTorch build does not expose a HIP runtime.", file=sys.stderr)
        return 1
    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False; no HIP GPU is usable.", file=sys.stderr)
        print(
            "Check /dev/kfd, /dev/dri/renderD*, video/render groups, and the AMDGPU kernel driver.",
            file=sys.stderr,
        )
        return 1

    try:
        device_name = torch.cuda.get_device_name(0)
        device_props = torch.cuda.get_device_properties(0)
        arch = getattr(device_props, "gcnArchName", "")
        if arch and arch.split(":", maxsplit=1)[0] != "gfx900":
            raise RuntimeError(f"Expected gfx900, detected {arch}")
        print(f"GPU: {device_name}")
        if arch:
            print(f"GPU architecture: {arch}")

        x = torch.arange(0, 16384, dtype=torch.float32, device="cuda")
        y = (x * 2.0) + 1.0
        torch.cuda.synchronize()
        expected = (torch.arange(0, 16384, dtype=torch.float32) * 2.0) + 1.0
        torch.testing.assert_close(y.cpu(), expected)
        print("PyTorch HIP tensor test: PASS")
    except Exception as exc:
        print(f"ERROR: PyTorch GPU operation failed: {exc}", file=sys.stderr)
        return 1

    triton_script = Path(__file__).with_name("triton_test.py")
    if not triton_script.is_file():
        print(f"ERROR: Triton test script not found: {triton_script}", file=sys.stderr)
        return 1

    print("Running the mandatory patched Triton vector-add test...")
    try:
        result = subprocess.run(
            [sys.executable, str(triton_script)],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        print("ERROR: Triton GPU test timed out after 900 seconds.", file=sys.stderr)
        return 1

    if result.stdout:
        print(result.stdout.rstrip())
    if result.returncode != 0:
        print("ERROR: patched Triton GPU test failed.", file=sys.stderr)
        return 1

    print("Patched Triton GFX900 GPU test: PASS")

    flash_attn_script = Path(__file__).with_name("flash_attn_gfx900_test.py")
    if not flash_attn_script.is_file():
        print(f"ERROR: FlashAttention test script not found: {flash_attn_script}", file=sys.stderr)
        return 1

    print("Running mandatory Dao-AILab FlashAttention GFX900 tests...")
    try:
        result = subprocess.run(
            [sys.executable, str(flash_attn_script)],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        print("ERROR: FlashAttention GFX900 test timed out after 900 seconds.", file=sys.stderr)
        return 1

    if result.stdout:
        print(result.stdout.rstrip())
    if result.returncode != 0:
        print("ERROR: FlashAttention GFX900 test failed.", file=sys.stderr)
        return 1

    print("Dao-AILab FlashAttention GFX900 GPU test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
