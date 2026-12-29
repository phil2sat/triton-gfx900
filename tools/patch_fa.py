#!/usr/bin/env python3
"""Patch a pinned Dao-AILab/flash-attention checkout for AMD GFX900."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


INTERFACE_OLD_IMPORT = '''USE_TRITON_ROCM = os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE"
if not USE_TRITON_ROCM and getattr(torch.version, 'hip', None) is not None:
    try:
        import flash_attn_2_cuda
    except ImportError:
        warnings.warn("flash_attn_2_cuda (which has ROCm/HIP kernels) not found, falling back to Triton implementation")
        USE_TRITON_ROCM = True

if USE_TRITON_ROCM:
    from aiter.ops.triton._triton_kernels.flash_attn_triton_amd import flash_attn_2 as flash_attn_gpu
else:
    import flash_attn_2_cuda as flash_attn_gpu
'''

INTERFACE_NEW_IMPORT = '''USE_TRITON_ROCM = os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE"


def _detect_gfx900() -> bool:
    """Detect gfx900 without requiring an environment override."""
    if getattr(torch.version, "hip", None) is None or not torch.cuda.is_available():
        return False
    try:
        for device_index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(device_index)
            arch = getattr(props, "gcnArchName", "")
            if str(arch).split(":", maxsplit=1)[0].lower() == "gfx900":
                return True
    except Exception:
        return False
    return False


_gfx900_override = os.getenv("FLASH_ATTENTION_GFX900_ENABLE", "AUTO").strip().upper()
if _gfx900_override in ("1", "TRUE", "YES", "ON"):
    USE_GFX900 = True
elif _gfx900_override in ("0", "FALSE", "NO", "OFF"):
    USE_GFX900 = False
else:
    USE_GFX900 = _detect_gfx900()

if USE_GFX900:
    # The GFX900 adapter replaces the public API at the end of this module.
    flash_attn_gpu = None
elif not USE_TRITON_ROCM and getattr(torch.version, 'hip', None) is not None:
    try:
        import flash_attn_2_cuda
    except ImportError:
        warnings.warn("flash_attn_2_cuda (which has ROCm/HIP kernels) not found, falling back to Triton implementation")
        USE_TRITON_ROCM = True

if not USE_GFX900:
    if USE_TRITON_ROCM:
        from aiter.ops.triton._triton_kernels.flash_attn_triton_amd import flash_attn_2 as flash_attn_gpu
    else:
        import flash_attn_2_cuda as flash_attn_gpu
'''

SETUP_OLD_BACKEND = '''ROCM_BACKEND: Optional[Literal["triton", "ck"]] = None
if IS_ROCM:
    ROCM_BACKEND = "triton" if os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE" else "ck"
'''

SETUP_NEW_BACKEND = '''ROCM_BACKEND: Optional[Literal["triton", "ck", "gfx900"]] = None
GFX900_MODE = os.getenv("FLASH_ATTENTION_GFX900_ENABLE", "FALSE").strip().upper() in ("1", "TRUE", "YES", "ON")
if IS_ROCM:
    ROCM_BACKEND = (
        "gfx900" if GFX900_MODE else
        ("triton" if os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE" else "ck")
    )
'''

SUBMODULE_OLD = '''if IS_ROCM:
    if ROCM_BACKEND == "triton":
'''

SUBMODULE_NEW = '''if IS_ROCM:
    if ROCM_BACKEND == "gfx900":
        # GFX900 uses the in-package adapter and does not build CK or AITER.
        pass
    elif ROCM_BACKEND == "triton":
'''

API_OVERRIDES = '''

# GFX900 installs a dedicated backend while retaining the upstream public API.
if USE_GFX900:
    from flash_attn.gfx900_backend import (
        flash_attn_func,
        flash_attn_kvpacked_func,
        flash_attn_qkvpacked_func,
        flash_attn_varlen_func,
        flash_attn_varlen_kvpacked_func,
        flash_attn_varlen_qkvpacked_func,
        flash_attn_with_kvcache,
    )
'''


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one patch anchor in {path}, found {count}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def append_once(path: Path, marker: str, text_to_append: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return
    path.write_text(text.rstrip() + text_to_append + "\n", encoding="utf-8")


def patch_triton_dot_calls(path: Path) -> None:
    """Replace removed tl.dot trans_a/trans_b arguments with explicit transposes."""
    text = path.read_text(encoding="utf-8")
    replacements = (
        ("tl.dot(q, k, trans_b=True)", "tl.dot(q, tl.trans(k))", 2),
        (
            "tl.dot(p.to(do.dtype), do, trans_a=True)",
            "tl.dot(tl.trans(p.to(do.dtype)), do)",
            1,
        ),
        ("tl.dot(do, v, trans_b=True)", "tl.dot(do, tl.trans(v))", 1),
        ("tl.dot(ds, q, trans_a=True)", "tl.dot(tl.trans(ds), q)", 1),
    )
    for old, new, expected_count in replacements:
        old_count = text.count(old)
        new_count = text.count(new)
        if old_count == expected_count:
            text = text.replace(old, new)
        elif old_count == 0 and new_count == expected_count:
            continue
        else:
            raise RuntimeError(
                f"Unexpected tl.dot compatibility anchor in {path}: "
                f"expected {expected_count} old or patched calls, found "
                f"{old_count} old and {new_count} patched calls."
            )

    if "trans_a=" in text or "trans_b=" in text:
        raise RuntimeError(f"Unsupported tl.dot transpose keyword remains in {path}")
    if text.count("tl.trans(") < 5:
        raise RuntimeError(f"Expected all five tl.dot transpose calls to be patched in {path}")

    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--backend", required=True, type=Path)
    parser.add_argument(
        "--kernel",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "patches"
        / "flash-attn-gfx900-kernel.py",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    interface = source / "flash_attn" / "flash_attn_interface.py"
    setup = source / "setup.py"
    triton_source = source / "flash_attn" / "flash_attn_triton.py"
    if not interface.is_file() or not setup.is_file() or not triton_source.is_file():
        raise SystemExit(f"Not a supported FlashAttention source checkout: {source}")
    if not args.backend.is_file():
        raise SystemExit(f"Missing GFX900 backend source: {args.backend}")
    if not args.kernel.is_file():
        raise SystemExit(f"Missing GFX900 Triton kernel source: {args.kernel}")

    replace_once(interface, INTERFACE_OLD_IMPORT, INTERFACE_NEW_IMPORT)
    replace_once(setup, SETUP_OLD_BACKEND, SETUP_NEW_BACKEND)
    replace_once(setup, SUBMODULE_OLD, SUBMODULE_NEW)
    patch_triton_dot_calls(triton_source)
    append_once(interface, "# GFX900 installs a dedicated backend", API_OVERRIDES)

    # pytest is only imported by the old test-oriented Triton module; it is not
    # a runtime dependency of the FlashAttention kernel.
    triton_text = triton_source.read_text(encoding="utf-8")
    triton_source.write_text(triton_text.replace("import pytest\n", ""), encoding="utf-8")

    shutil.copy2(args.backend, source / "flash_attn" / "gfx900_backend.py")
    shutil.copy2(args.kernel, source / "flash_attn" / "gfx900_kernel.py")
    print(f"Patched Dao-AILab/flash-attention for gfx900: {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
