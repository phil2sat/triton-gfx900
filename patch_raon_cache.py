#!/usr/bin/env python3
"""Compatibility CLI for the packaged Raon-1 Nano cache patch."""

from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_SOURCE = Path(__file__).resolve().parent / "plugins" / "axolotl-raon1-nano"
sys.path.insert(0, str(PLUGIN_SOURCE))

from raon_cache_patch import (  # noqa: E402
    MODEL_RELATIVE_PATH,
    PatchError,
    default_modules_cache,
    find_model_files,
    main,
    migrate_source,
    patch_file,
    write_atomically,
)

__all__ = [
    "MODEL_RELATIVE_PATH",
    "PatchError",
    "default_modules_cache",
    "find_model_files",
    "migrate_source",
    "patch_file",
    "write_atomically",
]

if __name__ == "__main__":
    raise SystemExit(main())
