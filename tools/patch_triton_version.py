#!/usr/bin/env python3
"""Pin Triton package metadata and its public runtime version."""

from __future__ import annotations

import argparse
from pathlib import Path

PINNED_VERSION = "3.9.0+gitaad2a60d.rocm10.2.0a20261022"
VERSION_PATCHES = (
    (
        Path("setup.py"),
        'TRITON_VERSION = "3.9.0" + get_triton_version_suffix()',
        f'TRITON_VERSION = "{PINNED_VERSION}"',
    ),
    (
        Path("python/triton/__init__.py"),
        "__version__ = '3.9.0'",
        f"__version__ = '{PINNED_VERSION}'",
    ),
)


def patch_file(path: Path, upstream_line: str, pinned_line: str) -> None:
    if not path.is_file():
        raise SystemExit(f"Triton version file was not found: {path}")

    content = path.read_text(encoding="utf-8")
    if pinned_line in content:
        print(f"Already pinned: {path}")
        return

    occurrences = content.count(upstream_line)
    if occurrences != 1:
        raise SystemExit(
            f"Unexpected Triton version definition in {path}: "
            f"expected one upstream anchor, found {occurrences}"
        )

    path.write_text(content.replace(upstream_line, pinned_line, 1), encoding="utf-8")
    print(f"Pinned {path} to {PINNED_VERSION}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    for relative_path, upstream_line, pinned_line in VERSION_PATCHES:
        patch_file(source / relative_path, upstream_line, pinned_line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
