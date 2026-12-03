#!/usr/bin/env python3
"""Pin the patched Triton wheel metadata to the repository's tested version."""

from __future__ import annotations

import argparse
from pathlib import Path

UPSTREAM_VERSION_LINE = 'TRITON_VERSION = "3.9.0" + get_triton_version_suffix()'
PINNED_VERSION = "3.9.0+gitaad2a60d.rocm10.2.0a20261022"
PINNED_VERSION_LINE = f'TRITON_VERSION = "{PINNED_VERSION}"'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()

    setup_path = args.source.resolve() / "setup.py"
    if not setup_path.is_file():
        raise SystemExit(f"Triton setup.py was not found: {setup_path}")

    content = setup_path.read_text(encoding="utf-8")
    if PINNED_VERSION_LINE in content:
        print(f"Triton wheel version already pinned: {PINNED_VERSION}")
        return 0

    count = content.count(UPSTREAM_VERSION_LINE)
    if count != 1:
        raise SystemExit(
            "Unexpected Triton setup.py version definition: "
            f"expected exactly one upstream anchor, found {count}"
        )

    setup_path.write_text(
        content.replace(UPSTREAM_VERSION_LINE, PINNED_VERSION_LINE, 1),
        encoding="utf-8",
    )
    print(f"Pinned Triton wheel metadata to {PINNED_VERSION}: {setup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
