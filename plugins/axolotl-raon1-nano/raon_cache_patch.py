#!/usr/bin/env python3
"""Migrate cached Raon-1 Nano remote code to the Transformers 5 cache API."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path


LEGACY_NAMES = ("past_key_values", "cache_params")
MODEL_RELATIVE_PATH = Path("transformers_modules/KRAFTON/Raon_hyphen_1_hyphen_nano")


class PatchError(RuntimeError):
    """Raised when cached model source does not match the expected layout."""


def default_modules_cache() -> Path:
    """Resolve the Hugging Face dynamic modules cache directory."""
    explicit = os.environ.get("HF_MODULES_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    return hf_home / "modules"


def find_model_files(modules_cache: Path) -> list[Path]:
    """Find all cached code revisions for KRAFTON/Raon-1-nano."""
    model_root = modules_cache / MODEL_RELATIVE_PATH
    if not model_root.is_dir():
        return []
    return sorted(model_root.glob("*/modeling_raon1_nano.py"))


def migrate_source(source: str) -> tuple[str, bool]:
    """Rename legacy cache arguments and output fields to the Transformers 5 API."""
    required_markers = (
        "create_causal_mask(",
        "BaseModelOutputWithPast",
        "CausalLMOutputWithPast",
    )
    missing = [marker for marker in required_markers if marker not in source]
    if missing:
        raise PatchError(
            "The cached file does not look like the expected Raon-1 Nano model; "
            f"missing markers: {', '.join(missing)}"
        )

    migrated = re.sub(r"\b(?:past_key_values|cache_params)\b", "cache", source)
    if migrated == source:
        compile(migrated, "modeling_raon1_nano.py", "exec")
        return source, False

    for legacy_name in LEGACY_NAMES:
        if re.search(rf"\b{legacy_name}\b", migrated):
            raise PatchError(f"Legacy cache name remains after migration: {legacy_name}")

    compile(migrated, "modeling_raon1_nano.py", "exec")
    if "cache=cache" not in migrated:
        raise PatchError("The causal-mask cache argument was not migrated as expected.")
    if "cache=outputs.cache" not in migrated:
        raise PatchError("The causal-language-model output cache was not migrated.")
    return migrated, True


def write_atomically(path: Path, content: str) -> None:
    """Replace a source file atomically while preserving its file mode."""
    original_mode = stat.S_IMODE(path.stat().st_mode)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)
        os.chmod(temporary_path, original_mode)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def patch_file(path: Path, dry_run: bool = False) -> str:
    """Patch one cached model file and preserve its original source as a backup."""
    if not path.is_file():
        raise PatchError(f"Cached model source does not exist: {path}")
    original = path.read_text(encoding="utf-8")
    migrated, changed = migrate_source(original)
    if not changed:
        return "already migrated"
    if dry_run:
        return "would patch"

    backup = path.with_name(f"{path.name}.pre-cache-patch")
    if not backup.exists():
        shutil.copy2(path, backup)
    write_atomically(path, migrated)
    return f"patched (backup: {backup.name})"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch cached Raon-1 Nano code for the Transformers 5 cache API."
    )
    parser.add_argument(
        "--modules-cache", type=Path, default=default_modules_cache(),
        help="Hugging Face modules cache directory (defaults to HF_MODULES_CACHE/HF_HOME).",
    )
    parser.add_argument("--file", type=Path, help="Patch one exact cached modeling_raon1_nano.py file.")
    parser.add_argument("--dry-run", action="store_true", help="Check cached revisions without modifying files.")
    args = parser.parse_args()

    if args.file is not None:
        model_files = [args.file.expanduser().resolve()]
    else:
        modules_cache = args.modules_cache.expanduser().resolve()
        model_files = find_model_files(modules_cache)

    if not model_files:
        expected = args.modules_cache.expanduser().resolve() / MODEL_RELATIVE_PATH
        print(f"No cached Raon-1 Nano model files found under: {expected}")
        return 2

    failures = 0
    for model_file in model_files:
        try:
            print(f"{patch_file(model_file, dry_run=args.dry_run)}: {model_file}")
        except (OSError, UnicodeError, SyntaxError, PatchError) as error:
            failures += 1
            print(f"ERROR: {model_file}: {error}")

    if failures:
        print(f"Failed to patch {failures} cached model file(s).")
        return 1
    action = "Dry-run completed" if args.dry_run else "Cache patch completed"
    print(f"{action}: {len(model_files)} model revision(s) checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
