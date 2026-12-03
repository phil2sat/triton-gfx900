#!/usr/bin/env python3
"""Migrate cached Raon-1 nano remote code to the Transformers cache API."""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path


LEGACY_NAMES = ("past_key_values", "cache_params")
MODEL_RELATIVE_PATH = Path(
    "transformers_modules/KRAFTON/Raon_hyphen_1_hyphen_nano"
)


class PatchError(RuntimeError):
    """Raised when the cached model source does not match the expected layout."""


def default_modules_cache() -> Path:
    """Resolve the Hugging Face dynamic modules cache directory."""
    explicit = os.environ.get("HF_MODULES_CACHE")
    if explicit:
        return Path(explicit).expanduser()

    hf_home = Path(
        os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    ).expanduser()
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
        "class Raon1NanoMLA",
        "class Raon1NanoRDA",
        "F.scaled_dot_product_attention(",
        "def _core(self, q, k, v, log_alpha, beta, state):",
    )
    missing = [marker for marker in required_markers if marker not in source]
    if missing:
        raise PatchError(
            "The cached file does not look like the expected Raon-1 nano model; "
            f"missing markers: {', '.join(missing)}"
        )

    pattern = r"\b(?:past_key_values|cache_params)\b"
    migrated = re.sub(pattern, "cache", source)
    changed = migrated != source

    if "_raon_mla_attention(" not in migrated:
        old_attention = """        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            is_causal=attention_mask is None and seq > 1,
            scale=self.softmax_scale,
        )"""
        new_attention = """        context = _raon_mla_attention(
            query,
            key,
            value,
            attention_mask,
            self.softmax_scale,
        )"""
        if migrated.count(old_attention) != 1:
            raise PatchError(
                "Expected exactly one Raon MLA SDPA call to replace; "
                f"found {migrated.count(old_attention)}."
            )
        migrated = migrated.replace(old_attention, new_attention, 1)
        changed = True

    if "def _raon_mla_attention(" not in migrated:
        helper_anchor = 'logger = logging.get_logger(__name__)\n'
        helper = '''


def _raon_mla_attention(query, key, value, attention_mask, softmax_scale):
    """Use fused GFX900 FlashAttention for unmasked causal MLA prefill."""
    if (
        attention_mask is None
        and query.shape[2] > 1
        and query.shape[2] == key.shape[2]
    ):
        try:
            from flash_attn.flash_attn_interface import USE_GFX900
        except (ImportError, AttributeError):
            USE_GFX900 = False

        if USE_GFX900:
            from flash_attn import flash_attn_func

            return flash_attn_func(
                query.transpose(1, 2).contiguous(),
                key.transpose(1, 2).contiguous(),
                value.transpose(1, 2).contiguous(),
                dropout_p=0.0,
                softmax_scale=softmax_scale,
                causal=True,
            ).transpose(1, 2)

    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        is_causal=attention_mask is None and query.shape[2] > 1,
        scale=softmax_scale,
    )
'''
        if migrated.count(helper_anchor) != 1:
            raise PatchError("Could not locate the Raon module logger to install the MLA helper.")
        migrated = migrated.replace(helper_anchor, helper_anchor + helper, 1)
        changed = True

    old_rda_core = """    def _core(self, q, k, v, log_alpha, beta, state):
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)
"""
    old_checkpointed_core = """    def _core(self, q, k, v, log_alpha, beta, state):
        if state is None:
            from therock_raon_rda import checkpointed_rda

            return checkpointed_rda(
                q,
                k,
                v,
                log_alpha,
                beta,
                torch_recurrent_rda,
            )
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)
"""
    new_rda_core = """    def _core(self, q, k, v, log_alpha, beta, state):
        if state is None:
            from therock_raon_rda import chunked_rda

            return chunked_rda(
                q,
                k,
                v,
                log_alpha,
                beta,
                state,
                torch_recurrent_rda,
            )
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)
"""
    if "chunked_rda(" not in migrated:
        if migrated.count(old_checkpointed_core) == 1:
            migrated = migrated.replace(old_checkpointed_core, new_rda_core, 1)
        elif migrated.count(old_rda_core) == 1:
            migrated = migrated.replace(old_rda_core, new_rda_core, 1)
        else:
            raise PatchError(
                "Expected one original or previous checkpointed Raon RDA core; "
                f"found original={migrated.count(old_rda_core)}, "
                f"checkpointed={migrated.count(old_checkpointed_core)}."
            )
        changed = True

    for legacy_name in LEGACY_NAMES:
        if re.search(rf"\b{legacy_name}\b", migrated):
            raise PatchError(f"Legacy cache name remains after migration: {legacy_name}")

    compile(migrated, "modeling_raon1_nano.py", "exec")
    if "cache=cache" not in migrated:
        raise PatchError("The causal-mask cache argument was not migrated as expected.")
    if "cache=outputs.cache" not in migrated:
        raise PatchError("The causal-language-model output cache was not migrated.")
    if "def _raon_mla_attention(" not in migrated:
        raise PatchError("The fused MLA helper was not installed.")
    if "flash_attn_func(" not in migrated:
        raise PatchError("The GFX900 FlashAttention call was not installed.")
    if "chunked_rda(" not in migrated:
        raise PatchError("The GFX900 RDA chunked Triton recurrence was not installed.")

    return migrated, changed


def write_atomically(path: Path, content: str) -> None:
    """Replace a source file atomically while preserving its file mode."""
    original_mode = stat.S_IMODE(path.stat().st_mode)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        os.chmod(temporary_path, original_mode)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def patch_file(path: Path, dry_run: bool = False) -> str:
    """Patch one cached model file while preserving its original source backup."""
    original = path.read_text(encoding="utf-8")
    backup = path.with_name(f"{path.name}.pre-cache-patch")
    patch_source = original

    # Upgrade cached files written by the previous FP32 checkpoint integration
    # from their untouched backup instead of stacking another source rewrite.
    if "checkpointed_rda(" in original and "chunked_rda(" not in original and backup.is_file():
        patch_source = backup.read_text(encoding="utf-8")

    migrated, changed = migrate_source(patch_source)
    if not changed and migrated == original:
        return "already migrated"

    if dry_run:
        return "would patch"

    if not backup.exists():
        shutil.copy2(path, backup)

    write_atomically(path, migrated)
    action = "upgraded" if patch_source != original else "patched"
    return f"{action} (backup: {backup.name})"





def _patch_transformers_module(module) -> None:
    """Wrap Transformers dynamic loading so Raon code is patched before execution."""
    original = getattr(module, "get_class_in_module", None)
    if original is None or getattr(original, "_therock_raon_patch", False):
        return

    def patched_get_class_in_module(class_name, module_path, *args, **kwargs):
        candidate = Path(module.HF_MODULES_CACHE) / module_path
        if (
            candidate.name == "modeling_raon1_nano.py"
            and MODEL_RELATIVE_PATH.as_posix() in candidate.as_posix()
            and candidate.is_file()
        ):
            patch_file(candidate)
        return original(class_name, module_path, *args, **kwargs)

    patched_get_class_in_module._therock_raon_patch = True
    module.get_class_in_module = patched_get_class_in_module


def install_transformers_import_hook() -> None:
    """Install a lazy hook without importing Transformers during Python startup."""
    import importlib.abc
    import sys
    from importlib.machinery import PathFinder

    class _Loader:
        def __init__(self, delegate):
            self.delegate = delegate

        def create_module(self, spec):
            creator = getattr(self.delegate, "create_module", None)
            return creator(spec) if creator is not None else None

        def exec_module(self, module):
            self.delegate.exec_module(module)
            if module.__name__ == "transformers.dynamic_module_utils":
                _patch_transformers_module(module)

    class _Finder(importlib.abc.MetaPathFinder):
        _therock_raon_patch_hook = True

        def find_spec(self, fullname, path=None, target=None):
            if fullname != "transformers.dynamic_module_utils":
                return None
            spec = PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec

    if not any(getattr(item, "_therock_raon_patch_hook", False) for item in sys.meta_path):
        sys.meta_path.insert(0, _Finder())

    loaded_module = sys.modules.get("transformers.dynamic_module_utils")
    if loaded_module is not None:
        _patch_transformers_module(loaded_module)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch cached Raon-1 nano code for the Transformers 5 cache API."
    )
    parser.add_argument(
        "--modules-cache",
        type=Path,
        default=default_modules_cache(),
        help="Hugging Face modules cache directory (defaults to HF_MODULES_CACHE/HF_HOME).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check matching cached revisions without modifying files.",
    )
    args = parser.parse_args()

    modules_cache = args.modules_cache.expanduser().resolve()
    model_files = find_model_files(modules_cache)
    if not model_files:
        expected = modules_cache / MODEL_RELATIVE_PATH
        print(f"No cached Raon-1 nano model files found under: {expected}")
        return 2

    failures = 0
    for model_file in model_files:
        try:
            result = patch_file(model_file, dry_run=args.dry_run)
            print(f"{result}: {model_file}")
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
