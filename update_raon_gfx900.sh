#!/usr/bin/env bash
set -Eeuo pipefail

# Update the Raon-specific runtime patches without reinstalling Axolotl dependencies.
REPO_DIR="$(cd -- "$(dirname -- "\${BASH_SOURCE[0]}")" && pwd -P)"
THEROCK_ROOT="$(printenv THEROCK_ROOT || true)"
if [[ -z "$THEROCK_ROOT" ]]; then
    THEROCK_ROOT="$HOME/therock"
fi
THEROCK_ROOT="$(cd -- "$THEROCK_ROOT" && pwd -P)"
APP_ROOT="$THEROCK_ROOT/apps/axolotl"
APP_PYTHON="$APP_ROOT/.venv/bin/python"

log() {
    printf '\n[raon-gfx900] %s\n' "$*"
}

fail() {
    printf '\n[raon-gfx900] ERROR: %s\n' "$*" >&2
    exit 1
}

[[ -x "$APP_PYTHON" ]] || fail "Axolotl overlay Python not found: $APP_PYTHON"
[[ -f "$REPO_DIR/patch_raon_cache.py" ]] || fail "Raon model patcher is missing."
[[ -f "$REPO_DIR/patches/raon-gfx900-rda.py" ]] || fail "Raon RDA checkpoint module is missing."

APP_SITE="$("$APP_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[[ -d "$APP_SITE" ]] || fail "Axolotl site-packages directory is missing: $APP_SITE"

log "Installing the Raon model and RDA checkpoint modules"
install -m 0644 "$REPO_DIR/patch_raon_cache.py" "$APP_SITE/therock_raon_patch.py"
install -m 0644 "$REPO_DIR/patches/raon-gfx900-rda.py" "$APP_SITE/therock_raon_rda.py"

SITE_CUSTOMIZE="$APP_SITE/sitecustomize.py"
if [[ ! -f "$SITE_CUSTOMIZE" ]]; then
    : > "$SITE_CUSTOMIZE"
fi
if ! grep -Fq "# TheRock Raon fused MLA attention hook" "$SITE_CUSTOMIZE"; then
    cat >> "$SITE_CUSTOMIZE" <<'PY'

# TheRock Raon fused MLA attention hook
from therock_raon_patch import install_transformers_import_hook
install_transformers_import_hook()
PY
fi

HF_MODULES_CACHE="$("$APP_PYTHON" -c 'from therock_raon_patch import default_modules_cache; print(default_modules_cache())')"
[[ -d "$HF_MODULES_CACHE" ]] || fail "Hugging Face model cache does not exist: $HF_MODULES_CACHE"

log "Patching the already-cached Raon model before the next training run"
"$APP_PYTHON" "$APP_SITE/therock_raon_patch.py" --modules-cache "$HF_MODULES_CACHE"

log "Verifying the live overlay hooks and cached model source"
"$APP_PYTHON" - "$APP_SITE" "$HF_MODULES_CACHE" <<'PY'
from pathlib import Path
import sys

site = Path(sys.argv[1]).resolve()
modules_cache = Path(sys.argv[2]).resolve()

import sys as runtime_sys
import therock_raon_patch
import therock_raon_rda

if not any(
    getattr(item, "_therock_raon_patch_hook", False)
    for item in runtime_sys.meta_path
):
    raise SystemExit("The Transformers dynamic-module import hook is not active.")

model_files = therock_raon_patch.find_model_files(modules_cache)
if not model_files:
    raise SystemExit(f"No cached Raon model files found under {modules_cache}")

for model_file in model_files:
    source = model_file.read_text(encoding="utf-8")
    compile(source, str(model_file), "exec")
    if "checkpointed_rda(" not in source:
        raise SystemExit(f"RDA activation checkpoint is missing from {model_file}")
    if "_raon_mla_attention(" not in source or "flash_attn_func(" not in source:
        raise SystemExit(f"Fused MLA dispatch is missing from {model_file}")
    print(f"Raon model patch: {model_file}")

print(f"RDA checkpoint module: {Path(therock_raon_rda.__file__).resolve()}")
print(f"Transformers patcher: {Path(therock_raon_patch.__file__).resolve()}")
print("Raon GFX900 RDA/MLA patches: verified")
PY

log "Update complete. No PyTorch, Triton, FlashAttention, or Axolotl dependencies were reinstalled."
