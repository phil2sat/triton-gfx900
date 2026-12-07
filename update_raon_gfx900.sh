#!/usr/bin/env bash
set -Eeuo pipefail

# Update the Raon GFX900 runtime without reinstalling Python dependencies.
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
THEROCK_ROOT="${THEROCK_ROOT:-$HOME/therock}"
THEROCK_ROOT="$(cd -- "$THEROCK_ROOT" && pwd -P)"
export THEROCK_ROOT
APP_ROOT="$THEROCK_ROOT/apps/axolotl"
APP_PYTHON="$APP_ROOT/.venv/bin/python"
FLA_REPOSITORY="https://github.com/fla-org/flash-linear-attention.git"
FLA_COMMIT="de713d5bfddf1d7835258d259e63f75c19059f89"
FLA_SOURCE="$THEROCK_ROOT/src/flash-linear-attention"

log() {
    printf '\n[raon-gfx900] %s\n' "$*"
}

fail() {
    printf '\n[raon-gfx900] ERROR: %s\n' "$*" >&2
    exit 1
}

command -v git >/dev/null 2>&1 || fail "Required command not found: git"
[[ -x "$APP_PYTHON" ]] || fail "Axolotl overlay Python not found: $APP_PYTHON"
[[ -f "$REPO_DIR/patch_raon_cache.py" ]] || fail "Raon model patcher is missing."
[[ -f "$REPO_DIR/patches/raon-gfx900-rda.py" ]] || fail "Raon RDA Triton adapter is missing."
[[ -f "$REPO_DIR/raon_fast_rda.py" ]] || fail "Raon PyTorch chunk implementation is missing."
[[ -f "$REPO_DIR/raon_mem.py" ]] || fail "Raon Axolotl plugin is missing."
[[ -f "$REPO_DIR/run_raon_ab.py" ]] || fail "Raon A/B runner is missing."
[[ -f "$REPO_DIR/raon_profile.py" ]] || fail "Raon profiling runner is missing."
[[ -f "$REPO_DIR/raon-profile" ]] || fail "Raon profiling launcher is missing."

log "Fetching the pinned Flash Linear Attention Triton kernels"
mkdir -p "$(dirname -- "$FLA_SOURCE")"
if [[ -d "$FLA_SOURCE/.git" ]]; then
    [[ "$(git -C "$FLA_SOURCE" remote get-url origin)" == "$FLA_REPOSITORY" ]] || fail "Unexpected origin in $FLA_SOURCE."
    git -C "$FLA_SOURCE" fetch --no-tags --depth=1 origin "$FLA_COMMIT"
    git -C "$FLA_SOURCE" checkout --detach "$FLA_COMMIT"
    git -C "$FLA_SOURCE" reset --hard "$FLA_COMMIT"
    git -C "$FLA_SOURCE" clean -fdx
elif [[ -e "$FLA_SOURCE" ]]; then
    fail "$FLA_SOURCE exists but is not a Git checkout."
else
    git clone --filter=blob:none --no-checkout "$FLA_REPOSITORY" "$FLA_SOURCE"
    git -C "$FLA_SOURCE" fetch --no-tags --depth=1 origin "$FLA_COMMIT"
    git -C "$FLA_SOURCE" checkout --detach "$FLA_COMMIT"
fi
[[ "$(git -C "$FLA_SOURCE" rev-parse HEAD)" == "$FLA_COMMIT" ]] || fail "Flash Linear Attention checkout is not the pinned commit."

APP_SITE="$("$APP_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[[ -d "$APP_SITE" ]] || fail "Axolotl site-packages directory is missing: $APP_SITE"


log "Installing TorchAO startup log filters"
[[ -f "$REPO_DIR/therock_log_filters.py" ]] || fail "TorchAO log filter module is missing."
install -m 0644 "$REPO_DIR/therock_log_filters.py" "$APP_SITE/therock_log_filters.py"
printf '%s\\n' 'import therock_log_filters; therock_log_filters.install()' > "$APP_SITE/00-therock-log-filters.pth"

"$APP_PYTHON" - "$APP_SITE" <<'PY'
from pathlib import Path
import logging
import sys

site = Path(sys.argv[1]).resolve()
if "therock_log_filters" not in sys.modules:
    raise SystemExit("TorchAO log filters were not loaded by the Python .pth startup hook.")

module = sys.modules["therock_log_filters"]
if Path(module.__file__).resolve().parent != site:
    raise SystemExit(f"TorchAO log filters loaded from an unexpected path: {module.__file__}")

probes = (
    (
        "torchao",
        f"Failed to load {site / 'torchao' / '_C_cutlass_90a.abi3.so'}: "
        f"Could not load this library: {site / 'torchao' / '_C_cutlass_90a.abi3.so'}",
    ),
    (
        "torch.utils._pytree",
        "<enum 'KernelPreference'> is an Enum subclass and is now natively supported "
        "by torch.compile as an opaque value type. Calling register_constant() on "
        "Enum subclasses is deprecated and will be an error in a future release.",
    ),
)

for logger_name, message in probes:
    logger = logging.getLogger(logger_name)
    filters = [
        item for item in logger.filters
        if isinstance(item, module.MessageFilter)
    ]
    if not filters:
        raise SystemExit(f"TorchAO log filter is not attached to {logger_name}.")
    record = logging.LogRecord(
        logger_name, logging.WARNING, __file__, 1, message, (), None
    )
    if any(item.filter(record) for item in filters):
        raise SystemExit(f"TorchAO log filter did not suppress the expected message from {logger_name}.")

print(f"TorchAO startup log filters: active ({module.__file__})")
PY

log "Installing the Axolotl Raon A/B training runner"
install -m 0644 "$REPO_DIR/run_raon_ab.py" "$APP_ROOT/.venv/bin/run_raon_ab.py"
install -m 0755 "$REPO_DIR/raon-ab" "$APP_ROOT/.venv/bin/raon-ab"
install -m 0644 "$REPO_DIR/raon_profile.py" "$APP_ROOT/.venv/bin/raon_profile.py"
install -m 0755 "$REPO_DIR/raon-profile" "$APP_ROOT/.venv/bin/raon-profile"
[[ -s "$APP_ROOT/.venv/bin/raon_profile.py" ]] || fail "Installed profiling runner is missing or empty."
"$APP_ROOT/.venv/bin/raon-profile" --help >/dev/null
[[ -s "$APP_ROOT/.venv/bin/run_raon_ab.py" ]] || fail "Installed A/B runner is missing or empty."
"$APP_ROOT/.venv/bin/raon-ab" --help >/dev/null

# Expose the pinned source without creating or changing any package dependencies.
printf '%s\n' "$FLA_SOURCE" > "$APP_SITE/00-fla.pth"

log "Installing the Raon model and BF16 RDA runtime modules"
install -m 0644 "$REPO_DIR/patch_raon_cache.py" "$APP_SITE/therock_raon_patch.py"
install -m 0644 "$REPO_DIR/patches/raon-gfx900-rda.py" "$APP_SITE/therock_raon_rda.py"
install -m 0644 "$REPO_DIR/raon_fast_rda.py" "$APP_SITE/raon_fast_rda.py"
install -m 0644 "$REPO_DIR/raon_mem.py" "$APP_SITE/raon_mem.py"

SITE_CUSTOMIZE="$APP_SITE/sitecustomize.py"
if [[ ! -f "$SITE_CUSTOMIZE" ]]; then
    : > "$SITE_CUSTOMIZE"
fi
if ! grep -Fq "# TheRock Raon fused MLA attention hook" "$SITE_CUSTOMIZE"; then
    cat >> "$SITE_CUSTOMIZE" <<'PY'

# TheRock Raon fused MLA attention hook
import os
os.environ.setdefault("FLA_TRIL_PRECISION", "ieee")
from therock_raon_patch import install_transformers_import_hook
install_transformers_import_hook()
PY
elif ! grep -Fq 'FLA_TRIL_PRECISION' "$SITE_CUSTOMIZE"; then
    cat >> "$SITE_CUSTOMIZE" <<'PY'

# Use the IEEE triangular solver path on GFX900.
import os
os.environ.setdefault("FLA_TRIL_PRECISION", "ieee")
PY
fi

HF_MODULES_CACHE="$("$APP_PYTHON" -c 'from therock_raon_patch import default_modules_cache; print(default_modules_cache())')"
[[ -d "$HF_MODULES_CACHE" ]] || fail "Hugging Face model cache does not exist: $HF_MODULES_CACHE"

log "Patching the already-cached Raon model before the next training run"
"$APP_PYTHON" "$APP_SITE/therock_raon_patch.py" --modules-cache "$HF_MODULES_CACHE"

log "Verifying the live overlay hooks, FLA kernels, and cached model source"
"$APP_PYTHON" - "$APP_SITE" "$HF_MODULES_CACHE" "$FLA_COMMIT" "$FLA_SOURCE" <<'PY'
from pathlib import Path
import subprocess
import sys

modules_cache = Path(sys.argv[2]).resolve()
expected_commit, fla_source = sys.argv[3:]
fla_source = Path(fla_source).resolve()

import os
import sys as runtime_sys
import fla
import therock_raon_patch
import therock_raon_rda
import raon_mem
from raon_fast_rda import chunk_rda
from fla.ops.kda import chunk_kda

if os.environ.get("FLA_TRIL_PRECISION") != "ieee":
    raise SystemExit("FLA_TRIL_PRECISION=ieee was not configured before imports.")

if not any(
    getattr(item, "_therock_raon_patch_hook", False)
    for item in runtime_sys.meta_path
):
    raise SystemExit("The Transformers dynamic-module import hook is not active.")

actual_commit = subprocess.check_output(
    ["git", "-C", str(fla_source), "rev-parse", "HEAD"],
    text=True,
).strip()
if actual_commit != expected_commit:
    raise SystemExit(f"Expected FLA commit {expected_commit}, found {actual_commit}")
if Path(fla.__file__).resolve().parent.parent != fla_source:
    raise SystemExit(f"FLA imported from an unexpected path: {fla.__file__}")

model_files = therock_raon_patch.find_model_files(modules_cache)
if not model_files:
    raise SystemExit(f"No cached Raon model files found under {modules_cache}")

for model_file in model_files:
    source = model_file.read_text(encoding="utf-8")
    compile(source, str(model_file), "exec")
    if "chunked_rda(" not in source:
        raise SystemExit(f"BF16 chunked RDA dispatch is missing from {model_file}")
    if "_raon_mla_attention(" not in source or "flash_attn_func(" not in source:
        raise SystemExit(f"Fused MLA dispatch is missing from {model_file}")
    print(f"Raon model patch: {model_file}")

print(f"FLA source commit: {actual_commit}")
print(f"FLA package: {Path(fla.__file__).resolve()}")
print(f"FLA chunk kernel: {chunk_kda.__module__}.{chunk_kda.__name__}")
print(f"RDA runtime: {Path(therock_raon_rda.__file__).resolve()}")
print(f"Raon PyTorch chunk plugin: {Path(raon_mem.__file__).resolve()}")
print(f"Raon PyTorch chunk function: {chunk_rda.__module__}.{chunk_rda.__name__}")
print(f"Transformers patcher: {Path(therock_raon_patch.__file__).resolve()}")
print("Raon GFX900 BF16 RDA/MLA patches: verified")
PY

log "Running the GFX900 BF16 chunked RDA forward/backward smoke test"
"$APP_PYTHON" "$REPO_DIR/tests/raon_gfx900_rda_test.py"

log "Raon A/B runner: $APP_ROOT/.venv/bin/raon-ab"
log "Update complete. PyTorch, Triton, FlashAttention, bitsandbytes, and Axolotl were not reinstalled."
