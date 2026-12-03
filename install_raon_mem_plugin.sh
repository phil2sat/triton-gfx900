#!/usr/bin/env bash
set -Eeuo pipefail

REPO_DIR="$(cd -- "$(dirname -- "\${BASH_SOURCE[0]}")" && pwd -P)"
THEROCK_ROOT="$(printenv THEROCK_ROOT || true)"
if [[ -z "$THEROCK_ROOT" ]]; then
    THEROCK_ROOT="$HOME/therock"
fi
THEROCK_ROOT="$(cd -- "$THEROCK_ROOT" && pwd -P)"
APP_ROOT="$THEROCK_ROOT/apps/axolotl"
APP_PYTHON="$APP_ROOT/.venv/bin/python"

log() {
    printf '\n[raon-plugin] %s\n' "$*"
}

fail() {
    printf '\n[raon-plugin] ERROR: %s\n' "$*" >&2
    exit 1
}

[[ -x "$APP_PYTHON" ]] || fail "Axolotl overlay Python not found: $APP_PYTHON"
[[ -f "$REPO_DIR/raon_fast_rda.py" ]] || fail "raon_fast_rda.py is missing from the repository."
[[ -f "$REPO_DIR/raon_mem.py" ]] || fail "raon_mem.py is missing from the repository."

APP_SITE="$("$APP_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[[ -d "$APP_SITE" ]] || fail "Axolotl site-packages directory is missing: $APP_SITE"

log "Installing only the Raon PyTorch plugin files"
install -m 0644 "$REPO_DIR/raon_fast_rda.py" "$APP_SITE/raon_fast_rda.py"
install -m 0644 "$REPO_DIR/raon_mem.py" "$APP_SITE/raon_mem.py"

log "Verifying imports and Axolotl plugin inheritance"
"$APP_PYTHON" - <<'PY'
from pathlib import Path

from axolotl.integrations.base import BasePlugin
import raon_fast_rda
import raon_mem

if not callable(raon_fast_rda.chunk_rda):
    raise SystemExit("raon_fast_rda.chunk_rda is not callable.")
if not issubclass(raon_mem.RaonMem, BasePlugin):
    raise SystemExit("RaonMem does not inherit from Axolotl BasePlugin.")

print(f"PyTorch chunk implementation: {Path(raon_fast_rda.__file__).resolve()}")
print(f"Axolotl plugin: {Path(raon_mem.__file__).resolve()}")
print("Plugin import and Axolotl BasePlugin verification: passed")
PY

log "Plugin files installed. No ROCm, PyTorch, Triton, FlashAttention, or FLA build was run."
printf '\nFor direct Axolotl runs, add this to the training YAML:\n'
printf 'plugins:\n  - raon_mem.RaonMem\n'
printf '\nThe A/B runner injects this plugin automatically into its temporary YAML.\n'
