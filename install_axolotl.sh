#!/usr/bin/env bash
set -Eeuo pipefail

# Install Axolotl from Git main into an overlay that reuses the TheRock base venv.
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
THEROCK_ROOT="$(printenv THEROCK_ROOT || true)"
if [[ -z "$THEROCK_ROOT" ]]; then
    THEROCK_ROOT="$HOME/therock"
fi
THEROCK_ROOT="$(cd -- "$THEROCK_ROOT" && pwd -P)"
export THEROCK_ROOT
BASE_VENV="$THEROCK_ROOT/.venv"
BASE_PYTHON="$BASE_VENV/bin/python"
APP_ROOT="$THEROCK_ROOT/apps/axolotl"
APP_VENV="$APP_ROOT/.venv"
APP_PYTHON="$APP_VENV/bin/python"
AXOLOTL_SOURCE="$APP_ROOT/source"
AXOLOTL_REPOSITORY="https://github.com/axolotl-ai-cloud/axolotl.git"
FLA_REPOSITORY="https://github.com/fla-org/flash-linear-attention.git"
FLA_COMMIT="de713d5bfddf1d7835258d259e63f75c19059f89"
FLA_SOURCE="$THEROCK_ROOT/src/flash-linear-attention"
AXOLOTL_REF="$(printenv AXOLOTL_REF || true)"
if [[ -z "$AXOLOTL_REF" ]]; then
    AXOLOTL_REF="main"
fi
# Build the vendored bitsandbytes source against the active TheRock HIP toolchain.
SKIP_REQUIREMENTS="torch,triton,tree-recurrence,bitsandbytes,xformers,flash-attn,flash-attn-4"
BITSANDBYTES_VERSION="0.49.2.dev0"
BITSANDBYTES_SOURCE="$REPO_DIR/vendor/bitsandbytes"
BITSANDBYTES_BUILD_SOURCE="$THEROCK_ROOT/src/bitsandbytes"
BITSANDBYTES_BUILD_DIR="$BITSANDBYTES_BUILD_SOURCE/build"
BITSANDBYTES_WHEEL_DIR="$THEROCK_ROOT/cache/bitsandbytes-wheelhouse"
BUILD_VENV="$THEROCK_ROOT/.triton-build-venv"
BUILD_PYTHON="$BUILD_VENV/bin/python"
CONSTRAINTS_FILE="$APP_ROOT/base-constraints.txt"
REQUIREMENTS_FILE="$APP_ROOT/overlay-requirements.txt"

# Pick a build parallelism that fits the available RAM (each LLVM/MLIR compile unit needs several GB).
# An explicit MAX_JOBS from the environment always wins.
default_build_jobs() {
    local mem_kb mem_gb cpus jobs
    mem_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || true)"
    cpus="$(nproc 2>/dev/null || echo 1)"
    if [[ -z "$mem_kb" ]]; then
        jobs=2
    else
        mem_gb=$(( mem_kb / 1024 / 1024 ))
        if   (( mem_gb <= 8 ));  then jobs=1
        elif (( mem_gb < 16 ));  then jobs=2
        elif (( mem_gb < 32 ));  then jobs=3
        else                          jobs=4
        fi
    fi
    (( jobs <= cpus )) || jobs="$cpus"
    printf '%s' "$jobs"
}

log() {
    printf '\n[axolotl-overlay] %s\n' "$*"
}

fail() {
    printf '\n[axolotl-overlay] ERROR: %s\n' "$*" >&2
    exit 1
}

for command_name in git uv; do
    command -v "$command_name" >/dev/null 2>&1 || fail "Required command not found: $command_name. Install the TheRock base environment first."
done

[[ -x "$BASE_PYTHON" ]] || fail "TheRock base Python was not found: $BASE_PYTHON"
[[ -d "$BASE_VENV" ]] || fail "TheRock base environment is missing: $BASE_VENV"

# The activation helper is optional for bootstrap; load the SDK paths directly if absent.
if [[ -f "$THEROCK_ROOT/activate" ]]; then
    # shellcheck disable=SC1091
    source "$THEROCK_ROOT/activate"
else
    # shellcheck disable=SC1091
    source "$BASE_VENV/bin/activate"
    export THEROCK_ROOT
    if [[ -x "$BASE_VENV/bin/rocm-sdk" ]]; then
        ROCM_ROOT="$("$BASE_VENV/bin/rocm-sdk" path --root)" || fail "Unable to resolve TheRock SDK root."
        ROCM_BIN="$("$BASE_VENV/bin/rocm-sdk" path --bin)" || fail "Unable to resolve TheRock SDK binary directory."
        export ROCM_PATH="$ROCM_ROOT" HIP_PATH="$ROCM_ROOT"
        [[ ! -d "$ROCM_BIN" ]] || export PATH="$ROCM_BIN:$PATH"
    fi
fi

mkdir -p "$APP_ROOT" "$THEROCK_ROOT/cache/uv" "$THEROCK_ROOT/cache/pip"
export UV_CACHE_DIR="$THEROCK_ROOT/cache/uv"
export PIP_CACHE_DIR="$THEROCK_ROOT/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
PYTORCH_ROCM_ARCH="$(printenv PYTORCH_ROCM_ARCH || true)"
if [[ -z "$PYTORCH_ROCM_ARCH" ]]; then
    export PYTORCH_ROCM_ARCH="gfx900"
fi

log "Validating the shared TheRock base environment"
"$BASE_PYTHON" - <<'PY'
import sys
import torch
import triton


def version_tuple(value: str) -> tuple[int, ...]:
    # Compare public numeric components without requiring packaging in the base venv.
    public_version = value.split("+", maxsplit=1)[0]
    try:
        return tuple(int(component) for component in public_version.split(".")[:3])
    except ValueError as exc:
        raise SystemExit(f"Cannot parse package version: {value}") from exc


if sys.version_info < (3, 12):
    raise SystemExit(f"Axolotl requires Python >=3.12; found {sys.version.split()[0]}")
torch_version = version_tuple(torch.__version__)
if torch_version < (2, 13, 0):
    raise SystemExit(f"Axolotl requires PyTorch >=2.13.0; found {torch.__version__}")
if torch_version >= (2, 16, 0):
    raise SystemExit(f"Current Axolotl main requires PyTorch <2.16.0; found {torch.__version__}")
if torch.version.hip is None:
    raise SystemExit("The base PyTorch installation is not a ROCm/HIP build.")
if version_tuple(triton.__version__) < (3, 4, 0):
    raise SystemExit(f"Axolotl requires Triton >=3.4.0; found {triton.__version__}")

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"PyTorch HIP: {torch.version.hip}")
print(f"Triton: {triton.__version__}")
print(f"PyTorch CUDA API available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    print(f"GPU: {props.name} ({arch})")
    if arch and arch.split(":", maxsplit=1)[0] != "gfx900":
        raise SystemExit(f"Expected gfx900, detected {arch}")
PY

log "Fetching Axolotl Git repository (ref: $AXOLOTL_REF)"
if [[ -d "$AXOLOTL_SOURCE/.git" ]]; then
    origin="$(git -C "$AXOLOTL_SOURCE" remote get-url origin)"
    [[ "$origin" == "$AXOLOTL_REPOSITORY" ]] || fail "Unexpected Axolotl source origin: $origin"
    [[ -z "$(git -C "$AXOLOTL_SOURCE" status --porcelain)" ]] || fail "Axolotl source has local changes. Preserve them or clean $AXOLOTL_SOURCE before updating."
    git -C "$AXOLOTL_SOURCE" fetch --no-tags origin "$AXOLOTL_REF"
    git -C "$AXOLOTL_SOURCE" checkout --detach FETCH_HEAD
elif [[ -e "$AXOLOTL_SOURCE" ]]; then
    fail "Axolotl source path exists but is not a Git checkout: $AXOLOTL_SOURCE"
else
    git clone --filter=blob:none --no-checkout "$AXOLOTL_REPOSITORY" "$AXOLOTL_SOURCE"
    git -C "$AXOLOTL_SOURCE" fetch --no-tags origin "$AXOLOTL_REF"
    git -C "$AXOLOTL_SOURCE" checkout --detach FETCH_HEAD
fi

AXOLOTL_COMMIT="$(git -C "$AXOLOTL_SOURCE" rev-parse HEAD)"
log "Using Axolotl commit $AXOLOTL_COMMIT"

[[ -f "$AXOLOTL_SOURCE/pyproject.toml" ]] || fail "Axolotl pyproject.toml was not found."
[[ -f "$REPO_DIR/activate_axolotl" ]] || fail "Axolotl activation helper is missing from the repository."
[[ -d "$AXOLOTL_SOURCE/packages/tree-recurrence" ]] || fail "Axolotl tree-recurrence package was not found."

log "Creating the Axolotl-only Python overlay"
if [[ ! -x "$APP_PYTHON" ]]; then
    [[ ! -e "$APP_VENV" ]] || fail "Invalid overlay environment exists: $APP_VENV"
    uv venv --python "$BASE_PYTHON" "$APP_VENV"
fi

APP_PYTHON_VERSION="$("$APP_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
BASE_PYTHON_VERSION="$("$BASE_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
[[ "$APP_PYTHON_VERSION" == "$BASE_PYTHON_VERSION" ]] || fail "Overlay Python $APP_PYTHON_VERSION does not match base Python $BASE_PYTHON_VERSION."

BASE_SITE="$("$BASE_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
APP_SITE="$("$APP_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[[ -d "$BASE_SITE" ]] || fail "TheRock base site-packages directory is missing: $BASE_SITE"
[[ -d "$APP_SITE" ]] || fail "Axolotl overlay site-packages directory is missing: $APP_SITE"

# Site-packages in the overlay comes first; this .pth path exposes shared base packages.
printf '%s\n' "$BASE_SITE" > "$APP_SITE/00-therock-base.pth"

# Install the TorchAO log filter before any overlay command imports torch or torchao.
install -m 0644 "$REPO_DIR/therock_log_filters.py" "$APP_SITE/therock_log_filters.py"
printf '%s\n' 'import therock_log_filters; therock_log_filters.install()' > "$APP_SITE/00-therock-log-filters.pth"

log "Verifying the TorchAO startup hook before installing dependencies"
"$APP_PYTHON" - <<'PY'
import logging
from io import StringIO

if "therock_log_filters" not in sys.modules:
    raise SystemExit("The TorchAO log filter .pth startup hook did not run.")
import therock_log_filters

# Exercise real logger dispatch by importing TorchAO before any direct torch import.
_capture = StringIO()
_handler = logging.StreamHandler(_capture)
_root_logger = logging.getLogger()
_root_logger.addHandler(_handler)
try:
    import torchao
finally:
    _root_logger.removeHandler(_handler)
    _handler.close()

_captured = _capture.getvalue()
if "Failed to load " in _captured and "torchao/_C" in _captured:
    raise SystemExit(f"TorchAO native-extension warnings escaped the startup filter: {_captured}")
if "register_constant() on Enum subclasses is deprecated" in _captured:
    raise SystemExit(f"PyTorch Enum deprecation warnings escaped the startup filter: {_captured}")

for _logger_name, _predicate in therock_log_filters.FILTERS:
    _logger = logging.getLogger(_logger_name)
    if not any(
        isinstance(_filter, therock_log_filters.MessageFilter)
        and _filter.predicate is _predicate
        for _filter in _logger.filters
    ):
        raise SystemExit(f"TorchAO log filter is not active on {_logger_name}.")

print(f"TorchAO runtime log filters verified: {therock_log_filters.__file__}")
print(f"TorchAO package: {torchao.__file__}")

import therock_raon_rda
import raon_mem
from raon_fast_rda import chunk_rda

print(f"Raon GFX900 model patcher: {therock_raon_patch.__file__}")
print(f"Raon PyTorch chunk plugin: {raon_mem.__file__}")
print(f"Raon PyTorch chunk function: {chunk_rda.__module__}.{chunk_rda.__name__}")
print(f"Raon BF16 RDA adapter: {therock_raon_rda.__file__}")
print("Raon GFX900 MLA/BF16 chunked-RDA startup hooks: enabled")
PY

log "Running the GFX900 BF16 chunked RDA forward/backward smoke test"
"$APP_PYTHON" "$REPO_DIR/tests/raon_gfx900_rda_test.py"

log "Validating the Axolotl CLI"
"$APP_ROOT/bin/axolotl" --help >/dev/null

log "Axolotl overlay installation completed"
printf '\nAxolotl source commit: %s\n' "$AXOLOTL_COMMIT"
printf 'Built bitsandbytes version: %s\n' "$BITSANDBYTES_VERSION"
printf 'Shared base: %s\n' "$BASE_VENV"
printf 'Overlay environment: %s\n' "$APP_VENV"
printf '\nActivate the Axolotl overlay with:\n  source %s/activate axolotl\n' "$THEROCK_ROOT"
printf '\nRun Axolotl with:\n  %s/bin/axolotl --help\n' "$APP_ROOT"
printf '\nNotes:\n'
printf '  - PyTorch and Triton are reused from the TheRock base.\n'
printf '  - bitsandbytes %s is built from the vendored source for gfx900.\n' "$BITSANDBYTES_VERSION"
printf '  - The bitsandbytes wheel is installed with --no-deps; framework dependencies are unchanged.\n'
printf '  - xformers is excluded for gfx900/ROCm compatibility.\n'
printf '  - Keep attn_implementation=sdpa; Raon MLA uses FlashAttention and RDA uses pinned BF16 chunked Triton KDA.\n'
