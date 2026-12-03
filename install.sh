#!/usr/bin/env bash
set -Eeuo pipefail

# Install the pinned TheRock, PyTorch, and GFX900-patched Triton stack.
ROOT="${THEROCK_ROOT:-$HOME/therock}"
ROOT="$(mkdir -p "$ROOT" && cd "$ROOT" && pwd -P)"
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VENV="$ROOT/.venv"
PYTHON_VERSION="3.12"
ROCM_VERSION="10.2.0a20261022"
TORCH_VERSION="2.15.0+rocm10.2.0a20261022"
TORCHVISION_VERSION="0.29.2+rocm10.2.0a20261022"
TORCHAUDIO_VERSION="2.11.1+rocm10.2.0a20261022"
TRITON_VERSION="3.9.0+gitaad2a60d.rocm10.2.0a20261022"
TRITON_REPO="https://github.com/triton-lang/triton.git"
TRITON_COMMIT="aad2a60d958f945420c5c40936b37d411fb02e89"
TRITON_SRC="$ROOT/src/triton"
BUILD_VENV="$ROOT/.triton-build-venv"
WHEEL_DIR="$ROOT/cache/triton-wheelhouse"
PATCH_FILE="$REPO_DIR/patches/triton-gfx900.patch"
FLASH_ATTN_REPO="https://github.com/Dao-AILab/flash-attention.git"
FLASH_ATTN_COMMIT="a135446e42dc6af8c8e9047d55ec7632dc09dfe9"
FLASH_ATTN_SRC="$ROOT/src/flash-attention"

log() { printf '\n[therock] %s\n' "$*"; }
fail() { printf '\n[therock] ERROR: %s\n' "$*" >&2; exit 1; }

command -v pacman >/dev/null 2>&1 || fail "Arch Linux with pacman is required."
[[ "$(uname -m)" == x86_64 ]] || fail "Only x86_64 is supported."
[[ -f "$PATCH_FILE" ]] || fail "Missing GFX900 patch: $PATCH_FILE"

# Install missing host build tools automatically.
HOST_PACKAGES=()
command -v uv >/dev/null 2>&1 || HOST_PACKAGES+=(uv)
command -v git >/dev/null 2>&1 || HOST_PACKAGES+=(git)
command -v c++ >/dev/null 2>&1 || HOST_PACKAGES+=(base-devel)
if (( ${#HOST_PACKAGES[@]} )); then
    log "Installing missing host packages: ${HOST_PACKAGES[*]}"
    if (( EUID == 0 )); then
        pacman -S --needed --noconfirm "${HOST_PACKAGES[@]}"
    elif command -v sudo >/dev/null 2>&1; then
        sudo pacman -S --needed --noconfirm "${HOST_PACKAGES[@]}"
    else
        fail "Install ${HOST_PACKAGES[*]} with pacman or make sudo available."
    fi
fi
command -v uv >/dev/null 2>&1 || fail "uv is unavailable after package installation."
command -v git >/dev/null 2>&1 || fail "git is unavailable after package installation."
command -v c++ >/dev/null 2>&1 || fail "The C++ compiler is unavailable after package installation."

if [[ -e /dev/kfd && ( ! -r /dev/kfd || ! -w /dev/kfd ) ]]; then
    CURRENT_USER="$(id -un)"
    if command -v sudo >/dev/null 2>&1; then
        sudo usermod -aG video,render "$CURRENT_USER"
        fail "Added $CURRENT_USER to video/render. Log out completely, log back in, then rerun ./install.sh."
    fi
    fail "No read/write access to /dev/kfd. Add the user to video and render, log out, and rerun."
fi
[[ -e /dev/kfd ]] || log "WARNING: /dev/kfd is missing; the final GPU tests will fail until the AMDGPU driver exposes KFD."

if [[ -x "$VENV/bin/python" ]]; then
    CURRENT_PYTHON="$("$VENV/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    [[ "$CURRENT_PYTHON" == "$PYTHON_VERSION" ]] || fail "$VENV contains Python $CURRENT_PYTHON; expected $PYTHON_VERSION."
else
    [[ ! -e "$VENV" ]] || fail "$VENV exists but is not a valid virtual environment. Move it aside before reinstalling."
fi

mkdir -p "$ROOT/python" "$ROOT/cache/pip" "$ROOT/cache/uv" "$WHEEL_DIR" "$ROOT/tests" "$ROOT/patches" "$ROOT/src"
export UV_PYTHON_INSTALL_DIR="$ROOT/python"
export UV_CACHE_DIR="$ROOT/cache/uv"
export PIP_CACHE_DIR="$ROOT/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1

log "Installing managed CPython $PYTHON_VERSION"
uv python install "$PYTHON_VERSION"
if [[ ! -x "$VENV/bin/python" ]]; then
    PYTHON_BIN="$(uv python find "$PYTHON_VERSION" --managed-python)"
    [[ -x "$PYTHON_BIN" ]] || fail "uv did not find managed Python $PYTHON_VERSION."
    uv venv --seed --python "$PYTHON_BIN" "$VENV"
fi
PYTHON="$VENV/bin/python"

log "Installing TheRock $ROCM_VERSION and its pinned PyTorch stack for gfx900"
"$PYTHON" -m pip install \
    --pre \
    --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://pypi.org/simple \
    "rocm[libraries,devel,device-gfx900]==$ROCM_VERSION" \
    "torch[device-gfx900]==$TORCH_VERSION" \
    "torchvision[device-gfx900]==$TORCHVISION_VERSION" \
    "torchaudio==$TORCHAUDIO_VERSION"

log "Initializing TheRock SDK"
"$VENV/bin/rocm-sdk" init
ROCM_ROOT="$("$VENV/bin/rocm-sdk" path --root)"
ROCM_BIN="$("$VENV/bin/rocm-sdk" path --bin)"
[[ -d "$ROCM_ROOT" ]] || fail "Cannot resolve TheRock SDK root."
export ROCM_PATH="$ROCM_ROOT" HIP_PATH="$ROCM_ROOT"
[[ ! -d "$ROCM_BIN" ]] || export PATH="$ROCM_BIN:$PATH"

# Copy the standalone activation helper as soon as TheRock SDK is initialized.
install -m 0755 "$REPO_DIR/activate" "$ROOT/activate"

log "Fetching pinned Dao-AILab FlashAttention source $FLASH_ATTN_COMMIT"
if [[ -d "$FLASH_ATTN_SRC/.git" ]]; then
    [[ "$(git -C "$FLASH_ATTN_SRC" remote get-url origin)" == "$FLASH_ATTN_REPO" ]] || fail "Unexpected origin in $FLASH_ATTN_SRC."
    git -C "$FLASH_ATTN_SRC" fetch --no-tags --depth=1 origin "$FLASH_ATTN_COMMIT"
    git -C "$FLASH_ATTN_SRC" checkout --detach "$FLASH_ATTN_COMMIT"
    git -C "$FLASH_ATTN_SRC" reset --hard "$FLASH_ATTN_COMMIT"
    git -C "$FLASH_ATTN_SRC" clean -fdx
elif [[ -e "$FLASH_ATTN_SRC" ]]; then
    fail "$FLASH_ATTN_SRC exists but is not a Git checkout."
else
    git clone --filter=blob:none --no-checkout "$FLASH_ATTN_REPO" "$FLASH_ATTN_SRC"
    git -C "$FLASH_ATTN_SRC" fetch --no-tags --depth=1 origin "$FLASH_ATTN_COMMIT"
    git -C "$FLASH_ATTN_SRC" checkout --detach "$FLASH_ATTN_COMMIT"
fi
[[ "$(git -C "$FLASH_ATTN_SRC" rev-parse HEAD)" == "$FLASH_ATTN_COMMIT" ]] || fail "FlashAttention checkout is not the pinned commit."

# Resolve the base interpreter explicitly; application overlays must never own this package.
FLASH_ATTN_BASE_PYTHON="$VENV/bin/python"
[[ -x "$FLASH_ATTN_BASE_PYTHON" ]] || fail "Base Python environment is missing: $FLASH_ATTN_BASE_PYTHON"
FLASH_ATTN_BASE_PREFIX="$("$FLASH_ATTN_BASE_PYTHON" -c 'import sys; print(sys.prefix)')"
EXPECTED_BASE_PREFIX="$(cd "$VENV" && pwd -P)"
[[ "$FLASH_ATTN_BASE_PREFIX" == "$EXPECTED_BASE_PREFIX" ]] || fail "Base Python prefix mismatch: expected $EXPECTED_BASE_PREFIX, found $FLASH_ATTN_BASE_PREFIX."

log "Preparing FlashAttention build dependencies in the shared base environment $FLASH_ATTN_BASE_PREFIX"
"$FLASH_ATTN_BASE_PYTHON" -m pip install --no-deps einops packaging setuptools wheel

log "Applying the GFX900 FlashAttention API and backend patch"
"$FLASH_ATTN_BASE_PYTHON" "$REPO_DIR/tools/patch_fa.py" \
    --source "$FLASH_ATTN_SRC" \
    --backend "$REPO_DIR/patches/flash-attn-gfx900-backend.py"

log "Installing patched FlashAttention-2 into the shared base environment"
(
    cd "$FLASH_ATTN_SRC"
    FLASH_ATTENTION_GFX900_ENABLE=TRUE \
    FLASH_ATTENTION_FORCE_BUILD=TRUE \
        "$FLASH_ATTN_BASE_PYTHON" -m pip install --no-deps --no-build-isolation --force-reinstall .
)

"$FLASH_ATTN_BASE_PYTHON" - <<'PY'
from importlib import metadata

try:
    distribution = metadata.distribution("flash-attn")
except metadata.PackageNotFoundError as exc:
    raise SystemExit("FlashAttention distribution is missing from the shared base environment") from exc

print(f"Installed FlashAttention distribution: {distribution.version}")
print(f"Distribution metadata: {distribution._path}")
PY

# The FlashAttention package is installed before Triton compilation. Re-running this
# installer must not rebuild a working pinned Triton installation each time.
TRITON_READY=0
if [[ "${REBUILD_TRITON:-0}" == "1" ]]; then
    log "REBUILD_TRITON=1 requested; rebuilding patched Triton."
else
    if "$PYTHON" - "$TORCH_VERSION" "$TRITON_VERSION" <<'PY'
import sys
import torch
import triton

expected_torch, expected_triton = sys.argv[1:]
if torch.__version__ != expected_torch:
    raise SystemExit(f"Base PyTorch mismatch: expected {expected_torch}, found {torch.__version__}")
if triton.__version__ != expected_triton:
    raise SystemExit(f"Base Triton mismatch: expected {expected_triton}, found {triton.__version__}")
if torch.version.hip is None:
    raise SystemExit("The existing PyTorch installation is not a HIP build")
print(f"Existing base PyTorch: {torch.__version__}")
print(f"Existing base Triton: {triton.__version__}")
PY
    then
        if "$PYTHON" - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
        then
            log "Checking the existing Triton GFX900 kernel before deciding whether to rebuild"
            if "$PYTHON" "$REPO_DIR/tests/triton_test.py"; then
                TRITON_READY=1
                log "Existing patched Triton passed its GFX900 runtime test; skipping the Triton build."
            else
                log "Existing Triton failed its GFX900 runtime test; a patched Triton rebuild is required."
            fi
        else
            TRITON_READY=1
            log "Pinned PyTorch/Triton versions are already installed. No GPU is currently available for the early Triton check; skipping rebuild and leaving the mandatory final GPU test enabled."
        fi
    else
        log "The installed PyTorch/Triton stack does not match the pinned versions; building the pinned GFX900 Triton."
    fi
fi

if (( TRITON_READY == 1 )); then
    log "Skipping Triton source checkout and compilation; the existing base Triton is retained."
else
    log "Fetching pinned Triton source $TRITON_COMMIT"
    if [[ -d "$TRITON_SRC/.git" ]]; then
        [[ "$(git -C "$TRITON_SRC" remote get-url origin)" == "$TRITON_REPO" ]] || fail "Unexpected origin in $TRITON_SRC."
        git -C "$TRITON_SRC" fetch --no-tags origin "$TRITON_COMMIT"
        git -C "$TRITON_SRC" checkout --detach "$TRITON_COMMIT"
        git -C "$TRITON_SRC" reset --hard "$TRITON_COMMIT"
        git -C "$TRITON_SRC" clean -fdx
    elif [[ -e "$TRITON_SRC" ]]; then
        fail "$TRITON_SRC exists but is not a Git checkout."
    else
        git clone --filter=blob:none --no-checkout "$TRITON_REPO" "$TRITON_SRC"
        git -C "$TRITON_SRC" fetch --no-tags origin "$TRITON_COMMIT"
        git -C "$TRITON_SRC" checkout --detach "$TRITON_COMMIT"
    fi
    [[ "$(git -C "$TRITON_SRC" rev-parse HEAD)" == "$TRITON_COMMIT" ]] || fail "Triton checkout is not the pinned commit."
    git -C "$TRITON_SRC" submodule update --init --recursive
    
    log "Applying the GFX900 patch"
    git -C "$TRITON_SRC" apply --check "$PATCH_FILE"
    git -C "$TRITON_SRC" apply "$PATCH_FILE"
    git -C "$TRITON_SRC" diff --check
    
    log "Preparing isolated Triton build tools"
    if [[ ! -x "$BUILD_VENV/bin/python" ]]; then
        "$PYTHON" -m venv "$BUILD_VENV"
    fi
    BUILD_PYTHON="$BUILD_VENV/bin/python"
    "$BUILD_PYTHON" -m pip install --upgrade pip setuptools wheel
    "$BUILD_PYTHON" -m pip install 'cmake>=3.20,<4.0' 'ninja>=1.11.1' 'nanobind==2.10.2'
    
    MAX_JOBS="${MAX_JOBS:-4}"
    [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] || fail "MAX_JOBS must be a positive integer."
    export TRITON_WHEEL_VERSION_SUFFIX=".rocm$ROCM_VERSION"
    export TRITON_BUILD_PROTON=OFF
    export TRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF
    export TRITON_APPEND_CMAKE_ARGS="${TRITON_APPEND_CMAKE_ARGS:+${TRITON_APPEND_CMAKE_ARGS} }-DTRITON_BUILD_UT=OFF"
    export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
    export TRITON_HOME="$ROOT/cache/triton-home"
    export PYTORCH_ROCM_ARCH=gfx900
    
    log "Building patched Triton $TRITON_VERSION (MAX_JOBS=$MAX_JOBS)"
    rm -f "$WHEEL_DIR"/triton-*.whl
    (
        cd "$TRITON_SRC"
        "$BUILD_PYTHON" -m pip wheel --no-build-isolation --no-deps --wheel-dir "$WHEEL_DIR" .
    )
    mapfile -t WHEELS < <(find "$WHEEL_DIR" -maxdepth 1 -type f -name 'triton-3.9.0+gitaad2a60d.rocm10.2.0a20261022-*.whl' -print)
    (( ${#WHEELS[@]} == 1 )) || fail "Expected one Triton wheel, found ${#WHEELS[@]}."
    WHEEL="${WHEELS[0]}"
    "$BUILD_PYTHON" - "$WHEEL" "$TRITON_VERSION" <<'PY'
    from email.parser import Parser
    from pathlib import Path
    import sys
    import zipfile
    
    wheel = Path(sys.argv[1])
    expected = sys.argv[2]
    with zipfile.ZipFile(wheel) as archive:
        metadata_files = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise SystemExit(f"Expected one METADATA file, found {len(metadata_files)}")
        actual = Parser().parsestr(archive.read(metadata_files[0]).decode()).get("Version")
    if actual != expected:
        raise SystemExit(f"Expected Triton {expected}, found {actual}")
    print(f"Wheel metadata verified: triton=={actual}")
    PY
    
    log "Installing patched Triton without changing PyTorch or ROCm dependencies"
    "$PYTHON" -m pip install --no-deps --force-reinstall "$WHEEL"
    "$PYTHON" -m pip check
    "$PYTHON" - "$TORCH_VERSION" "$TRITON_VERSION" <<'PY'
    import sys
    import torch
    import triton
    
    expected_torch, expected_triton = sys.argv[1:]
    if torch.__version__ != expected_torch:
        raise SystemExit(f"Expected PyTorch {expected_torch}, found {torch.__version__}")
    if triton.__version__ != expected_triton:
        raise SystemExit(f"Expected Triton {expected_triton}, found {triton.__version__}")
    if torch.version.hip is None:
        raise SystemExit("Installed PyTorch is not a HIP build")
    print(f"PyTorch: {torch.__version__}")
    print(f"Triton: {triton.__version__}")
    print(f"HIP: {torch.version.hip}")
    PY
fi

log "Verifying FlashAttention is imported from the shared base environment"
FLASH_ATTENTION_GFX900_ENABLE=TRUE "$FLASH_ATTN_BASE_PYTHON" - "$EXPECTED_BASE_PREFIX" <<'PY'
from pathlib import Path
import sys

import flash_attn
from flash_attn.flash_attn_interface import USE_GFX900

base_prefix = Path(sys.argv[1]).resolve()
package_path = Path(flash_attn.__file__).resolve()
try:
    package_path.relative_to(base_prefix)
except ValueError as exc:
    raise SystemExit(
        f"FlashAttention was not installed in the shared base environment: {package_path}"
    ) from exc

if not USE_GFX900:
    raise SystemExit("FlashAttention did not activate its GFX900 backend")

print(f"FlashAttention: {flash_attn.__version__}")
print(f"FlashAttention package: {package_path}")
print(f"Shared base environment: {base_prefix}")
print("FlashAttention GFX900 backend: enabled")
PY
"$FLASH_ATTN_BASE_PYTHON" -m pip check

log "Installing runtime tests, patches, and README"
cp "$REPO_DIR/tests/smoke_test.py" "$ROOT/tests/smoke_test.py"
cp "$REPO_DIR/tests/triton_test.py" "$ROOT/tests/triton_test.py"
cp "$REPO_DIR/tests/flash_attn_gfx900_test.py" "$ROOT/tests/flash_attn_gfx900_test.py"
cp "$PATCH_FILE" "$ROOT/patches/triton-gfx900.patch"
cp "$REPO_DIR/patches/flash-attn-gfx900-backend.py" "$ROOT/patches/flash-attn-gfx900-backend.py"
cp "$REPO_DIR/README.md" "$ROOT/README.md"
cp "$REPO_DIR/install.sh" "$ROOT/install.sh"
chmod +x "$ROOT/install.sh" "$ROOT/tests/smoke_test.py" "$ROOT/tests/triton_test.py" "$ROOT/tests/flash_attn_gfx900_test.py"


log "Running mandatory PyTorch and Triton GFX900 GPU tests"
TRITON_HOME="$ROOT/cache/triton-runtime" "$PYTHON" "$ROOT/tests/smoke_test.py"

log "TheRock + PyTorch + patched Triton installation completed successfully"
printf '\nActivate with: source %q\n' "$ROOT/activate"
printf 'Environment: %s\n' "$ROOT"
printf 'PyTorch: %s\nTriton: %s\nROCm: %s\n' "$TORCH_VERSION" "$TRITON_VERSION" "$ROCM_VERSION"
printf 'FlashAttention commit: %s\n' "$FLASH_ATTN_COMMIT"
printf 'Triton rebuild override: REBUILD_TRITON=1\n'
