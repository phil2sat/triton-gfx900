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
TRITON_VERSION_PATCHER="$REPO_DIR/tools/patch_triton_version.py"
TRITON_PATCH_STATE="$ROOT/cache/triton-gfx900-patch.sha256"
FLASH_ATTN_REPO="https://github.com/Dao-AILab/flash-attention.git"
FLASH_ATTN_COMMIT="a135446e42dc6af8c8e9047d55ec7632dc09dfe9"
FLASH_ATTN_SRC="$ROOT/src/flash-attention"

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

log() { printf '\n[therock] %s\n' "$*"; }
fail() { printf '\n[therock] ERROR: %s\n' "$*" >&2; exit 1; }

command -v pacman >/dev/null 2>&1 || fail "Arch Linux with pacman is required."
[[ "$(uname -m)" == x86_64 ]] || fail "Only x86_64 is supported."
[[ -f "$PATCH_FILE" ]] || fail "Missing GFX900 patch: $PATCH_FILE"
[[ -f "$TRITON_VERSION_PATCHER" ]] || fail "Missing Triton version patcher: $TRITON_VERSION_PATCHER"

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
    "rocm[libraries,devel,profiler,device-gfx900]==$ROCM_VERSION" \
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

# ROCprofiler belongs to the shared base environment, not the Axolotl overlay.
ROCPROFV3="$VENV/bin/rocprofv3"
[[ -x "$ROCPROFV3" ]] || fail "rocprofv3 is missing from the TheRock base environment: $ROCPROFV3. The base install must include rocm[profiler]."
"$ROCPROFV3" --help >/dev/null 2>&1 || fail "rocprofv3 exists in the base environment but cannot be executed: $ROCPROFV3"
log "Verified ROCprofiler in the shared base environment: $ROCPROFV3"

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
        "$FLASH_ATTN_BASE_PYTHON" "$REPO_DIR/tools/pip_quiet.py" install --no-deps --no-build-isolation --force-reinstall .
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

# Rebuild Triton only when the GFX900 patch inputs have changed.
# The version patcher is part of the fingerprint because it controls wheel metadata.
TRITON_PATCH_HASH="$(
    {
        sha256sum "$PATCH_FILE" | awk '{print $1}'
        sha256sum "$TRITON_VERSION_PATCHER" | awk '{print $1}'
    } | sha256sum | awk '{print $1}'
)"
TRITON_BUILD_REQUIRED=1
if [[ -f "$TRITON_PATCH_STATE" ]]; then
    PREVIOUS_TRITON_PATCH_HASH="$(<"$TRITON_PATCH_STATE")"
    if [[ "$PREVIOUS_TRITON_PATCH_HASH" == "$TRITON_PATCH_HASH" ]]; then
        INSTALLED_TRITON_VERSION="$("$PYTHON" -c 'import importlib.metadata; print(importlib.metadata.version("triton"))' 2>/dev/null || true)"
        INSTALLED_TRITON_MODULE_VERSION="$("$PYTHON" -c 'import triton; print(triton.__version__)' 2>/dev/null || true)"
        if [[ "$INSTALLED_TRITON_VERSION" != "$TRITON_VERSION" || "$INSTALLED_TRITON_MODULE_VERSION" != "$TRITON_VERSION" ]]; then
            mapfile -t CACHED_TRITON_WHEELS < <(find "$WHEEL_DIR" -maxdepth 1 -type f -name 'triton-3.9.0+gitaad2a60d.rocm10.2.0a20261022-*.whl' -print)
            (( ${#CACHED_TRITON_WHEELS[@]} == 1 )) || fail "The GFX900 patch is unchanged and Triton will not be rebuilt. The cached patched Triton wheel is unavailable."
            log "Restoring the cached patched Triton wheel without recompiling because the GFX900 patch is unchanged."
            "$PYTHON" -m pip install --no-deps --force-reinstall "${CACHED_TRITON_WHEELS[0]}"
            INSTALLED_TRITON_VERSION="$("$PYTHON" -c 'import importlib.metadata; print(importlib.metadata.version("triton"))')"
            INSTALLED_TRITON_MODULE_VERSION="$("$PYTHON" -c 'import triton; print(triton.__version__)')"
        fi
        [[ "$INSTALLED_TRITON_VERSION" == "$TRITON_VERSION" ]] || fail "Triton distribution version mismatch: expected $TRITON_VERSION, found $INSTALLED_TRITON_VERSION."
        [[ "$INSTALLED_TRITON_MODULE_VERSION" == "$TRITON_VERSION" ]] || fail "Triton runtime version mismatch: expected $TRITON_VERSION, found $INSTALLED_TRITON_MODULE_VERSION."
        TRITON_BUILD_REQUIRED=0
        log "GFX900 Triton patch is unchanged ($TRITON_PATCH_HASH); reusing Triton $INSTALLED_TRITON_VERSION without recompilation."
    else
        log "GFX900 Triton patch changed ($PREVIOUS_TRITON_PATCH_HASH -> $TRITON_PATCH_HASH); rebuilding Triton."
    fi
else
    log "No successful GFX900 Triton patch build is recorded; building the pinned Triton wheel once."
fi

if (( TRITON_BUILD_REQUIRED == 1 )); then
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

    log "Pinning the Triton wheel version"
    "$PYTHON" "$TRITON_VERSION_PATCHER" --source "$TRITON_SRC"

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

    MAX_JOBS="${MAX_JOBS:-$(default_build_jobs)}"
    [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] || fail "MAX_JOBS must be a positive integer."
    export TRITON_BUILD_PROTON=OFF
    export TRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF
    export TRITON_APPEND_CMAKE_ARGS="${TRITON_APPEND_CMAKE_ARGS:+${TRITON_APPEND_CMAKE_ARGS} }-DTRITON_BUILD_UT=OFF"
    # Export MAX_JOBS: Triton's setup.py otherwise defaults to 2x CPU cores (-j16) and ignores CMAKE_BUILD_PARALLEL_LEVEL.
    export MAX_JOBS
    export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
    export TRITON_HOME="$ROOT/cache/triton-home"
    export PYTORCH_ROCM_ARCH=gfx900

    log "Building patched Triton $TRITON_VERSION (MAX_JOBS=$MAX_JOBS)"
    rm -f "$WHEEL_DIR"/triton-*.whl
    (
        cd "$TRITON_SRC"
        "$BUILD_PYTHON" "$REPO_DIR/tools/pip_quiet.py" wheel --no-build-isolation --no-deps --wheel-dir "$WHEEL_DIR" .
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
print(f"Verified Triton wheel metadata: {actual}")
PY

    log "Installing patched Triton without changing PyTorch or ROCm dependencies"
    "$PYTHON" -m pip install --no-deps --force-reinstall "$WHEEL"
    "$PYTHON" -m pip check
    INSTALLED_TRITON_VERSION="$("$PYTHON" -c 'import importlib.metadata; print(importlib.metadata.version("triton"))')"
    [[ "$INSTALLED_TRITON_VERSION" == "$TRITON_VERSION" ]] || fail "Installed Triton package version mismatch: expected $TRITON_VERSION, found $INSTALLED_TRITON_VERSION."

    log "Running the patched Triton GFX900 runtime test before recording the patch fingerprint"
    "$PYTHON" "$REPO_DIR/tests/triton_test.py"
    printf '%s\n' "$TRITON_PATCH_HASH" > "$TRITON_PATCH_STATE.tmp"
    mv -f "$TRITON_PATCH_STATE.tmp" "$TRITON_PATCH_STATE"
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
cp "$REPO_DIR/patches/flash-attn-gfx900-kernel.py" "$ROOT/patches/flash-attn-gfx900-kernel.py"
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
