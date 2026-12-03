#!/usr/bin/env bash
set -Eeuo pipefail

# Build the exact Triton source revision required by the installed TheRock PyTorch wheel.
readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly THEROCK_ROOT="${THEROCK_ROOT:-$HOME/therock}"
readonly TARGET_VENV="$THEROCK_ROOT/.venv"
readonly TARGET_PYTHON="$TARGET_VENV/bin/python"
readonly BUILD_ROOT="${BUILD_ROOT:-$HOME/triton-gfx900-build}"
readonly SOURCE_DIR="$BUILD_ROOT/triton"
readonly BUILD_VENV="$BUILD_ROOT/build-venv"
readonly BUILD_PYTHON="$BUILD_VENV/bin/python"
readonly WHEEL_DIR="$BUILD_ROOT/wheelhouse"
readonly UPSTREAM_URL="https://github.com/triton-lang/triton.git"
readonly UPSTREAM_COMMIT="aad2a60d958f945420c5c40936b37d411fb02e89"
readonly EXPECTED_TORCH="2.15.0+rocm10.2.0a20261022"
readonly EXPECTED_TRITON="3.9.0+gitaad2a60d.rocm10.2.0a20261022"
readonly WHEEL_SUFFIX=".rocm10.2.0a20261022"
readonly PATCH_FILE="$SCRIPT_DIR/patches/triton-gfx900.patch"
readonly SMOKE_TEST="$SCRIPT_DIR/tests/gfx900_smoke.py"

log() {
    printf '[triton-gfx900] %s\n' "$*"
}

die() {
    printf '[triton-gfx900] ERROR: %s\n' "$*" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

for command_name in git bash; do
    require_command "$command_name"
done

[[ -x "$TARGET_PYTHON" ]] || die "TheRock Python environment not found: $TARGET_PYTHON"
[[ -f "$PATCH_FILE" ]] || die "Patch file not found: $PATCH_FILE"
[[ -f "$SMOKE_TEST" ]] || die "Smoke test not found: $SMOKE_TEST"

mkdir -p "$BUILD_ROOT" "$WHEEL_DIR"

log "Checking the existing TheRock/PyTorch environment"
"$TARGET_PYTHON" - <<'PY'
import sys
import torch

expected_torch = "2.15.0+rocm10.2.0a20261022"
if torch.__version__ != expected_torch:
    raise SystemExit(
        f"Expected torch {expected_torch}, found {torch.__version__}"
    )
if torch.version.hip is None:
    raise SystemExit("The selected PyTorch build is not a HIP build")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access an AMD GPU")

properties = torch.cuda.get_device_properties(0)
arch = getattr(properties, "gcnArchName", "")
if arch.split(":", maxsplit=1)[0] != "gfx900":
    raise SystemExit(f"Expected gfx900, detected {arch!r}")

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"HIP: {torch.version.hip}")
print(f"GPU: {properties.name} ({arch})")
PY

log "Preparing the pinned Triton source checkout"
if [[ -d "$SOURCE_DIR/.git" ]]; then
    remote_url="$(git -C "$SOURCE_DIR" remote get-url origin)"
    [[ "$remote_url" == "$UPSTREAM_URL" ]] ||
        die "Existing source directory has unexpected origin: $remote_url"
    git -C "$SOURCE_DIR" fetch --no-tags origin "$UPSTREAM_COMMIT"
    git -C "$SOURCE_DIR" checkout --detach "$UPSTREAM_COMMIT"
    git -C "$SOURCE_DIR" reset --hard "$UPSTREAM_COMMIT"
    git -C "$SOURCE_DIR" clean -fdx
elif [[ -e "$SOURCE_DIR" ]]; then
    die "Source path exists but is not a Git checkout: $SOURCE_DIR"
else
    git clone --filter=blob:none --no-checkout "$UPSTREAM_URL" "$SOURCE_DIR"
    git -C "$SOURCE_DIR" fetch --no-tags origin "$UPSTREAM_COMMIT"
    git -C "$SOURCE_DIR" checkout --detach "$UPSTREAM_COMMIT"
fi

actual_commit="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
[[ "$actual_commit" == "$UPSTREAM_COMMIT" ]] ||
    die "Unexpected Triton source commit: $actual_commit"

log "Initializing pinned Triton submodules"
git -C "$SOURCE_DIR" submodule update --init --recursive

log "Applying the GFX900 compatibility patch"
if git -C "$SOURCE_DIR" apply --check "$PATCH_FILE"; then
    git -C "$SOURCE_DIR" apply "$PATCH_FILE"
elif git -C "$SOURCE_DIR" apply --reverse --check "$PATCH_FILE"; then
    log "Patch is already applied"
else
    die "Patch does not apply cleanly to the pinned Triton source"
fi
git -C "$SOURCE_DIR" diff --check

log "Creating an isolated build environment"
if [[ ! -x "$BUILD_PYTHON" ]]; then
    "$TARGET_PYTHON" -m venv "$BUILD_VENV"
fi

source "$BUILD_VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install "cmake>=3.20,<4.0" "ninja>=1.11.1" "nanobind==2.10.2"

command -v cmake >/dev/null 2>&1 || die "CMake is not available in the build environment"
command -v ninja >/dev/null 2>&1 || die "Ninja is not available in the build environment"
command -v c++ >/dev/null 2>&1 || die "A C++ compiler is required; install Arch's base-devel group"

log "Building Triton $EXPECTED_TRITON"
export TRITON_WHEEL_VERSION_SUFFIX="$WHEEL_SUFFIX"
export TRITON_BUILD_PROTON=OFF
export TRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF
export TRITON_APPEND_CMAKE_ARGS="${TRITON_APPEND_CMAKE_ARGS:+${TRITON_APPEND_CMAKE_ARGS} }-DTRITON_BUILD_UT=OFF"
export MAX_JOBS="${MAX_JOBS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
export TRITON_HOME="$BUILD_ROOT/triton-home"

(
    cd "$SOURCE_DIR"
    python -m pip wheel \
        --no-build-isolation \
        --no-deps \
        --wheel-dir "$WHEEL_DIR" \
        .
)

mapfile -t wheels < <(
    find "$WHEEL_DIR" -maxdepth 1 -type f \
        -name 'triton-3.9.0+gitaad2a60d.rocm10.2.0a20261022-*.whl' \
        -print
)
[[ "${#wheels[@]}" -eq 1 ]] ||
    die "Expected exactly one wheel for $EXPECTED_TRITON; found ${#wheels[@]}"

wheel_path="${wheels[0]}"
log "Built wheel: $wheel_path"

"$BUILD_PYTHON" - "$wheel_path" "$EXPECTED_TRITON" <<'PY'
from email.parser import Parser
from pathlib import Path
import sys
import zipfile

wheel = Path(sys.argv[1])
expected_version = sys.argv[2]
with zipfile.ZipFile(wheel) as archive:
    metadata_paths = [
        name for name in archive.namelist()
        if name.endswith(".dist-info/METADATA")
    ]
    if len(metadata_paths) != 1:
        raise SystemExit(f"Expected one wheel METADATA file, found {len(metadata_paths)}")
    metadata = Parser().parsestr(archive.read(metadata_paths[0]).decode())
actual_version = metadata.get("Version")
if actual_version != expected_version:
    raise SystemExit(f"Expected wheel version {expected_version}, found {actual_version}")
print(f"Verified wheel metadata: triton=={actual_version}")
PY

log "Installing Triton without changing PyTorch or ROCm dependencies"
"$TARGET_PYTHON" -m pip install --no-deps --force-reinstall "$wheel_path"

log "Running the GFX900 kernel smoke test"
TRITON_HOME="$BUILD_ROOT/runtime-home" \
    "$TARGET_PYTHON" "$SMOKE_TEST"

log "Completed successfully"
log "Installed Triton: $EXPECTED_TRITON"
log "PyTorch and ROCm dependencies were left unchanged"
