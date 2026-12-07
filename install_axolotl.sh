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
import sys

if "therock_log_filters" not in sys.modules:
    raise SystemExit("TorchAO log filters did not load from the Axolotl .pth startup hook.")

import therock_log_filters
for logger_name, predicate in therock_log_filters.FILTERS:
    logger = logging.getLogger(logger_name)
    if not any(
        isinstance(item, therock_log_filters.MessageFilter)
        and item.predicate is predicate
        for item in logger.filters
    ):
        raise SystemExit(f"TorchAO log filter is not active on {logger_name}.")

print(f"TorchAO startup filter: {therock_log_filters.__file__}")
PY

log "Pinning shared framework packages to their installed base versions"
"$BASE_PYTHON" - "$CONSTRAINTS_FILE" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

target = Path(sys.argv[1])
packages = ("torch", "triton", "torchvision", "torchaudio")
lines = []
for package in packages:
    try:
        installed = version(package)
    except PackageNotFoundError:
        if package in ("torch", "triton"):
            raise SystemExit(f"Required base package is missing: {package}")
        continue
    lines.append(f"{package}==={installed}")
target.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(target.read_text(encoding="utf-8"), end="")
PY

log "Preparing overlay build tools"
uv pip install --python "$APP_PYTHON" \
    --constraint "$CONSTRAINTS_FILE" \
    "packaging>=26.0" \
    "setuptools>=70.1" \
    "setuptools_scm>=8" \
    wheel

log "Resolving Axolotl main dependencies without replacing the base framework"
"$APP_PYTHON" - "$AXOLOTL_SOURCE/pyproject.toml" "$REQUIREMENTS_FILE" "$SKIP_REQUIREMENTS" <<'PY'
from pathlib import Path
import re
import sys
import tomllib

from packaging.markers import default_environment
from packaging.requirements import Requirement

pyproject_path = Path(sys.argv[1])
requirements_path = Path(sys.argv[2])
skip = {name.strip().lower().replace("_", "-") for name in sys.argv[3].split(",")}

with pyproject_path.open("rb") as stream:
    project = tomllib.load(stream)["project"]

environment = default_environment()
requirements = []
skipped = []
for raw in project.get("dependencies", []):
    requirement = Requirement(raw)
    normalized_name = re.sub(r"[-_.]+", "-", requirement.name).lower()
    if requirement.marker and not requirement.marker.evaluate(environment):
        continue
    if normalized_name in skip:
        skipped.append(str(requirement))
    else:
        requirements.append(str(requirement))

requirements_path.write_text("\n".join(requirements) + "\n", encoding="utf-8")
print(f"Resolved {len(requirements)} active Axolotl dependencies for this platform.")
print("Shared or GFX900-excluded packages:")
for item in skipped:
    print(f"  - {item}")
PY

log "Checking that the resolver sees the shared TheRock packages"
UV_PACKAGE_LIST="$(uv pip list --python "$APP_PYTHON" --format freeze)"
if ! printf '%s\n' "$UV_PACKAGE_LIST" | grep -qi '^torch==' ||
   ! printf '%s\n' "$UV_PACKAGE_LIST" | grep -qi '^triton=='; then
    log "uv does not enumerate packages exposed by the .pth bridge; switching dependency resolution to pip."
    uv pip install --python "$APP_PYTHON" pip
    PACKAGE_INSTALLER=("$APP_PYTHON" -m pip install)
else
    PACKAGE_INSTALLER=(uv pip install --python "$APP_PYTHON")
fi

log "Installing Axolotl runtime dependencies into the overlay"
"${PACKAGE_INSTALLER[@]}" \
    --constraint "$CONSTRAINTS_FILE" \
    --requirement "$REQUIREMENTS_FILE"

log "Validating vendored bitsandbytes source and checking the cached GFX900 build"
[[ -f "$BITSANDBYTES_SOURCE/CMakeLists.txt" ]] || fail "Vendored bitsandbytes CMakeLists.txt is missing."
[[ -f "$BITSANDBYTES_SOURCE/pyproject.toml" ]] || fail "Vendored bitsandbytes pyproject.toml is missing."

"$BASE_PYTHON" - "$BITSANDBYTES_SOURCE" "$BITSANDBYTES_VERSION" <<'PY'
import ast
from pathlib import Path
import sys

source = Path(sys.argv[1]).resolve()
expected_version = sys.argv[2]
init_file = source / "bitsandbytes" / "__init__.py"
tree = ast.parse(init_file.read_text(encoding="utf-8"), filename=str(init_file))
version = next(
    (
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ),
    None,
)
if version != expected_version:
    raise SystemExit(
        f"Vendored bitsandbytes version mismatch: expected {expected_version}, found {version}"
    )

forbidden_suffixes = {".so", ".pyc", ".pyo", ".o", ".a", ".dll", ".dylib", ".whl"}
for path in source.rglob("*"):
    if path.is_file() and (
        path.suffix.lower() in forbidden_suffixes or "__pycache__" in path.parts
    ):
        raise SystemExit(
            f"Vendored source contains a generated binary/cache artifact: {path}"
        )

print(f"Vendored bitsandbytes version: {version}")
PY

BITSANDBYTES_BUILD_STATE="$THEROCK_ROOT/cache/bitsandbytes-gfx900-build-state"
BITSANDBYTES_EXPECTED_STATE="${BITSANDBYTES_VERSION}|gfx900"
mkdir -p "$(dirname -- "$BITSANDBYTES_BUILD_STATE")"

BITSANDBYTES_SKIP_BUILD=0
BITSANDBYTES_STATE_CHANGED=0
if [[ -f "$BITSANDBYTES_BUILD_STATE" ]] &&
   [[ "$(cat "$BITSANDBYTES_BUILD_STATE")" != "$BITSANDBYTES_EXPECTED_STATE" ]]; then
    BITSANDBYTES_STATE_CHANGED=1
    log "Cached bitsandbytes build version/target changed; a rebuild is required."
fi
# A changed build state must skip the cache check and fall through to the rebuild branch.
if [[ "$BITSANDBYTES_STATE_CHANGED" == "0" ]] && "$APP_PYTHON" - "$BITSANDBYTES_VERSION" <<'PY'
from importlib import metadata
from pathlib import Path
import sys

expected_version = sys.argv[1]

try:
    installed_version = metadata.version("bitsandbytes")
    if installed_version != expected_version:
        raise RuntimeError(
            f"Installed version {installed_version} does not match {expected_version}"
        )

    import torch
    import bitsandbytes
    import bitsandbytes.cextension as cextension

    if torch.version.hip is None:
        raise RuntimeError("The installed PyTorch package is not a ROCm build")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot detect the ROCm GPU")
    if isinstance(
        cextension.lib,
        cextension.ErrorHandlerMockBNBNativeLibrary,
    ):
        raise RuntimeError(
            f"bitsandbytes native library failed to load: {cextension.lib.error_msg}"
        )

    native_library = Path(cextension.lib._lib._name).resolve()
    if not native_library.is_file():
        raise RuntimeError(f"Native library does not exist: {native_library}")
    if "rocm72" in native_library.name.lower():
        raise RuntimeError(f"Obsolete ROCm 7.2 native library detected: {native_library}")

    print(f"Cached bitsandbytes version: {installed_version}")
    print(f"Cached native library: {native_library}")
    print(f"PyTorch HIP runtime: {torch.version.hip}")
except Exception as exc:
    print(f"Cached bitsandbytes build is not reusable: {exc}")
    raise SystemExit(1)
PY
then
    BITSANDBYTES_SKIP_BUILD=1
    log "Existing bitsandbytes $BITSANDBYTES_VERSION GFX900 build is valid; skipping CMake, compilation, and wheel packaging."
else
    log "No valid cached bitsandbytes $BITSANDBYTES_VERSION GFX900 build found; compiling."

    [[ -x "$BUILD_PYTHON" ]] || fail "The shared Triton build environment is missing: $BUILD_PYTHON. Run ./install.sh first."

    # Reuse the isolated CMake/Ninja toolchain already prepared by install.sh.
    export PATH="$BUILD_VENV/bin:$PATH"
    command -v cmake >/dev/null 2>&1 || fail "CMake is missing from $BUILD_VENV."
    command -v ninja >/dev/null 2>&1 || fail "Ninja is missing from $BUILD_VENV."

    if [[ -z "${ROCM_PATH:-}" && -x "$BASE_VENV/bin/rocm-sdk" ]]; then
        ROCM_ROOT="$("$BASE_VENV/bin/rocm-sdk" path --root)" || fail "Unable to resolve TheRock SDK root."
        ROCM_BIN="$("$BASE_VENV/bin/rocm-sdk" path --bin)" || fail "Unable to resolve TheRock SDK binary directory."
        export ROCM_PATH="$ROCM_ROOT" HIP_PATH="$ROCM_ROOT"
        [[ ! -d "$ROCM_BIN" ]] || export PATH="$ROCM_BIN:$PATH"
    fi
    [[ -n "${ROCM_PATH:-}" ]] || fail "ROCM_PATH is not configured. Activate the TheRock environment first."
    command -v hipconfig >/dev/null 2>&1 || fail "hipconfig is missing from the active TheRock SDK."
    export CMAKE_PREFIX_PATH="$ROCM_PATH${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

    BITSANDBYTES_BUILD_JOBS="${MAX_JOBS:-$(default_build_jobs)}"
    [[ "$BITSANDBYTES_BUILD_JOBS" =~ ^[1-9][0-9]*$ ]] || fail "MAX_JOBS must be a positive integer."

    # Build outside the repository so CMake artifacts never pollute the vendored source.
    rm -rf "$BITSANDBYTES_BUILD_SOURCE" "$BITSANDBYTES_WHEEL_DIR"
    mkdir -p "$(dirname -- "$BITSANDBYTES_BUILD_SOURCE")" "$BITSANDBYTES_WHEEL_DIR"
    cp -a "$BITSANDBYTES_SOURCE" "$BITSANDBYTES_BUILD_SOURCE"
    rm -rf "$BITSANDBYTES_BUILD_DIR"

    export BNB_ROCM_ARCH="gfx900"
    export PYTORCH_ROCM_ARCH="gfx900"
    export CMAKE_BUILD_PARALLEL_LEVEL="$BITSANDBYTES_BUILD_JOBS"

    log "Configuring bitsandbytes HIP build for gfx900"
    cmake -S "$BITSANDBYTES_BUILD_SOURCE" -B "$BITSANDBYTES_BUILD_DIR" \
        -G Ninja \
        -DCOMPUTE_BACKEND=hip \
        -DBNB_ROCM_ARCH=gfx900 \
        -DCMAKE_HIP_ARCHITECTURES=gfx900 \
        -DCMAKE_BUILD_TYPE=Release

    log "Compiling bitsandbytes native library"
    cmake --build "$BITSANDBYTES_BUILD_DIR" --parallel "$BITSANDBYTES_BUILD_JOBS"

    mapfile -t BUILT_NATIVE_LIBRARIES < <(find "$BITSANDBYTES_BUILD_SOURCE/bitsandbytes" -maxdepth 1 -type f -name 'libbitsandbytes_rocm*.so' -print)
    (( ${#BUILT_NATIVE_LIBRARIES[@]} == 1 )) || fail "Expected one freshly built ROCm native library, found ${#BUILT_NATIVE_LIBRARIES[@]}."
    [[ "$(basename -- "${BUILT_NATIVE_LIBRARIES[0]}")" != *rocm72* ]] || fail "The build produced an obsolete ROCm 7.2 library."

    log "Packaging bitsandbytes source and the freshly built native library"
    (
        cd "$BITSANDBYTES_BUILD_SOURCE"
        BNB_SKIP_CMAKE=1 "$BUILD_PYTHON" "$REPO_DIR/tools/pip_quiet.py" wheel \
            --no-deps \
            --wheel-dir "$BITSANDBYTES_WHEEL_DIR" \
            .
    )

    mapfile -t BITSANDBYTES_WHEELS < <(find "$BITSANDBYTES_WHEEL_DIR" -maxdepth 1 -type f -name 'bitsandbytes-*.whl' -print)
    (( ${#BITSANDBYTES_WHEELS[@]} == 1 )) || fail "Expected one bitsandbytes wheel, found ${#BITSANDBYTES_WHEELS[@]}."
    BITSANDBYTES_WHEEL="${BITSANDBYTES_WHEELS[0]}"

    "$BUILD_PYTHON" - "$BITSANDBYTES_WHEEL" "$BITSANDBYTES_VERSION" <<'PY'
from email.parser import Parser
from pathlib import Path
import sys
import zipfile

wheel = Path(sys.argv[1])
expected_version = sys.argv[2]
with zipfile.ZipFile(wheel) as archive:
    metadata_files = [
        name for name in archive.namelist()
        if name.endswith(".dist-info/METADATA")
    ]
    if len(metadata_files) != 1:
        raise SystemExit(
            f"Expected one wheel METADATA file, found {len(metadata_files)}"
        )
    metadata = Parser().parsestr(
        archive.read(metadata_files[0]).decode("utf-8")
    )
    actual_version = metadata.get("Version")
    if actual_version != expected_version:
        raise SystemExit(
            f"Expected bitsandbytes {expected_version}, found {actual_version}"
        )
    native_libraries = [
        name for name in archive.namelist()
        if name.startswith("bitsandbytes/libbitsandbytes_rocm")
        and name.endswith(".so")
    ]
    if len(native_libraries) != 1:
        raise SystemExit(
            f"Expected one ROCm native library in the wheel, found {native_libraries}"
        )
    if any("rocm72" in name.lower() for name in native_libraries):
        raise SystemExit(
            f"Refusing to install an old ROCm 7.2 native library: {native_libraries[0]}"
        )

print(f"Verified bitsandbytes wheel: {actual_version}")
print(f"Included native library: {native_libraries[0]}")
PY

    log "Installing the locally built bitsandbytes wheel without resolving dependencies"
    uv pip uninstall --python "$APP_PYTHON" bitsandbytes >/dev/null 2>&1 || true
    uv pip install --python "$APP_PYTHON" --no-deps "$BITSANDBYTES_WHEEL"
fi

log "Verifying the active GFX900 bitsandbytes native library"
"$APP_PYTHON" - "$BITSANDBYTES_VERSION" <<'PY'
from importlib import metadata
from pathlib import Path
import sys

import bitsandbytes
import bitsandbytes.cextension as cextension
import torch

expected_version = sys.argv[1]
installed_version = metadata.version("bitsandbytes")
if installed_version != expected_version:
    raise SystemExit(
        f"Expected bitsandbytes {expected_version}; found {installed_version}"
    )
if torch.version.hip is None:
    raise SystemExit("The installed PyTorch package is not a ROCm build.")
if not torch.cuda.is_available():
    raise SystemExit(
        "PyTorch cannot detect the ROCm GPU; refusing to accept an unverified CPU-only load."
    )
if isinstance(cextension.lib, cextension.ErrorHandlerMockBNBNativeLibrary):
    raise SystemExit(
        f"bitsandbytes failed to load its native library: {cextension.lib.error_msg}"
    )

native_library = Path(cextension.lib._lib._name).resolve()
if not native_library.is_file():
    raise SystemExit(f"The loaded bitsandbytes native library does not exist: {native_library}")
if "rocm72" in native_library.name.lower():
    raise SystemExit(f"Loaded an obsolete ROCm 7.2 native library: {native_library}")

print(f"bitsandbytes: {installed_version} -> {Path(bitsandbytes.__file__).resolve()}")
print(f"Native library: {native_library}")
print(f"PyTorch HIP runtime: {torch.version.hip}")
PY

printf '%s\n' "$BITSANDBYTES_EXPECTED_STATE" > "$BITSANDBYTES_BUILD_STATE"
if [[ "$BITSANDBYTES_SKIP_BUILD" == "1" ]]; then
    log "Compile stop active: bitsandbytes $BITSANDBYTES_VERSION already exists; no compilation was performed."
else
    log "Compile stop recorded: bitsandbytes $BITSANDBYTES_EXPECTED_STATE"
fi


log "Installing Axolotl's in-tree tree-recurrence package"
uv pip install --python "$APP_PYTHON" \
    --no-deps \
    --no-build-isolation \
    --editable "$AXOLOTL_SOURCE/packages/tree-recurrence"

log "Installing Axolotl from Git source (editable, no dependency resolver)"
uv pip install --python "$APP_PYTHON" \
    --no-deps \
    --no-build-isolation \
    --editable "$AXOLOTL_SOURCE"

log "Fetching pinned Flash Linear Attention Triton kernels"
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
printf '%s\n' "$FLA_SOURCE" > "$APP_SITE/00-fla.pth"

log "Verifying the pinned FLA KDA implementation through the Axolotl overlay"
FLA_TRIL_PRECISION=ieee "$APP_PYTHON" - "$FLA_COMMIT" "$FLA_SOURCE" <<'PY'
from pathlib import Path
import subprocess
import sys

expected_commit, source_path = sys.argv[1:]
import fla
from fla.ops.kda import chunk_kda

actual_commit = subprocess.check_output(
    ["git", "-C", source_path, "rev-parse", "HEAD"],
    text=True,
).strip()
if actual_commit != expected_commit:
    raise SystemExit(f"Expected FLA commit {expected_commit}, found {actual_commit}")
if Path(fla.__file__).resolve().parent.parent != Path(source_path).resolve():
    raise SystemExit(f"FLA imported from an unexpected path: {fla.__file__}")
print(f"FLA source commit: {actual_commit}")
print(f"FLA package: {Path(fla.__file__).resolve()}")
print(f"Chunked KDA: {chunk_kda.__module__}.{chunk_kda.__name__}")
PY

log "Verifying shared framework imports and package origins"
"$APP_PYTHON" - "$BASE_SITE" <<'PY'
from importlib import import_module, metadata
from pathlib import Path
import sys

base_site = Path(sys.argv[1]).resolve()
for name in ("torch", "triton"):
    module = import_module(name)
    origin = Path(module.__file__).resolve()
    if base_site not in origin.parents:
        raise SystemExit(f"{name} was shadowed or copied into the overlay: {origin}")
    print(f"{name} {metadata.version(name)} -> {origin}")

import axolotl
print(f"Axolotl {axolotl.__version__} -> {Path(axolotl.__file__).resolve()}")
PY

log "Checking dependency consistency"
set +e
PIP_CHECK_OUTPUT="$("$APP_PYTHON" -m pip check 2>&1)"
PIP_CHECK_STATUS=$?
set -e
if (( PIP_CHECK_STATUS != 0 )); then
    printf '%s\n' "$PIP_CHECK_OUTPUT"
    unexpected="$(printf '%s\n' "$PIP_CHECK_OUTPUT" | grep -Ev '^axolotl .* has requirement (bitsandbytes|xformers).* but you have ' || true)"
    [[ -z "$unexpected" ]] || fail "Unexpected dependency conflicts were found in the Axolotl overlay."
    log "The known-working bitsandbytes version override and the GFX900 xformers exclusion are active."
else
    log "pip check: no dependency conflicts."
fi

log "Creating Axolotl activation and launcher commands"
install -m 0644 "$REPO_DIR/activate_axolotl" "$APP_ROOT/activate"

mkdir -p "$APP_ROOT/bin"
cat > "$APP_ROOT/bin/axolotl" <<'LAUNCHER_EOF'
#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "$BASH_SOURCE")/.." && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/activate"
exec "$SCRIPT_DIR/.venv/bin/axolotl" "$@"
LAUNCHER_EOF
chmod 0755 "$APP_ROOT/bin/axolotl"

log "Installing the Axolotl Raon A/B and profiling runners"
[[ -f "$REPO_DIR/run_raon_ab.py" ]] || fail "Raon A/B runner is missing from the repository."
[[ -x "$REPO_DIR/raon-ab" ]] || fail "Raon A/B launcher is missing or not executable from the repository."
install -m 0644 "$REPO_DIR/run_raon_ab.py" "$APP_VENV/bin/run_raon_ab.py"
install -m 0755 "$REPO_DIR/raon-ab" "$APP_VENV/bin/raon-ab"
[[ -f "$REPO_DIR/raon_profile.py" ]] || fail "Raon profiling runner is missing."
[[ -f "$REPO_DIR/raon-profile" ]] || fail "Raon profiling launcher is missing."
install -m 0644 "$REPO_DIR/raon_profile.py" "$APP_VENV/bin/raon_profile.py"
install -m 0755 "$REPO_DIR/raon-profile" "$APP_VENV/bin/raon-profile"
[[ -s "$APP_VENV/bin/raon_profile.py" ]] || fail "Installed profiling runner is missing or empty."
"$APP_VENV/bin/raon-profile" --help >/dev/null
[[ -s "$APP_VENV/bin/run_raon_ab.py" ]] || fail "Installed A/B runner is missing or empty."
"$APP_VENV/bin/raon-ab" --help >/dev/null

log "Installing the Raon GFX900 MLA and RDA memory patches"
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
# Drop the older inline torchao filter block (superseded by therock_log_filters.py).
"$APP_PYTHON" - "$SITE_CUSTOMIZE" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
cleaned = re.sub(
    r"\n?# TheRock torchao CUDA extension warning filter\n.*?"
    r"_therock_logging\.getLogger\(\"torchao\"\)\.addFilter\(_TheRockTorchaoCudaExtFilter\(\)\)\n",
    "\n",
    text,
    flags=re.S,
)
if cleaned != text:
    path.write_text(cleaned, encoding="utf-8")
PY
install -m 0644 "$REPO_DIR/therock_log_filters.py" "$APP_SITE/therock_log_filters.py"
printf '%s\n' 'import therock_log_filters; therock_log_filters.install()' > "$APP_SITE/00-therock-log-filters.pth"
if ! grep -Fq "import therock_log_filters" "$SITE_CUSTOMIZE"; then
    cat >> "$SITE_CUSTOMIZE" <<'PY'

# TheRock log noise filters (torchao NVIDIA-only extensions, Enum register_constant notice)
import therock_log_filters
therock_log_filters.install()
PY
fi
"$APP_PYTHON" - <<'PY'
import os
import sys
import therock_raon_patch

if os.environ.get("FLA_TRIL_PRECISION") != "ieee":
    raise SystemExit("FLA_TRIL_PRECISION=ieee was not configured before imports.")

if not any(
    getattr(item, "_therock_raon_patch_hook", False)
    for item in sys.meta_path
):
    raise SystemExit("The Raon Transformers import hook was not activated by sitecustomize.")

import logging
from io import StringIO

if "therock_log_filters" not in sys.modules:
    raise SystemExit("The TorchAO log filter .pth startup hook did not run.")
import therock_log_filters

# Import TorchAO under a capture handler to verify that both known warnings are suppressed.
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

print(f"TorchAO runtime filter verified: {therock_log_filters.__file__}")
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
