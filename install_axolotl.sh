#!/usr/bin/env bash
set -Eeuo pipefail

# Install Axolotl from Git main into an overlay that reuses the TheRock base venv.
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
THEROCK_ROOT="$(printenv THEROCK_ROOT || true)"
if [[ -z "$THEROCK_ROOT" ]]; then
    THEROCK_ROOT="$HOME/therock"
fi
THEROCK_ROOT="$(cd -- "$THEROCK_ROOT" && pwd -P)"
BASE_VENV="$THEROCK_ROOT/.venv"
BASE_PYTHON="$BASE_VENV/bin/python"
APP_ROOT="$THEROCK_ROOT/apps/axolotl"
APP_VENV="$APP_ROOT/.venv"
APP_PYTHON="$APP_VENV/bin/python"
AXOLOTL_SOURCE="$APP_ROOT/source"
AXOLOTL_REPOSITORY="https://github.com/axolotl-ai-cloud/axolotl.git"
AXOLOTL_REF="$(printenv AXOLOTL_REF || true)"
if [[ -z "$AXOLOTL_REF" ]]; then
    AXOLOTL_REF="main"
fi
# bitsandbytes is built from source for gfx900 below; never resolve the upstream wheel.
SKIP_REQUIREMENTS="torch,triton,tree-recurrence,bitsandbytes,xformers"
BITSANDBYTES_VERSION="0.50.2"
BITSANDBYTES_SOURCE="$APP_ROOT/bitsandbytes-source"
BITSANDBYTES_REPOSITORY="https://github.com/bitsandbytes-foundation/bitsandbytes.git"
CONSTRAINTS_FILE="$APP_ROOT/base-constraints.txt"
REQUIREMENTS_FILE="$APP_ROOT/overlay-requirements.txt"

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

log "Installing build tools for the GFX900 bitsandbytes source build"
uv pip install --python "$APP_PYTHON" \
    "cmake>=3.31.6" \
    ninja \
    scikit-build-core \
    "setuptools>=77.0.3" \
    "trove-classifiers>=2025.8.6.13"

export PATH="$APP_VENV/bin:$PATH"
[[ -x "$APP_VENV/bin/cmake" ]] || fail "CMake was not installed into the Axolotl overlay."
[[ -x "$APP_VENV/bin/ninja" ]] || fail "Ninja was not installed into the Axolotl overlay."
[[ -n "${ROCM_PATH:-}" && -d "$ROCM_PATH" ]] || fail "TheRock ROCm SDK path is not available."

log "Fetching bitsandbytes $BITSANDBYTES_VERSION source for a native gfx900 build"
if [[ -d "$BITSANDBYTES_SOURCE/.git" ]]; then
    bnb_origin="$(git -C "$BITSANDBYTES_SOURCE" remote get-url origin)"
    [[ "$bnb_origin" == "$BITSANDBYTES_REPOSITORY" ]] || fail "Unexpected bitsandbytes source origin: $bnb_origin"
    [[ -z "$(git -C "$BITSANDBYTES_SOURCE" status --porcelain)" ]] || fail "bitsandbytes source has local changes: $BITSANDBYTES_SOURCE"
    git -C "$BITSANDBYTES_SOURCE" fetch --no-tags origin "refs/tags/$BITSANDBYTES_VERSION"
    git -C "$BITSANDBYTES_SOURCE" checkout --detach FETCH_HEAD
elif [[ -e "$BITSANDBYTES_SOURCE" ]]; then
    fail "bitsandbytes source path exists but is not a Git checkout: $BITSANDBYTES_SOURCE"
else
    git clone --filter=blob:none --no-checkout "$BITSANDBYTES_REPOSITORY" "$BITSANDBYTES_SOURCE"
    git -C "$BITSANDBYTES_SOURCE" fetch --no-tags origin "refs/tags/$BITSANDBYTES_VERSION"
    git -C "$BITSANDBYTES_SOURCE" checkout --detach FETCH_HEAD
fi

BITSANDBYTES_COMMIT="$(git -C "$BITSANDBYTES_SOURCE" rev-parse HEAD)"
[[ -f "$BITSANDBYTES_SOURCE/CMakeLists.txt" ]] || fail "bitsandbytes CMakeLists.txt is missing."
[[ -f "$BITSANDBYTES_SOURCE/pyproject.toml" ]] || fail "bitsandbytes pyproject.toml is missing."

BITSANDBYTES_HIP_VERSION="$("$BASE_PYTHON" -c 'import torch; print(torch.version.hip or "")')"
[[ -n "$BITSANDBYTES_HIP_VERSION" ]] || fail "PyTorch does not report a HIP runtime version."
BITSANDBYTES_ROCM_VERSION="$("$BASE_PYTHON" - "$BITSANDBYTES_HIP_VERSION" <<'PY'
import re
import sys

match = re.match(r"^(\d+)\.(\d+)", sys.argv[1])
if not match:
    raise SystemExit(f"Cannot parse PyTorch HIP version: {sys.argv[1]}")
major, minor = (int(value) for value in match.groups())
if major >= 10:
    raise SystemExit(
        f"bitsandbytes {sys.argv[1]} uses a ROCm version parser that does not support a two-digit major version."
    )
print(f"{major}{minor}")
PY
)" || fail "Unable to map PyTorch HIP version to the bitsandbytes library suffix."

log "Building bitsandbytes $BITSANDBYTES_VERSION for $PYTORCH_ROCM_ARCH with HIP $BITSANDBYTES_HIP_VERSION"
export CMAKE_GENERATOR="Ninja"
export CMAKE_ARGS="-DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH=$PYTORCH_ROCM_ARCH -DROCM_VERSION=$BITSANDBYTES_ROCM_VERSION -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH"
uv pip install --python "$APP_PYTHON" \
    --no-deps \
    --no-build-isolation \
    "$BITSANDBYTES_SOURCE"
unset CMAKE_ARGS
unset CMAKE_GENERATOR

log "Verifying the GFX900 bitsandbytes native library"
"$APP_PYTHON" - "$BITSANDBYTES_VERSION" "$BITSANDBYTES_ROCM_VERSION" <<'PY'
from importlib import metadata
from pathlib import Path
import sys

import bitsandbytes
import bitsandbytes.consts as consts
import torch

expected_version, rocm_version = sys.argv[1:]
installed_version = metadata.version("bitsandbytes")
if installed_version != expected_version:
    raise SystemExit(f"Expected bitsandbytes {expected_version}; found {installed_version}")
if torch.version.hip is None:
    raise SystemExit("The installed PyTorch package is not a ROCm build.")

native_library = Path(consts.PACKAGE_DIR) / f"libbitsandbytes_rocm{rocm_version}.so"
if not native_library.is_file():
    available = sorted(path.name for path in Path(consts.PACKAGE_DIR).glob("libbitsandbytes_rocm*.so"))
    raise SystemExit(
        f"Expected native HIP library was not built: {native_library}. "
        f"Available ROCm libraries: {available}"
    )

print(f"bitsandbytes: {installed_version} -> {Path(bitsandbytes.__file__).resolve()}")
print(f"Native HIP library: {native_library.resolve()}")
print(f"PyTorch HIP runtime: {torch.version.hip}")
PY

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
    unexpected="$(printf '%s\n' "$PIP_CHECK_OUTPUT" | grep -Ev '^axolotl .* requires xformers' || true)"
    [[ -z "$unexpected" ]] || fail "Unexpected dependency conflicts were found in the Axolotl overlay."
    log "Only the documented GFX900 exclusion (xformers) is missing."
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

log "Validating the Axolotl CLI"
"$APP_ROOT/bin/axolotl" --help >/dev/null

log "Axolotl overlay installation completed"
printf '\nAxolotl source commit: %s\n' "$AXOLOTL_COMMIT"
printf 'Shared base: %s\n' "$BASE_VENV"
printf 'Overlay environment: %s\n' "$APP_VENV"
printf '\nActivate the Axolotl overlay with:\n  source %s/activate axolotl\n' "$THEROCK_ROOT"
printf '\nRun Axolotl with:\n  %s/bin/axolotl --help\n' "$APP_ROOT"
printf '\nNotes:\n'
printf '  - PyTorch and Triton are reused from the TheRock base.\n'
printf '  - bitsandbytes %s is source-built for gfx900 using the active HIP SDK.\n' "$BITSANDBYTES_VERSION"
printf '  - xformers is excluded for gfx900/ROCm compatibility.\n'
printf '  - Use SDPA for the first GFX900 training tests; do not select xformers attention.\n'
