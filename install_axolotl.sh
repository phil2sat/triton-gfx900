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
# Keep the already validated GFX900 build from the previous working environment.
SKIP_REQUIREMENTS="torch,triton,tree-recurrence,bitsandbytes,xformers"
BITSANDBYTES_VERSION="0.49.2.dev0"
BITSANDBYTES_REFERENCE_PYTHON="${BITSANDBYTES_REFERENCE_PYTHON:-}"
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

log "Locating the known-working bitsandbytes $BITSANDBYTES_VERSION installation"
if [[ -z "$BITSANDBYTES_REFERENCE_PYTHON" ]]; then
    declare -a BITSANDBYTES_REFERENCE_CANDIDATES=()
    if [[ -n "${VIRTUAL_ENV:-}" && "${VIRTUAL_ENV:-}" != "$APP_VENV" ]]; then
        BITSANDBYTES_REFERENCE_CANDIDATES+=("${VIRTUAL_ENV}/bin/python")
    fi
    BITSANDBYTES_REFERENCE_CANDIDATES+=(
        "$BASE_PYTHON"
        "/daten/test/axolotl-venv/bin/python"
        "$HOME/axolotl-venv/bin/python"
    )

    for candidate in "${BITSANDBYTES_REFERENCE_CANDIDATES[@]}"; do
        if [[ -x "$candidate" ]] && "$candidate" -c \
            'import importlib.metadata as m; import bitsandbytes; assert m.version("bitsandbytes") == "0.49.2.dev0"' \
            >/dev/null 2>&1; then
            BITSANDBYTES_REFERENCE_PYTHON="$candidate"
            break
        fi
    done
fi

[[ -x "$BITSANDBYTES_REFERENCE_PYTHON" ]] || fail \
    "The working bitsandbytes 0.49.2.dev0 environment was not found. Set BITSANDBYTES_REFERENCE_PYTHON to its bin/python."

log "Copying the validated bitsandbytes package and native library into the Axolotl overlay"
"$BASE_PYTHON" - "$BITSANDBYTES_REFERENCE_PYTHON" "$APP_SITE" "$BITSANDBYTES_VERSION" <<'PY'
from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

reference_python = Path(sys.argv[1]).resolve()
target_site = Path(sys.argv[2]).resolve()
expected_version = sys.argv[3]

probe = r"""
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import torch
import bitsandbytes.cextension as cextension

distribution = importlib.metadata.distribution("bitsandbytes")
spec = importlib.util.find_spec("bitsandbytes")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("bitsandbytes is installed without an importable package directory")
if torch.version.hip is None or not torch.cuda.is_available():
    raise SystemExit("The reference environment cannot detect the ROCm GPU")
if isinstance(cextension.lib, cextension.ErrorHandlerMockBNBNativeLibrary):
    raise SystemExit(f"The reference bitsandbytes native library failed to load: {cextension.lib.error_msg}")
native_library = Path(cextension.lib._lib._name).resolve()
if not native_library.is_file():
    raise SystemExit(f"The reference native library does not exist: {native_library}")

print(json.dumps({
    "version": distribution.version,
    "python": [sys.version_info.major, sys.version_info.minor],
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "package": str(Path(next(iter(spec.submodule_search_locations))).resolve()),
    "dist_info": str(Path(distribution._path).resolve()),
    "native_library": str(native_library),
}))
"""

try:
    result = subprocess.run(
        [str(reference_python), "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
except subprocess.CalledProcessError as exc:
    raise SystemExit(
        "Cannot inspect the reference bitsandbytes environment:\n"
        f"{exc.stderr.strip() or exc.stdout.strip()}"
    ) from exc

reference = json.loads(result.stdout)
if reference["version"] != expected_version:
    raise SystemExit(
        f"Expected reference bitsandbytes {expected_version}; found {reference['version']} "
        f"in {reference_python}"
    )
if reference["python"] != [sys.version_info.major, sys.version_info.minor]:
    raise SystemExit(
        "The reference bitsandbytes environment uses Python "
        f"{reference['python']}, but the Axolotl overlay uses "
        f"{sys.version_info.major}.{sys.version_info.minor}."
    )

import torch

if reference["torch"] != torch.__version__ or reference["hip"] != torch.version.hip:
    raise SystemExit(
        "The reference environment does not use the same PyTorch/HIP build as TheRock:\n"
        f"  Reference: torch {reference['torch']}, HIP {reference['hip']}\n"
        f"  TheRock:   torch {torch.__version__}, HIP {torch.version.hip}\n"
        "Refusing to copy a native library built against a different runtime."
    )

source_package = Path(reference["package"])
source_dist_info = Path(reference["dist_info"])
if not (source_package / "__init__.py").is_file():
    raise SystemExit(f"Reference bitsandbytes package is incomplete: {source_package}")
if not (source_dist_info / "METADATA").is_file():
    raise SystemExit(f"Reference bitsandbytes distribution metadata is missing: {source_dist_info}")

target_package = target_site / "bitsandbytes"
if target_package.exists():
    shutil.rmtree(target_package)
for old_dist_info in target_site.glob("bitsandbytes-*.dist-info"):
    shutil.rmtree(old_dist_info)

shutil.copytree(source_package, target_package, symlinks=False)
target_dist_info = target_site / source_dist_info.name
shutil.copytree(source_dist_info, target_dist_info, symlinks=False)

print(f"Reused bitsandbytes {expected_version}")
print(f"Reference environment: {reference_python}")
print(f"Reference package: {source_package}")
print(f"Overlay package: {target_package}")
print(f"Reference native library: {reference['native_library']}")
print(f"Native libraries copied: {len(list(target_package.glob('*.so')))}")
PY

log "Verifying the reused GFX900 bitsandbytes native library"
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
    raise SystemExit(f"Expected bitsandbytes {expected_version}; found {installed_version}")
if torch.version.hip is None:
    raise SystemExit("The installed PyTorch package is not a ROCm build.")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot detect the ROCm GPU; refusing to accept an unverified CPU-only load.")
if isinstance(cextension.lib, cextension.ErrorHandlerMockBNBNativeLibrary):
    raise SystemExit(f"bitsandbytes failed to load its native library: {cextension.lib.error_msg}")

native_library = Path(cextension.lib._lib._name).resolve()
if not native_library.is_file():
    raise SystemExit(f"The loaded bitsandbytes native library does not exist: {native_library}")

print(f"bitsandbytes: {installed_version} -> {Path(bitsandbytes.__file__).resolve()}")
print(f"Native library: {native_library}")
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

log "Validating the Axolotl CLI"
"$APP_ROOT/bin/axolotl" --help >/dev/null

log "Axolotl overlay installation completed"
printf '\nAxolotl source commit: %s\n' "$AXOLOTL_COMMIT"
printf 'Reused bitsandbytes version: %s\n' "$BITSANDBYTES_VERSION"
printf 'Shared base: %s\n' "$BASE_VENV"
printf 'Overlay environment: %s\n' "$APP_VENV"
printf '\nActivate the Axolotl overlay with:\n  source %s/activate axolotl\n' "$THEROCK_ROOT"
printf '\nRun Axolotl with:\n  %s/bin/axolotl --help\n' "$APP_ROOT"
printf '\nNotes:\n'
printf '  - PyTorch and Triton are reused from the TheRock base.\n'
printf '  - bitsandbytes %s is reused from the previous working environment.\n' "$BITSANDBYTES_VERSION"
printf '  - xformers is excluded for gfx900/ROCm compatibility.\n'
printf '  - Use SDPA for the first GFX900 training tests; do not select xformers attention.\n'
