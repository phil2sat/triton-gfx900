#!/usr/bin/env bash
set -Eeuo pipefail

# Bootstrap the GFX900 Triton installer and run the pinned source build.
readonly REPOSITORY_URL="https://github.com/phil2sat/triton-gfx900.git"
readonly INSTALL_ROOT="${INSTALL_ROOT:-$HOME/triton-gfx900-installer}"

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

require_command git

# Reuse this checkout when install.sh is executed from the cloned repository.
SCRIPT_PATH="${BASH_SOURCE[0]:-}"
SCRIPT_DIR=""
if [[ -n "$SCRIPT_PATH" && -f "$SCRIPT_PATH" ]]; then
    SCRIPT_DIR="$(cd -- "$(dirname -- "$SCRIPT_PATH")" && pwd)"
fi

if [[ -n "$SCRIPT_DIR" && -f "$SCRIPT_DIR/build.sh" ]]; then
    REPOSITORY_DIR="$SCRIPT_DIR"
else
    log "Fetching installer repository"
    if [[ -d "$INSTALL_ROOT/.git" ]]; then
        remote_url="$(git -C "$INSTALL_ROOT" remote get-url origin)"
        [[ "$remote_url" == "$REPOSITORY_URL" ]] ||
            die "Existing installer directory has unexpected origin: $remote_url"

        git -C "$INSTALL_ROOT" fetch --no-tags origin main
        git -C "$INSTALL_ROOT" checkout main
        git -C "$INSTALL_ROOT" pull --ff-only origin main
    elif [[ -e "$INSTALL_ROOT" ]]; then
        die "Install path exists but is not a Git checkout: $INSTALL_ROOT"
    else
        mkdir -p "$(dirname -- "$INSTALL_ROOT")"
        git clone --depth 1 --branch main "$REPOSITORY_URL" "$INSTALL_ROOT"
    fi
    REPOSITORY_DIR="$INSTALL_ROOT"
fi

[[ -f "$REPOSITORY_DIR/build.sh" ]] || die "Build script not found in $REPOSITORY_DIR"

log "Starting the pinned Triton GFX900 build"
exec bash "$REPOSITORY_DIR/build.sh" "$@"
