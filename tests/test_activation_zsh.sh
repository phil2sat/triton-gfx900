#!/usr/bin/env bash
set -Eeuo pipefail

REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
TEMP_ROOT="$(mktemp -d)"
FIXTURE_HOME="$TEMP_ROOT/home"
THEROCK_ROOT="$FIXTURE_HOME/therock"
trap 'rm -rf "$TEMP_ROOT"' EXIT

mkdir -p \
    "$THEROCK_ROOT/.venv/bin" \
    "$THEROCK_ROOT/.venv/lib/python3.12/site-packages" \
    "$THEROCK_ROOT/rocm/bin" \
    "$THEROCK_ROOT/apps/axolotl/.venv/bin" \
    "$THEROCK_ROOT/apps/axolotl/.venv/lib/python3.12/site-packages"

touch \
    "$THEROCK_ROOT/.venv/bin/python" \
    "$THEROCK_ROOT/.venv/bin/rocprofv3" \
    "$THEROCK_ROOT/apps/axolotl/.venv/bin/python" \
    "$THEROCK_ROOT/apps/axolotl/.venv/lib/python3.12/site-packages/00-therock-base.pth"
chmod +x \
    "$THEROCK_ROOT/.venv/bin/python" \
    "$THEROCK_ROOT/apps/axolotl/.venv/bin/python"

cat > "$THEROCK_ROOT/.venv/bin/activate" <<'BASE_VENV_EOF'
VIRTUAL_ENV="$FIXTURE_ROOT/.venv"
export VIRTUAL_ENV
PATH="$VIRTUAL_ENV/bin:$PATH"
export PATH
BASE_VENV_EOF

cat > "$THEROCK_ROOT/apps/axolotl/.venv/bin/activate" <<'OVERLAY_VENV_EOF'
VIRTUAL_ENV="$FIXTURE_ROOT/apps/axolotl/.venv"
export VIRTUAL_ENV
PATH="$VIRTUAL_ENV/bin:$PATH"
export PATH
OVERLAY_VENV_EOF

cat > "$THEROCK_ROOT/.venv/bin/rocm-sdk" <<'ROCM_SDK_EOF'
#!/usr/bin/env bash
case "$1:$2" in
    path:--root) printf '%s\n' "$FIXTURE_ROOT/rocm" ;;
    path:--bin) printf '%s\n' "$FIXTURE_ROOT/rocm/bin" ;;
    *) exit 2 ;;
esac
ROCM_SDK_EOF
chmod +x "$THEROCK_ROOT/.venv/bin/rocm-sdk"

cp "$REPOSITORY_ROOT/activate" "$THEROCK_ROOT/activate"
cp "$REPOSITORY_ROOT/activate_axolotl" "$THEROCK_ROOT/apps/axolotl/activate"

# Run from outside the TheRock directory to verify that HOME, not the current
# working directory or the shell's sourced-file variable, selects the install.
cd "$TEMP_ROOT"

env -u THEROCK_ROOT -u AXOLOTL_DO_NOT_TRACK \
    HOME="$FIXTURE_HOME" \
    FIXTURE_ROOT="$THEROCK_ROOT" \
    zsh -fc '
        source "$HOME/therock/activate" axolotl

        [[ "$THEROCK_ROOT" == "$FIXTURE_ROOT" ]]
        [[ "$THEROCK_APP" == "axolotl" ]]
        [[ "$AXOLOTL_ROOT" == "$FIXTURE_ROOT/apps/axolotl" ]]
        [[ "$AXOLOTL_DO_NOT_TRACK" == "1" ]]
        [[ "$VIRTUAL_ENV" == "$FIXTURE_ROOT/apps/axolotl/.venv" ]]
        [[ "$ROCM_PATH" == "$FIXTURE_ROOT/rocm" ]]
        [[ "$HIP_PATH" == "$FIXTURE_ROOT/rocm" ]]
        [[ "$PYTORCH_ROCM_ARCH" == "gfx900" ]]
        [[ "$PATH" == "$FIXTURE_ROOT/apps/axolotl/.venv/bin:"* ]]
        [[ ":$PATH:" == *":$FIXTURE_ROOT/.venv/bin:"* ]]
        [[ "$(command -v rocprofv3)" == "$FIXTURE_ROOT/.venv/bin/rocprofv3" ]]

        print "Zsh main Axolotl switch from unrelated cwd: PASS"

        source "$HOME/therock/activate"

        [[ "$THEROCK_ROOT" == "$FIXTURE_ROOT" ]]
        [[ -z "${THEROCK_APP:-}" ]]
        [[ -z "${AXOLOTL_ROOT:-}" ]]
        [[ "$VIRTUAL_ENV" == "$FIXTURE_ROOT/.venv" ]]
        [[ "$PATH" == "$FIXTURE_ROOT/.venv/bin:"* ]]

        print "Zsh switch back to base: PASS"

        unset AXOLOTL_DO_NOT_TRACK
        source "$HOME/therock/apps/axolotl/activate"

        [[ "$THEROCK_APP" == "axolotl" ]]
        [[ "$AXOLOTL_DO_NOT_TRACK" == "1" ]]
        [[ "$VIRTUAL_ENV" == "$FIXTURE_ROOT/apps/axolotl/.venv" ]]

        print "Zsh compatibility activation shim default: PASS"

        export AXOLOTL_DO_NOT_TRACK=0
        source "$HOME/therock/activate" axolotl
        [[ "$AXOLOTL_DO_NOT_TRACK" == "0" ]]

        print "Zsh explicit telemetry override: PASS"
    '

printf 'Activation fixture tests completed successfully.\n'
