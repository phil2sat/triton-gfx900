# Triton GFX900 Compatibility Overlay

This repository carries a minimal GFX900/GCN5 compatibility patch for the exact Triton source revision required by the ROCm 10.2 PyTorch wheel:

- Upstream repository: https://github.com/triton-lang/triton
- Upstream commit: `aad2a60d958f945420c5c40936b37d411fb02e89`
- Triton version: `3.9.0+gitaad2a60d.rocm10.2.0a20261022`
- PyTorch version: `2.15.0+rocm10.2.0a20261022`
- ROCm snapshot: `10.2.0a20261022`

The overlay does not replace or downgrade the working TheRock/PyTorch installation. It checks out the pinned Triton source, applies the patch, builds a wheel with the exact local version required by PyTorch, and installs that wheel into `~/therock/.venv`.

## Root cause

At the pinned upstream commit, `TargetFeatures::getISAFamily()` recognizes `gfx906` as `GCN5_1`, but does not recognize `gfx900`. It consequently returns `Unknown`. The AMD `ConvertWarpPipeline` pass rejects unknown GPU families with:

```text
unsupported target: 'gfx900'
```

## Patch

The patch:

1. Adds `GCN5_0` for `gfx900` and `gfx902`.
2. Gives GCN5.0 the correct 64-lane wave size.
3. Marks GCN5.0 as supporting DPP broadcast, matching the existing GCN5.1 handling.
4. Adds a GFX900 runtime smoke test that compiles and launches a real Triton kernel, exercising the AMD compiler pipeline on the target GPU.

The patch intentionally does not enable the DPP full-wavefront reduction path on `gfx900`. The pinned upstream implementation gates that optimization to newer GFX9 targets; GFX900 continues to use the conservative fallback.

## Build and install

Requirements:

- Arch Linux x86_64
- TheRock environment at `~/therock`
- PyTorch `2.15.0+rocm10.2.0a20261022` working on the GFX900 GPU
- Arch packages `git` and `base-devel` (GCC/G++ and standard build tools)
- Enough disk space and RAM for a Triton C++ build

Install directly from GitHub with one command:

```bash
sudo pacman -S --needed git curl base-devel
curl -fsSL https://raw.githubusercontent.com/phil2sat/triton-gfx900/main/install.sh | bash
```

The bootstrap installer fetches this repository automatically. It then fetches the exact upstream Triton commit, applies the GFX900 patch, builds the wheel, and installs it. No manual repository checkout is required.

To run the installer from an existing checkout instead:

```bash
THEROCK_ROOT="$HOME/therock" MAX_JOBS=4 bash install.sh
```

Optional environment variables:

- `THEROCK_ROOT`: TheRock installation directory (default: `~/therock`).
- `BUILD_ROOT`: Triton source/build directory (default: `~/triton-gfx900-build`).
- `INSTALL_ROOT`: Installer checkout directory used by the bootstrap (default: `~/triton-gfx900-installer`).
- `MAX_JOBS`: Maximum parallel build jobs (default: `4`).

The build script creates a separate build virtual environment under `~/triton-gfx900-build`, installs pinned build tools there, checks out the exact Triton commit, initializes its submodules, applies the GFX900 patch, and builds a wheel with version suffix `.rocm10.2.0a20261022`. It then installs that wheel into `~/therock/.venv` using `pip --no-deps`. The existing PyTorch and ROCm dependencies are not resolved or replaced during installation. Preserving the upstream Git HEAD is important: it produces the exact package version required by the installed PyTorch wheel:

```text
triton==3.9.0+gitaad2a60d.rocm10.2.0a20261022
```

The default build directory is `~/triton-gfx900-build`. Override it with `BUILD_ROOT=/path/to/build`.

## Runtime validation

The build script runs `tests/gfx900_smoke.py` after installation. The test compiles and launches a real Triton vector-add kernel on the detected GPU and compares the output against PyTorch.

The CI workflow verifies that the patch applies cleanly to the pinned upstream commit and that the installer scripts pass syntax checks. The runtime smoke test must pass on the target GFX900 hardware to confirm actual GPU execution.
