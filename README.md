# TheRock 10.2 + PyTorch + patched Triton for GFX900

This repository installs one complete, isolated ROCm/TheRock, PyTorch, and GFX900-enabled Triton environment on Arch Linux. There is only one entry point: `./install.sh`.

## Pinned stack

| Component | Version / target |
|---|---|
| ROCm / TheRock SDK | `10.2.0a20261022` |
| PyTorch | `2.15.0+rocm10.2.0a20261022` |
| TorchVision | `0.29.2+rocm10.2.0a20261022` |
| TorchAudio | `2.11.1+rocm10.2.0a20261022` |
| Triton | `3.9.0+gitaad2a60d.rocm10.2.0a20261022` |
| Triton source commit | `aad2a60d958f945420c5c40936b37d411fb02e89` |
| GPU target | `gfx900` |
| Python | Managed CPython `3.12` |

## Install everything

Clone this repository and run its installer:

```bash
git clone https://github.com/phil2sat/triton-gfx900.git
cd triton-gfx900
./install.sh
```

The installer automatically installs missing Arch host build tools (`uv`, `git`, and `base-devel`) using `pacman` and `sudo` when necessary. It then performs the complete installation without requiring a second script or manual Triton steps:

1. Installs managed CPython 3.12 and creates `~/therock/.venv`.
2. Installs the pinned TheRock SDK, PyTorch, TorchVision, and TorchAudio wheels from AMD's nightly package index.
3. Initializes the TheRock SDK.
4. Fetches the exact upstream Triton commit and its submodules.
5. Applies `patches/triton-gfx900.patch`.
6. Builds the precisely versioned Triton wheel in an isolated build environment.
7. Installs patched Triton into the same `~/therock/.venv` without replacing PyTorch or ROCm dependencies.
8. Runs a PyTorch HIP test and compiles/executes a real Triton vector-add kernel on the GFX900 GPU.

The installer stops on source, patch, build, version, dependency, or runtime-test failures. It does not silently report success when the GPU kernel test fails.

## Host requirements

- Arch Linux x86_64.
- An installed and working AMDGPU kernel driver and firmware for the card.
- `/dev/kfd` and `/dev/dri/renderD*` exposed by the host kernel.
- A user session with access to the `video` and `render` device groups.
- Enough free disk space and RAM for the ROCm SDK and Triton C++ build.

Missing `uv`, `git`, or C++ build tools are installed by `./install.sh`. The kernel driver and firmware are host components and are not installed or replaced by this user-space installer. If the current user lacks `/dev/kfd` access, the installer adds the user to the required groups and asks for a full logout/login before rerunning.

Do not install Arch's ROCm/HIP packages just for this environment. The TheRock user-space SDK is managed inside `~/therock`; the AMDGPU kernel driver remains a host dependency.

## Use the environment

The installer creates `~/therock/activate` immediately after initializing the TheRock SDK, before the Triton build starts. The file is therefore available even while Triton is still compiling. Activate the environment in the current shell:

```bash
source ~/therock/activate
```

Verify the installed stack:

```bash
python -c 'import torch, triton; print("PyTorch:", torch.__version__); print("HIP:", torch.version.hip); print("Triton:", triton.__version__); print("GPU:", torch.cuda.get_device_name(0))'
```

Run the GPU smoke tests again:

```bash
python ~/therock/tests/smoke_test.py
```

## Installation layout

All managed software, caches, Triton sources, and the build environment are stored under `~/therock`:

```text
~/therock/
├── activate
├── cache/
│   ├── pip/
│   ├── triton-home/
│   └── triton-wheelhouse/
├── patches/
│   └── triton-gfx900.patch
├── python/
├── src/
│   └── triton/
├── tests/
├── .triton-build-venv/
└── .venv/
```

`MAX_JOBS` controls Triton's build parallelism and defaults to `4`. For example:

```bash
MAX_JOBS=8 ./install.sh
```

`THEROCK_ROOT` changes the installation directory. The default is `~/therock`.

## GFX900 patch

At the pinned upstream commit, Triton's AMD ISA-family detection does not classify `gfx900`, which causes the AMD compiler pipeline to reject the target. The patch adds the GCN5.0 family for `gfx900` and `gfx902`, uses the correct 64-lane wave size, and enables DPP broadcast support. The conservative full-wavefront reduction fallback remains unchanged.

## CI and hardware validation

GitHub Actions verifies that the patch applies cleanly to the pinned Triton source and checks the installer/test script syntax. Actual kernel execution is validated by `./install.sh` on the target GFX900 machine; CI does not emulate or claim a hardware runtime test.

## References

- [TheRock GPU support status](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md)
- [TheRock release and installation instructions](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)
- [TheRock environment setup guide](https://github.com/ROCm/TheRock/blob/main/docs/environment_setup_guide.md)
- [AMD Nightly package index](https://nightly.repo.amd.com/rocm/whl-next/)
- [Pinned Triton source commit](https://github.com/triton-lang/triton/commit/aad2a60d958f945420c5c40936b37d411fb02e89)
