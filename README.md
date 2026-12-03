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

The installer creates `~/therock/activate` immediately after initializing the TheRock SDK, before the Triton build starts. The file is therefore available even while Triton is still compiling. Activate the base TheRock environment:

```bash
source ~/therock/activate
```

Activate TheRock plus an installed application overlay with one switch:

```bash
source ~/therock/activate axolotl
```

The same entry point can activate any future overlay stored as `~/therock/apps/<name>/.venv` with a `00-therock-base.pth` bridge. Omit the application name to return to the base environment.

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
│   ├── triton/
│   └── bitsandbytes/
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


## Axolotl Git overlay

Axolotl is installed separately on top of the TheRock base environment. This avoids creating another large PyTorch/ROCm environment.

Run the additional installer after the base `install.sh` has completed and the patched Triton wheel has passed its runtime test:

```bash
bash install_axolotl.sh
```

The installer clones the current Axolotl Git `main` branch (not a PyPI release) into `~/therock/apps/axolotl/source` and creates a small overlay environment in `~/therock/apps/axolotl/.venv`.

The overlay uses a `00-therock-base.pth` file to expose the base `~/therock/.venv` site-packages directory. The overlay's own site-packages has precedence, so Axolotl-specific packages are installed separately while PyTorch, Triton, TorchVision, and TorchAudio are reused from the base. Exact constraints are generated from the installed base versions to prevent the dependency resolver from replacing the ROCm framework.

The installer reads Axolotl's active dependencies directly from its Git `pyproject.toml`, installs them into the overlay, and installs Axolotl plus its in-tree `tree-recurrence` package in editable mode. It then verifies that imports for both `torch` and `triton` still resolve to the TheRock base and checks the Axolotl CLI.

### GFX900 build behavior

- `bitsandbytes` source is vendored under `vendor/bitsandbytes` from source commit `17d32f15e356d92e3e32ce68a134e16a7e5904ba`.
- During Axolotl installation, `install_axolotl.sh` builds that source with the active TheRock HIP toolchain and explicitly targets `gfx900`. It does not reuse a prebuilt ROCm 7.2 library.
- The built wheel is installed with `--no-deps`. PyTorch, Triton, ROCm, and the existing dependency constraints are not upgraded or replaced by the bitsandbytes build.
- `xformers` remains excluded for GFX900/ROCm compatibility. Use PyTorch SDPA for the initial GFX900 tests and do not select `xformers` attention.

Other Axolotl Python dependencies are resolved from the current Git `main` metadata. Custom Triton kernels from optional integrations still require runtime validation on GFX900.

### Raon-1-nano Axolotl support

The Axolotl installer also installs the local model-support plugin from
`plugins/axolotl-raon1-nano`. It uses Axolotl's `axolotl.model_support`
entry-point API and does not modify the upstream Axolotl checkout.

The plugin recognizes `KRAFTON/Raon-1-nano` (`model_type: raon1_nano`) and
prepares its Transformers dynamic-module cache before the model code is
imported. The cache migration changes the legacy `past_key_values` /
`cache_params` names to the Transformers 5 `cache` API. The original cached
file is kept as `modeling_raon1_nano.py.pre-cache-patch`.

Raon's MLP is not numerically identical to Axolotl's generic fused SwiGLU
path: Raon evaluates `silu(gate.float()) * up.float()` entirely in FP32,
then casts once before the down projection. The plugin therefore supplies
custom forward and backward Triton kernels for that exact FP32 activation
and passes them into Axolotl's fused `LoRA_MLP` implementation. The plugin
installs this path after LoRA/QLoRA adapters are loaded.

Raon's hybrid RDA/MLA attention is not compatible with Axolotl's generic
QKV/O forward rewriter. The plugin disables `lora_qkv_kernel` and
`lora_o_kernel`, and also disables Axolotl's generic `lora_mlp_kernel`
because its activation rounding differs. The Raon-specific fused MLP kernel
is installed independently; keep these generic flags disabled in the YAML:

```yaml
base_model: KRAFTON/Raon-1-nano
trust_remote_code: true
adapter: lora

lora_mlp_kernel: false
lora_qkv_kernel: false
lora_o_kernel: false
```

Run `bash install_axolotl.sh` after updating this repository. The installer
installs and verifies the plugin, then runs the cache-patch and FP32 SwiGLU
regression tests. When PyTorch detects a GPU/HIP device, the Triton tests
also compile and execute the new forward and backward kernels on that device.
These tests validate the activation kernel, not a complete Raon training run;
the first training run should still use a small batch and sequence length.

The cache migration can also be run manually after the model source has been
cached:

```bash
python patch_raon_cache.py --dry-run
python patch_raon_cache.py
```

### Activate and run

The main activation helper supports both Bash and Zsh and selects the Axolotl overlay by name:

```bash
source ~/therock/activate axolotl
axolotl --help
axolotl train /path/to/your/config.yml
```

The base environment can be selected again with `source ~/therock/activate`. The legacy `source ~/therock/apps/axolotl/activate` path remains available as a compatibility shim.

For an existing Axolotl installation created by an earlier installer revision, update the helpers after pulling the repository:

```bash
cp activate ~/therock/activate
cp activate_axolotl ~/therock/apps/axolotl/activate
source ~/therock/activate axolotl
hash -r
type -a axolotl
```

The first `axolotl` command path must be `~/therock/apps/axolotl/.venv/bin/axolotl`, not an executable from another virtual environment.

The direct launcher also activates the overlay automatically:

```bash
~/therock/apps/axolotl/bin/axolotl train /path/to/your/config.yml
```

By default, the installer tracks `main`. Set `AXOLOTL_REF` to a branch, tag, or commit to test a different Git revision:

```bash
AXOLOTL_REF=main bash install_axolotl.sh
```

## References

- [TheRock GPU support status](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md)
- [TheRock release and installation instructions](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)
- [TheRock environment setup guide](https://github.com/ROCm/TheRock/blob/main/docs/environment_setup_guide.md)
- [AMD Nightly package index](https://nightly.repo.amd.com/rocm/whl-next/)
- [Pinned Triton source commit](https://github.com/triton-lang/triton/commit/aad2a60d958f945420c5c40936b37d411fb02e89)
