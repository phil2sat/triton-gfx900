# TheRock 10.2 + PyTorch + patched Triton + FlashAttention for GFX900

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
| FlashAttention | `2.8.4` (pinned upstream commit) |
| FlashAttention source commit | `a135446e42dc6af8c8e9047d55ec7632dc09dfe9` |
| Flash Linear Attention KDA source commit | `de713d5bfddf1d7835258d259e63f75c19059f89` |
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
2. Installs the pinned TheRock SDK, ROCm profiling tools (`rocprofv3`, ROCm Systems Profiler, and ROCm Compute Profiler), PyTorch, TorchVision, and TorchAudio wheels from AMD's nightly package index.
3. Initializes the TheRock SDK.
4. Clones the pinned Dao-AILab FlashAttention source into `~/therock/src/flash-attention`.
5. Applies the GFX900 API/backend patch without building CK or AITER.
6. Installs FlashAttention-2 directly into `~/therock/.venv` and verifies its installed distribution metadata.
7. Computes a fingerprint from the GFX900 Triton patch and the exact wheel-version patch. Triton is rebuilt only when that fingerprint changes or no successful build has been recorded.
8. Applies the GFX900 patch and pins the built wheel metadata to `3.9.0+gitaad2a60d.rocm10.2.0a20261022`.
9. Installs the patched Triton wheel into the shared base environment and verifies both package metadata and the GFX900 runtime test.
10. Verifies that FlashAttention imports from `~/therock/.venv`, then runs the mandatory PyTorch, Triton, and FlashAttention GFX900 GPU tests.

A successful Triton build stores the patch fingerprint under `~/therock/cache`. Unchanged patch inputs reuse the installed Triton package without recompilation.

The installer stops on source, patch, build, version, dependency, or runtime-test failures. It does not silently report success when the GPU kernel test fails.

## FlashAttention on GFX900

The base installer also installs the Dao-AILab FlashAttention-2 Python package. It pins the upstream commit above, applies `tools/patch_fa.py`, and installs the result into `~/therock/.venv`. The CK and AITER build paths are bypassed for gfx900.

The patched package keeps the normal imports, including:

```python
from flash_attn import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_kvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
```

The GFX900 backend rejects CPU tensors and non-GFX900 devices; it never silently executes attention on the CPU. The hardware test asserts that every input and output remains on `cuda:0`.

The pinned upstream Triton FlashAttention kernel is experimental and currently produces incorrect numerical results on GFX900, so its fused path remains disabled. A separate GFX900 Triton kernel is provided for Raon-1 nano's MLA layout: Q/K head dimension 192 and V head dimension 128. It uses tiled online softmax in the forward pass and tiled custom gradients for Q, K, and V. FP32 accumulators preserve numerical stability while the full attention score matrix is never materialized in global memory. The kernel supports BF16 and FP16 inputs; BF16 is the intended training precision for the WX 9100 setup described by this repository.

The MLA kernels skip the fully masked half of the causal triangle and split the 192-wide Q/K channels into 128+64 chunks, so no padded channels are multiplied. Tile sizes and warps depend on the GPU and its power limit; `tools/tune_mla_blocks.py` sweeps `BLOCK_M`, `BLOCK_N` and `NUM_WARPS` (each candidate is checked against the default tiling) and prints the best one, which you can enable with `export FLASH_ATTENTION_GFX900_MLA_BLOCKS="BLOCK_M,BLOCK_N,NUM_WARPS"`. `tests/flash_attn_gfx900_stress_test.py` is an opt-in check of the BF16 value range (raw `Q.K` far above the FP16 maximum), peak memory and long-sequence correctness, and it prints the achieved TFLOP/s.

The Raon MLA kernel is selected only for unmasked, causal, equal-length MLA calls matching the 192/192/128 layout. The Axolotl overlay installs a `sitecustomize` hook that patches the cached Hugging Face Raon model source immediately before Transformers imports it. It changes only the MLA SDPA call. Masked or cached-chunk MLA calls retain their original SDPA path. Keep `attn_implementation: sdpa` in the Axolotl configuration; the model's own MLA call is redirected by the startup hook.

Raon also has 18 recurrent RDA layers. Their pure-PyTorch reference converts Q/K/V to FP32 and updates a full FP32 `[B,H,V,K]` state for every token. Autograd therefore retains the serial state-update graph across the complete sequence. The Axolotl overlay replaces this training path on GFX900 with the pinned Flash Linear Attention `chunk_kda` Triton implementation. It uses Raon's already-normalized and scaled Q, normalized K, BF16 V, FP32 `log_alpha`, and sigmoid-activated BF16 `beta`; the adapter passes `scale=1.0` because Q is already scaled by the model.

The chunked kernel uses a 64-token chunk size and a custom Triton backward. Q/K/V stay BF16 tensors; Triton kernels use FP32 accumulators for recurrent math. The forward pass does not retain a full FP32 state for every token; the custom backward recomputes BF16 chunk-boundary states instead. It uses the V-first `[V,K]` state layout from Raon. The training path requires `use_cache: false`; cached decode with a supplied recurrent state continues to use Raon's original reference path. On GFX900, the FLA triangular solver is pinned to `FLA_TRIL_PRECISION=ieee` so it does not select the BF16x3 solver path based on a generic AMD capability flag.

This changes the RDA activation storage and backward implementation; it does not reduce the separate FP32 work in Raon_mHC, the per-layer embedding table, or the vocabulary logits. It is therefore not a guarantee that every 2048-token configuration fits in 16 GiB. A GFX900 BF16 RDA smoke test runs during Axolotl setup and checks forward output against the original recurrence plus finite gradients. The original remote model source is preserved as a `.pre-cache-patch` backup.

The setup smoke test uses 256 tokens by default. To measure a full 2048-token RDA layer on the WX 9100 after updating the overlay, run from the repository root:

```bash
source ~/therock/activate axolotl
python tests/raon_gfx900_rda_test.py --sequence-length 2048
```

The test compares the first 128 output tokens against the original reference recurrence, runs backward over the complete requested sequence, and reports peak PyTorch allocation.

The fused MLA kernel is covered by mandatory GFX900 hardware tests for forward and backward execution in both FP16 and BF16, including comparisons against an FP32 PyTorch reference. These tests run on the target GPU as part of the base installer. CI checks source syntax and patch integrity only; it does not emulate GFX900 or establish numerical hardware correctness.

The GFX900 source patch rewrites the upstream kernel's removed `tl.dot(trans_a=.../trans_b=...)` arguments as explicit `tl.trans(...)` operands for compatibility with the pinned Triton 3.9 API.

Other combinations use a correctness-first PyTorch FP32 attention fallback. This includes unequal sequence lengths, causal bottom-right alignment, local windows, ALiBi, softcap, dropout, and requests for attention probabilities. This fallback materializes the attention score matrix and is not intended to match the memory efficiency or throughput of the fused kernel.

The variable-length API is implemented by processing each sequence separately. Dense and paged KV-cache access is supported. Rotary transforms for KV-cache updates are applied with separate PyTorch operations rather than fused into the attention kernel. Paged `block_table` in the variable-length API is not currently implemented and raises an explicit error rather than silently returning incorrect results.

Sourcing `~/therock/activate` enables `FLASH_ATTENTION_GFX900_ENABLE=TRUE` in the base environment and any application overlay. Automatic GPU architecture detection remains available when the variable is unset.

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

## General ROCm profiling

ROCprofiler is a system-wide profiling tool for any HIP/ROCm application. It is installed in the shared base environment, not in an application overlay. The installer uses `rocm[profiler]`; the `rocprofv3` console command is provided by `rocm-sdk-core`, while the optional profiler package adds ROCm Systems Profiler and ROCm Compute Profiler.

The activation helper loads the base virtual environment first and an application overlay second. It keeps both command directories on `PATH`: the overlay stays first for application-specific Python commands, and the base environment remains available for shared tools such as `rocprofv3`. This also applies when `~/therock/activate axolotl` is sourced from `.zshenv`.

Check the executable and inspect its options:

```bash
command -v rocprofv3
rocprofv3 --help
```

Collect GPU kernel dispatches for any command:

```bash
rocprofv3 --kernel-trace -- python your_script.py
```

Collect a broader system trace including HIP/HSA APIs, kernels, memory copies, and allocations:

```bash
rocprofv3 --sys-trace -- python your_script.py
```

The current ROCprofiler documentation recommends the default ROCPD output format for data collection. Convert the generated database to CSV afterward when needed:

```bash
rocpd convert -i <profile-results.db> --output-format csv
```

These commands do not depend on Axolotl, Raon, or the repository's model-specific profiling helpers. They can wrap any application launched as a command.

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
│   ├── flash-attention/
│   ├── flash-linear-attention/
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

The installer reads Axolotl's active dependencies directly from its Git `pyproject.toml`, installs them into the overlay, and installs Axolotl plus its in-tree `tree-recurrence` package in editable mode. It checks out the pinned Flash Linear Attention source into `~/therock/src/flash-linear-attention` and exposes it to the overlay through a dedicated `.pth` file without changing the base PyTorch/Triton packages or Axolotl dependency resolver. It then installs the Raon MLA/RDA runtime helpers in the overlay, enables the Transformers import hook and `FLA_TRIL_PRECISION=ieee` through `sitecustomize.py`, verifies the FLA `chunk_kda` import and model patch, runs the BF16 RDA forward/backward smoke test on GFX900, and checks the Axolotl CLI.

For an existing overlay, update the pinned FLA kernels, Raon source patch, and BF16 RDA runtime without reinstalling Python dependencies:

```bash
bash update_raon_gfx900.sh
```

The updater patches already-cached Raon revisions, verifies the RDA checkpoint call and MLA dispatch in the cached source, and preserves the original model source backup.

### GFX900 build behavior

- `bitsandbytes` source is vendored under `vendor/bitsandbytes` from source commit `17d32f15e356d92e3e32ce68a134e16a7e5904ba`.
- During Axolotl installation, `install_axolotl.sh` builds that source with the active TheRock HIP toolchain and explicitly targets `gfx900`. It does not reuse a prebuilt ROCm 7.2 library.
- The built wheel is installed with `--no-deps`. PyTorch, Triton, ROCm, and the existing dependency constraints are not upgraded or replaced by the bitsandbytes build.
- `xformers` remains excluded for GFX900/ROCm compatibility. Keep `attn_implementation: sdpa` and set `use_cache: false` for training; compatible Raon MLA calls use the tiled GFX900 FlashAttention kernel, while RDA training uses the pinned BF16 chunked Triton KDA path.
- `flash-attn` and CUDA-only `flash-attn-4` are excluded from the Axolotl overlay. The patched FlashAttention-2 package is shared from the base environment; FA4's CUDA CuTe backend is not built for gfx900.

Other Axolotl Python dependencies are resolved from the current Git `main` metadata. Custom Triton kernels from optional integrations still require runtime validation on GFX900.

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


## PyTorch chunked Raon plugin and A/B testing

The Axolotl installer installs the Raon runtime helpers and the A/B runner into the existing overlay. No separate plugin installer, manual file copy, or additional dependency installation is required.

The repository contains an executable `raon-ab` launcher. The Axolotl installer and updater install this tracked launcher and `run_raon_ab.py` side by side in `~/therock/apps/axolotl/.venv/bin/`. When invoked as `./raon-ab` from the repository, the launcher uses the adjacent repository copy of `run_raon_ab.py`. There is no separate plugin installer.

Run it after activating the overlay, using the same training YAML that you already use for Raon:

```bash
source ~/therock/activate axolotl
raon-ab --config /path/to/your/training.yml --variants baseline,no_ckpt --max-steps 5
```

The runner creates isolated temporary YAML files, injects `raon_mem.RaonMem`, sets each profile's environment variables, and starts a fresh Axolotl process for every profile. The original training YAML is not modified.

By default, the runner keeps console output concise: it reports profile starts, the active Raon memory path, important warnings/errors, and a final comparison table. The complete combined Axolotl stdout/stderr is retained in `training.log` inside each profile output directory. A machine-readable `ab-<run-id>-summary.json` is written beside the profile directories. Use `--verbose` to stream the complete log to the terminal as well.

For a controlled CPU thread sweep, run one profile at a time with an unchanged training YAML:

```bash
raon-ab --config /path/to/your/training.yml --variants baseline --cpu-threads 2,4,8 --max-steps 5
```

Each thread count runs in a fresh process. The runner sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to the selected value before Python starts. It also passes `--num_cpu_threads_per_process` explicitly to `accelerate launch`, overriding any saved Accelerate default. The RaonMem plugin logs the effective PyTorch intra-op/inter-op counts, OMP/MKL settings, and available CPU affinity from inside the training worker. This changes CPU parallelism only; it does not change the RDA kernel, chunk size, checkpointing profile, PLE behavior, or the source training YAML. For long-context OOM investigations, start with `baseline`; compare `no_ckpt` only after a stable baseline has been established.

The `baseline` and `no_ckpt` profiles both use the PyTorch chunked RDA plugin and differ only in Raon decoder-layer checkpointing. The `no_ple` profile disables CPU PLE offload. The `fla_rda` profile leaves the cache-patched Flash Linear Attention RDA core selected.

A valid plugin-enabled run must log:

- `Plugin loaded successfully: raon_mem.RaonMem`
- `RaonMem module scan` with non-zero RDA, decoder, and PLE counts
- `First PyTorch chunked RDA call`

For normal training without the A/B runner, add the plugin entry below to the Axolotl YAML:

```yaml
plugins:
  - raon_mem.RaonMem
```

## Quiet local source-build output

Local source builds of Triton, FlashAttention, and bitsandbytes use `tools/pip_quiet.py` as a narrow pip frontend wrapper. It filters only pip's `BuildBackendWarning` containing the exact setuptools message `License classifiers are deprecated.`. Other backend warnings, compiler output, and errors remain visible. This avoids changing global Python warning settings or modifying third-party package metadata.


### One-step GPU and operator profiling

The dedicated profiler runs one warmup optimizer step followed by one measured step. `./install.sh` installs `rocm[profiler]` into the shared TheRock base environment at `~/therock/.venv`, alongside the ROCm SDK and PyTorch. This provides `rocprofv3` plus the ROCm Systems and Compute Profiler tools in the base environment; none of these tools are installed into the Axolotl overlay. The launcher resolves `rocprofv3` only from the base virtual environment or its `_rocm_sdk_core` package directory, while resolving `accelerate` from the Axolotl overlay. The runner writes direct CSV traces and can also capture the measured step with the PyTorch profiler. The source training YAML is not modified; a separate two-step profiling YAML is generated in the run directory. RDA, decoder, and PLE ranges are enabled only in the profiling child process through `RAON_PROFILE=1`. No RDA or attention kernel implementation is changed. The default `--mode torch` uses only the PyTorch profiler; pass `--mode runtime` to enable full `rocprofv3` runtime tracing, or `--mode kernel` for kernel and memory-copy traces.

Run it from the repository root:

```bash
source ~/therock/activate axolotl
bash ./raon-profile \
  --config /path/to/your/training.yml \
  --run-dir /models/axolotl/out/raon-profile-2048 \
  --cpu-threads 2 \
  --mode runtime
```

The output directory must be new. Complete process output is written to `./raon-profile.log` in the invocation directory and to `training.log` inside the run directory. The run directory also contains `profile-config.yml`, `profiler_trace.json`, direct ROCprof CSV files, `analysis.md`, and `profile-summary.json`. A failed run writes `profile-failure.txt`.

Open the stable diagnostic log with:

```bash
less ./raon-profile.log
```
