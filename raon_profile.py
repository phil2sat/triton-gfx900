#!/usr/bin/env python3
"""Profile one warmed Axolotl step and summarize GFX900 GPU kernel timing."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from collections import defaultdict
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import yaml


PLUGIN = "raon_mem.RaonMem"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def build_profile_config(
    base: dict[str, Any], run_dir: Path, torch_profiler: bool = True
) -> dict[str, Any]:
    """Create a two-step run; the second step is captured by Axolotl's profiler.

    ``torch_profiler=False`` drops the PyTorch profiler keys so that rocprofv3 is
    the only tool hooked into the process (two profilers in one process conflict).
    """
    config = dict(base)
    plugins = config.get("plugins") or []
    if not isinstance(plugins, list):
        raise TypeError("Axolotl 'plugins' must be a YAML list.")
    config["plugins"] = list(plugins)
    if PLUGIN not in config["plugins"]:
        config["plugins"].append(PLUGIN)
    config.update({
        "output_dir": str(run_dir),
        "max_steps": 2,
        "logging_steps": 1,
        "save_strategy": "no",
    })
    # Profiling must not save checkpoints; remove the source config's save_steps
    # because Axolotl rejects save_steps together with save_strategy="no".
    if torch_profiler:
        config.update({"profiler_steps": 1, "profiler_steps_start": 1})
    else:
        config.pop("profiler_steps", None)
        config.pop("profiler_steps_start", None)
    config.pop("save_steps", None)
    config.pop("resume_from_checkpoint", None)
    return config


def is_system_rocm_path(value: str) -> bool:
    """Identify obsolete system ROCm prefixes that must not enter this run."""
    try:
        resolved = str(Path(value).expanduser().resolve())
    except OSError:
        resolved = os.path.normpath(value)
    return (
        resolved == "/opt/rocm"
        or resolved.startswith("/opt/rocm/")
        or resolved.startswith("/opt/rocm-")
    )


def build_profile_env(base: dict[str, str], threads: int, rda: str = "fla") -> dict[str, str]:
    """Select the RDA backend (fla|torch) and prioritize the active TheRock runtime libraries."""
    env = dict(base)
    env.update({
        "RAON_RDA": "0" if rda == "fla" else "1",
        "RAON_CKPT": "1",
        "RAON_PLE": "1",
        "RAON_PROFILE": "1",
        "OMP_DYNAMIC": "FALSE",
        "MKL_DYNAMIC": "FALSE",
        "PYTHONUNBUFFERED": "1",
    })

    # TheRock's split Python SDK keeps HIP/HSA runtime libraries in _rocm_sdk_core
    # and developer symlinks in ROCM_PATH/lib. Put both ahead of system ROCm paths.
    runtime_dirs = []
    for site_dir in sys.path:
        candidate = Path(site_dir) / "_rocm_sdk_core" / "lib"
        if (candidate / "libamdhip64.so.7").is_file():
            runtime_dirs.append(str(candidate.resolve()))
            break

    rocm_path = env.get("ROCM_PATH")
    if rocm_path:
        devel_lib = Path(rocm_path).expanduser() / "lib"
        if devel_lib.is_dir():
            runtime_dirs.append(str(devel_lib.resolve()))

    # Never mix this standalone TheRock SDK with a dormant system ROCm install.
    for variable in ("PATH", "LD_LIBRARY_PATH"):
        entries = [
            entry
            for entry in env.get(variable, "").split(os.pathsep)
            if entry and not is_system_rocm_path(entry)
        ]
        if entries:
            env[variable] = os.pathsep.join(entries)
        else:
            env.pop(variable, None)

    existing_dirs = [
        entry for entry in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry
    ]
    ordered_dirs = list(dict.fromkeys(runtime_dirs + existing_dirs))
    if ordered_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ordered_dirs)

    for name in THREAD_ENV:
        env[name] = str(threads)
    return env


def resolve_executable(
    value: str,
    role: str,
    env: dict[str, str] | None = None,
) -> str:
    """Resolve ROCprofiler from the base SDK and Accelerate from its overlay."""
    source_env = os.environ if env is None else env
    root_value = source_env.get("THEROCK_ROOT")
    if not root_value:
        raise RuntimeError(
            "THEROCK_ROOT is not set. Start with the repository's ./raon-profile "
            "launcher or source the TheRock activate helper first."
        )

    root = Path(root_value).expanduser().resolve()
    if role == "rocprofv3":
        # ROCprofiler is shared by every application and must live in the base venv.
        managed_root = (root / ".venv").resolve()
        tool_directories = [managed_root / "bin"]
        sdk_cli = managed_root / "bin" / "rocm-sdk"
        if not sdk_cli.is_file() or not os.access(sdk_cli, os.X_OK):
            raise FileNotFoundError(f"TheRock SDK CLI is missing: {sdk_cli}")

        sdk_env = dict(source_env)
        sdk_env["THEROCK_ROOT"] = str(root)
        try:
            result = subprocess.run(
                [str(sdk_cli), "path", "--bin"],
                check=True,
                capture_output=True,
                text=True,
                env=sdk_env,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                f"Unable to resolve the active TheRock SDK binary directory: {error}"
            ) from error

        bin_value = result.stdout.strip()
        if bin_value:
            tool_directories.append(Path(bin_value).expanduser().resolve())

        # TheRock wheels also retain the native executable inside rocm-sdk-core.
        for lib_root in (managed_root / "lib", managed_root / "lib64"):
            for package_bin in lib_root.glob(
                "python*/site-packages/_rocm_sdk_core/bin"
            ):
                tool_directories.append(package_bin.resolve())

    elif role == "accelerate":
        managed_root = (
            root / "apps" / "axolotl" / ".venv"
        ).resolve()
        tool_directories = [managed_root / "bin"]
    else:
        raise ValueError(f"Unsupported profiling tool role: {role}")

    requested = Path(value).expanduser()
    if requested.is_absolute() or requested.parent != Path("."):
        candidates = [requested.resolve()]
    else:
        candidates = [
            (directory / requested.name).resolve()
            for directory in tool_directories
        ]

    for candidate in candidates:
        try:
            candidate.relative_to(managed_root)
        except ValueError as error:
            raise ValueError(
                f"{role} must be inside the managed TheRock environment "
                f"{managed_root}; refusing external executable {candidate}."
            ) from error

        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    searched = ", ".join(str(directory) for directory in tool_directories)
    raise FileNotFoundError(
        f"{role} was not found or is not executable in the managed environment. "
        f"Searched: {searched}. Install ROCprofiler into the base environment "
        "with ./install.sh; system ROCm and Axolotl overlay paths are not used."
    )

def norm(row: dict[str, Any]) -> dict[str, str]:
    return {re.sub(r"[^a-z0-9]", "", str(k).lower()): str(v or "").strip() for k, v in row.items() if k}


def get(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(re.sub(r"[^a-z0-9]", "", key.lower()), "")
        if value:
            return value
    return ""


def num(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def duration_ms(row: dict[str, str]) -> float | None:
    duration = num(get(row, "DurationNs", "Duration"))
    if duration is not None:
        return duration / 1e6
    start, end = num(get(row, "Start_Timestamp")), num(get(row, "End_Timestamp"))
    if start is None or end is None or end < start:
        return None
    return (end - start) / 1e6


def read_trace(trace_dir: Path, suffix: str) -> tuple[list[dict[str, str]], list[str]]:
    files = sorted(trace_dir.rglob(f"*{suffix}.csv"))
    rows = []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows.extend(norm(row) for row in csv.DictReader(stream))
    return rows, [str(path) for path in files]


def aggregate(rows: list[dict[str, str]], names: tuple[str, ...]) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    groups: dict[str, list[float]] = defaultdict(list)
    intervals = []
    for row in rows:
        duration = duration_ms(row)
        if duration is None:
            continue
        groups[get(row, *names) or "UNKNOWN"].append(duration)
        start, end = num(get(row, "Start_Timestamp")), num(get(row, "End_Timestamp"))
        if start is not None and end is not None and end >= start:
            intervals.append((start, end))
    result = []
    for name, values in groups.items():
        total = sum(values)
        result.append({"name": name, "calls": len(values), "total_ms": total, "avg_ms": total / len(values), "max_ms": max(values)})
    result.sort(key=lambda item: item["total_ms"], reverse=True)
    return result, intervals


def union_ms(intervals: list[tuple[float, float]]) -> float:
    events = sorted(intervals)
    if not events:
        return 0.0
    start, end = events[0]
    total = 0.0
    for next_start, next_end in events[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return (total + end - start) / 1e6


def chrome_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for event in payload.get("traceEvents", []):
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        duration = num(str(event.get("dur", "")))
        if duration is not None and duration >= 0:
            groups[(str(event.get("cat", "other")), str(event.get("name", "UNKNOWN")))].append(duration / 1000)
    rows = []
    for (category, name), values in groups.items():
        rows.append({"category": category, "name": name, "calls": len(values), "total_ms": sum(values), "avg_ms": sum(values) / len(values)})
    return sorted(rows, key=lambda item: item["total_ms"], reverse=True)


KERNEL_CLASSES = (
    ("FLA/Triton RDA (chunk_kda)", r"kda|chunk_|fla_|recompute_w_u|fwd_prepare|gated_delta"),
    ("GEMM (rocBLAS/Tensile/hipBLASLt)", r"^cijk|tensile|gemm|hipblaslt|rocblas|^ck_"),
    ("Attention (SDPA/flash)", r"flash|sdpa|attn|attention|softmax"),
    ("Elementwise / dtype casts", r"elementwise|vectorized|cast|copy_|fill|clamp|mul_|add_|where"),
    ("Reductions / norms / softmax", r"reduce|norm|sum|mean|argmax|index"),
    ("Embedding / gather / scatter", r"embedding|gather|scatter|index_put|take"),
    ("Memcpy / memset", r"memcpy|memset|htod|dtoh|dtod"),
)


def classify_kernel(name: str) -> str:
    """Bucket a kernel name so the report shows where GPU time goes by kind of work."""
    lowered = name.lower()
    for label, pattern in KERNEL_CLASSES:
        if re.search(pattern, lowered):
            return label
    return "Other"


def by_class(kernels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for row in kernels:
        entry = groups.setdefault(classify_kernel(row["name"]), {"name": "", "calls": 0, "total_ms": 0.0})
        entry["calls"] += row["calls"]
        entry["total_ms"] += row["total_ms"]
    total = sum(item["total_ms"] for item in groups.values()) or 1.0
    result = []
    for label, item in groups.items():
        item["name"] = label
        item["avg_ms"] = item["total_ms"] / max(item["calls"], 1)
        item["share"] = f"{100.0 * item['total_ms'] / total:.1f}%"
        result.append(item)
    return sorted(result, key=lambda item: item["total_ms"], reverse=True)


def chrome_kernels(path: Path) -> tuple[list[dict[str, Any]], list[tuple[float, float]], float | None]:
    """GPU kernels and the profiled step's wall time from the PyTorch/kineto trace.

    Returns (kernel rows, busy intervals in ns, ProfilerStep wall time in ms).
    """
    if not path.is_file():
        return [], [], None
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[str, list[float]] = defaultdict(list)
    intervals: list[tuple[float, float]] = []
    step_ms: float | None = None
    for event in payload.get("traceEvents", []):
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        duration = num(str(event.get("dur", "")))
        if duration is None or duration < 0:
            continue
        name = str(event.get("name", "UNKNOWN"))
        category = str(event.get("cat", ""))
        if category == "kernel":
            groups[name].append(duration / 1000)
            start = num(str(event.get("ts", "")))
            if start is not None:
                intervals.append((start * 1000, (start + duration) * 1000))
        elif name.startswith("ProfilerStep#"):
            step_ms = (step_ms or 0.0) + duration / 1000
    rows = []
    for name, values in groups.items():
        total = sum(values)
        rows.append({"name": name, "calls": len(values), "total_ms": total, "avg_ms": total / len(values), "max_ms": max(values)})
    rows.sort(key=lambda item: item["total_ms"], reverse=True)
    return rows, intervals, step_ms


def table(rows: list[dict[str, Any]], headers: tuple[tuple[str, str, str], ...], limit: int = 20) -> str:
    lines = ["| " + " | ".join(x[0] for x in headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows[:limit]:
        cells = []
        for _, key, kind in headers:
            value = row.get(key)
            if value is None:
                cells.append("-")
            elif kind == "ms":
                cells.append(f"{float(value):.3f}")
            elif kind == "int":
                cells.append(str(int(value)))
            else:
                cells.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else "_No events found._"


def analyse(run_dir: Path) -> dict[str, Any]:
    """Write a Markdown report plus a machine-readable trace summary."""
    trace_dir = run_dir / "rocprof"
    kernel_rows, kernel_files = read_trace(trace_dir, "kernel_trace")
    copy_rows, copy_files = read_trace(trace_dir, "memory_copy_trace")
    hip_rows, hip_files = read_trace(trace_dir, "hip_api_trace")
    scratch_rows, scratch_files = read_trace(trace_dir, "scratch_memory_trace")
    allocation_rows, allocation_files = read_trace(trace_dir, "memory_allocation_trace")
    kernels, intervals = aggregate(kernel_rows, ("Kernel_Name", "Name"))
    trace_kernels, trace_intervals, step_wall_ms = chrome_kernels(run_dir / "profiler_trace.json")
    kernel_source = "rocprofv3"
    if not kernels and trace_kernels:
        kernels, intervals, kernel_source = trace_kernels, trace_intervals, "PyTorch profiler (second step only)"
    copies, _ = aggregate(copy_rows, ("Direction", "Operation", "Name"))
    hip, _ = aggregate(hip_rows, ("Function", "Name"))
    scratch, _ = aggregate(scratch_rows, ("Operation", "Name"))
    allocations, _ = aggregate(allocation_rows, ("Operation", "Name"))
    cpu_gpu_ops = chrome_events(run_dir / "profiler_trace.json")
    total_kernel_ms = sum(row["total_ms"] for row in kernels)
    summary = {
        "kernel_source": kernel_source,
        "step_wall_ms": step_wall_ms,
        "kernel_by_class": by_class(kernels),
        "kernel_calls": sum(row["calls"] for row in kernels),
        "kernel_sum_ms": total_kernel_ms,
        "kernel_union_ms": union_ms(intervals),
        "kernels": kernels,
        "copies": copies,
        "hip_apis": hip,
        "scratch": scratch,
        "allocations": allocations,
        "pytorch_step_events": cpu_gpu_ops,
        "trace_files": {
            "kernels": kernel_files, "copies": copy_files, "hip": hip_files,
            "scratch": scratch_files, "allocations": allocation_files,
        },
    }
    text = [
        "# Raon GFX900 profiling report",
        "",
        "rocprofv3 writes per-domain CSV traces directly; no rocpd database conversion is used.",
        "The GPU trace includes startup, model loading, warmup and training.",
        "The PyTorch trace records only the second training step after one warmup step.",
        "Kernel/API totals may overlap across queues or nested CPU operators; they are not wall time.",
        "",
        "## GPU kernel overview",
        "",
        f"- Source: **{kernel_source}**",
        f"- Dispatches: **{summary['kernel_calls']}**",
        f"- Sum of kernel durations: **{total_kernel_ms:.3f} ms**",
        f"- Union of GPU-active intervals: **{summary['kernel_union_ms']:.3f} ms**",
        "",
        *(
            [
                f"- Profiled step wall time: **{step_wall_ms:.1f} ms**",
                f"- GPU busy / wall: **{100.0 * summary['kernel_union_ms'] / step_wall_ms:.0f}%** "
                "(low = CPU/launch/sync-bound, high = GPU-bound)",
            ]
            if step_wall_ms and kernel_source != "rocprofv3"
            else []
        ),
        "",
        "### GPU time by kind of work",
        "",
        table(summary["kernel_by_class"], (("Class", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"), ("Share", "share", "str"))),
        "",
        "### Slowest GPU kernels",
        "",
        table(kernels, (("Kernel", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"), ("Avg ms", "avg_ms", "ms"), ("Max ms", "max_ms", "ms"))),
        "",
        "## Host/device memory copies",
        "",
        f"- Copy events: **{sum(row['calls'] for row in copies)}**",
        "- This CSV schema reports direction and duration, not bytes transferred.",
        "",
        table(copies, (("Direction", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"), ("Avg ms", "avg_ms", "ms"))),
        "",
        "## HIP runtime API",
        "",
        table(hip, (("Function", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"), ("Avg ms", "avg_ms", "ms"))),
        "",
        "## Scratch memory",
        "",
        table(scratch, (("Operation", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"))),
        "",
        "## GPU allocations",
        "",
        table(allocations, (("Operation", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"))),
        "",
        "## PyTorch operators from the profiled training step",
        "",
        table(cpu_gpu_ops, (("Category", "category", "str"), ("Operator/event", "name", "str"), ("Calls", "calls", "int"), ("Total ms", "total_ms", "ms"), ("Avg ms", "avg_ms", "ms"))),
        "",
        "## Interpretation",
        "",
        "- PyTorch operator times are inclusive and can overlap; do not sum nested operator rows as wall time.",
        "- rocprofv3 GPU kernel duration sum may exceed elapsed time when kernels overlap on multiple queues.",
        "- Compare the Raon PLE CPUOffload, RDA FLAChunkKDA, and decoder ranges in profiler_trace.json.",
        "- Memory-copy duration by direction helps verify whether CPU PLE offload is transfer-bound; byte counts are not present in this CSV.",
        "",
        "## Trace files",
        "",
    ]
    for paths in summary["trace_files"].values():
        text.extend(f"- {path}" for path in paths)
    if (run_dir / "profiler_trace.json").is_file():
        text.append(str(run_dir / "profiler_trace.json"))
    (run_dir / "analysis.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (run_dir / "profile-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def console_summary(summary: dict[str, Any], limit: int = 6) -> list[str]:
    """Short console lines: GPU busy vs step wall time and the top kernel classes."""
    lines = []
    wall = summary.get("step_wall_ms")
    if wall and summary.get("kernel_source") != "rocprofv3":
        lines.append(
            f"[Raon Profile] profiled step wall: {wall:.0f} ms, GPU busy: "
            f"{100.0 * summary['kernel_union_ms'] / wall:.0f}% "
            f"({summary['kernel_calls']} kernels, avg "
            f"{1000.0 * summary['kernel_sum_ms'] / max(summary['kernel_calls'], 1):.0f} us)"
        )
    for item in summary.get("kernel_by_class", [])[:limit]:
        lines.append(
            f"[Raon Profile]   {item['share']:>6}  {item['total_ms']:>10.0f} ms  "
            f"{item['calls']:>7} calls  {item['name']}"
        )
    for item in summary.get("kernels", [])[:3]:
        lines.append(f"[Raon Profile]   top kernel: {item['name'][:90]} ({item['total_ms']:.0f} ms, {item['calls']} calls)")
    return lines


def diagnostic_log_path(directory: Path | None = None) -> Path:
    """Return the stable diagnostic log path in the invocation directory."""
    return (directory or Path.cwd()) / "raon-profile.log"


def build_accelerate_command(accelerate: str, config: Path, threads: int) -> list[str]:
    return [
        accelerate,
        "launch",
        "--num_cpu_threads_per_process",
        str(threads),
        "-m",
        "axolotl.cli.train",
        str(config),
    ]


def build_rocprof_command(
    rocprof: str, trace_dir: Path, train_command: list[str], mode: str = "runtime"
) -> list[str]:
    # "kernel" only records dispatches and copies; "runtime" additionally traces the
    # whole HIP/HSA API, allocations and scratch, which is far heavier.
    trace_flags = ["--kernel-trace", "--memory-copy-trace"] if mode == "kernel" else ["--runtime-trace"]
    return [
        rocprof,
        *trace_flags,
        "--output-format",
        "csv",
        "--output-directory",
        str(trace_dir),
        "--output-file",
        "raon",
        "--",
        *train_command,
    ]


def run(
    config_path: Path,
    run_dir: Path,
    threads: int,
    rocprof: str,
    accelerate: str,
    mode: str = "runtime",
    rda: str = "fla",
) -> int:
    """mode: "torch" = PyTorch profiler only (no rocprofv3), "kernel" = rocprofv3
    kernel/copy trace only, "runtime" = rocprofv3 runtime trace + PyTorch profiler."""
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise TypeError("Axolotl configuration root must be a YAML mapping.")
    run_dir.mkdir(parents=True, exist_ok=False)
    trace_dir = run_dir / "rocprof"
    trace_dir.mkdir()
    config = build_profile_config(base, run_dir, torch_profiler=mode != "kernel")
    config_path_out = run_dir / "profile-config.yml"
    config_path_out.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    train_command = build_accelerate_command(accelerate, config_path_out, threads)
    command = (
        train_command
        if mode == "torch"
        else build_rocprof_command(rocprof, trace_dir, train_command, mode)
    )
    env = build_profile_env(os.environ, threads, rda)
    (run_dir / "profile-metadata.json").write_text(
        json.dumps(
            {
                "source_config": str(config_path),
                "rda_path": (
                    "cache-patched FLA chunk_kda Triton adapter (RAON_RDA=0)"
                    if rda == "fla"
                    else "PyTorch chunked RDA from raon_mem (RAON_RDA=1)"
                ),
                "warmup_steps": 1,
                "profiled_steps": 1,
                "mode": mode,
                "cpu_threads": threads,
                "command": command,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    log_path = run_dir / "training.log"
    diagnostic_path = diagnostic_log_path()
    print(
        "[Raon Profile] RDA backend: "
        + ("FLA/Triton adapter (RAON_RDA=0)" if rda == "fla" else "PyTorch chunked (RAON_RDA=1)")
    )
    print(f"[Raon Profile] CPU threads/process: {threads}")
    print("[Raon Profile] Running 1 warmup step + 1 profiled step")
    print(f"[Raon Profile] All files: {run_dir}")
    print(f"[Raon Profile] Diagnostic log: {diagnostic_path}", flush=True)

    def record_result(message: str) -> None:
        """Append a final status line to both log files."""
        for path in (log_path, diagnostic_path):
            with path.open("a", encoding="utf-8", errors="replace") as stream:
                stream.write(message + "\n")

    result = 127
    header = [
        f"Started: {dt.datetime.now().astimezone().isoformat()}",
        f"Working directory: {Path.cwd()}",
        f"Source config: {config_path}",
        f"Run directory: {run_dir}",
        f"CPU threads/process: {threads}",
        f"Command: {json.dumps(command)}",
        f"ROCM_PATH: {env.get('ROCM_PATH', '')}",
        f"LD_LIBRARY_PATH: {env.get('LD_LIBRARY_PATH', '')}",
        "----- complete rocprofv3 / Axolotl output -----",
    ]

    with (
        log_path.open("w", encoding="utf-8", errors="replace") as log,
        diagnostic_path.open("w", encoding="utf-8", errors="replace") as diagnostic,
    ):
        for line in header:
            log.write(line + "\n")
            diagnostic.write(line + "\n")
        log.flush()
        diagnostic.flush()

        try:
            process = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            message = f"Failed to start profiling command: {error}"
            log.write(message + "\n")
            diagnostic.write(message + "\n")
            log.flush()
            diagnostic.flush()
            print(f"[Raon Profile] ERROR: {message}", file=sys.stderr)
        else:
            assert process.stdout is not None
            important = (
                "CPU thread diagnostics:",
                "Raon RDA backend selected:",
                "RaonMem loaded:",
                "RaonMem module scan:",
                "Raon PLE table offloaded",
                "Raon GFX900 RDA kernel:",
                "Traceback",
                "out of memory",
                "ERROR",
                "Error",
            )
            for line in process.stdout:
                log.write(line)
                diagnostic.write(line)
                log.flush()
                diagnostic.flush()
                if any(marker in line for marker in important):
                    print(line.rstrip(), flush=True)
            result = process.wait()

    kernel_rows, _ = read_trace(trace_dir, "kernel_trace")
    trace_files = sorted(trace_dir.rglob("*.csv"))
    print(f"[Raon Profile] Direct ROCprof CSV files: {len(trace_files)}")
    print(f"[Raon Profile] Kernel dispatch records: {len(kernel_rows)}")
    record_result(f"Direct ROCprof CSV files: {len(trace_files)}")
    record_result(f"Kernel dispatch records: {len(kernel_rows)}")
    record_result(f"Axolotl/rocprofv3 exit status: {result}")

    have_trace = (run_dir / "profiler_trace.json").is_file()
    if result != 0 or not (kernel_rows or (mode == "torch" and have_trace)):
        reason = (
            f"Axolotl/rocprofv3 exited with status {result}."
            if result != 0
            else "no kernel records were produced."
        )
        message = (
            f"{reason} No performance report was generated. "
            f"Inspect the complete log: {log_path}"
        )
        print(f"[Raon Profile] ERROR: {message}", file=sys.stderr)
        record_result(f"ERROR: {message}")
        (run_dir / "profile-failure.txt").write_text(
            message + "\n",
            encoding="utf-8",
        )
        return result if result != 0 else 1

    try:
        summary = analyse(run_dir)
    except Exception as error:
        message = f"Profiling analysis failed: {type(error).__name__}: {error}"
        record_result(f"ERROR: {message}")
        raise

    print(
        f"[Raon Profile] GPU kernels: {summary['kernel_calls']} dispatches, "
        f"{summary['kernel_sum_ms']:.3f} ms summed"
    )
    print(
        f"[Raon Profile] GPU active interval union: "
        f"{summary['kernel_union_ms']:.3f} ms"
    )
    for line in console_summary(summary):
        print(line)
        record_result(line)
    print(f"[Raon Profile] Report: {run_dir / 'analysis.md'}")
    record_result(
        f"GPU kernels: {summary['kernel_calls']} dispatches, "
        f"{summary['kernel_sum_ms']:.3f} ms summed"
    )
    record_result(
        f"GPU active interval union: {summary['kernel_union_ms']:.3f} ms"
    )
    record_result(f"Analysis report: {run_dir / 'analysis.md'}")
    record_result(f"Diagnostic log: {diagnostic_path}")
    if not (run_dir / "profiler_trace.json").is_file():
        warning = "WARNING: PyTorch profiler_trace.json was not produced."
        print(f"[Raon Profile] {warning}")
        record_result(warning)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--cpu-threads", type=int, default=1,
        help="CPU threads/process (default 1, the same as a normal Axolotl run)",
    )
    parser.add_argument(
        "--rda", choices=("torch", "fla"), default="torch",
        help="RDA backend: torch = raon_mem PyTorch chunked (the normal training default), fla = FLA chunk_kda",
    )
    parser.add_argument("--rocprofv3", default="rocprofv3")
    parser.add_argument(
        "--mode",
        choices=("torch", "kernel", "runtime"),
        default="torch",
        help="torch: PyTorch profiler only (default, safest); kernel: rocprofv3 "
        "kernel+copy trace only; runtime: rocprofv3 full runtime trace",
    )
    parser.add_argument("--accelerate", default="accelerate")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive.")
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Axolotl config not found: {config_path}")
    rocprof = resolve_executable(args.rocprofv3, "rocprofv3") if args.mode != "torch" else ""
    accelerate = resolve_executable(args.accelerate, "accelerate")
    if args.run_dir:
        run_dir = args.run_dir.expanduser().resolve()
    else:
        base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        output = Path(base.get("output_dir") or config_path.parent).expanduser()
        if not output.is_absolute():
            output = (Path.cwd() / output).resolve()
        run_dir = output.parent / ("raon-profile-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    if run_dir.exists():
        raise FileExistsError(f"Output directory already exists: {run_dir}")
    return run(config_path, run_dir, args.cpu_threads, rocprof, accelerate, args.mode, args.rda)


if __name__ == "__main__":
    raise SystemExit(main())
