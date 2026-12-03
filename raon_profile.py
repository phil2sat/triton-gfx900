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
import shutil
import subprocess
import sys
from typing import Any

import yaml


PLUGIN = "raon_mem.RaonMem"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def build_profile_config(base: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Create a two-step run with the second step captured by Axolotl's profiler."""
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
        "profiler_steps": 1,
        "profiler_steps_start": 1,
        "logging_strategy": "steps",
        "logging_steps": 1,
        "save_strategy": "no",
    })
    config.pop("resume_from_checkpoint", None)
    return config


def build_profile_env(base: dict[str, str], threads: int) -> dict[str, str]:
    """Select FLA/Triton RDA and prioritize the active TheRock runtime libraries."""
    env = dict(base)
    env.update({
        "RAON_RDA": "0",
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

    existing_dirs = [entry for entry in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry]
    ordered_dirs = list(dict.fromkeys(runtime_dirs + existing_dirs))
    if ordered_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ordered_dirs)

    for name in THREAD_ENV:
        env[name] = str(threads)
    return env


def resolve_executable(value: str) -> str:
    """Resolve an executable from PATH, ROCm_PATH, or standard ROCm locations."""
    resolved = shutil.which(value)
    if resolved:
        return resolved
    candidate = Path(value).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate.resolve())

    roots = []
    if os.environ.get("ROCM_PATH"):
        roots.append(Path(os.environ["ROCM_PATH"]) / "bin" / value)
    roots.append(Path("/opt/rocm/bin") / value)
    roots.extend(Path("/opt").glob(f"rocm-*/bin/{value}"))
    for path in roots:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    raise FileNotFoundError(
        f"Executable not found: {value}. Activate TheRock and verify the ROCm tools are installed."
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


def analyse(run_dir: Path, trace_error: str | None = None) -> dict[str, Any]:
    """Write a Markdown report plus a machine-readable trace summary."""
    trace_dir = run_dir / "rocprof"
    kernel_rows, kernel_files = read_trace(trace_dir, "kernel_trace")
    copy_rows, copy_files = read_trace(trace_dir, "memory_copy_trace")
    hip_rows, hip_files = read_trace(trace_dir, "hip_api_trace")
    scratch_rows, scratch_files = read_trace(trace_dir, "scratch_memory_trace")
    allocation_rows, allocation_files = read_trace(trace_dir, "memory_allocation_trace")
    kernels, intervals = aggregate(kernel_rows, ("Kernel_Name", "Name"))
    copies, _ = aggregate(copy_rows, ("Direction", "Operation", "Name"))
    hip, _ = aggregate(hip_rows, ("Function", "Name"))
    scratch, _ = aggregate(scratch_rows, ("Operation", "Name"))
    allocations, _ = aggregate(allocation_rows, ("Operation", "Name"))
    cpu_gpu_ops = chrome_events(run_dir / "profiler_trace.json")
    total_kernel_ms = sum(row["total_ms"] for row in kernels)
    summary = {
        "kernel_calls": len(kernel_rows),
        "kernel_sum_ms": total_kernel_ms,
        "kernel_union_ms": union_ms(intervals),
        "kernels": kernels,
        "copies": copies,
        "hip_apis": hip,
        "scratch": scratch,
        "allocations": allocations,
        "pytorch_step_events": cpu_gpu_ops,
        "rocprof_conversion_error": trace_error,
        "trace_files": {
            "kernels": kernel_files, "copies": copy_files, "hip": hip_files,
            "scratch": scratch_files, "allocations": allocation_files,
        },
    }
    text = [
        "# Raon GFX900 profiling report",
        "",
        "rocprofv3 stores the complete process trace in native rocpd SQLite databases.",
        "The converted GPU trace includes startup, model loading, warmup and training.",
        "The PyTorch trace records only the second training step after one warmup step.",
        "Kernel/API totals may overlap across queues or nested CPU operators; they are not wall time.",
        "",
        "## GPU kernel overview",
        "",
        f"- Dispatches: **{len(kernel_rows)}**",
        f"- Sum of kernel durations: **{total_kernel_ms:.3f} ms**",
        f"- Union of GPU-active intervals: **{summary['kernel_union_ms']:.3f} ms**",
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
    if trace_error:
        text += ["", "## Trace conversion warning", "", trace_error]
    for paths in summary["trace_files"].values():
        text.extend(f"- {path}" for path in paths)
    db_files = sorted(trace_dir.rglob("*.db"))
    if db_files:
        text += ["", "## Native rocprof databases", ""]
        text.extend(f"- {path}" for path in db_files)
    if (run_dir / "profiler_trace.json").is_file():
        text.append(str(run_dir / "profiler_trace.json"))
    (run_dir / "analysis.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (run_dir / "profile-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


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
    rocprof: str, trace_dir: Path, train_command: list[str]
) -> list[str]:
    return [
        rocprof,
        "--runtime-trace",
        "--output-format",
        "rocpd",
        "--output-directory",
        str(trace_dir),
        "--output-file",
        "raon",
        "--",
        *train_command,
    ]


def build_rocpd2csv_command(
    converter: str, trace_dir: Path, database_files: list[Path]
) -> list[str]:
    """Convert native rocprof databases into per-domain CSV files for analysis."""
    if not database_files:
        raise ValueError("No native rocprof .db files were produced.")
    output_dir = trace_dir / "csv"
    return [
        converter,
        "-i",
        *[str(path) for path in database_files],
        "-d",
        str(output_dir),
        "-o",
        "raon",
    ]


def convert_rocpd_traces(trace_dir: Path, converter: str, log_path: Path) -> str | None:
    """Convert all rocprof databases and preserve converter output in the run folder."""
    database_files = sorted(trace_dir.rglob("*.db"))
    if not database_files:
        return "rocprofv3 produced no .db files. Check training.log and the native trace directory."
    output_dir = trace_dir / "csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    command = build_rocpd2csv_command(converter, output_dir, database_files)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    log_path.write_text(
        "COMMAND: " + " ".join(command) + "\n\n" + result.stdout + "\n" + result.stderr,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        return (
            f"rocpd2csv exited with code {result.returncode}. "
            f"See {log_path} and the preserved native .db files."
        )
    return None


def run(
    config_path: Path,
    run_dir: Path,
    threads: int,
    rocprof: str,
    accelerate: str,
    rocpd2csv: str,
) -> int:
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise TypeError("Axolotl configuration root must be a YAML mapping.")
    run_dir.mkdir(parents=True, exist_ok=False)
    trace_dir = run_dir / "rocprof"
    trace_dir.mkdir()
    config = build_profile_config(base, run_dir)
    config_path_out = run_dir / "profile-config.yml"
    config_path_out.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    train_command = build_accelerate_command(accelerate, config_path_out, threads)
    command = build_rocprof_command(rocprof, trace_dir, train_command)
    env = build_profile_env(os.environ, threads)
    (run_dir / "profile-metadata.json").write_text(json.dumps({
        "source_config": str(config_path),
        "rda_path": "cache-patched FLA chunk_kda Triton adapter (RAON_RDA=0)",
        "warmup_steps": 1, "profiled_steps": 1, "cpu_threads": threads,
        "command": command,
    }, indent=2) + "\n", encoding="utf-8")

    log_path = run_dir / "training.log"
    print("[Raon Profile] RDA backend: FLA/Triton adapter (RAON_RDA=0)")
    print(f"[Raon Profile] CPU threads/process: {threads}")
    print("[Raon Profile] Running 1 warmup step + 1 profiled step")
    print(f"[Raon Profile] All files: {run_dir}", flush=True)

    result = 127
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        try:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        except OSError as error:
            log.write(f"Failed to start profiling command: {error}\n")
            print(f"[Raon Profile] ERROR: {error}", file=sys.stderr)
        else:
            assert process.stdout is not None
            important = ("CPU thread diagnostics:", "Raon RDA backend selected:", "RaonMem loaded:", "RaonMem module scan:", "Raon PLE table offloaded", "Raon GFX900 RDA kernel:", "Traceback", "out of memory", "ERROR", "Error")
            for line in process.stdout:
                log.write(line)
                log.flush()
                if any(marker in line for marker in important):
                    print(line.rstrip(), flush=True)
            result = process.wait()

    database_files = sorted(trace_dir.rglob("*.db"))
    print(f"[Raon Profile] Native rocprof databases: {len(database_files)}")

    if not database_files:
        message = (
            "Profiling produced no native rocprof database. "
            f"The wrapped process exited with status {result}; see {log_path}. "
            "No kernel timing report was generated because zero events are not a valid measurement."
        )
        print(f"[Raon Profile] ERROR: {message}", file=sys.stderr)
        (run_dir / "profile-failure.txt").write_text(message + "\\n", encoding="utf-8")
        return result if result != 0 else 1

    conversion_error = convert_rocpd_traces(
        trace_dir,
        rocpd2csv,
        run_dir / "rocpd-convert.log",
    )
    summary = analyse(run_dir, conversion_error)
    if conversion_error:
        print(f"[Raon Profile] WARNING: {conversion_error}", file=sys.stderr)
    print(f"[Raon Profile] GPU kernels: {summary['kernel_calls']} dispatches, {summary['kernel_sum_ms']:.3f} ms summed")
    print(f"[Raon Profile] GPU active interval union: {summary['kernel_union_ms']:.3f} ms")
    print(f"[Raon Profile] Report: {run_dir / 'analysis.md'}")
    if not (run_dir / "profiler_trace.json").is_file():
        print("[Raon Profile] WARNING: PyTorch profiler_trace.json was not produced.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--rocprofv3", default="rocprofv3")
    parser.add_argument("--rocpd2csv", default="rocpd2csv")
    parser.add_argument("--accelerate", default="accelerate")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive.")
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Axolotl config not found: {config_path}")
    rocprof = resolve_executable(args.rocprofv3)
    rocpd2csv = resolve_executable(args.rocpd2csv)
    accelerate = resolve_executable(args.accelerate)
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
    return run(config_path, run_dir, args.cpu_threads, rocprof, accelerate, rocpd2csv)


if __name__ == "__main__":
    raise SystemExit(main())
