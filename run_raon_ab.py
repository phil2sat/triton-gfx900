#!/usr/bin/env python3
"""Run isolated Axolotl A/B profiles with quiet console output and full log files."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from collections import deque
from typing import Any

import yaml


PLUGIN = "raon_mem.RaonMem"
PROFILES = {
    "baseline": {"RAON_RDA": "1", "RAON_CKPT": "1", "RAON_PLE": "1"},
    "no_ckpt": {"RAON_RDA": "1", "RAON_CKPT": "0", "RAON_PLE": "1"},
    "no_ple": {"RAON_RDA": "1", "RAON_CKPT": "1", "RAON_PLE": "0"},
    # RAON_RDA=0 leaves the cache-patched FLA RDA core selected.
    "fla_rda": {"RAON_RDA": "0", "RAON_CKPT": "1", "RAON_PLE": "1"},
}
CPU_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
NOISY_WARNING_PARTS = (
    "torchao] Failed to load",
    "The following values were not passed to `accelerate launch`",
    "--num_processes",
    "--num_machines",
    "--mixed_precision",
    "--dynamo_backend",
    "To avoid this warning pass in values",
    "Could not import model-support entry point 'axolotl_raon1_nano'",
    "`gradient_checkpointing` is deprecated",
    "KernelPreference' is an Enum subclass",
    "ScaleCalculationMode' is an Enum subclass",
    "CK grouped conv library not found",
    "ROCm origami GEMM selection is not supported",
)
PROGRESS_RE = re.compile(
    r"\b(?P<done>\d+)\s*/\s*(?P<total>\d+)\b.*?"
    r"(?P<seconds>\d+(?:\.\d+)?)s/it"
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
OOM_PARTS = (
    "out of memory",
    "hiperroroutofmemory",
    "torch.cuda.outofmemoryerror",
    "failed to allocate",
)


def ensure_plugin(config: dict, plugin: str = PLUGIN) -> dict:
    """Copy the config and guarantee that the RaonMem plugin is listed."""
    result = dict(config)
    configured = result.get("plugins")
    if configured is None:
        plugins = []
    elif isinstance(configured, list):
        plugins = list(configured)
    else:
        raise TypeError("Axolotl 'plugins' must be a YAML list of plugin import paths")
    if plugin not in plugins:
        plugins.append(plugin)
    result["plugins"] = plugins
    return result


def build_variant_config(
    base_config: dict,
    output_dir: Path,
    max_steps: int,
    plugin: str = PLUGIN,
) -> dict:
    """Build a clean run config with the RaonMem plugin explicitly enabled."""
    run_config = ensure_plugin(base_config, plugin)
    run_config["output_dir"] = str(output_dir)
    run_config["max_steps"] = max_steps
    run_config.pop("resume_from_checkpoint", None)
    return run_config


def parse_cpu_threads(value: str | None) -> list[int | None]:
    """Parse a comma-separated CPU thread sweep; None preserves inherited settings."""
    if value is None:
        return [None]

    result: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            threads = int(item)
        except ValueError as exc:
            raise ValueError(f"Invalid CPU thread count: {item!r}") from exc
        if threads < 1:
            raise ValueError("CPU thread counts must be positive integers")
        if threads not in result:
            result.append(threads)

    if not result:
        raise ValueError("--cpu-threads requires at least one positive integer")
    return result


def build_process_env(
    base_env: dict[str, str],
    variant: str,
    chunk: int,
    cpu_threads: int | None,
) -> dict[str, str]:
    """Create an isolated process environment for one profile/thread combination."""
    env = dict(base_env)
    env.update(PROFILES[variant])
    env["RAON_CHUNK"] = str(chunk)
    env["PYTHONUNBUFFERED"] = "1"

    if cpu_threads is not None:
        for name in CPU_THREAD_ENV:
            env[name] = str(cpu_threads)
        env["OMP_DYNAMIC"] = "FALSE"
        env["MKL_DYNAMIC"] = "FALSE"

    return env


def build_training_command(
    command_prefix: list[str],
    config_path: Path,
    cpu_threads: int | None,
) -> list[str]:
    """Build the training command and explicitly override Accelerate thread defaults."""
    command = list(command_prefix)

    if cpu_threads is not None:
        launch_index = next(
            (
                index
                for index, token in enumerate(command[:-1])
                if Path(token).name in {"accelerate", "accelerate.exe"}
                and command[index + 1] == "launch"
            ),
            None,
        )
        if launch_index is None:
            raise ValueError(
                "--cpu-threads requires an 'accelerate launch' command so the "
                "thread count can be passed explicitly to Accelerate."
            )

        command[launch_index + 2 : launch_index + 2] = [
            "--num_cpu_threads_per_process",
            str(cpu_threads),
        ]

    command.append(str(config_path))
    return command


def parse_metric_payload(line: str) -> dict[str, Any] | None:
    """Parse Axolotl's Python-dict metric lines without evaluating arbitrary code."""
    start = line.find("{")
    end = line.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = ast.literal_eval(line[start : end + 1])
    except (SyntaxError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def as_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def update_metrics(metrics: dict[str, Any], line: str) -> None:
    """Collect the latest training values and the highest observed memory values."""
    payload = parse_metric_payload(line)
    if payload is not None:
        if "loss" in payload:
            metrics["steps_completed"] = int(metrics["steps_completed"]) + 1

        direct_fields = {
            "loss": "loss",
            "grad_norm": "grad_norm",
            "tokens_per_sec": "tokens/train_per_sec_per_gpu",
            "train_runtime_sec": "train_runtime",
        }
        for destination, source in direct_fields.items():
            value = as_float(payload.get(source))
            if value is not None:
                metrics[destination] = value

        memory_fields = {
            "peak_active_gib": "memory/max_active (GiB)",
            "peak_allocated_gib": "memory/max_allocated (GiB)",
            "peak_reserved_gib": "memory/device_reserved (GiB)",
        }
        for destination, source in memory_fields.items():
            value = as_float(payload.get(source))
            if value is not None:
                previous = metrics.get(destination)
                metrics[destination] = value if previous is None else max(previous, value)

    progress = PROGRESS_RE.search(ANSI_RE.sub("", line))
    if progress:
        metrics["steps_completed"] = max(
            int(metrics["steps_completed"]), int(progress.group("done"))
        )
        metrics["steps_total"] = int(progress.group("total"))
        metrics["seconds_per_step"] = float(progress.group("seconds"))


def is_oom_line(line: str) -> bool:
    lowered = line.lower().replace(" ", "")
    return any(part.replace(" ", "") in lowered for part in OOM_PARTS)


def should_suppress_line(line: str) -> bool:
    return any(part in line for part in NOISY_WARNING_PARTS)


def compact_console_message(line: str, seen: set[str]) -> str | None:
    """Return only high-value events for the default console view."""
    clean = ANSI_RE.sub("", line).strip()
    if not clean or clean.startswith(("0%|", "100%|")):
        return None

    lowered = clean.lower()
    optional_raon_support_marker = (
        "Could not import model-support entry point 'axolotl_raon1_nano"
    )
    optional_raon_support_end = (
        "ModuleNotFoundError: No module named 'axolotl_raon1_nano'"
    )
    traceback_state = "skip-optional-raon-support-traceback"

    # Axolotl catches this optional entry-point import failure and skips it.
    # Collapse only its known traceback; keep the complete details in training.log.
    if traceback_state in seen:
        if optional_raon_support_end in clean:
            seen.remove(traceback_state)
        return None

    if optional_raon_support_marker in clean:
        seen.add(traceback_state)
        return "Axolotl skipped an unavailable optional Raon model-support entry point."

    if should_suppress_line(clean):
        return None

    if "CPU thread diagnostics:" in clean:
        if "cpu-thread-diagnostics" in seen:
            return None
        seen.add("cpu-thread-diagnostics")
        return clean[clean.find("CPU thread diagnostics:") :]

    if "RaonMem loaded:" in clean:
        if "raonmem-loaded" in seen:
            return None
        seen.add("raonmem-loaded")
        return "RaonMem runtime configuration detected."

    if "RaonMem module scan:" in clean:
        if "raonmem-scan" in seen:
            return None
        seen.add("raonmem-scan")
        payload = parse_metric_payload(clean)
        if payload is not None:
            return "RaonMem module scan: " + ", ".join(
                f"{key}={value}" for key, value in payload.items()
            )
        return "RaonMem module scan completed."

    if "First PyTorch chunked RDA call:" in clean:
        if "rda-first-call" in seen:
            return None
        seen.add("rda-first-call")
        return "PyTorch chunked RDA path is active."

    if "Raon GFX900 RDA kernel:" in clean:
        if "rda-kernel" in seen:
            return None
        seen.add("rda-kernel")
        return clean[clean.find("Raon GFX900 RDA kernel:") :]

    if "Plugin loaded successfully: raon_mem.RaonMem" in clean:
        if "plugin-loaded" in seen:
            return None
        seen.add("plugin-loaded")
        return "Axolotl loaded the RaonMem plugin."

    if is_oom_line(clean):
        return clean

    if any(token in lowered for token in ("traceback", " error", "error:", "exception")):
        return clean

    if "warning" in lowered:
        important_warning = (
            "out of memory",
            "failed",
            "not found",
            "unsupported",
            "fallback",
            "oom",
            "cannot load",
            "could not load",
        )
        return clean if any(token in lowered for token in important_warning) else None

    if "Training completed!" in clean:
        return "Training process completed."

    if "Model successfully saved" in clean:
        return "Model output saved."

    return None


def new_run_metrics() -> dict[str, Any]:
    return {
        "steps_completed": 0,
        "steps_total": None,
        "seconds_per_step": None,
        "loss": None,
        "grad_norm": None,
        "tokens_per_sec": None,
        "peak_active_gib": None,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "train_runtime_sec": None,
        "oom_message": None,
    }


def run_profile(
    *,
    variant: str,
    cpu_threads: int | None,
    profile_output: Path,
    config_path: Path,
    base_config: dict,
    max_steps: int,
    chunk: int,
    plugin: str,
    plugin_added: bool,
    command_prefix: list[str],
    verbose: bool,
) -> dict[str, Any]:
    """Run one clean Axolotl process and preserve its complete combined output."""
    profile_output.mkdir(parents=True, exist_ok=True)
    label = variant if cpu_threads is None else f"{variant}-t{cpu_threads}"
    log_path = profile_output / "training.log"
    run_config = build_variant_config(
        base_config,
        output_dir=profile_output,
        max_steps=max_steps,
        plugin=plugin,
    )
    metrics = new_run_metrics()
    seen: set[str] = set()
    tail = deque(maxlen=16)
    return_code = 127
    temp_config_path: Path | None = None

    env = build_process_env(os.environ, variant, chunk, cpu_threads)

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=f".{variant}.yaml",
            prefix=".raon-ab-",
            dir=config_path.parent,
            delete=False,
        ) as handle:
            yaml.safe_dump(run_config, handle, sort_keys=False, allow_unicode=True)
            temp_config_path = Path(handle.name)

        command = build_training_command(
            command_prefix,
            temp_config_path,
            cpu_threads,
        )
        print(
            f"[Raon A/B] {label}: started; Accelerate CPU threads/process="
            f"{cpu_threads if cpu_threads is not None else 'config default'}; "
            f"log={log_path}",
            flush=True,
        )
        sequence_len = int(base_config.get("sequence_len") or 0)
        if sequence_len >= 1024 and variant == "no_ckpt":
            print(
                f"[{label}] WARNING: no_ckpt at sequence_len={sequence_len} "
                "can require substantially more VRAM; baseline is the safe starting profile.",
                flush=True,
            )
        if sequence_len >= 1024 and variant == "no_ple":
            print(
                f"[{label}] WARNING: no_ple keeps the large PLE table on GPU; "
                "expect higher VRAM use at long context.",
                flush=True,
            )

        with log_path.open("w", encoding="utf-8", errors="replace") as log_handle:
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
            except OSError as exc:
                log_handle.write(f"Failed to start Axolotl command: {exc}\n")
                print(f"[{label}] ERROR: failed to start Axolotl: {exc}", file=sys.stderr)
            else:
                assert process.stdout is not None
                for raw_line in process.stdout:
                    log_handle.write(raw_line)
                    log_handle.flush()

                    for part in raw_line.rstrip("\r\n").split("\r"):
                        if not part.strip():
                            continue
                        tail.append(part)
                        update_metrics(metrics, part)

                        if is_oom_line(part) and metrics["oom_message"] is None:
                            metrics["oom_message"] = part.strip()[:500]

                        if verbose:
                            print(part, flush=True)
                        else:
                            message = compact_console_message(part, seen)
                            if message:
                                print(f"[{label}] {message}", flush=True)

                return_code = process.wait()
    finally:
        if temp_config_path is not None:
            temp_config_path.unlink(missing_ok=True)

    status = "OOM" if metrics["oom_message"] else ("OK" if return_code == 0 else "FAILED")
    result = {
        "profile": variant,
        "label": label,
        "cpu_threads": cpu_threads,
        "status": status,
        "returncode": return_code,
        "steps_completed": metrics["steps_completed"],
        "steps_total": metrics["steps_total"] or max_steps,
        "seconds_per_step": metrics["seconds_per_step"],
        "train_runtime_sec": metrics["train_runtime_sec"],
        "peak_active_gib": metrics["peak_active_gib"],
        "peak_allocated_gib": metrics["peak_allocated_gib"],
        "peak_reserved_gib": metrics["peak_reserved_gib"],
        "loss": metrics["loss"],
        "grad_norm": metrics["grad_norm"],
        "tokens_per_sec": metrics["tokens_per_sec"],
        "oom_message": metrics["oom_message"],
        "output_dir": str(profile_output),
        "log_file": str(log_path),
    }

    if status != "OK" and not verbose:
        print(f"[{label}] {status}: exit code {return_code}. Last log lines:", flush=True)
        for line in tail:
            clean = ANSI_RE.sub("", line).strip()
            if clean and not clean.startswith(("0%|", "100%|")):
                print(f"[{label}] {clean}", flush=True)

    return result


def format_metric(value: Any, suffix: str = "", digits: int = 2) -> str:
    parsed = as_float(value)
    return "-" if parsed is None else f"{parsed:.{digits}f}{suffix}"


def print_summary(results: list[dict[str, Any]], summary_path: Path) -> None:
    """Print one compact comparison table after all selected profiles have exited."""
    columns = (
        ("PROFILE", "label", 18),
        ("CPU", "cpu_threads", 5),
        ("STATUS", "status", 8),
        ("STEPS", "steps_completed", 7),
        ("s/it", "seconds_per_step", 9),
        ("ACTIVE", "peak_active_gib", 9),
        ("ALLOC", "peak_allocated_gib", 9),
        ("RESERVED", "peak_reserved_gib", 10),
        ("LOSS", "loss", 8),
        ("TOK/s", "tokens_per_sec", 9),
    )
    header = " ".join(title.ljust(width) for title, _, width in columns)
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)

    for result in results:
        values = {
            "label": str(result["label"]),
            "cpu_threads": str(result["cpu_threads"] or "-"),
            "status": str(result["status"]),
            "steps_completed": str(result["steps_completed"]),
            "seconds_per_step": format_metric(result["seconds_per_step"]),
            "peak_active_gib": format_metric(result["peak_active_gib"]),
            "peak_allocated_gib": format_metric(result["peak_allocated_gib"]),
            "peak_reserved_gib": format_metric(result["peak_reserved_gib"]),
            "loss": format_metric(result["loss"], digits=3),
            "tokens_per_sec": format_metric(result["tokens_per_sec"]),
        }
        print(
            " ".join(values[key][:width].ljust(width) for _, key, width in columns),
            flush=True,
        )

    log_root = str(Path(results[0]["output_dir"]).parent) if results else "-"
    print(f"\nFull logs: {log_root}", flush=True)
    print(f"JSON summary: {summary_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run fresh-process Axolotl A/B tests. Console output is summarized; "
            "complete stdout/stderr is saved per profile."
        )
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--variants",
        default="baseline,no_ckpt",
        help="Profiles: baseline,no_ckpt,no_ple,fla_rda",
    )
    parser.add_argument(
        "--cpu-threads",
        "--threads",
        dest="cpu_threads",
        default=None,
        help="Optional comma-separated CPU thread sweep, for example 2,4,8.",
    )
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--plugin", default=PLUGIN)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show the complete live Axolotl output in addition to writing training.log.",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    try:
        args.cpu_thread_values = parse_cpu_threads(args.cpu_threads)
    except ValueError as exc:
        parser.error(str(exc))

    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        args.command = ["accelerate", "launch", "-m", "axolotl.cli.train"]
    return args


def main() -> int:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Axolotl config not found: {config_path}")

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = [item for item in variants if item not in PROFILES]
    if unknown:
        raise ValueError(f"Unknown profiles: {unknown}; choose from {', '.join(PROFILES)}")
    if not variants:
        raise ValueError("No A/B profiles were selected")

    with config_path.open("r", encoding="utf-8") as handle:
        base_config = yaml.safe_load(handle)
    if not isinstance(base_config, dict):
        raise TypeError("Axolotl configuration root must be a YAML mapping")

    original_plugins = base_config.get("plugins") or []
    if not isinstance(original_plugins, list):
        raise TypeError("Axolotl 'plugins' must be a YAML list of plugin import paths")
    plugin_added = args.plugin not in original_plugins

    original_output = base_config.get("output_dir")
    if original_output:
        output_root = Path(original_output).expanduser()
        if not output_root.is_absolute():
            output_root = (Path.cwd() / output_root).resolve()
    else:
        output_root = (config_path.parent / "raon-ab-results").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results: list[dict[str, Any]] = []

    for variant in variants:
        for cpu_threads in args.cpu_thread_values:
            thread_suffix = "" if cpu_threads is None else f"-t{cpu_threads}"
            profile_output = output_root / f"ab-{run_id}-{variant}{thread_suffix}"
            result = run_profile(
                variant=variant,
                cpu_threads=cpu_threads,
                profile_output=profile_output,
                config_path=config_path,
                base_config=base_config,
                max_steps=args.max_steps,
                chunk=args.chunk,
                plugin=args.plugin,
                plugin_added=plugin_added,
                command_prefix=args.command,
                verbose=args.verbose,
            )
            results.append(result)

    summary_path = output_root / f"ab-{run_id}-summary.json"
    summary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(results, summary_path)

    failed = [result for result in results if result["status"] != "OK"]
    if failed:
        print(
            f"\n{len(failed)} of {len(results)} profile run(s) failed. "
            "Use the per-profile training.log files for full diagnostics.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    print(f"\nAll {len(results)} Raon A/B profile run(s) completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
