#!/usr/bin/env python3
"""Run isolated Axolotl A/B profiles with the RaonMem plugin enabled."""

from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml


PLUGIN = "raon_mem.RaonMem"
PROFILES = {
    "baseline": {"RAON_RDA": "1", "RAON_CKPT": "1", "RAON_PLE": "1"},
    "no_ckpt": {"RAON_RDA": "1", "RAON_CKPT": "0", "RAON_PLE": "1"},
    "no_ple": {"RAON_RDA": "1", "RAON_CKPT": "1", "RAON_PLE": "0"},
    # RAON_RDA=0 leaves the cache-patched FLA RDA core selected.
    "fla_rda": {"RAON_RDA": "0", "RAON_CKPT": "1", "RAON_PLE": "1"},
}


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run fresh-process Axolotl A/B tests with RaonMem explicitly loaded."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--variants",
        default="baseline,no_ckpt",
        help="Profiles: baseline,no_ckpt,no_ple,fla_rda",
    )
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--plugin", default=PLUGIN)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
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
    for variant in variants:
        profile_output = output_root / f"ab-{run_id}-{variant}"
        profile_output.mkdir(parents=True, exist_ok=True)
        run_config = build_variant_config(
            base_config,
            output_dir=profile_output,
            max_steps=args.max_steps,
            plugin=args.plugin,
        )

        env = os.environ.copy()
        env.update(PROFILES[variant])
        env["RAON_CHUNK"] = str(args.chunk)
        env["PYTHONUNBUFFERED"] = "1"

        temp_config_path = None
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

            command = [*args.command, str(temp_config_path)]
            print("\n" + "=" * 78, flush=True)
            print(f"Raon A/B profile: {variant}", flush=True)
            print(f"Config: {config_path}", flush=True)
            print(f"Temporary config: {temp_config_path}", flush=True)
            print(f"Output: {profile_output}", flush=True)
            print(
                f"Axolotl plugin: {args.plugin} "
                f"({'injected' if plugin_added else 'already configured'})",
                flush=True,
            )
            print(
                "Runtime: "
                + " ".join(
                    f"{key}={env[key]}"
                    for key in ("RAON_RDA", "RAON_CKPT", "RAON_PLE")
                )
                + f" RAON_CHUNK={env['RAON_CHUNK']}",
                flush=True,
            )
            print("Command: " + " ".join(command), flush=True)

            result = subprocess.run(command, env=env, check=False)
            if result.returncode != 0:
                print(
                    f"Profile {variant} failed with exit code {result.returncode}",
                    file=sys.stderr,
                    flush=True,
                )
                return result.returncode
        finally:
            if temp_config_path is not None:
                temp_config_path.unlink(missing_ok=True)

    print("\nAll selected Raon A/B profiles completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
