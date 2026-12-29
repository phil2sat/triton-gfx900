"""Tests for the isolated Axolotl GFX900 profiling runner."""

import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from raon_profile import (
    analyse,
    aggregate,
    build_accelerate_command,
    build_profile_config,
    build_profile_env,
    build_rocprof_command,
    diagnostic_log_path,
    run,
    resolve_executable,
    union_ms,
)


class LauncherTests(unittest.TestCase):
    def test_shell_variables_are_not_escaped_as_literal_text(self):
        launcher = (REPOSITORY_ROOT / "raon-profile").read_text(encoding="utf-8")
        self.assertIn('THEROCK_ROOT="${THEROCK_ROOT:-$HOME/therock}"', launcher)
        self.assertIn('"${BASH_SOURCE[0]}"', launcher)
        self.assertNotIn(chr(92) + "${THEROCK_ROOT", launcher)
        self.assertNotIn(chr(92) + "${BASH_SOURCE[0]}", launcher)


class BaseInstallTests(unittest.TestCase):
    def test_rocprofiler_is_installed_by_the_base_installer_not_the_overlay(self):
        installer = (REPOSITORY_ROOT / "install.sh").read_text(encoding="utf-8")
        overlay = (REPOSITORY_ROOT / "install_axolotl.sh").read_text(encoding="utf-8")
        self.assertIn(
            '"rocm[libraries,devel,profiler,device-gfx900]==$ROCM_VERSION"',
            installer,
        )
        self.assertIn('ROCPROFV3="$VENV/bin/rocprofv3"', installer)
        self.assertNotIn("rocm[profiler]", overlay)


class ProfileConfigTests(unittest.TestCase):
    def test_profile_config_adds_plugin_and_profiles_only_second_step(self):
        result = build_profile_config(
            {"plugins": ["custom.Plugin"], "max_steps": 99},
            Path("/tmp/raon-profile"),
        )
        self.assertEqual(result["plugins"], ["custom.Plugin", "raon_mem.RaonMem"])
        self.assertEqual(result["output_dir"], "/tmp/raon-profile")
        self.assertEqual(result["max_steps"], 2)
        self.assertEqual(result["profiler_steps"], 1)
        self.assertEqual(result["profiler_steps_start"], 1)
        self.assertEqual(result["logging_steps"], 1)
        self.assertEqual(result["save_strategy"], "no")
        self.assertNotIn("save_steps", result)
        self.assertNotIn("logging_strategy", result)

    def test_existing_plugin_is_not_duplicated(self):
        result = build_profile_config(
            {"plugins": ["raon_mem.RaonMem"]},
            Path("/tmp/raon-profile"),
        )
        self.assertEqual(result["plugins"], ["raon_mem.RaonMem"])

    def test_invalid_plugin_config_is_rejected(self):
        with self.assertRaises(TypeError):
            build_profile_config({"plugins": "not-a-list"}, Path("/tmp/run"))


class ProfileCommandTests(unittest.TestCase):
    def test_diagnostic_log_uses_stable_filename_in_invocation_directory(self):
        self.assertEqual(
            diagnostic_log_path(Path("/tmp/raon-profile-test")),
            Path("/tmp/raon-profile-test/raon-profile.log"),
        )

    def test_full_process_output_is_mirrored_to_stable_and_run_logs(self):
        class FakeProcess:
            def __init__(self):
                self.stdout = iter(
                    [
                        "Traceback (most recent call last):\n",
                        "ModuleNotFoundError: No module named 'axolotl_raon1_nano'\n",
                    ]
                )

            def wait(self):
                return 1

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "train.yml"
            config_path.write_text("{}\n", encoding="utf-8")
            run_dir = root / "profile-run"

            with (
                patch("raon_profile.Path.cwd", return_value=root),
                patch("raon_profile.subprocess.Popen", return_value=FakeProcess()),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                result = run(
                    config_path,
                    run_dir,
                    2,
                    "/fake/rocprofv3",
                    "/fake/accelerate",
                )

            stable_log = root / "raon-profile.log"
            run_log = run_dir / "training.log"
            self.assertEqual(result, 1)
            self.assertTrue(stable_log.is_file())
            self.assertTrue(run_log.is_file())
            self.assertTrue((run_dir / "profile-failure.txt").is_file())
            for path in (stable_log, run_log):
                content = path.read_text(encoding="utf-8")
                self.assertIn("Working directory:", content)
                self.assertIn("Source config:", content)
                self.assertIn("ModuleNotFoundError: No module named 'axolotl_raon1_nano'", content)
                self.assertIn("Axolotl/rocprofv3 exit status: 1", content)

    def test_profile_environment_selects_fla_rda_and_cpu_ple(self):
        base = {"KEEP_ME": "yes", "OMP_NUM_THREADS": "99"}
        result = build_profile_env(base, 2)
        self.assertEqual(result["RAON_RDA"], "0")
        self.assertEqual(result["RAON_CKPT"], "1")
        self.assertEqual(result["RAON_PLE"], "1")
        self.assertEqual(result["RAON_PROFILE"], "1")
        self.assertEqual(result["OMP_NUM_THREADS"], "2")
        self.assertEqual(result["MKL_NUM_THREADS"], "2")
        self.assertEqual(result["OPENBLAS_NUM_THREADS"], "2")
        self.assertEqual(result["NUMEXPR_NUM_THREADS"], "2")
        self.assertEqual(result["KEEP_ME"], "yes")
        self.assertEqual(base["OMP_NUM_THREADS"], "99")

    def test_profile_environment_prioritizes_therock_runtime_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            site_dir = Path(temp_dir) / "site-packages"
            core_lib = site_dir / "_rocm_sdk_core" / "lib"
            devel_lib = Path(temp_dir) / "_rocm_sdk_devel" / "lib"
            core_lib.mkdir(parents=True)
            devel_lib.mkdir(parents=True)
            (core_lib / "libamdhip64.so.7").touch()

            import raon_profile
            original_path = list(raon_profile.sys.path)
            try:
                raon_profile.sys.path.insert(0, str(site_dir))
                result = build_profile_env(
                    {
                        "ROCM_PATH": str(devel_lib.parent),
                        "LD_LIBRARY_PATH": "/usr/lib/legacy-rocm",
                    },
                    2,
                )
            finally:
                raon_profile.sys.path[:] = original_path

            self.assertEqual(
                result["LD_LIBRARY_PATH"].split(os.pathsep),
                [
                    str(core_lib.resolve()),
                    str(devel_lib.resolve()),
                    "/usr/lib/legacy-rocm",
                ],
            )

    def test_tool_resolution_prefers_base_venv_binary_and_uses_overlay_for_accelerate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "therock"
            base_bin = root / ".venv" / "bin"
            sdk_bin = root / ".venv" / "lib" / "python3.12" / "site-packages" / "_rocm_sdk_devel" / "bin"
            accelerate_bin = root / "apps" / "axolotl" / ".venv" / "bin"
            for directory in (base_bin, sdk_bin, accelerate_bin):
                directory.mkdir(parents=True)
            rocprof = base_bin / "rocprofv3"
            accelerate = accelerate_bin / "accelerate"
            sdk_cli = base_bin / "rocm-sdk"
            for executable in (rocprof, accelerate, sdk_cli):
                executable.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
                executable.chmod(0o755)

            env = {"THEROCK_ROOT": str(root), "PATH": "/usr/bin"}
            fake_result = type("Result", (), {"stdout": str(sdk_bin) + "\\n"})()
            with patch("raon_profile.subprocess.run", return_value=fake_result):
                self.assertEqual(
                    resolve_executable("rocprofv3", "rocprofv3", env),
                    str(rocprof.resolve()),
                )
            self.assertEqual(
                resolve_executable("accelerate", "accelerate", env),
                str(accelerate.resolve()),
            )

    def test_tool_resolution_finds_native_binary_inside_base_core_package(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "therock"
            base_bin = root / ".venv" / "bin"
            sdk_bin = root / ".venv" / "lib" / "python3.12" / "site-packages" / "_rocm_sdk_devel" / "bin"
            core_bin = root / ".venv" / "lib" / "python3.12" / "site-packages" / "_rocm_sdk_core" / "bin"
            base_bin.mkdir(parents=True)
            sdk_bin.mkdir(parents=True)
            core_bin.mkdir(parents=True)
            sdk_cli = base_bin / "rocm-sdk"
            rocprof = core_bin / "rocprofv3"
            for executable in (sdk_cli, rocprof):
                executable.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
                executable.chmod(0o755)

            env = {"THEROCK_ROOT": str(root), "PATH": "/usr/bin"}
            fake_result = type("Result", (), {"stdout": str(sdk_bin) + "\\n"})()
            with patch("raon_profile.subprocess.run", return_value=fake_result):
                self.assertEqual(
                    resolve_executable("rocprofv3", "rocprofv3", env),
                    str(rocprof.resolve()),
                )

    def test_tool_resolution_rejects_rocprofiler_from_axolotl_overlay(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "therock"
            base_bin = root / ".venv" / "bin"
            overlay_bin = root / "apps" / "axolotl" / ".venv" / "bin"
            base_bin.mkdir(parents=True)
            overlay_bin.mkdir(parents=True)
            sdk_cli = base_bin / "rocm-sdk"
            overlay_rocprof = overlay_bin / "rocprofv3"
            for executable in (sdk_cli, overlay_rocprof):
                executable.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
                executable.chmod(0o755)

            env = {"THEROCK_ROOT": str(root), "PATH": "/usr/bin"}
            fake_result = type("Result", (), {"stdout": str(base_bin) + "\\n"})()
            with (
                patch("raon_profile.subprocess.run", return_value=fake_result),
                self.assertRaisesRegex(ValueError, "inside the managed TheRock environment"),
            ):
                resolve_executable(str(overlay_rocprof), "rocprofv3", env)

    def test_tool_resolution_rejects_system_rocm_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "therock"
            sdk_bin = root / ".venv" / "lib" / "site-packages" / "_rocm_sdk_devel" / "bin"
            sdk_bin.mkdir(parents=True)
            sdk_cli = root / ".venv" / "bin" / "rocm-sdk"
            sdk_cli.parent.mkdir(parents=True)
            sdk_cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            sdk_cli.chmod(0o755)
            fake_result = type("Result", (), {"stdout": str(sdk_bin) + "\n"})()
            with (
                patch("raon_profile.subprocess.run", return_value=fake_result),
                self.assertRaisesRegex(ValueError, "refusing external executable"),
            ):
                resolve_executable(
                    "/opt/rocm/bin/rocprofv3",
                    "rocprofv3",
                    {"THEROCK_ROOT": str(root)},
                )

    def test_tool_resolution_requires_therock_root(self):
        with self.assertRaisesRegex(RuntimeError, "THEROCK_ROOT is not set"):
            resolve_executable("rocprofv3", "rocprofv3", {"PATH": "/usr/bin"})

    def test_profile_environment_removes_dead_system_rocm_paths(self):
        result = build_profile_env(
            {
                "PATH": "/opt/rocm/bin:/usr/bin",
                "LD_LIBRARY_PATH": "/opt/rocm/lib:/usr/lib",
            },
            2,
        )
        self.assertNotIn("/opt/rocm", result.get("PATH", ""))
        self.assertNotIn("/opt/rocm", result.get("LD_LIBRARY_PATH", ""))
        self.assertIn("/usr/bin", result["PATH"])
        self.assertIn("/usr/lib", result["LD_LIBRARY_PATH"])

    def test_accelerate_command_has_explicit_thread_override(self):
        command = build_accelerate_command(
            "/venv/bin/accelerate", Path("/tmp/profile.yml"), 2
        )
        self.assertEqual(
            command,
            [
                "/venv/bin/accelerate",
                "launch",
                "--num_cpu_threads_per_process",
                "2",
                "-m",
                "axolotl.cli.train",
                "/tmp/profile.yml",
            ],
        )

    def test_rocprof_wraps_accelerate_command(self):
        command = build_rocprof_command(
            "/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/bin/rocprofv3",
            Path("/tmp/profile/rocprof"),
            ["accelerate", "launch", "-m", "axolotl.cli.train"],
        )
        self.assertEqual(command[:2], ["/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/bin/rocprofv3", "--runtime-trace"])
        self.assertIn("--output-format", command)
        self.assertEqual(command[command.index("--output-format") + 1], "csv")
        self.assertIn("--output-directory", command)
        self.assertEqual(command[-4:], ["accelerate", "launch", "-m", "axolotl.cli.train"])

    def test_kernel_aggregation_calculates_time_and_call_count(self):
        rows = [
            {
                "kernelname": "chunk_kda_fwd",
                "starttimestamp": "1000000000",
                "endtimestamp": "1002000000",
            },
            {
                "kernelname": "chunk_kda_fwd",
                "starttimestamp": "1003000000",
                "endtimestamp": "1005000000",
            },
            {
                "kernelname": "matmul",
                "starttimestamp": "1005000000",
                "endtimestamp": "1006000000",
            },
        ]
        result, intervals = aggregate(rows, ("Kernel_Name",))
        self.assertEqual(result[0]["name"], "chunk_kda_fwd")
        self.assertEqual(result[0]["calls"], 2)
        self.assertAlmostEqual(result[0]["total_ms"], 4.0)
        self.assertAlmostEqual(union_ms(intervals), 5.0)

    def test_empty_trace_has_zero_union(self):
        self.assertEqual(union_ms([]), 0.0)

    def test_report_analyser_reads_csv_and_chrome_trace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            trace_dir = root / "rocprof" / "host" / "1234"
            trace_dir.mkdir(parents=True)
            (trace_dir / "raon_kernel_trace.csv").write_text(
                "Kernel_Name,Start_Timestamp,End_Timestamp\n"
                "chunk_kda_fwd,1000000000,1003000000\n",
                encoding="utf-8",
            )
            (trace_dir / "raon_memory_copy_trace.csv").write_text(
                "Direction,Start_Timestamp,End_Timestamp\n"
                "DEVICE_TO_HOST,1000000000,1001000000\n",
                encoding="utf-8",
            )
            (root / "profiler_trace.json").write_text(
                json.dumps(
                    {
                        "traceEvents": [
                            {"ph": "X", "cat": "cpu_op", "name": "aten::embedding", "dur": 2500}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            kernel_rows = [
                {
                    "kernelname": "chunk_kda_fwd",
                    "starttimestamp": "1000000000",
                    "endtimestamp": "1003000000",
                }
            ]
            aggregate_result, intervals = aggregate(kernel_rows, ("Kernel_Name",))
            self.assertEqual(aggregate_result[0]["calls"], 1)
            self.assertAlmostEqual(aggregate_result[0]["total_ms"], 3.0)
            self.assertAlmostEqual(union_ms(intervals), 3.0)
            summary = analyse(root)
            self.assertEqual(summary["kernel_calls"], 1)
            self.assertAlmostEqual(summary["kernel_sum_ms"], 3.0)
            self.assertEqual(summary["copies"][0]["name"], "DEVICE_TO_HOST")
            self.assertEqual(summary["pytorch_step_events"][0]["name"], "aten::embedding")
            self.assertTrue((root / "analysis.md").is_file())
            self.assertTrue((root / "profile-summary.json").is_file())

class ProfileModeTests(unittest.TestCase):
    def test_kernel_classes(self):
        from raon_profile import classify_kernel

        self.assertEqual(classify_kernel("chunk_kda_fwd_kernel"), "FLA/Triton RDA (chunk_kda)")
        self.assertEqual(classify_kernel("Cijk_Alik_Bljk_BBS_BH"), "GEMM (rocBLAS/Tensile/hipBLASLt)")
        self.assertEqual(classify_kernel("at::native::vectorized_elementwise_kernel"), "Elementwise / dtype casts")
        self.assertEqual(classify_kernel("something_unknown"), "Other")

    def test_kernel_mode_drops_runtime_trace_and_torch_profiler(self):
        command = build_rocprof_command("rocprofv3", Path("/t"), ["accelerate"], "kernel")
        self.assertIn("--kernel-trace", command)
        self.assertNotIn("--runtime-trace", command)
        config = build_profile_config({"profiler_steps": 5}, Path("/t"), torch_profiler=False)
        self.assertNotIn("profiler_steps", config)
        self.assertNotIn("profiler_steps_start", config)
        self.assertEqual(build_profile_config({}, Path("/t"))["profiler_steps"], 1)

    def test_torch_mode_report_uses_kineto_kernels_and_step_wall_time(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "rocprof").mkdir()
            events = [
                {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "ts": 0, "dur": 10000},
                {"ph": "X", "cat": "kernel", "name": "chunk_kda_fwd", "ts": 100, "dur": 4000},
                {"ph": "X", "cat": "kernel", "name": "Cijk_gemm", "ts": 5000, "dur": 1000},
            ]
            (root / "profiler_trace.json").write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            summary = analyse(root)
            self.assertEqual(summary["kernel_calls"], 2)
            self.assertAlmostEqual(summary["kernel_sum_ms"], 5.0)
            self.assertAlmostEqual(summary["kernel_union_ms"], 5.0)
            self.assertAlmostEqual(summary["step_wall_ms"], 10.0)
            self.assertEqual(summary["kernel_by_class"][0]["name"], "FLA/Triton RDA (chunk_kda)")
            self.assertIn("GPU busy / wall", (root / "analysis.md").read_text(encoding="utf-8"))

    def test_console_summary_reports_busy_ratio_and_top_classes(self):
        from raon_profile import console_summary

        lines = console_summary({
            "step_wall_ms": 100.0, "kernel_source": "PyTorch profiler (second step only)",
            "kernel_union_ms": 80.0, "kernel_sum_ms": 80.0, "kernel_calls": 4,
            "kernel_by_class": [{"name": "GEMM", "share": "75.0%", "total_ms": 60.0, "calls": 2}],
            "kernels": [{"name": "Cijk_x", "total_ms": 60.0, "calls": 2}],
        })
        self.assertIn("GPU busy: 80%", lines[0])
        self.assertTrue(any("GEMM" in line for line in lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)
