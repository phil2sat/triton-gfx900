"""Tests for the isolated Axolotl GFX900 profiling runner."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from raon_profile import (
    analyse,
    aggregate,
    build_accelerate_command,
    build_profile_config,
    build_profile_env,
    build_rocpd2csv_command,
    build_rocprof_command,
    union_ms,
)


class LauncherTests(unittest.TestCase):
    def test_shell_variables_are_not_escaped_as_literal_text(self):
        launcher = (REPOSITORY_ROOT / "raon-profile").read_text(encoding="utf-8")
        self.assertIn('THEROCK_ROOT="${THEROCK_ROOT:-$HOME/therock}"', launcher)
        self.assertIn('"${BASH_SOURCE[0]}"', launcher)
        self.assertNotIn(chr(92) + "${THEROCK_ROOT", launcher)
        self.assertNotIn(chr(92) + "${BASH_SOURCE[0]}", launcher)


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
        self.assertEqual(result["save_strategy"], "no")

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
            "/opt/rocm/bin/rocprofv3",
            Path("/tmp/profile/rocprof"),
            ["accelerate", "launch", "-m", "axolotl.cli.train"],
        )
        self.assertEqual(command[:2], ["/opt/rocm/bin/rocprofv3", "--runtime-trace"])
        self.assertIn("--output-format", command)
        self.assertEqual(command[command.index("--output-format") + 1], "rocpd")
        self.assertIn("--output-directory", command)
        self.assertEqual(command[-4:], ["accelerate", "launch", "-m", "axolotl.cli.train"])

    def test_rocpd2csv_receives_all_databases_and_one_output_directory(self):
        databases = [Path("/tmp/host/100_results.db"), Path("/tmp/host/101_results.db")]
        command = build_rocpd2csv_command(
            "/opt/rocm/bin/rocpd2csv",
            Path("/tmp/profile/rocprof"),
            databases,
        )
        self.assertEqual(
            command,
            [
                "/opt/rocm/bin/rocpd2csv",
                "-i",
                "/tmp/host/100_results.db",
                "/tmp/host/101_results.db",
                "-d",
                "/tmp/profile/rocprof/csv",
                "-o",
                "raon",
            ],
        )


class TraceAggregationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
