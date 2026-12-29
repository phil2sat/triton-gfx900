"""Tests for the quiet Axolotl A/B runner and its benchmark controls."""

import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from run_raon_ab import (
    PLUGIN,
    build_process_env,
    build_training_command,
    build_variant_config,
    compact_console_message,
    new_run_metrics,
    parse_cpu_threads,
    update_metrics,
)


class VariantConfigTests(unittest.TestCase):
    def test_plugin_is_injected(self):
        result = build_variant_config(
            {"base_model": "KRAFTON/Raon-1-nano"},
            output_dir=Path("/tmp/raon-ab-test"),
            max_steps=5,
        )
        self.assertEqual(result["plugins"], [PLUGIN])

    def test_existing_plugins_are_preserved(self):
        result = build_variant_config(
            {"plugins": ["custom.ExistingPlugin"]},
            output_dir=Path("/tmp/raon-ab-test"),
            max_steps=5,
        )
        self.assertEqual(result["plugins"], ["custom.ExistingPlugin", PLUGIN])

    def test_plugin_is_not_duplicated(self):
        result = build_variant_config(
            {"plugins": [PLUGIN]},
            output_dir=Path("/tmp/raon-ab-test"),
            max_steps=5,
        )
        self.assertEqual(result["plugins"], [PLUGIN])

    def test_resume_from_checkpoint_is_removed(self):
        result = build_variant_config(
            {"resume_from_checkpoint": False},
            output_dir=Path("/tmp/raon-ab-test"),
            max_steps=5,
        )
        self.assertNotIn("resume_from_checkpoint", result)


class CpuThreadTests(unittest.TestCase):
    def test_default_preserves_inherited_thread_settings(self):
        self.assertEqual(parse_cpu_threads(None), [None])

    def test_thread_sweep_is_parsed_and_deduplicated(self):
        self.assertEqual(parse_cpu_threads("2,4,8,4"), [2, 4, 8])

    def test_invalid_thread_counts_are_rejected(self):
        for value in ("0", "-2", "two", ",,"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_cpu_threads(value)

    def test_thread_environment_is_isolated(self):
        base = {"OMP_NUM_THREADS": "99", "KEEP_ME": "yes"}
        result = build_process_env(base, "baseline", 16, 8)
        self.assertEqual(result["OMP_NUM_THREADS"], "8")
        self.assertEqual(result["MKL_NUM_THREADS"], "8")
        self.assertEqual(result["OPENBLAS_NUM_THREADS"], "8")
        self.assertEqual(result["NUMEXPR_NUM_THREADS"], "8")
        self.assertEqual(result["RAON_CHUNK"], "16")
        self.assertEqual(result["KEEP_ME"], "yes")
        self.assertEqual(base["OMP_NUM_THREADS"], "99")

    def test_profile_flags_are_kept_while_setting_thread_count(self):
        result = build_process_env({}, "baseline", 16, 4)
        self.assertEqual(result["RAON_RDA"], "1")
        self.assertEqual(result["RAON_CKPT"], "1")
        self.assertEqual(result["RAON_PLE"], "1")
        self.assertEqual(result["OMP_NUM_THREADS"], "4")


    def test_accelerate_thread_override_is_explicit(self):
        command = build_training_command(
            ["accelerate", "launch", "-m", "axolotl.cli.train"],
            Path("/tmp/raon-ab.yaml"),
            8,
        )
        self.assertEqual(
            command,
            [
                "accelerate",
                "launch",
                "--num_cpu_threads_per_process",
                "8",
                "-m",
                "axolotl.cli.train",
                "/tmp/raon-ab.yaml",
            ],
        )

    def test_custom_launcher_without_accelerate_is_rejected_for_thread_sweeps(self):
        with self.assertRaisesRegex(ValueError, "accelerate launch"):
            build_training_command(
                ["python", "-m", "axolotl.cli.train"],
                Path("/tmp/raon-ab.yaml"),
                4,
            )

    def test_accelerate_command_is_unchanged_without_thread_override(self):
        command = build_training_command(
            ["accelerate", "launch", "-m", "axolotl.cli.train"],
            Path("/tmp/raon-ab.yaml"),
            None,
        )
        self.assertEqual(
            command,
            [
                "accelerate",
                "launch",
                "-m",
                "axolotl.cli.train",
                "/tmp/raon-ab.yaml",
            ],
        )


class MetricsTests(unittest.TestCase):
    def test_step_metrics_track_loss_and_peak_memory(self):
        metrics = new_run_metrics()
        update_metrics(
            metrics,
            (
                "{'loss': '3.016', 'grad_norm': '0.3703', "
                "'memory/max_active (GiB)': '9.47', "
                "'memory/max_allocated (GiB)': '9.47', "
                "'memory/device_reserved (GiB)': '13.9', "
                "'tokens/train_per_sec_per_gpu': '72.59'}"
            ),
        )
        update_metrics(
            metrics,
            (
                "{'loss': '2.913', 'grad_norm': '0.267', "
                "'memory/max_active (GiB)': '9.49', "
                "'memory/max_allocated (GiB)': '9.49', "
                "'memory/device_reserved (GiB)': '11.89', "
                "'tokens/train_per_sec_per_gpu': '77.57'}"
            ),
        )
        self.assertEqual(metrics["steps_completed"], 2)
        self.assertAlmostEqual(metrics["loss"], 2.913)
        self.assertAlmostEqual(metrics["grad_norm"], 0.267)
        self.assertAlmostEqual(metrics["tokens_per_sec"], 77.57)
        self.assertAlmostEqual(metrics["peak_active_gib"], 9.49)
        self.assertAlmostEqual(metrics["peak_allocated_gib"], 9.49)
        self.assertAlmostEqual(metrics["peak_reserved_gib"], 13.9)

    def test_progress_bar_extracts_seconds_per_step(self):
        metrics = new_run_metrics()
        update_metrics(
            metrics,
            "100%|##########| 5/5 [07:15<00:00, 87.77s/it]",
        )
        self.assertEqual(metrics["steps_completed"], 5)
        self.assertEqual(metrics["steps_total"], 5)
        self.assertAlmostEqual(metrics["seconds_per_step"], 87.77)

    def test_final_trainer_memory_does_not_replace_step_peak(self):
        metrics = new_run_metrics()
        update_metrics(
            metrics,
            "{'loss': '2.8', 'memory/max_allocated (GiB)': '9.49', "
            "'memory/device_reserved (GiB)': '14.7'}",
        )
        update_metrics(
            metrics,
            "{'train_runtime': '436.8', 'memory/max_allocated (GiB)': '2.88', "
            "'memory/device_reserved (GiB)': '13.07'}",
        )
        self.assertAlmostEqual(metrics["peak_allocated_gib"], 9.49)
        self.assertAlmostEqual(metrics["peak_reserved_gib"], 14.7)
        self.assertAlmostEqual(metrics["train_runtime_sec"], 436.8)


class ConsoleFilterTests(unittest.TestCase):
    def test_duplicate_plugin_messages_are_suppressed(self):
        seen = set()
        line = "RaonMem loaded: RAON_RDA=True RAON_CKPT=True RAON_PLE=True"
        self.assertIsNotNone(compact_console_message(line, seen))
        self.assertIsNone(compact_console_message(line, seen))

    def test_known_noisy_warnings_are_suppressed(self):
        seen = set()
        line = "WARNING: gradient_checkpointing is deprecated"
        self.assertIsNone(compact_console_message(line, seen))

    def test_unimportant_warnings_are_suppressed(self):
        seen = set()
        self.assertIsNone(compact_console_message("WARNING: harmless notice", seen))

    def test_effective_cpu_thread_diagnostics_are_visible_once(self):
        seen = set()
        line = (
            "CPU thread diagnostics: torch_intraop=8 torch_interop=96 "
            "affinity_cpus=16 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8"
        )
        self.assertEqual(compact_console_message(line, seen), line)
        self.assertIsNone(compact_console_message(line, seen))


    def test_important_warnings_remain_visible(self):
        seen = set()
        line = "WARNING: failed to allocate GPU workspace"
        self.assertEqual(compact_console_message(line, seen), line)


    def test_optional_raon_model_support_traceback_is_collapsed(self):
        seen = set()
        marker = (
            "Could not import model-support entry point "
            "'axolotl_raon1_nano:Raon1NanoSupport'; skipping it"
        )
        self.assertEqual(
            compact_console_message(marker, seen),
            "Axolotl skipped an unavailable optional Raon model-support entry point.",
        )
        self.assertIsNone(
            compact_console_message("Traceback (most recent call last):", seen)
        )
        self.assertIsNone(
            compact_console_message(
                "ModuleNotFoundError: No module named 'axolotl_raon1_nano'",
                seen,
            )
        )
        self.assertNotIn("skip-optional-raon-support-traceback", seen)
        self.assertEqual(
            compact_console_message("Traceback: unrelated runtime failure", seen),
            "Traceback: unrelated runtime failure",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
