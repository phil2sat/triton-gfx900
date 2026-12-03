"""Tests for the Axolotl A/B runner's plugin registration."""

import unittest
from pathlib import Path

from run_raon_ab import PLUGIN, build_variant_config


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
