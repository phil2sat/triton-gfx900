#!/usr/bin/env python3
"""Regression tests for the Raon-1 nano remote-code cache patch."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patch_raon_cache import PatchError, migrate_source


class RaonCachePatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = """
def run_model(past_key_values=None, cache_params=None):
    causal_mask = create_causal_mask(past_key_values=past_key_values)
    base_output = BaseModelOutputWithPast(past_key_values=past_key_values)
    return CausalLMOutputWithPast(
        past_key_values=base_output.past_key_values,
        cache_params=cache_params,
    )
"""

    def test_renames_mask_arguments_and_model_outputs(self) -> None:
        migrated, changed = migrate_source(self.source)

        self.assertTrue(changed)
        self.assertIn("cache=cache", migrated)
        self.assertIn("cache=base_output.cache", migrated)
        self.assertNotIn("past_key_values", migrated)
        self.assertNotIn("cache_params", migrated)

    def test_migration_is_idempotent(self) -> None:
        migrated, changed = migrate_source(self.source)
        self.assertTrue(changed)

        second_result, changed_again = migrate_source(migrated)

        self.assertFalse(changed_again)
        self.assertEqual(second_result, migrated)

    def test_rejects_unexpected_model_source(self) -> None:
        with self.assertRaises(PatchError):
            migrate_source("def unrelated_function():\n    return None\n")


if __name__ == "__main__":
    unittest.main()
