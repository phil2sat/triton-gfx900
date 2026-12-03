#!/usr/bin/env python3
"""Regression tests for the Raon cache, MLA, and RDA source patches."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patch_raon_cache import PatchError, migrate_source


class RaonCachePatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = """
logger = logging.get_logger(__name__)


def torch_recurrent_rda(q, k, v, log_alpha, beta, state):
    return q, state


class Raon1NanoRDA:
    def _core(self, q, k, v, log_alpha, beta, state):
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)


class Raon1NanoMLA:
    def forward(self, query, key, value, attention_mask):
        seq = query.shape[2]
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            is_causal=attention_mask is None and seq > 1,
            scale=self.softmax_scale,
        )
        return context


def run_model(past_key_values=None):
    causal_mask = create_causal_mask(past_key_values=past_key_values)
    outputs = BaseModelOutputWithPast(past_key_values=past_key_values)
    return CausalLMOutputWithPast(past_key_values=outputs.past_key_values)
"""

    def test_patches_cache_api_mla_and_rda_attention(self) -> None:
        migrated, changed = migrate_source(self.source)

        self.assertTrue(changed)
        self.assertIn("cache=cache", migrated)
        self.assertIn("cache=outputs.cache", migrated)
        self.assertNotIn("past_key_values", migrated)
        self.assertNotIn("cache_params", migrated)
        self.assertIn("def _raon_mla_attention(", migrated)
        self.assertIn("flash_attn_func(", migrated)
        self.assertIn("context = _raon_mla_attention(", migrated)
        self.assertIn("return F.scaled_dot_product_attention(", migrated)
        self.assertIn("from therock_raon_rda import checkpointed_rda", migrated)
        self.assertIn("torch_recurrent_rda,", migrated)

    def test_migration_is_idempotent(self) -> None:
        migrated, changed = migrate_source(self.source)
        self.assertTrue(changed)

        second_result, changed_again = migrate_source(migrated)

        self.assertFalse(changed_again)
        self.assertEqual(second_result, migrated)

    def test_rejects_unexpected_model_source(self) -> None:
        with self.assertRaises(PatchError):
            migrate_source("def unrelated_function():\n    return None\n")

    def test_rejects_changed_mla_sdpa_anchor(self) -> None:
        source = self.source.replace("scale=self.softmax_scale,", "scale=1.0,")
        with self.assertRaises(PatchError):
            migrate_source(source)

    def test_rejects_changed_rda_core_anchor(self) -> None:
        source = self.source.replace(
            "return torch_recurrent_rda(q, k, v, log_alpha, beta, state)",
            "return q, state",
        )
        with self.assertRaises(PatchError):
            migrate_source(source)


if __name__ == "__main__":
    unittest.main()
