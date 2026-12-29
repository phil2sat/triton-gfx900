#!/usr/bin/env python3
"""Regression tests for the Raon cache, MLA, and BF16 RDA source patches."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patch_raon_cache import PatchError, migrate_source, patch_file


SOURCE = """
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def expect_patch_error(source: str, label: str) -> None:
    try:
        migrate_source(source)
    except PatchError:
        return
    raise AssertionError(f"Unexpectedly accepted invalid {label} source.")


def test_upgrades_legacy_checkpoint_source() -> None:
    original_core = """    def _core(self, q, k, v, log_alpha, beta, state):
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)
"""
    legacy_core = """    def _core(self, q, k, v, log_alpha, beta, state):
        if state is None:
            from therock_raon_rda import checkpointed_rda

            return checkpointed_rda(
                q,
                k,
                v,
                log_alpha,
                beta,
                torch_recurrent_rda,
            )
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)
"""
    legacy_source = SOURCE.replace(original_core, legacy_core)
    require(legacy_source != SOURCE, "The legacy checkpoint fixture was not created.")

    migrated, changed = migrate_source(legacy_source)
    require(changed, "The legacy checkpoint source must be upgraded.")
    require("checkpointed_rda(" not in migrated, "The obsolete FP32 checkpoint remains.")
    require("chunked_rda(" in migrated, "The BF16 chunked RDA call is missing.")
    require(
        "                state,\n                torch_recurrent_rda," in migrated,
        "The recurrent state was not passed to the BF16 adapter.",
    )

    with tempfile.TemporaryDirectory(prefix="raon-patch-test-") as directory:
        model_file = Path(directory) / "modeling_raon1_nano.py"
        backup_file = model_file.with_name(f"{model_file.name}.pre-cache-patch")
        model_file.write_text(legacy_source, encoding="utf-8")
        backup_file.write_text(SOURCE, encoding="utf-8")

        result = patch_file(model_file)
        patched_source = model_file.read_text(encoding="utf-8")

        require(result.startswith("upgraded"), "The cached legacy source was not upgraded.")
        require("checkpointed_rda(" not in patched_source, "The cache retained the old FP32 wrapper.")
        require("chunked_rda(" in patched_source, "The cache is missing the BF16 chunked kernel.")
        require(backup_file.read_text(encoding="utf-8") == SOURCE, "The original backup was modified.")


def main() -> int:
    test_upgrades_legacy_checkpoint_source()
    migrated, changed = migrate_source(SOURCE)
    require(changed, "The first migration must change the source.")
    require("cache=cache" in migrated, "The cache argument was not migrated.")
    require("cache=outputs.cache" in migrated, "The output cache was not migrated.")
    require("past_key_values" not in migrated, "A legacy cache name remains.")
    require("cache_params" not in migrated, "A legacy cache name remains.")
    require("def _raon_mla_attention(" in migrated, "The MLA helper is missing.")
    require("flash_attn_func(" in migrated, "The FlashAttention call is missing.")
    require(
        "context = _raon_mla_attention(" in migrated,
        "The MLA SDPA call was not redirected.",
    )
    require(
        "return F.scaled_dot_product_attention(" in migrated,
        "The original SDPA fallback was not preserved.",
    )
    require(
        "from therock_raon_rda import chunked_rda" in migrated,
        "The BF16 chunked RDA adapter import is missing.",
    )
    require(
        "                state,\n                torch_recurrent_rda," in migrated,
        "The current recurrent state and reference implementation were not passed.",
    )

    second, changed_again = migrate_source(migrated)
    require(not changed_again, "The source patch is not idempotent.")
    require(second == migrated, "The second migration changed the source.")

    expect_patch_error(
        SOURCE.replace("scale=self.softmax_scale,", "scale=1.0,"),
        "modified MLA",
    )
    expect_patch_error(
        SOURCE.replace(
            "return torch_recurrent_rda(q, k, v, log_alpha, beta, state)",
            "return q, state",
        ),
        "modified RDA",
    )
    expect_patch_error("def unrelated_function():\n    return None\n", "unrelated")

    print("Raon cache migration, legacy-wrapper upgrade, MLA, and BF16 chunked RDA tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
