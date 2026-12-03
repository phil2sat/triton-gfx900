"""Axolotl model support for KRAFTON/Raon-1-nano."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from axolotl.model_support import (
    ModelHookContext,
    ModelHookPhase,
    ModelHooks,
    ModelMatchers,
    ModelProfile,
    ModelStrategyOverrides,
    ModelSupport,
    VANILLA_CAUSAL_LM,
    register_model_support,
)

LOG = logging.getLogger(__name__)


def _is_raon_source(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    normalized = value.replace("\\", "/").lower()
    if "krafton/raon-1-nano" in normalized or "raon-1-nano" in normalized:
        return True
    local_path = Path(value).expanduser()
    return local_path.is_dir() and (local_path / "configuration_raon1_nano.py").is_file()


def _matches_raon_cfg(cfg: Any) -> bool:
    return any(
        _is_raon_source(getattr(cfg, field, None))
        for field in ("base_model", "base_model_config", "tokenizer_config")
    )


def _prepare_remote_code(context: ModelHookContext) -> None:
    """Download and migrate remote modeling code before Transformers imports it."""
    cfg = context.cfg
    source = getattr(cfg, "base_model", None)
    if not source:
        raise ValueError("Raon-1-nano support requires base_model to be set.")

    from transformers.dynamic_module_utils import HF_MODULES_CACHE, get_cached_module_file

    from raon_cache_patch import patch_file

    relative_module_path = get_cached_module_file(
        source,
        "modeling_raon1_nano.py",
        revision=getattr(cfg, "revision_of_model", None),
    )
    module_path = Path(relative_module_path)
    if not module_path.is_absolute():
        module_path = Path(HF_MODULES_CACHE) / module_path

    result = patch_file(module_path)
    LOG.info("Raon-1-nano Transformers cache compatibility: %s (%s)", result, module_path)


def _lora_attention_cls(cfg: Any) -> type:
    """Resolve the remote RDA class for Axolotl's remote-code validation gate.

    Raon is hybrid (RDA + MLA), so generic QKV/O rewriting is disabled during
    CONFIGURE_RUN. This provider lets the MLP option pass Axolotl's schema gate;
    it is not used to patch attention in this integration.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(
        "modeling_raon1_nano.Raon1NanoRDA",
        cfg.base_model,
        revision=getattr(cfg, "revision_of_model", None),
    )


def _configure_run(context: ModelHookContext) -> None:
    cfg = context.cfg
    if not bool(getattr(cfg, "trust_remote_code", False)):
        raise ValueError("KRAFTON/Raon-1-nano requires `trust_remote_code: true`.")

    model_type = getattr(context.model_config, "model_type", None)
    if model_type and model_type != "raon1_nano":
        raise ValueError(f"Raon support matched an unexpected model_type: {model_type}.")

    # Axolotl's generic activation rounds SiLU to the model dtype before the
    # multiplication. Raon performs the complete gated activation in FP32.
    # The Raon-specific fused Triton MLP is installed after adapter loading.
    for field in ("lora_mlp_kernel", "lora_qkv_kernel", "lora_o_kernel"):
        if bool(getattr(cfg, field, False)):
            setattr(cfg, field, False)
            LOG.warning(
                "Disabling Axolotl's generic %s for Raon-1-nano; "
                "the Raon-specific FP32 Triton MLP path is used instead.",
                field,
            )


def _patch_lora_mlp(context: ModelHookContext) -> None:
    adapter = getattr(context.cfg, "adapter", None)
    adapter = getattr(adapter, "value", adapter)
    if str(adapter).lower() not in ("lora", "qlora"):
        return

    if context.model is None:
        raise RuntimeError("Raon-1-nano LoRA patch received no loaded model.")

    from raon_triton_mlp import patch_raon_mlp_modules

    patched = patch_raon_mlp_modules(context.model)
    if patched == 0:
        raise RuntimeError(
            "No Raon1NanoMLP modules were found after adapter loading. "
            "The remote model implementation may have changed; refusing to "
            "continue with an unpatched LoRA MLP."
        )

    LOG.info(
        "Installed the Raon FP32 SwiGLU Triton LoRA MLP on %d layer(s).",
        patched,
    )


@register_model_support
class Raon1NanoSupport(ModelSupport):
    """Model descriptor for the hybrid Raon-1-nano remote-code architecture."""

    model_types = ("raon1_nano",)
    profile = ModelProfile(
        family=VANILLA_CAUSAL_LM,
        strategies=ModelStrategyOverrides(lora_attention_cls=_lora_attention_cls),
        matchers=ModelMatchers(cfg=_matches_raon_cfg),
        hooks=ModelHooks(
            by_phase={
                ModelHookPhase.BEFORE_CONFIG_LOAD: (_prepare_remote_code,),
                ModelHookPhase.CONFIGURE_RUN: (_configure_run,),
                ModelHookPhase.AFTER_ADAPTER_LOAD: (_patch_lora_mlp,),
            }
        ),
    )


__all__ = ["Raon1NanoSupport"]
