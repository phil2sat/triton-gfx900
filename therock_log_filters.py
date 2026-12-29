"""Hide harmless, unfixable log noise on ROCm/gfx900.

Installed into the Axolotl overlay's site-packages and imported from its
sitecustomize.py, so it is active in every Python process (including the
accelerate workers) before torchao or torch.compile log anything.

Each filter is deliberately narrow: only the exact known message on the exact
logger is dropped, everything else stays visible.
"""

import logging


def is_torchao_cuda_extension_failure(message):
    """torchao ships NVIDIA-only prebuilt extensions (_C_cutlass_90a, _C_mxfp8, ...)."""
    return (
        message.startswith("Failed to load ")
        and "torchao/_C" in message
        and ".so" in message
    )


def is_torchao_enum_register_constant_deprecation(message):
    """torchao still calls register_constant() on its own enums."""
    return (
        "is an Enum subclass and is now natively supported by torch.compile" in message
        and ("KernelPreference" in message or "ScaleCalculationMode" in message)
    )


class MessageFilter(logging.Filter):
    """Drop log records whose formatted message matches a predicate."""

    def __init__(self, predicate):
        super().__init__()
        self.predicate = predicate

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        return not self.predicate(message)


FILTERS = (
    ("torchao", is_torchao_cuda_extension_failure),
    ("torch.utils._pytree", is_torchao_enum_register_constant_deprecation),
)


def install():
    """Attach every filter once; safe to call repeatedly."""
    for logger_name, predicate in FILTERS:
        logger = logging.getLogger(logger_name)
        if not any(
            isinstance(item, MessageFilter) and item.predicate is predicate
            for item in logger.filters
        ):
            logger.addFilter(MessageFilter(predicate))
