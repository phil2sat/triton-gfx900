"""Tests for the narrow ROCm/gfx900 log noise filters."""

import importlib.util
import logging
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "therock_log_filters.py"
SPEC = importlib.util.spec_from_file_location("therock_log_filters", MODULE_PATH)
therock_log_filters = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(therock_log_filters)

SITE = "/home/u/therock/apps/axolotl/.venv/lib/python3.12/site-packages/torchao"
CUTLASS = f"{SITE}/_C_cutlass_90a.abi3.so"
MXFP8 = f"{SITE}/_C_mxfp8.cpython-310-x86_64-linux-gnu.so"
ENUM = (
    "<enum 'KernelPreference'> is an Enum subclass and is now natively supported "
    "by torch.compile as an opaque value type. Calling register_constant() on "
    "Enum subclasses is deprecated and will be an error in a future release."
)


class PredicateTests(unittest.TestCase):
    def test_matches_abi3_and_versioned_torchao_extensions(self):
        for path in (CUTLASS, MXFP8):
            message = f"Failed to load {path}: Could not load this library: {path}"
            self.assertTrue(therock_log_filters.is_torchao_cuda_extension_failure(message))

    def test_ignores_other_failures(self):
        for message in (
            "Failed to load /site-packages/other/_C_thing.so: boom",
            "Skipping import of cpp extensions due to incompatible torch version",
            f"Loading {CUTLASS}",
        ):
            self.assertFalse(therock_log_filters.is_torchao_cuda_extension_failure(message))

    def test_enum_deprecation_only_for_torchao_enums(self):
        self.assertTrue(therock_log_filters.is_torchao_enum_register_constant_deprecation(ENUM))
        self.assertTrue(
            therock_log_filters.is_torchao_enum_register_constant_deprecation(
                ENUM.replace("KernelPreference", "ScaleCalculationMode")
            )
        )
        self.assertFalse(
            therock_log_filters.is_torchao_enum_register_constant_deprecation(
                ENUM.replace("KernelPreference", "SomethingElse")
            )
        )


class InstallTests(unittest.TestCase):
    def test_install_filters_the_right_loggers_and_is_idempotent(self):
        therock_log_filters.install()
        therock_log_filters.install()
        records = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        messages = (
            ("torchao", f"Failed to load {MXFP8}: nope"),
            ("torchao", "Skipping import of cpp extensions"),
            ("torch.utils._pytree", ENUM),
            ("other", f"Failed to load {CUTLASS}: nope"),
        )
        for name in {name for name, _ in messages}:
            logger = logging.getLogger(name)
            logger.propagate = False
            logger.addHandler(Capture())
        for name, message in messages:
            logging.getLogger(name).warning(message)

        self.assertEqual(
            sorted(records),
            sorted(["Skipping import of cpp extensions", f"Failed to load {CUTLASS}: nope"]),
        )
        for name, _ in therock_log_filters.FILTERS:
            count = sum(
                isinstance(f, therock_log_filters.MessageFilter)
                for f in logging.getLogger(name).filters
            )
            self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
