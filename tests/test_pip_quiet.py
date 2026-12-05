"""Tests for the targeted pip backend warning filter."""

import importlib.util
import logging
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "pip_quiet.py"
SPEC = importlib.util.spec_from_file_location("pip_quiet", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load pip warning filter from {MODULE_PATH}")
pip_quiet = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pip_quiet)


class LicenseClassifierFilterTests(unittest.TestCase):
    def setUp(self):
        self.filter = pip_quiet.LicenseClassifierWarningFilter()

    def make_record(self, logger_name, message, level=logging.WARNING):
        return logging.LogRecord(
            name=logger_name,
            level=level,
            pathname="setuptools/dist.py",
            lineno=765,
            msg=message,
            args=(),
            exc_info=None,
        )

    def test_suppresses_exact_license_classifier_backend_warning(self):
        record = self.make_record(
            "pip._internal.build_backend",
            "setuptools/dist.py: BuildBackendWarning: "
            "License classifiers are deprecated.",
        )
        self.assertFalse(self.filter.filter(record))

    def test_preserves_other_backend_warnings(self):
        record = self.make_record(
            "pip._internal.build_backend",
            "BuildBackendWarning: project.license table is deprecated.",
        )
        self.assertTrue(self.filter.filter(record))

    def test_preserves_same_text_from_other_logger(self):
        record = self.make_record(
            "pip._internal.index",
            "License classifiers are deprecated.",
        )
        self.assertTrue(self.filter.filter(record))

    def test_filter_is_attached_once(self):
        pip_quiet.install_warning_filter()
        pip_quiet.install_warning_filter()
        logger = logging.getLogger("pip._internal.build_backend")
        matches = [
            item
            for item in logger.filters
            if isinstance(item, pip_quiet.LicenseClassifierWarningFilter)
        ]
        self.assertEqual(len(matches), 1)


class AbsentTritonBackendPackageFilterTests(unittest.TestCase):
    MESSAGE = (
        "setuptools/command/build_py.py:215: BuildBackendWarning: "
        "Package 'triton.backends.nvidia.lib' is absent from the `packages` "
        "configuration.\n!!\n  Package would be ignored\n!!"
    )

    def setUp(self):
        self.filter = pip_quiet.AbsentTritonPackageWarningFilter()

    def make_record(self, logger_name, message):
        return logging.LogRecord(
            name=logger_name,
            level=logging.WARNING,
            pathname="setuptools/command/build_py.py",
            lineno=215,
            msg=message,
            args=(),
            exc_info=None,
        )

    def test_suppresses_triton_backend_absent_package_warning(self):
        record = self.make_record("pip._internal.build_backend", self.MESSAGE)
        self.assertFalse(self.filter.filter(record))

    def test_suppresses_absent_package_warning_for_other_triton_packages(self):
        record = self.make_record(
            "pip._internal.build_backend",
            "BuildBackendWarning: Package 'triton.tools.extra' is absent from the "
            "`packages` configuration.",
        )
        self.assertFalse(self.filter.filter(record))

    def test_preserves_absent_package_warning_for_other_packages(self):
        record = self.make_record(
            "pip._internal.build_backend",
            "BuildBackendWarning: Package 'mypkg.data' is absent from the "
            "`packages` configuration.",
        )
        self.assertTrue(self.filter.filter(record))

    def test_preserves_same_text_from_other_logger(self):
        record = self.make_record("pip._internal.index", self.MESSAGE)
        self.assertTrue(self.filter.filter(record))

    def test_install_attaches_both_filters_once(self):
        pip_quiet.install_warning_filter()
        pip_quiet.install_warning_filter()
        logger = logging.getLogger("pip._internal.build_backend")
        for filter_class in (
            pip_quiet.LicenseClassifierWarningFilter,
            pip_quiet.AbsentTritonPackageWarningFilter,
        ):
            matches = [i for i in logger.filters if isinstance(i, filter_class)]
            self.assertEqual(len(matches), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
