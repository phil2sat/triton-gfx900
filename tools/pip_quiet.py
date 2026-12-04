#!/usr/bin/env python3
"""Run pip while filtering two noisy, harmless setuptools backend warnings.

Only pip's BuildBackendWarning for the license-classifier deprecation and the
"Package 'triton.backends.*' is absent from the `packages` configuration"
notice (Triton ships data directories such as triton.backends.nvidia.lib that
setuptools mistakes for packages) are suppressed. All other pip output,
backend warnings, and build errors remain visible.
"""

from __future__ import annotations

import logging
import sys


LICENSE_CLASSIFIER_MESSAGE = "License classifiers are deprecated."
ABSENT_PACKAGE_PREFIX = "Package 'triton.backends."
ABSENT_PACKAGE_MESSAGE = "is absent from the `packages` configuration"
BACKEND_LOGGER_NAME = "pip._internal.build_backend"


class LicenseClassifierWarningFilter(logging.Filter):
    """Suppress only the repeated setuptools license-classifier notice."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != BACKEND_LOGGER_NAME:
            return True

        try:
            message = record.getMessage()
        except Exception:
            return True

        return LICENSE_CLASSIFIER_MESSAGE not in message


class AbsentTritonBackendPackageWarningFilter(logging.Filter):
    """Suppress setuptools' "absent from `packages`" notice for Triton backend data dirs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != BACKEND_LOGGER_NAME:
            return True

        try:
            message = record.getMessage()
        except Exception:
            return True

        return not (
            ABSENT_PACKAGE_PREFIX in message
            and ABSENT_PACKAGE_MESSAGE in message
        )


def install_warning_filter() -> None:
    """Install the narrow filters before pip configures its logging handlers."""
    logger = logging.getLogger(BACKEND_LOGGER_NAME)
    for filter_class in (
        LicenseClassifierWarningFilter,
        AbsentTritonBackendPackageWarningFilter,
    ):
        if not any(isinstance(item, filter_class) for item in logger.filters):
            logger.addFilter(filter_class())


def main() -> int:
    install_warning_filter()

    from pip._internal.cli.main import main as pip_main

    return int(pip_main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
