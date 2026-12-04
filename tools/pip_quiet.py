#!/usr/bin/env python3
"""Run pip while filtering narrowly defined setuptools backend warnings.

Suppress only:
- The deprecated license-classifier notice.
- Setuptools absent-package notices for Triton packages.

All other backend warnings, compiler output, and build errors remain visible.
"""

from __future__ import annotations

import logging
import sys


LICENSE_CLASSIFIER_MESSAGE = "License classifiers are deprecated."
TRITON_PACKAGE_PREFIX = "Package 'triton."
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


class AbsentTritonPackageWarningFilter(logging.Filter):
    """Suppress only setuptools package-discovery notices for Triton."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != BACKEND_LOGGER_NAME:
            return True

        try:
            message = record.getMessage()
        except Exception:
            return True

        return not (
            TRITON_PACKAGE_PREFIX in message
            and ABSENT_PACKAGE_MESSAGE in message
        )


def install_warning_filter() -> None:
    """Install narrow filters before pip configures its logging handlers."""

    logger = logging.getLogger(BACKEND_LOGGER_NAME)

    for filter_class in (
        LicenseClassifierWarningFilter,
        AbsentTritonPackageWarningFilter,
    ):
        if not any(isinstance(item, filter_class) for item in logger.filters):
            logger.addFilter(filter_class())


def main() -> int:
    install_warning_filter()

    from pip._internal.cli.main import main as pip_main

    return int(pip_main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
