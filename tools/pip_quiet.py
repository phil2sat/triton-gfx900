#!/usr/bin/env python3
"""Run pip while filtering one noisy setuptools backend deprecation warning.

Only pip's BuildBackendWarning containing the exact license-classifier message
is suppressed. All other pip output, backend warnings, and build errors remain
visible.
"""

from __future__ import annotations

import logging
import sys


LICENSE_CLASSIFIER_MESSAGE = "License classifiers are deprecated."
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


def install_warning_filter() -> None:
    """Install the narrow filter before pip configures its logging handlers."""
    logger = logging.getLogger(BACKEND_LOGGER_NAME)
    if not any(
        isinstance(item, LicenseClassifierWarningFilter)
        for item in logger.filters
    ):
        logger.addFilter(LicenseClassifierWarningFilter())


def main() -> int:
    install_warning_filter()

    from pip._internal.cli.main import main as pip_main

    return int(pip_main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
