"""
Structured JSON logger using python-json-logger.
Produces machine-readable logs in production and human-readable in development.
"""

import logging
import sys
from app.core.config import get_settings

_settings = get_settings()


def _build_formatter() -> logging.Formatter:
    if _settings.log_format == "json":
        from pythonjsonlogger import jsonlogger  # type: ignore

        formatter = jsonlogger.JsonFormatter(
            fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    return formatter


def _configure_root_logger() -> None:
    root = logging.getLogger()
    if root.handlers:
        # Already configured (e.g., by uvicorn) — just set level
        root.setLevel(_settings.log_level.upper())
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_build_formatter())

    root.setLevel(_settings.log_level.upper())
    root.addHandler(handler)

    # Silence noisy third-party loggers
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Returns a named logger.  Call this at module level:

        logger = get_logger(__name__)
    """
    _configure_root_logger()
    return logging.getLogger(name)
