"""Logging setup for Clinex AI."""

from __future__ import annotations

import logging

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure the `clinex_ai` package logger safely even when run under Uvicorn."""
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("clinex_ai")
    logger.setLevel(resolved_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)

    for existing_handler in logger.handlers:
        existing_handler.setLevel(resolved_level)

    logger.propagate = False
    return logger
