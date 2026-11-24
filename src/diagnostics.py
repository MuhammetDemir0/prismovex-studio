"""Logging and last-resort error reporting for the desktop application."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from version import APP_NAME, APP_VERSION

LOGGER = logging.getLogger("prismovex")


def log_directory() -> Path:
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "Prismovex" / "logs"


def setup_logging() -> Path | None:
    """Write a rotating log (3 × 1 MB). Returns the log path or None if unavailable."""
    if LOGGER.handlers:
        handler = LOGGER.handlers[0]
        return Path(handler.baseFilename) if isinstance(handler, RotatingFileHandler) else None
    LOGGER.setLevel(logging.INFO)
    try:
        folder = log_directory()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "prismovex.log"
        handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        LOGGER.addHandler(logging.NullHandler())
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.info("%s %s started (Python %s)", APP_NAME, APP_VERSION, sys.version.split()[0])
    return path


def install_exception_hooks(show_dialog) -> None:
    """Log unexpected exceptions and let the UI show a friendly message.

    ``show_dialog(text)`` is called on the main thread for main-thread errors.
    Exceptions in Qt slots would otherwise be printed to a console that a
    windowed executable does not have.
    """

    def main_hook(kind, value, traceback):
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, traceback)
            return
        LOGGER.error("Unhandled exception", exc_info=(kind, value, traceback))
        try:
            show_dialog(f"{kind.__name__}: {value}")
        except Exception:  # never raise from the hook itself
            LOGGER.exception("Could not show the error dialog")

    def thread_hook(args):
        LOGGER.error("Unhandled exception in thread %s", args.thread.name if args.thread else "?",
                     exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = main_hook
    threading.excepthook = thread_hook
