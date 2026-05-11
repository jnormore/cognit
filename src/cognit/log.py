"""Process-wide logging setup for cognit.

A single ``setup_logging()`` call wires up a rotating file handler at
``~/.cognit/cognit.log`` plus an optional stderr handler. All cognit
modules log through ``logging.getLogger("cognit")`` (or a child like
``cognit.server``); user-facing prints stay separate for CLI UX.

Idempotent — calling twice is a no-op.

Override level via ``COGNIT_LOG_LEVEL`` env var (DEBUG / INFO / WARNING / …)
or the ``level`` argument. File size cap: 10 MB × 3 rotated backups.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path

from cognit.profile.profile import DEFAULT_ROOT


DEFAULT_LOG_PATH = DEFAULT_ROOT / "cognit.log"
_FORMAT = "%(asctime)s %(levelname)-5s %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    *,
    level: str | None = None,
    log_path: Path | None = None,
    stderr: bool = False,
) -> Path:
    """Configure the ``cognit`` logger. Returns the active log file path.

    - ``level``: explicit level name. Falls back to ``COGNIT_LOG_LEVEL`` env
      var, then to ``INFO``.
    - ``log_path``: override the file location. Defaults to
      ``~/.cognit/cognit.log``.
    - ``stderr``: also mirror records to stderr. Off by default because
      most CLI commands have their own user-facing prints; on for the
      ``cognit serve`` process so its terminal still shows what's happening.
    """
    if log_path is None:
        log_path = DEFAULT_LOG_PATH
    if level is None:
        level = os.environ.get("COGNIT_LOG_LEVEL", "INFO")

    logger = logging.getLogger("cognit")
    if logger.handlers:
        return log_path  # already configured

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=3,
    )
    fh.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    logger.addHandler(fh)

    if stderr:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        logger.addHandler(sh)

    return log_path
