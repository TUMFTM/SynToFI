"""Shared logging setup: console + a timestamped run log file under ``logs/``.

``__main__`` blocks call ``setup_logging("<name>")`` instead of ``logging.basicConfig(...)``,
so each run's output, including the metrics it printed, is also kept in a file.
"""
import logging
from datetime import datetime
from pathlib import Path

LOG_DIR = Path("logs")

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(name: str = "run") -> Path:
    """Configure root logging at INFO with a console handler and a file handler.

    Returns the path of the log file. Safe to call once per process; it won't stack duplicate
    console handlers.
    """
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter(_FORMAT, _DATEFMT)

    # Add the console handler only once (FileHandler is a StreamHandler subclass,
    # so exclude it from this check).
    has_console = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
                      for h in root.handlers)
    if not has_console:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        root.addHandler(ch)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    logging.getLogger(__name__).info("Logging to %s", log_path)
    return log_path
