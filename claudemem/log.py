"""Rotating file logger. Hooks must NEVER print logs to stdout (stdout is the
hook contract channel) — everything goes to data/logs/claudemem.log."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from .config import DATA_DIR

_LOG_DIR = DATA_DIR / "logs"
_configured = False


class SharedRotatingFileHandler(RotatingFileHandler):
    """A rotating log that several processes can share on Windows.

    The warm server, every detached ``mem index``, the MCP stdio proxies and the hooks all log
    to one file. A stock RotatingFileHandler keeps the file open for the life of the process,
    and Windows refuses to rename a file another process has open, so once the file reached
    maxBytes every rollover raised WinError 32 -- and the stock handler drops the record when
    rollover fails. Measured 2026-09-23: claudemem.log frozen at 1,999,993 bytes from 15:10,
    every later line (the server's included) lost.

    Two changes: the file is open only while one record is written (so a rename rarely meets
    an open handle), and a rename that still loses the race is retried on a later record
    instead of costing this one. A log line is never dropped for the sake of rotation.
    """

    def __init__(self, filename, **kwargs):
        kwargs["delay"] = True
        super().__init__(filename, **kwargs)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            try:
                if self.shouldRollover(record):
                    self.doRollover()
            except OSError:
                # Another process holds the file (or already rotated it). Write anyway; the
                # next record retries the rollover.
                if self.stream is not None:
                    try:
                        self.stream.close()
                    except OSError:
                        pass
                    self.stream = None
            logging.FileHandler.emit(self, record)
        except Exception:
            self.handleError(record)
        finally:
            if self.stream is not None:
                try:
                    self.stream.close()
                except OSError:
                    pass
                self.stream = None


def get_logger(name: str = "claudemem") -> logging.Logger:
    global _configured
    logger = logging.getLogger(name)
    if not _configured:
        try:
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            handler = SharedRotatingFileHandler(
                _LOG_DIR / "claudemem.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s %(process)d %(message)s"))
            root = logging.getLogger("claudemem")
            root.addHandler(handler)
            root.setLevel(logging.INFO)
            root.propagate = False
        except Exception:
            # Never let logging setup break a hook.
            pass
        _configured = True
    return logger
