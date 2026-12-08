# src/common/logger.py
# One shared logger so every agent prints progress in the same clean format.

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Return a logger for an agent, e.g. get_logger("reader")."""
    logger = logging.getLogger(name)

    # Only attach a handler once. Without this check, calling get_logger
    # twice would print every message twice.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)  # print to the terminal
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(name)-10s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)  # show normal progress messages

    return logger
