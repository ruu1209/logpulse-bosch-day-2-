# src/common/storage.py
# Safe saving of output files, shared by every Day 2 agent.
#
# Why: if the program crashes halfway through writing a big file, the file is left
# broken and the dashboard fails to read it. So we write to a temporary file first,
# and only when it is complete we swap it into place with os.replace (one quick step).

import json
import os
from pathlib import Path

import pandas as pd


def _temp_path(path: Path) -> Path:
    """The temporary file sits next to the real one, e.g. incidents.parquet.tmp"""
    return path.with_name(path.name + ".tmp")


def write_json(obj, path: Path) -> None:
    """Save a dict or list as JSON, safely."""
    tmp = _temp_path(path)
    with open(tmp, "w", encoding="utf-8") as f:
        # default=str turns timestamps and other odd types into text instead of crashing
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path: Path):
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Save a table as parquet, safely."""
    tmp = _temp_path(path)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
