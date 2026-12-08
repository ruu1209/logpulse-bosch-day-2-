# src/common/timesplit.py
# One place that decides where TRAIN, VALIDATION and TEST start and end.
# Every Day 2 agent uses this, so they all agree on the same dates.
#
# The split is by TIME, never random: the model learns from the past and is tested
# on the future, the same way it would be used in real life.

import pandas as pd


def time_split(cfg: dict) -> dict:
    """Return the four boundary times: start, train_end, val_end, end."""
    # The full time range is the range of the 5 minute windows built on Day 1.
    windows = pd.read_parquet(cfg["paths"]["features"], columns=["window"])["window"]
    start, end = windows.min(), windows.max()
    span = end - start

    freq = f"{cfg['features']['window_minutes']}min"
    # floor() snaps each boundary onto a window start, so no window is cut in half.
    train_end = (start + span * cfg["split"]["train_fraction"]).floor(freq)
    val_end = (train_end + span * cfg["split"]["validation_fraction"]).floor(freq)
    return {"start": start, "train_end": train_end, "val_end": val_end, "end": end}


def split_name(ts: pd.Timestamp, bounds: dict) -> str:
    """Which part of the split a time belongs to: train, validation or test."""
    if ts < bounds["train_end"]:
        return "train"
    if ts < bounds["val_end"]:
        return "validation"
    return "test"


def describe(bounds: dict) -> str:
    """Plain text version of the split, printed in the logs and the reports."""
    return (f"train {bounds['start']:%Y-%m-%d} to {bounds['train_end']:%Y-%m-%d %H:%M}, "
            f"validation to {bounds['val_end']:%Y-%m-%d %H:%M}, "
            f"test to {bounds['end']:%Y-%m-%d %H:%M}")
