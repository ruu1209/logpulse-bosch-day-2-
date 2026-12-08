# tests/test_timesplit.py
# Tests time_split() and split_name(): where TRAIN, VALIDATION and TEST start and end.
#
# Why: every Day 2 agent uses these boundaries. If they are wrong, the model could train on
# the future (lookahead), and the final TEST numbers would be too good to be true.
# We write a tiny features.parquet (only the "window" column, 1000 windows of 5 minutes)
# into a temporary folder, so the real data/processed files are never touched.

import pandas as pd
import pytest

from src.common.timesplit import time_split, split_name

N_WINDOWS = 1000


@pytest.fixture
def bounds(cfg):
    """Write 1000 five minute windows to tmp_path and return the split boundaries."""
    windows = pd.date_range("2005-06-01 00:00", periods=N_WINDOWS, freq="5min")
    pd.DataFrame({"window": windows}).to_parquet(cfg["paths"]["features"], index=False)
    return time_split(cfg)


def test_boundaries_are_in_time_order(bounds):
    """start < train_end < val_end < end, so the three parts never overlap."""
    assert bounds["start"] < bounds["train_end"] < bounds["val_end"] < bounds["end"]


def test_start_and_end_are_first_and_last_window(bounds):
    """The split covers exactly the range of windows in the file."""
    assert bounds["start"] == pd.Timestamp("2005-06-01 00:00")
    assert bounds["end"] == pd.Timestamp("2005-06-01 00:00") + pd.Timedelta(minutes=5 * (N_WINDOWS - 1))


def test_boundaries_land_on_5_minute_marks(bounds):
    """train_end and val_end are window starts, so no window is cut in half."""
    for key in ["train_end", "val_end"]:
        assert bounds[key] == bounds[key].floor("5min")


def test_split_name_for_each_part(bounds):
    """split_name says train before train_end, validation before val_end, test after."""
    five = pd.Timedelta(minutes=5)
    assert split_name(bounds["start"], bounds) == "train"
    assert split_name(bounds["train_end"] - five, bounds) == "train"
    assert split_name(bounds["train_end"], bounds) == "validation"
    assert split_name(bounds["val_end"] - five, bounds) == "validation"
    assert split_name(bounds["val_end"], bounds) == "test"
    assert split_name(bounds["end"], bounds) == "test"


def test_shares_are_about_60_20_20(bounds):
    """About 60% of windows are train, 20% validation and 20% test."""
    windows = pd.date_range("2005-06-01 00:00", periods=N_WINDOWS, freq="5min")
    names = pd.Series([split_name(w, bounds) for w in windows])
    shares = names.value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.6, abs=0.02)
    assert shares["validation"] == pytest.approx(0.2, abs=0.02)
    assert shares["test"] == pytest.approx(0.2, abs=0.02)
