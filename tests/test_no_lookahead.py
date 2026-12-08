# tests/test_no_lookahead.py
# The most important honesty test for the Forecaster: a feature at time T must only use
# data that existed by the end of window T. We build features on a synthetic log, then
# build them again with everything after T deleted, and check the rows up to T are equal.
# If any feature peeked into the future, deleting the future would change it.

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.day2.forecaster_agent import BASE_COLS, build_feature_table


def make_synthetic(n_windows=600, seed=1):
    """A fake 5 minute window table and fake log lines with bursts of severe lines."""
    rng = np.random.default_rng(seed)
    windows = pd.date_range("2005-06-01", periods=n_windows, freq="5min")
    win = pd.DataFrame(index=windows)
    win.index.name = "window"
    for col in BASE_COLS:
        win[col] = rng.poisson(3, n_windows).astype(float)
    win["top_midplane"] = "R01-M0"

    rows = []
    for w in windows:
        for _ in range(rng.integers(0, 6)):
            rows.append((w + pd.Timedelta(seconds=int(rng.integers(0, 300))),
                         int(rng.integers(0, 5)), f"R0{rng.integers(0, 3)}-M0",
                         rng.choice(["INFO", "INFO", "ERROR", "FATAL"])))
    lines = pd.DataFrame(rows, columns=["timestamp", "event_id", "midplane", "level"]).sort_values("timestamp")
    episodes = [(windows[i], code) for i, code in ((100, 2), (300, 1), (500, 2)) if i < n_windows]
    return win, lines.reset_index(drop=True), episodes


def test_features_at_T_do_not_change_when_the_future_is_deleted():
    """Every feature up to T is identical whether or not data after T exists."""
    cfg = load_config()
    win, lines, episodes = make_synthetic()
    full = build_feature_table(win, lines, [1, 2], episodes, cfg)

    T = win.index[400]                                   # cut after window T
    end_of_T = T + pd.Timedelta(minutes=cfg["features"]["window_minutes"])
    cut = build_feature_table(win.loc[:T], lines[lines["timestamp"] < end_of_T].reset_index(drop=True),
                              [1, 2], [e for e in episodes if e[0] <= T], cfg)

    pd.testing.assert_frame_equal(full.loc[:T], cut, check_dtype=False)


def test_no_label_columns_are_features():
    """Columns starting with gt_ come from the labels and must never be model inputs."""
    cfg = load_config()
    win, lines, episodes = make_synthetic(n_windows=120)
    X = build_feature_table(win, lines, [], episodes, cfg)
    assert not [c for c in X.columns if c.startswith("gt_")]
