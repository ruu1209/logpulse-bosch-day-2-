# src/day1/features.py
# Cuts the whole log into 5 minute windows and builds one row of numbers per window.
# This is what the Doctor reads. Windows are SYSTEM WIDE (all nodes together);
# the localisation columns (top_midplane, node counts) say whether the activity is
# concentrated in one place or spread out.
#
# IMPORTANT: columns starting with gt_ come from BGL's labels. They are for
# VALIDATION ONLY. They are NOT in FEATURE_COLS, so no detector can see them.

import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S

log = get_logger("features")

# The only columns the Doctor is allowed to use as model input.
FEATURE_COLS = [
    "n_lines",              # volume: how many log lines in the window
    "n_severe",             # how many ERROR/FATAL/SEVERE/FAILURE lines
    "severe_rate",          # severe lines divided by all lines
    "n_warning",            # how many WARNING lines
    "n_events",             # how many different event types appeared
    "n_new_events",         # event types seen for the FIRST time in the whole log
    "event_entropy",        # how mixed the event types are (drift in behaviour)
    "top_event_share",      # share of the window taken by its most common event
    "n_midplanes",          # how many midplanes were active (spread)
    "top_midplane_share",   # share taken by the busiest midplane (concentration)
]


def build_features(cfg=None) -> dict:
    cfg = cfg or load_config()
    start = time.time()
    minutes = cfg["features"]["window_minutes"]
    freq = f"{minutes}min"

    # Load only the needed columns. Text columns become categories to save memory.
    cols = [S.COL_TIMESTAMP, S.COL_NODE, S.COL_MIDPLANE, S.COL_LEVEL,
            S.COL_EVENT_ID, S.COL_IS_ALERT]
    df = pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas(strings_to_categorical=True)

    # Put every line into its 5 minute slice.
    df["window"] = df[S.COL_TIMESTAMP].dt.floor(freq)
    df["is_severe"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    df["is_warning"] = df[S.COL_LEVEL] == "WARNING"

    # ---- Basic counts per window ----
    feat = df.groupby("window").agg(
        n_lines=(S.COL_EVENT_ID, "size"),
        n_severe=("is_severe", "sum"),
        n_warning=("is_warning", "sum"),
        n_events=(S.COL_EVENT_ID, "nunique"),
        n_nodes=(S.COL_NODE, "nunique"),
        n_midplanes=(S.COL_MIDPLANE, "nunique"),
        gt_alert_lines=(S.COL_IS_ALERT, "sum"),   # validation only
    )

    # ---- Event mix per window: entropy, most common event and its share ----
    ev = df.groupby(["window", S.COL_EVENT_ID], observed=True).size().rename("c").reset_index()
    total = ev.groupby("window")["c"].transform("sum")
    p = ev["c"] / total
    ev["plogp"] = p * np.log(p)
    feat["event_entropy"] = -ev.groupby("window")["plogp"].sum()
    top_ev = ev.loc[ev.groupby("window")["c"].idxmax()].set_index("window")
    feat["top_event"] = top_ev[S.COL_EVENT_ID]
    feat["top_event_share"] = top_ev["c"] / feat["n_lines"]

    # ---- Where is the activity? busiest midplane and its share ----
    mp = df.groupby(["window", S.COL_MIDPLANE], observed=True).size().rename("c").reset_index()
    top_mp = mp.loc[mp.groupby("window")["c"].idxmax()].set_index("window")
    feat["top_midplane"] = top_mp[S.COL_MIDPLANE].astype(str)
    feat["top_midplane_share"] = top_mp["c"] / feat["n_lines"]

    # ---- New events: event types whose very first appearance is in this window ----
    first_seen = df.groupby(S.COL_EVENT_ID)["window"].min()
    feat["n_new_events"] = first_seen.value_counts().reindex(feat.index, fill_value=0)

    # ---- Add quiet windows (no logs at all) so time has no gaps ----
    full_range = pd.date_range(feat.index.min(), feat.index.max(), freq=freq)
    feat = feat.reindex(full_range)
    feat.index.name = "window"

    count_cols = ["n_lines", "n_severe", "n_warning", "n_events", "n_nodes",
                  "n_midplanes", "n_new_events", "gt_alert_lines"]
    feat[count_cols] = feat[count_cols].fillna(0).astype(int)
    for c in ["event_entropy", "top_event_share", "top_midplane_share"]:
        feat[c] = feat[c].fillna(0.0)
    feat["top_event"] = feat["top_event"].fillna(-1).astype(int)
    feat["top_midplane"] = feat["top_midplane"].fillna("none")
    feat["severe_rate"] = (feat["n_severe"] / feat["n_lines"].replace(0, np.nan)).fillna(0.0)
    feat["gt_has_alert"] = feat["gt_alert_lines"] > 0     # validation only

    feat.reset_index().to_parquet(cfg["paths"]["features"], index=False)

    summary = {"agent": "features", "windows": int(len(feat)),
               "windows_with_logs": int((feat["n_lines"] > 0).sum()),
               "seconds": round(time.time() - start, 1)}
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    build_features()
