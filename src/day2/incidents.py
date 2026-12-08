# src/day2/incidents.py
# Builds the list of REAL incidents from the BGL labels: incidents.parquet.
#
# What is an incident? BGL marks single log lines as alerts. One hardware problem
# produces hundreds of alert lines, so we group them: alert windows less than
# gap_minutes (60) apart belong to the same incident. Same rule as Day 1 validation.
#
# IMPORTANT: this file is built from the labels. It is used to GRADE the agents,
# to show incident timelines, and (TRAIN range only) to teach the Forecaster and
# mine precursors. It is never a model input for the test range.

import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S
from src.common.storage import write_parquet
from src.common.timesplit import time_split, split_name, describe
from src.evaluation.metrics import group_incidents

log = get_logger("incidents")


def category_of(label: str, categories: dict) -> str:
    """Map an alert label like KERNDTLB to a plain category like 'kernel / compute node'."""
    # Try longer prefixes first, so MMCS is not mistaken for something shorter.
    for prefix in sorted(categories, key=len, reverse=True):
        if label.startswith(prefix):
            return categories[prefix]
    return "other"


def load_alert_lines(cfg) -> pd.DataFrame:
    """Read only the labelled alert lines (348k of 4.7M), already in time order."""
    cols = [S.COL_TIMESTAMP, S.COL_LABEL, S.COL_NODE, S.COL_RACK,
            S.COL_MIDPLANE, S.COL_COMPONENT]
    table = pq.read_table(cfg["paths"]["parsed"], columns=cols,
                          filters=[(S.COL_IS_ALERT, "=", True)])
    return table.to_pandas()


def describe_incident(alerts: pd.DataFrame, categories: dict) -> dict:
    """Summarise the alert lines of one incident: when, what, where."""
    types = alerts[S.COL_LABEL].value_counts()                 # alert type -> line count
    known = alerts[alerts[S.COL_MIDPLANE] != "unknown"]        # lines with a real location
    racks = sorted(known[S.COL_RACK].unique())
    midplanes = sorted(known[S.COL_MIDPLANE].unique())
    nodes = known[S.COL_NODE].unique()

    return {
        "start": alerts[S.COL_TIMESTAMP].iloc[0],              # first alert line = onset
        "end": alerts[S.COL_TIMESTAMP].iloc[-1],               # last alert line
        "n_alert_lines": int(len(alerts)),
        "alert_types": list(types.index),                      # most frequent first
        "top_alert_type": types.index[0],
        "category": category_of(types.index[0], categories),
        "components": sorted(alerts[S.COL_COMPONENT].unique()),
        "racks": racks,
        "midplanes": midplanes,
        "n_racks": len(racks),
        "n_midplanes": len(midplanes),
        "n_nodes": int(len(nodes)),
        "first_midplane": known[S.COL_MIDPLANE].iloc[0] if len(known) else "unknown",
        "nodes_sample": [str(n) for n in nodes[:10]],          # a few nodes, for display
    }


def build_incidents(cfg=None) -> dict:
    cfg = cfg or load_config()
    started = time.time()
    minutes = cfg["features"]["window_minutes"]

    # 1) Group alert windows into incidents (same function Day 1 validation uses).
    feat = pd.read_parquet(cfg["paths"]["features"], columns=["window", "gt_has_alert"])
    has_alert = feat.set_index("window")["gt_has_alert"]
    spans = group_incidents(has_alert, cfg["incidents"]["gap_minutes"])

    # 2) Load the alert lines once. They are sorted by time, so each incident's lines
    #    can be cut out quickly with searchsorted (binary search) instead of filtering.
    alerts = load_alert_lines(cfg)
    times = alerts[S.COL_TIMESTAMP].to_numpy()
    bounds = time_split(cfg)

    rows = []
    prev_end = None
    for number, (first_win, last_win) in enumerate(spans, start=1):
        lo = np.searchsorted(times, first_win.to_datetime64(), side="left")
        hi = np.searchsorted(times, (last_win + pd.Timedelta(minutes=minutes)).to_datetime64(), side="left")
        row = {"incident_id": S.incident_id(number)}
        row.update(describe_incident(alerts.iloc[lo:hi], cfg["alert_categories"]))
        row["duration_minutes"] = round((row["end"] - row["start"]).total_seconds() / 60, 1)
        row["n_alert_windows"] = int(has_alert.loc[first_win:last_win].sum())
        # How long the system was quiet before this incident (empty for the first one).
        row["minutes_since_prev"] = (round((row["start"] - prev_end).total_seconds() / 60, 1)
                                     if prev_end is not None else None)
        row["split"] = split_name(row["start"], bounds)
        prev_end = row["end"]
        rows.append(row)

    incidents = pd.DataFrame(rows)
    write_parquet(incidents, cfg["paths"]["incidents"])

    per_split = incidents["split"].value_counts().to_dict()
    summary = {"agent": "incidents", "incidents": int(len(incidents)),
               "train_incidents": int(per_split.get("train", 0)),
               "validation_incidents": int(per_split.get("validation", 0)),
               "test_incidents": int(per_split.get("test", 0)),
               "median_duration_min": float(incidents["duration_minutes"].median()),
               "split": describe(bounds),
               "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    build_incidents()
