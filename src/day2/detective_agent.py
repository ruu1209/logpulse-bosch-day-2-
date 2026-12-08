# src/day2/detective_agent.py
# The Detective agent (Day 2, Stage B): correlate and enrich.
#
# Day 1 found WHEN something went wrong (anomalies). The labels tell us when real
# incidents happened. The Detective explains each one:
#   * precursors  : which events show up more often in the hour BEFORE an incident
#                   than in normal time (learned on the TRAIN range only)
#   * timeline    : which events appeared from 2 hours before the onset to the end
#   * spread path : in which order the midplanes started logging severe lines
#   * blast radius: how many racks, midplanes, node cards and nodes were hit
#   * root cause CANDIDATE: the earliest unusual event at the first affected midplane
#   * evidence graph: a small graph (events and locations) the dashboard can draw
#
# Outputs (paths in config.yaml): correlations.json, precursors.json, evidence_graphs.json.
# The formats are described in docs/DATA_CONTRACTS.md.
#
# IMPORTANT about labels: is_alert, label and incidents.parquet come from the BGL labels.
# Here they are used only to describe incidents, to build the event -> alert category
# map and to mine precursors, and the last two use the TRAIN range only (onset before
# train_end). Nothing in this file is a model input for the test range.
#
# Run it:  python -m src.day2.detective_agent
# Quick test on the small sample: LOGPULSE_TEST_LINES=100000 python -m src.day2.detective_agent

import math
import time
from dataclasses import dataclass
from datetime import datetime

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S
from src.common.storage import write_json, read_json
from src.common.timesplit import time_split
from src.day2.incidents import category_of

log = get_logger("detective")

# ---------- Settings that are not in config.yaml (listed in the hand-over report) ----------
# Severity from mildest to worst. "Worst level" of an event = the highest one in this list.
LEVEL_ORDER = ["INFO", "WARNING", "ERROR", "SEVERE", "FAILURE", "FATAL"]
UNKNOWN_LEVEL = "UNKNOWN"     # a few broken lines have levels like "Kill"; they rank below INFO
UNKNOWN_PLACE = "unknown"     # the Reader writes this when a line has no location

# Root cause confidence = LIFT_WEIGHT x lift score + EARLINESS_WEIGHT x earliness score.
LIFT_WEIGHT = 0.5
EARLINESS_WEIGHT = 0.5
FULL_SCORE_LIFT = 10.0        # a lift of 10 or more gives the full lift score (1.0)

# Honesty check: "mostly severe" / "mostly alert" means more than half of the event's lines.
MOSTLY_SHARE = 0.5

MS_PER_MINUTE = 60_000        # times are kept as whole milliseconds since 1970 (fast to compare)
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"   # the text form of every time in the output files
PROGRESS_EVERY = 250          # print a progress line every 250 items


@dataclass
class Context:
    """Everything the per item work needs, loaded once and shared."""
    lines: pd.DataFrame       # parsed log lines (only the needed columns), sorted by time
    times: np.ndarray         # line times as int64 milliseconds, for fast searchsorted
    events: dict              # event_id -> {"text": representative, "severe_share": float}
    lifts: dict               # event_id -> lift (only events with enough TRAIN support)
    alert_categories: dict    # event_id -> alert category learned from TRAIN alert lines
    midplanes: set            # every real midplane name, to check if an anomaly scope is one
    settings: dict            # the "detective" section of config.yaml


# ======================= small helpers =======================

def to_ms(when) -> int:
    """Any time (text or Timestamp) -> whole milliseconds since 1970."""
    # .value is always in nanoseconds, so divide by one million.
    return int(pd.Timestamp(when).value // 1_000_000)


def ms_to_text(ms: int) -> str:
    """Milliseconds since 1970 -> '2005-11-14 10:35:00'."""
    return pd.Timestamp(int(ms), unit="ms").strftime(TIME_FORMAT)


def minutes_between(earlier_ms: int, later_ms: int) -> float:
    """Minutes from one time to another, rounded to 0.1 (negative if 'later' is earlier)."""
    # "+ 0.0" turns the odd looking -0.0 (from tiny negative values) into a plain 0.0.
    return round((later_ms - earlier_ms) / MS_PER_MINUTE, 1) + 0.0


def level_name(rank: int) -> str:
    """Position in LEVEL_ORDER -> level text (UNKNOWN for broken levels)."""
    return LEVEL_ORDER[rank] if 0 <= rank < len(LEVEL_ORDER) else UNKNOWN_LEVEL


def smoothed_lift(pre_hits, n_pre, normal_hits, n_normal):
    """How many times more common an event is before onsets than in normal time.

    Add-one smoothing (+1 and +2) stops a rare event from getting a huge lift
    (or a division by zero) just because it was never seen in normal time.
    Works on single numbers and on whole pandas columns.
    """
    return ((pre_hits + 1) / (n_pre + 2)) / ((normal_hits + 1) / (n_normal + 2))


def node_card_of(node: str):
    """'R02-M1-N0-C:J12-U11' -> 'R02-M1-N0'. Link and service cards (L, S) have no node card."""
    parts = node.split("-")
    if len(parts) >= 3 and parts[2].startswith("N"):
        return "-".join(parts[:3])
    return None


def distinct_text(column: pd.Series) -> list:
    """Sorted list of the different values in a column, as plain text."""
    return sorted(str(value) for value in column.unique())


def most_common_per_key(df: pd.DataFrame, key_col: str, value_col: str) -> dict:
    """For each key (e.g. event_id), the value seen most often (e.g. component)."""
    counts = df.groupby([key_col, value_col], observed=True).size().reset_index(name="n")
    # Stable sort so ties are always broken the same way (repeatable output).
    counts = counts.sort_values([key_col, "n"], ascending=[True, False], kind="stable")
    first_per_key = counts.drop_duplicates(subset=key_col, keep="first")
    return {int(k): str(v) for k, v in zip(first_per_key[key_col], first_per_key[value_col])}


# ======================= loading =======================

def load_lines(cfg) -> tuple:
    """Load the parsed log with only the columns we need (never the text columns).

    Returns (lines, times). Text columns become categories to save memory.
    """
    cols = [S.COL_TIMESTAMP, S.COL_NODE, S.COL_RACK, S.COL_MIDPLANE, S.COL_COMPONENT,
            S.COL_LEVEL, S.COL_EVENT_ID, S.COL_LABEL, S.COL_IS_ALERT]
    table = pq.read_table(cfg["paths"]["parsed"], columns=cols)
    lines = table.to_pandas(strings_to_categorical=True)
    del table

    # Time as whole milliseconds. Comparing plain integers is fast and has no unit surprises.
    lines["t_ms"] = lines[S.COL_TIMESTAMP].to_numpy().astype("datetime64[ms]").astype(np.int64)

    # Level -> rank in LEVEL_ORDER (unknown levels get -1). Done on the few categories,
    # then spread to every line through the category codes.
    level_cats = list(lines[S.COL_LEVEL].cat.categories)
    rank_of_cat = np.array([LEVEL_ORDER.index(c) if c in LEVEL_ORDER else -1 for c in level_cats],
                           dtype=np.int8)
    codes = lines[S.COL_LEVEL].cat.codes.to_numpy()
    lines["level_rank"] = np.where(codes >= 0, rank_of_cat[codes], -1).astype(np.int8)
    lines["is_severe"] = lines[S.COL_LEVEL].isin(S.SEVERE_LEVELS).to_numpy()

    lines = lines.drop(columns=[S.COL_TIMESTAMP, S.COL_LEVEL])
    times = lines["t_ms"].to_numpy()
    return lines, times


def load_events(cfg) -> dict:
    """event_id -> representative text and severe share, from templates.json."""
    events = {}
    for e in read_json(cfg["paths"]["templates"])["events"]:
        events[int(e["event_id"])] = {"text": e["representative"],
                                      "severe_share": float(e["severe_share"])}
    return events


# ======================= (c) precursors, TRAIN range only =======================

def label_train_windows(cfg, bounds, train_incidents) -> tuple:
    """Give every 5 minute TRAIN window a type: 'pre_onset', 'incident' or 'normal'.

    Returns (window_type, pre_pairs, has_logs):
      window_type: Series indexed by window start (ms) -> type
      pre_pairs  : table (incident_id, window) of each incident's pre-onset windows
      has_logs   : Series indexed by window start (ms) -> True if the window has any line
    """
    step = cfg["features"]["window_minutes"] * MS_PER_MINUTE
    n_pre = cfg["detective"]["precursor_minutes"] // cfg["features"]["window_minutes"]

    # All windows (quiet ones included) come from features.parquet.
    feat = pd.read_parquet(cfg["paths"]["features"], columns=["window", "n_lines"])
    feat = feat[(feat["window"] >= bounds["start"]) & (feat["window"] < bounds["train_end"])]
    window_ms = feat["window"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    window_type = pd.Series("normal", index=window_ms)
    has_logs = pd.Series(feat["n_lines"].to_numpy() > 0, index=window_ms)

    # Pre-onset windows: the windows in [onset window - 60 min, onset window).
    rows = []
    for inc in train_incidents.itertuples():
        onset_window = to_ms(inc.start) // step * step
        for k in range(1, n_pre + 1):
            rows.append({"incident_id": inc.incident_id, "window": onset_window - k * step})
    pre_pairs = pd.DataFrame(rows, columns=["incident_id", "window"])
    pre_pairs = pre_pairs[pre_pairs["window"].isin(window_type.index)]   # stay inside TRAIN
    window_type.loc[pre_pairs["window"].unique()] = "pre_onset"

    # Incident windows: from the onset window to the window holding the last alert line.
    # Marked AFTER pre-onset, so a window that is both counts as incident (it holds alerts).
    for inc in train_incidents.itertuples():
        first_w = to_ms(inc.start) // step * step
        last_w = to_ms(inc.end) // step * step
        window_type.loc[first_w:last_w] = "incident"      # index is sorted, label slice is inclusive

    pre_pairs = pre_pairs[pre_pairs["window"].map(window_type) == "pre_onset"]
    return window_type, pre_pairs, has_logs


def event_presence(train_lines: pd.DataFrame, step: int) -> pd.DataFrame:
    """One row per (window, event) pair: 'this event appeared at least once in this window'."""
    pairs = pd.DataFrame({"window": train_lines["t_ms"].to_numpy() // step * step,
                          "event_id": train_lines[S.COL_EVENT_ID].to_numpy()})
    return pairs.drop_duplicates()


def lift_table(pairs, window_type, pre_pairs) -> tuple:
    """Per event: pre-onset and normal window counts, rates, lift and incident support."""
    pairs = pairs.copy()
    pairs["type"] = pairs["window"].map(window_type)
    n_pre = int((window_type == "pre_onset").sum())
    n_normal = int((window_type == "normal").sum())

    pre_hits = pairs[pairs["type"] == "pre_onset"].groupby("event_id").size()
    normal_hits = pairs[pairs["type"] == "normal"].groupby("event_id").size()

    # Support: how many different TRAIN incidents had the event in their pre-onset hour.
    joined = pre_pairs.merge(pairs[["window", "event_id"]], on="window")
    support = joined.groupby("event_id")["incident_id"].nunique()

    table = pd.DataFrame(index=pd.Index(sorted(pairs["event_id"].unique()), name="event_id"))
    table["pre_hits"] = pre_hits.reindex(table.index, fill_value=0)
    table["normal_hits"] = normal_hits.reindex(table.index, fill_value=0)
    table["support_incidents"] = support.reindex(table.index, fill_value=0)
    table["pre_onset_rate"] = table["pre_hits"] / max(n_pre, 1)
    table["normal_rate"] = table["normal_hits"] / max(n_normal, 1)
    table["lift"] = smoothed_lift(table["pre_hits"], n_pre, table["normal_hits"], n_normal)
    return table, n_pre, n_normal


def honesty_check(top, table, window_type, has_logs, train_lines, events, settings) -> dict:
    """Are the top precursors real early signs, or just early alerts / busier logs?

    1) Mostly severe or mostly alert events may simply BE the start of the incident.
    2) The log is quiet 77% of the time. If the hour before an incident is simply busier,
       every event looks more common there. We measure that with an 'activity lift'
       (same formula, for 'the window has any log line') and recompute each top lift
       using only windows that have logs.
    """
    is_pre = window_type == "pre_onset"
    is_normal = window_type == "normal"
    active = has_logs.reindex(window_type.index, fill_value=False)
    n_pre, n_normal = int(is_pre.sum()), int(is_normal.sum())
    n_pre_active, n_normal_active = int((is_pre & active).sum()), int((is_normal & active).sum())
    activity_lift = smoothed_lift(n_pre_active, n_pre, n_normal_active, n_normal)

    # Share of each event's TRAIN lines that are labelled alerts.
    alert_share = train_lines.groupby(S.COL_EVENT_ID)[S.COL_IS_ALERT].mean()

    per_event = []
    for row in top:
        eid = row["event_id"]
        hits = table.loc[eid]
        # An event can only appear in a window that has logs, so the hits stay the same;
        # only the number of windows we divide by changes.
        lift_active = smoothed_lift(hits["pre_hits"], n_pre_active, hits["normal_hits"], n_normal_active)
        per_event.append({"event_id": eid,
                          "severe_share": events.get(eid, {}).get("severe_share", 0.0),
                          "train_alert_share": round(float(alert_share.get(eid, 0.0)), 3),
                          "lift_active_windows_only": round(float(lift_active), 3)})

    mostly_severe = sum(1 for e in per_event if e["severe_share"] > MOSTLY_SHARE)
    mostly_alert = sum(1 for e in per_event if e["train_alert_share"] > MOSTLY_SHARE)
    still_unusual = sum(1 for e in per_event
                        if e["lift_active_windows_only"] >= settings["anomalous_lift"])
    return {
        "n_top": len(top),
        "n_top_mostly_severe": mostly_severe,
        "n_top_mostly_alert_lines": mostly_alert,
        "pre_onset_windows": n_pre, "normal_windows": n_normal,
        "pre_onset_share_with_logs": round(n_pre_active / max(n_pre, 1), 3),
        "normal_share_with_logs": round(n_normal_active / max(n_normal, 1), 3),
        "activity_lift": round(float(activity_lift), 3),
        "n_top_still_unusual_on_active_windows": still_unusual,
        "per_event": per_event,
        "note": ("Lifts compare all windows, quiet ones included. If activity_lift is well above 1, "
                 "part of every lift is just 'the log is busier before incidents'. "
                 "lift_active_windows_only removes that part."),
    }


def mine_precursors(cfg, bounds, lines, times, incidents, events) -> tuple:
    """Find events that are more common in the hour before TRAIN incidents than in normal time.

    Returns (precursors_json, lifts, alert_categories).
    """
    settings = cfg["detective"]
    step = cfg["features"]["window_minutes"] * MS_PER_MINUTE
    train_incidents = incidents[incidents["split"] == "train"]

    # TRAIN lines are one block at the start, because the log is sorted by time.
    lo = int(np.searchsorted(times, to_ms(bounds["start"]), side="left"))
    hi = int(np.searchsorted(times, to_ms(bounds["train_end"]), side="left"))
    train_lines = lines.iloc[lo:hi]

    window_type, pre_pairs, has_logs = label_train_windows(cfg, bounds, train_incidents)
    pairs = event_presence(train_lines, step)
    table, n_pre, n_normal = lift_table(pairs, window_type, pre_pairs)

    # all_lifts: only events seen before enough different incidents (one lucky hit is not a pattern).
    kept = table[table["support_incidents"] >= settings["precursor_min_support"]]
    lifts = {int(eid): round(float(v), 3) for eid, v in kept["lift"].items()}

    # Most common software component of each event, in TRAIN lines.
    components = most_common_per_key(train_lines, S.COL_EVENT_ID, S.COL_COMPONENT)

    top = []
    best = kept.sort_values(["lift", "support_incidents"], ascending=False, kind="stable")
    for eid, row in best.head(settings["precursor_top_k"]).iterrows():
        eid = int(eid)
        top.append({"event_id": eid,
                    "event": events.get(eid, {}).get("text", f"event {eid}"),
                    "lift": round(float(row["lift"]), 3),
                    "support_incidents": int(row["support_incidents"]),
                    "pre_onset_rate": round(float(row["pre_onset_rate"]), 4),
                    "normal_rate": round(float(row["normal_rate"]), 4),
                    "component": components.get(eid, UNKNOWN_PLACE),
                    "severe_share": events.get(eid, {}).get("severe_share", 0.0)})

    # Event -> alert category, learned from TRAIN alert lines only.
    alert_lines = train_lines[train_lines[S.COL_IS_ALERT]]
    top_label = most_common_per_key(alert_lines, S.COL_EVENT_ID, S.COL_LABEL)
    alert_categories = {eid: category_of(label, cfg["alert_categories"])
                        for eid, label in top_label.items()}

    honesty = honesty_check(top, table, window_type, has_logs, train_lines, events, settings)

    result = {
        "generated_at": datetime.now().strftime(TIME_FORMAT),
        "train_range": [bounds["start"].strftime(TIME_FORMAT), bounds["train_end"].strftime(TIME_FORMAT)],
        "precursor_minutes": settings["precursor_minutes"],
        "n_train_incidents": int(len(train_incidents)),
        "n_pre_onset_windows": n_pre,
        "n_normal_windows": n_normal,
        "top": top,
        "all_lifts": {str(eid): v for eid, v in lifts.items()},
        "honesty_check": honesty,
    }
    return result, lifts, alert_categories


# ======================= (a) timeline =======================

def slice_lines(ctx: Context, start_ms: int, end_ms: int, end_inclusive: bool) -> pd.DataFrame:
    """Cut out the lines between two times with a binary search (the log is sorted by time)."""
    lo = int(np.searchsorted(ctx.times, start_ms, side="left"))
    hi = int(np.searchsorted(ctx.times, end_ms, side="right" if end_inclusive else "left"))
    return ctx.lines.iloc[lo:hi]


def event_entries(window_lines: pd.DataFrame, onset_ms: int, ctx: Context) -> list:
    """One timeline entry per event seen in the lines, earliest first.

    Location and component are those of the event's FIRST line in the item.
    """
    if len(window_lines) == 0:
        return []
    table = window_lines.groupby(S.COL_EVENT_ID, sort=False).agg(
        first_ms=("t_ms", "first"),                # lines are sorted, so first = earliest
        count=("t_ms", "size"),
        worst_rank=("level_rank", "max"),
        node=(S.COL_NODE, "first"),
        rack=(S.COL_RACK, "first"),
        midplane=(S.COL_MIDPLANE, "first"),
        component=(S.COL_COMPONENT, "first"),
    ).sort_values("first_ms", kind="stable")

    anomalous_lift = ctx.settings["anomalous_lift"]
    entries = []
    for eid, row in table.iterrows():
        eid = int(eid)
        level = level_name(int(row["worst_rank"]))
        severe = level in S.SEVERE_LEVELS
        lift = ctx.lifts.get(eid)                   # None when the event had too little TRAIN support
        unusual = severe or (lift is not None and lift >= anomalous_lift)
        entries.append({
            "event_id": eid,
            "event": ctx.events.get(eid, {}).get("text", f"event {eid}"),
            "first_seen": ms_to_text(row["first_ms"]),
            "minutes_from_start": minutes_between(onset_ms, int(row["first_ms"])),
            "node": str(row["node"]), "rack": str(row["rack"]),
            "midplane": str(row["midplane"]), "component": str(row["component"]),
            "level": level,
            "count": int(row["count"]),
            "severe": bool(severe),
            "lift": lift,
            "unusual": bool(unusual),
            "alert_category": ctx.alert_categories.get(eid),
            "_first_ms": int(row["first_ms"]),       # private, used for sorting, removed before saving
        })
    return entries


def pick_timeline(entries: list, root_event_id, max_events: int) -> list:
    """Keep at most max_events entries, shown earliest first.

    Which ones: the root cause event always, then unusual events, then the rest,
    each group in time order. Without this, the 15 slots fill up with routine
    events that happen to appear at the start of the 2 hour look back.
    """
    root = [e for e in entries if e["event_id"] == root_event_id]
    unusual = [e for e in entries if e["unusual"] and e["event_id"] != root_event_id]
    routine = [e for e in entries if not e["unusual"] and e["event_id"] != root_event_id]
    kept = (root + unusual + routine)[:max_events]
    return sorted(kept, key=lambda e: e["_first_ms"])


def public(entry: dict) -> dict:
    """Copy of an entry without the private keys (those starting with '_')."""
    return {k: v for k, v in entry.items() if not k.startswith("_")}


# ======================= (b) spread path and blast radius =======================

def spread_and_blast(onset_lines: pd.DataFrame) -> tuple:
    """Where did the trouble go, in which order, and how big did it get?

    Uses the severe lines from onset to end (lines without a location are skipped).
    If there are none, uses all located lines instead (blast_radius["based_on"] says which).
    """
    located = onset_lines[onset_lines[S.COL_MIDPLANE] != UNKNOWN_PLACE]
    severe = located[located["is_severe"]]
    if len(severe) > 0:
        chosen, based_on = severe, "severe_lines"
    else:
        chosen, based_on = located, "all_lines"

    # Spread path: each midplane with the time of its first line, in time order.
    first_per_midplane = (chosen.groupby(S.COL_MIDPLANE, observed=True)["t_ms"].min()
                          .sort_values(kind="stable"))
    spread_path = []
    if len(first_per_midplane) > 0:
        first_ms = int(first_per_midplane.iloc[0])
        for midplane, t in first_per_midplane.items():
            spread_path.append({"midplane": str(midplane),
                                "first_severe_at": ms_to_text(t),
                                "lag_minutes": minutes_between(first_ms, int(t))})

    nodes = distinct_text(chosen[S.COL_NODE])
    node_cards = {node_card_of(n) for n in nodes} - {None}
    racks = distinct_text(chosen[S.COL_RACK])
    midplanes = distinct_text(chosen[S.COL_MIDPLANE])
    blast_radius = {"racks": len(racks), "midplanes": len(midplanes),
                    "node_cards": len(node_cards), "nodes": len(nodes),
                    "rack_list": racks, "midplane_list": midplanes,
                    "based_on": based_on}
    return spread_path, blast_radius, based_on


# ======================= (d) root cause candidate =======================

def first_affected_midplane(spread_path, based_on, fallback, ctx: Context):
    """Midplane of the first severe line at or after onset, else the fallback (if it is a real midplane)."""
    if based_on == "severe_lines" and spread_path:
        return spread_path[0]["midplane"]
    if fallback in ctx.midplanes:              # "system-wide" and "unknown" are not midplanes
        return fallback
    return None


def confidence_of(lift, minutes_before_onset: float, lookback_minutes: int) -> float:
    """0 to 1: higher when the event is a strong precursor (lift) and appeared early."""
    lift_score = 0.0
    if lift is not None and lift > 1:
        lift_score = min(1.0, math.log(lift) / math.log(FULL_SCORE_LIFT))
    earliness_score = min(1.0, max(0.0, minutes_before_onset / lookback_minutes))
    return round(LIFT_WEIGHT * lift_score + EARLINESS_WEIGHT * earliness_score, 2)


def explain_root_cause(entry, midplane, minutes_before_onset) -> str:
    """One plain English sentence about why this event is the candidate."""
    if minutes_before_onset > 0:
        when = f"{minutes_before_onset:g} minutes before the onset"
    elif minutes_before_onset == 0:
        when = "right at the onset"
    else:
        when = f"{-minutes_before_onset:g} minutes after the onset"
    if entry["lift"] is not None:
        strength = f"it is {entry['lift']:.1f} times more common before past incidents than in normal time"
    else:
        strength = "it was too rare before past incidents to measure a lift"
    return (f"Event {entry['event_id']} ({entry['event']}) was the earliest unusual event at {midplane}, "
            f"first seen there {when} with worst level {entry['level']}, and {strength}; "
            f"this is a candidate, not a proven cause.")


def find_root_cause(window_lines, midplane, entries, onset_ms, ctx: Context):
    """Earliest unusual event seen AT the first affected midplane (look back start to end)."""
    if midplane is None or len(window_lines) == 0:
        return None
    by_event = {e["event_id"]: e for e in entries}
    at_midplane = window_lines[window_lines[S.COL_MIDPLANE] == midplane]
    first_seen_here = (at_midplane.groupby(S.COL_EVENT_ID, sort=False)["t_ms"].first()
                       .sort_values(kind="stable"))
    for eid, first_ms in first_seen_here.items():
        entry = by_event.get(int(eid))
        if entry is None or not entry["unusual"]:
            continue
        minutes_before = minutes_between(int(first_ms), onset_ms)
        return {"event_id": entry["event_id"], "event": entry["event"], "midplane": midplane,
                "first_seen": ms_to_text(first_ms),           # first time AT this midplane
                "minutes_before_onset": minutes_before,
                "lift": entry["lift"],
                "confidence": confidence_of(entry["lift"], minutes_before,
                                            ctx.settings["lookback_minutes"]),
                "label": "candidate",
                "why": explain_root_cause(entry, midplane, minutes_before)}
    return None


# ======================= (e) evidence graph =======================

def build_graph(item_id, timeline, root, max_events) -> dict:
    """Small directed graph: events in time order, each linked to the midplane where it appeared.

    Edge event_i -> event_(i+1) (relation 'preceded_by'): event_i came first, lag in minutes.
    Edge event -> midplane (relation 'occurred_at'): where the event's first line was.
    """
    shown = timeline[:max_events]
    root_id = root["event_id"] if root else None
    if root_id is not None and all(e["event_id"] != root_id for e in shown):
        # Make sure the root cause candidate is in the picture.
        root_entry = [e for e in timeline if e["event_id"] == root_id]
        shown = sorted(shown[:max_events - 1] + root_entry, key=lambda e: e["_first_ms"])

    graph = nx.DiGraph(item_id=item_id)
    for e in shown:
        graph.add_node(f"event:{e['event_id']}", kind="event", label=e["event"],
                       event_id=e["event_id"], first_seen=e["first_seen"], level=e["level"],
                       unusual=e["unusual"], root_cause=(e["event_id"] == root_id))
        if e["midplane"] != UNKNOWN_PLACE:      # no location node for lines without a location
            loc = f"loc:{e['midplane']}"
            graph.add_node(loc, kind="location", label=e["midplane"])
            graph.add_edge(f"event:{e['event_id']}", loc, relation="occurred_at")

    for earlier, later in zip(shown, shown[1:]):
        graph.add_edge(f"event:{earlier['event_id']}", f"event:{later['event_id']}",
                       relation="preceded_by",
                       lag_minutes=minutes_between(earlier["_first_ms"], later["_first_ms"]))
    return nx.node_link_data(graph, edges="links")


# ======================= one item = one incident or one anomaly =======================

def incident_items(incidents: pd.DataFrame) -> list:
    """Turn incidents.parquet rows into the common 'item' form."""
    items = []
    for inc in incidents.itertuples():
        items.append({"id": inc.incident_id, "kind": "incident",
                      "onset_ms": to_ms(inc.start), "end_ms": to_ms(inc.end),
                      "end_inclusive": True,           # end = the last alert line itself
                      "fallback_midplane": inc.first_midplane,
                      "extra": {"category": inc.category, "top_alert_type": inc.top_alert_type}})
    return items


def anomaly_items(findings: list) -> list:
    """Turn confirmed and downgraded Day 1 anomalies into the common 'item' form."""
    items = []
    for f in findings:
        if f["verdict"] not in (S.CONFIRMED, S.DOWNGRADED):
            continue
        items.append({"id": f["anomaly_id"], "kind": "anomaly",
                      "onset_ms": to_ms(f["window_start"]), "end_ms": to_ms(f["window_end"]),
                      "end_inclusive": False,          # window_end is where the last window stops
                      "fallback_midplane": f["scope"],
                      "extra": {"verdict": f["verdict"], "scope": f["scope"]}})
    return sorted(items, key=lambda it: it["id"])


def correlate_item(item: dict, ctx: Context) -> tuple:
    """Build the correlations entry and the evidence graph for one incident or anomaly."""
    settings = ctx.settings
    onset, end = item["onset_ms"], item["end_ms"]
    lookback_start = onset - settings["lookback_minutes"] * MS_PER_MINUTE

    # (a) every event from the look back start to the end
    window_lines = slice_lines(ctx, lookback_start, end, item["end_inclusive"])
    entries = event_entries(window_lines, onset, ctx)

    # (b) spread and blast radius, onset to end only
    onset_lines = slice_lines(ctx, onset, end, item["end_inclusive"])
    spread_path, blast_radius, based_on = spread_and_blast(onset_lines)

    # (d) root cause candidate
    midplane = first_affected_midplane(spread_path, based_on, item["fallback_midplane"], ctx)
    root = find_root_cause(window_lines, midplane, entries, onset, ctx)

    timeline = pick_timeline(entries, root["event_id"] if root else None,
                             settings["timeline_max_events"])
    # (e) evidence graph
    graph = build_graph(item["id"], timeline, root, settings["graph_max_events"])

    # (f) the record, in the order of the data contract
    record = {"id": item["id"], "kind": item["kind"],
              "start": ms_to_text(onset), "end": ms_to_text(end),
              "lookback_start": ms_to_text(lookback_start)}
    record.update(item["extra"])
    record["timeline"] = [public(e) for e in timeline]
    record["spread_path"] = spread_path
    record["blast_radius"] = blast_radius
    record["root_cause_candidate"] = root
    return record, graph


# ======================= main =======================

def summarise(records: dict, precursors: dict, started: float) -> dict:
    """Short summary for the UI and the run log."""
    incident_recs = [r for r in records.values() if r["kind"] == "incident"]
    anomaly_recs = [r for r in records.values() if r["kind"] == "anomaly"]
    with_root = [r for r in records.values() if r["root_cause_candidate"]]
    inc_roots = [r["root_cause_candidate"] for r in incident_recs if r["root_cause_candidate"]]

    def median(values):
        return round(float(np.median(values)), 1) if values else None

    return {"agent": "detective",
            "items": len(records),
            "incidents": len(incident_recs),
            "anomalies": len(anomaly_recs),
            "precursors_kept": len(precursors["top"]),
            "events_with_lift": len(precursors["all_lifts"]),
            "root_causes_found": len(with_root),
            "incident_root_cause_share": round(len(inc_roots) / max(len(incident_recs), 1), 3),
            "median_root_cause_minutes_before_onset": median([r["minutes_before_onset"] for r in inc_roots]),
            "median_incident_blast_midplanes": median([r["blast_radius"]["midplanes"] for r in incident_recs]),
            "median_incident_blast_nodes": median([r["blast_radius"]["nodes"] for r in incident_recs]),
            "seconds": round(time.time() - started, 1)}


def run_detective(cfg=None) -> dict:
    """Run the whole Detective: precursors, then one correlation record and graph per item."""
    cfg = cfg or load_config()
    started = time.time()
    bounds = time_split(cfg)

    lines, times = load_lines(cfg)
    events = load_events(cfg)
    incidents = pd.read_parquet(cfg["paths"]["incidents"])
    findings = read_json(cfg["paths"]["verified"])["findings"]
    log.info(f"Loaded {len(lines):,} lines, {len(incidents)} incidents, {len(findings)} anomalies "
             f"({time.time() - started:.1f}s)")

    # (c) precursors first: the timelines need the lifts.
    precursors, lifts, alert_categories = mine_precursors(cfg, bounds, lines, times, incidents, events)
    write_json(precursors, cfg["paths"]["precursors"])
    h = precursors["honesty_check"]
    log.info(f"Precursors: {len(lifts)} events with enough support, top {len(precursors['top'])} kept. "
             f"Honesty: {h['n_top_mostly_severe']} mostly severe, {h['n_top_mostly_alert_lines']} mostly alert, "
             f"activity lift {h['activity_lift']}, "
             f"{h['n_top_still_unusual_on_active_windows']} still unusual on active windows only "
             f"({time.time() - started:.1f}s)")

    ctx = Context(lines=lines, times=times, events=events, lifts=lifts,
                  alert_categories=alert_categories,
                  midplanes=set(lines[S.COL_MIDPLANE].cat.categories) - {UNKNOWN_PLACE},
                  settings=cfg["detective"])

    items = incident_items(incidents) + anomaly_items(findings)
    records, graphs = {}, {}
    for number, item in enumerate(items, start=1):
        records[item["id"]], graphs[item["id"]] = correlate_item(item, ctx)
        if number % PROGRESS_EVERY == 0:
            log.info(f"  {number}/{len(items)} items done ({time.time() - started:.1f}s)")

    split_text = {k: v.strftime(TIME_FORMAT) for k, v in bounds.items()}
    correlations = {"generated_at": datetime.now().strftime(TIME_FORMAT),
                    "split": split_text, "items": records}
    write_json(correlations, cfg["paths"]["correlations"])
    write_json(graphs, cfg["paths"]["evidence_graphs"])

    summary = summarise(records, precursors, started)
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_detective()
