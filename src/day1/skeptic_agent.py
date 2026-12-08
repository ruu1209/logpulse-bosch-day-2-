# src/day1/skeptic_agent.py
# Agent 3: the SKEPTIC ("are you sure?").
# Takes every anomaly the Doctor flagged and tries to knock it down with 4 checks:
#   1) Persistence : did it last long enough, or was it a one window blip?
#                    (a single window with many severe lines is a burst, not a blip)
#   2) Agreement   : did BOTH detectors (z score and isolation forest) flag it?
#   3) Daily rhythm: is it really above normal for THIS time of day?
#   4) Noise       : is it just a routine, low severity message flooding in?
# Verdict: confirmed (3 of the 3 scoring checks pass), downgraded (2 pass), rejected (0 or 1 pass,
# or the noise check fails). Every verdict comes with its reasons.
# All thresholds live in the skeptic section of config/config.yaml.

import json
import time
from collections import Counter

import pandas as pd

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.schemas import Finding, CONFIRMED, DOWNGRADED, REJECTED, anomaly_id

log = get_logger("skeptic")


def tag(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def run_skeptic(cfg=None) -> dict:
    cfg = cfg or load_config()
    scfg = cfg["skeptic"]
    minutes = cfg["features"]["window_minutes"]
    started = time.time()

    # Load what the Doctor flagged, the window features, and the event catalog.
    with open(cfg["paths"]["candidates"], "r", encoding="utf-8") as f:
        candidates = [Finding(**c) for c in json.load(f)]
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    feat["hour"] = feat.index.hour                     # hour of day, for the daily rhythm check
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    severe_share = {e["event_id"]: e["severe_share"] for e in catalog["events"]}

    for c in candidates:
        start, end = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        peak = pd.Timestamp(c.peak_window)
        episode = feat.loc[start: end - pd.Timedelta(minutes=minutes)]
        row = feat.loc[peak]
        notes = []

        # Check 1: persistence. Long enough, OR one short but heavy burst of severe lines.
        n_win = len(episode)
        peak_severe = int(episode["n_severe"].max())    # most severe lines in any one window
        long_enough = n_win >= scfg["persistence_windows"]
        heavy_burst = peak_severe >= scfg["single_window_min_severe"]
        persistent = long_enough or heavy_burst
        notes.append(f"{tag(persistent)} persistence: lasted {n_win} window(s) "
                     f"({n_win * minutes} min), needs {scfg['persistence_windows']}, "
                     f"or one window with {scfg['single_window_min_severe']}+ severe lines "
                     f"(peak had {peak_severe})")

        # Check 2: both detectors agree
        agree = len(set(c.detectors)) == 2
        notes.append(f"{tag(agree)} agreement: flagged by {' + '.join(c.detectors)}")

        # Check 3: above normal for this time of day (compare with the same hour on every day)
        same_hour = feat[feat["hour"] == peak.hour]
        pct = max((same_hour[col] < row[col]).mean() for col in ("n_lines", "n_severe"))
        beyond_rhythm = pct >= scfg["daily_rhythm_percentile"]
        notes.append(f"{tag(beyond_rhythm)} daily rhythm: bigger than {pct:.0%} of windows "
                     f"at {peak.hour:02d}:00, needs {scfg['daily_rhythm_percentile']:.0%}")

        # Check 4: noise. One routine event flooding the window with almost no severe lines.
        # A window that still holds severe lines is never called noise: a flood of 4,000
        # routine lines once hid 54 FATAL alert lines by pushing the severe rate down to 1%.
        top_share = float(row["top_event_share"])
        top_sev = severe_share.get(int(row["top_event"]), 1.0)
        noisy = (top_share >= scfg["noisy_template_share"]
                 and top_sev < scfg["routine_event_severe_share"]
                 and row["severe_rate"] < scfg["routine_window_severe_rate"]
                 and row["n_severe"] < scfg["noise_min_severe_to_keep"])
        notes.append(f"{tag(not noisy)} noise: top event is {top_share:.0%} of the window, "
                     f"only {top_sev:.0%} of that event is severe, "
                     f"window has {int(row['n_severe'])} severe line(s)")

        # Extra context (not scored)
        notes.append(f"INFO severe lines in the whole episode: {int(episode['n_severe'].sum())}; "
                     f"scope: {c.scope}")

        # Verdict
        passes = int(persistent) + int(agree) + int(beyond_rhythm)
        if noisy:
            c.verdict = REJECTED
        elif passes == 3:
            c.verdict = CONFIRMED
        elif passes == 2:
            c.verdict = DOWNGRADED
        else:
            c.verdict = REJECTED
        c.skeptic_notes = notes

    # Give every anomaly a stable id in time order (ANOM-0001 is the earliest).
    # Day 2 agents, the Advisor and the dashboard all refer to anomalies by this id.
    for number, c in enumerate(sorted(candidates, key=lambda x: x.window_start), start=1):
        c.anomaly_id = anomaly_id(number)

    counts = Counter(c.verdict for c in candidates)
    summary = {"candidates": len(candidates),
               "confirmed": counts[CONFIRMED],
               "downgraded": counts[DOWNGRADED],
               "rejected": counts[REJECTED]}
    with open(cfg["paths"]["verified"], "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "findings": [c.to_dict() for c in candidates]}, f, indent=2)

    result = {"agent": "skeptic", **summary, "seconds": round(time.time() - started, 1)}
    log.info(f"{summary['candidates']} candidates -> {summary['confirmed']} confirmed, "
             f"{summary['downgraded']} downgraded, {summary['rejected']} rejected")
    return result


if __name__ == "__main__":
    run_skeptic()
