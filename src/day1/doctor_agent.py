# src/day1/doctor_agent.py
# Agent 2: the DOCTOR (pathologist).
# Looks at the 5 minute feature windows and flags the abnormal ones using two detectors:
#   1) Rolling robust z score: is this window far above the recent ACTIVE windows?
#      (uses only past data, so it could run live)
#   2) Isolation Forest: is the COMBINATION of features unusual?
#      (fit on the whole history, so it is a retrospective detector; the Day 2
#       forecaster uses a strict time split)
# Neighbouring flagged windows are merged into one anomaly episode.
# The Doctor never sees BGL labels. Labels are only used later to score it.
#
# Why "active" windows only: BGL is silent most of the time. If silent windows are part
# of "normal", normal is 0 lines, and every small burst gets a huge z score. That made the
# old Doctor flag 17% of all windows. Silent windows are missing data, not normal behaviour.

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.schemas import Finding
from src.day1.features import FEATURE_COLS

log = get_logger("doctor")


def warmup_windows(cfg) -> int:
    """How many windows the warm up period covers (24 hours = 288 windows of 5 minutes)."""
    return int(cfg["doctor"]["warmup_hours"] * 60 / cfg["features"]["window_minutes"])


def mad(values: np.ndarray) -> float:
    """Median absolute deviation: a spread measure that one huge spike cannot distort."""
    return np.median(np.abs(values - np.median(values)))


def rolling_zscores(feat: pd.DataFrame, floors: dict, n_base: int, min_base: int):
    """Robust z score of each feature against the previous n_base ACTIVE windows.

    Returns two tables with one row per window: the z scores and the baseline medians.
    Silent windows (no logs) get no z score (NaN), because nothing in them can be high.
    """
    active = feat[feat["n_lines"] > 0]                 # only windows that have at least one log line
    z = pd.DataFrame(index=active.index)
    med = pd.DataFrame(index=active.index)
    for col, floor in floors.items():
        past = active[col].shift(1)                    # shift so the current window is NOT in its own baseline
        roll = past.rolling(n_base, min_periods=min_base)
        median = roll.median()
        spread = roll.apply(mad, raw=True)
        scale = np.maximum(1.4826 * spread, floor)     # 1.4826 makes MAD comparable to a standard deviation
        z[col] = (active[col] - median) / scale
        med[col] = median
    # Put the silent windows back, so the tables line up with feat again.
    return z.reindex(feat.index), med.reindex(feat.index)


def run_doctor(cfg=None) -> dict:
    cfg = cfg or load_config()
    dcfg = cfg["doctor"]
    start = time.time()
    minutes = cfg["features"]["window_minutes"]

    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    active = feat["n_lines"] > 0

    # ---- Detector 1: rolling robust z score against recent active windows ----
    z, med = rolling_zscores(feat, dcfg["zscore_floors"],
                             dcfg["baseline_active_windows"], dcfg["min_baseline_windows"])
    z_max = z.max(axis=1).fillna(0)                    # worst feature in each window
    flag_z = z_max > dcfg["z_threshold"]

    # ---- Detector 2: Isolation Forest, fit on active windows only ----
    X = np.log1p(feat.loc[active, FEATURE_COLS])       # log tames the huge spikes
    forest = IsolationForest(n_estimators=dcfg["n_estimators"],
                             contamination=dcfg["contamination"],
                             random_state=dcfg["random_seed"])
    flag_if = pd.Series(False, index=feat.index)       # silent windows are never flagged
    flag_if.loc[X.index] = forest.fit_predict(X) == -1
    iso_score = pd.Series(0.0, index=feat.index)       # higher = stranger, 0 for silent windows
    iso_score.loc[X.index] = -forest.score_samples(X)

    # ---- Combine ----
    flagged = flag_z | flag_if
    flagged.iloc[:warmup_windows(cfg)] = False         # first 24h has no history yet, ignore it
    # Fill a single window gap, so one quiet window does not split an episode in two.
    member = flagged | (flagged.shift(1, fill_value=False) & flagged.shift(-1, fill_value=False))
    # One score per window: average rank of the two detectors (0 to 1).
    score = 0.5 * z_max.rank(pct=True) + 0.5 * iso_score.rank(pct=True)

    # ---- Group consecutive flagged windows into episodes ----
    run_id = (member != member.shift()).cumsum()
    findings = []
    for _, windows in run_id[member].groupby(run_id[member]):
        idx = windows.index
        peak = score.loc[idx].idxmax()                 # the worst window of the episode

        detectors = []
        if flag_z.loc[idx].any():
            detectors.append("zscore")
        if flag_if.loc[idx].any():
            detectors.append("iforest")

        # Plain words reasons, taken from the peak window.
        reasons = []
        for col, val in z.loc[peak].sort_values(ascending=False).head(3).items():
            if val > dcfg["z_threshold"]:
                reasons.append(f"{col} = {feat.loc[peak, col]:g} vs normal {med.loc[peak, col]:g} "
                               f"(robust z {val:.1f})")
        if flag_if.loc[peak]:
            reasons.append("unusual combination of features (isolation forest)")
        if not reasons:
            reasons.append("flagged next to the peak window of this episode")

        # Where: one midplane if it dominates the peak window, otherwise system wide.
        mp, share = feat.loc[peak, "top_midplane"], feat.loc[peak, "top_midplane_share"]
        scope = mp if (share >= 0.5 and mp != "none") else "system-wide"

        findings.append(Finding(
            window_start=str(idx[0]),
            window_end=str(idx[-1] + pd.Timedelta(minutes=minutes)),
            scope=scope,
            score=round(float(score.loc[idx].max()), 4),
            detectors=detectors,
            reasons=reasons,
            peak_window=str(peak),
        ))

    findings.sort(key=lambda f: -f.score)
    with open(cfg["paths"]["candidates"], "w", encoding="utf-8") as f:
        json.dump([x.to_dict() for x in findings], f, indent=2)

    summary = {"agent": "doctor", "windows": int(len(feat)),
               "windows_flagged": int(member.sum()), "candidates": len(findings),
               "seconds": round(time.time() - start, 1)}
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_doctor()
