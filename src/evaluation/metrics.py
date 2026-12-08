# src/evaluation/metrics.py
# Scores the Doctor and the Skeptic against the BGL labels.
# This is the ONLY place the labels are used, and only to grade, never to train.
# group_incidents() is reused on Day 2 to define incidents.

import json

import pandas as pd

from src.common.config import load_config
from src.common.logger import get_logger
from src.day1.doctor_agent import warmup_windows

log = get_logger("metrics")


def group_incidents(has_alert: pd.Series, gap_minutes: int):
    """Group windows that have alerts into incidents. Returns a list of (start, end) times."""
    times = has_alert[has_alert].index
    if len(times) == 0:
        return []
    gap = pd.Timedelta(minutes=gap_minutes)
    incidents = []
    start = prev = times[0]
    for t in times[1:]:
        if t - prev > gap:          # long quiet gap, so a new incident starts here
            incidents.append((start, prev))
            start = t
        prev = t
    incidents.append((start, prev))
    return incidents


def flagged_mask(findings, index, minutes) -> pd.Series:
    """True for every window that falls inside any of the given anomalies."""
    mask = pd.Series(False, index=index)
    for f in findings:
        s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
        mask.loc[s: e - pd.Timedelta(minutes=minutes)] = True
    return mask


def evaluate(name, findings, feat, minutes, warmup, incidents) -> dict:
    """Score one set of anomalies against the labels."""
    gt = feat["gt_has_alert"]
    mask = flagged_mask(findings, feat.index, minutes)
    after = feat.index[warmup:]                          # skip the first 24h (no baseline yet)

    tp = int((mask & gt)[after].sum())
    flagged = int(mask[after].sum())
    gt_total = int(gt[after].sum())

    # Episode level: how many anomalies overlap a real alert at all?
    real = 0
    for f in findings:
        s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
        real += int(gt.loc[s: e - pd.Timedelta(minutes=minutes)].any())

    # Incident level: how many real incidents were caught while they were happening?
    hit = sum(int(mask.loc[s:e].any()) for s, e in incidents)

    return {
        "name": name,
        "episodes": len(findings),
        "false_episodes": len(findings) - real,
        "episode_precision": round(real / len(findings), 3) if findings else 0.0,
        "window_precision": round(tp / flagged, 3) if flagged else 0.0,
        "window_recall": round(tp / gt_total, 3) if gt_total else 0.0,
        "incident_recall": round(hit / len(incidents), 3) if incidents else 0.0,
    }


def evaluate_test_range(cfg, findings, feat, minutes, sets) -> dict:
    """The same scores, but only on the last 20% of time (the TEST range).

    The Day 1 settings were chosen while looking at scores on the whole log, so the
    whole log numbers are a little optimistic. The test range is the honest number,
    because Day 2 never tunes anything on it.
    """
    from src.common.timesplit import time_split   # imported here to keep Day 1 imports light
    test_start = time_split(cfg)["val_end"]
    test_feat = feat.loc[test_start:]
    test_incidents = group_incidents(test_feat["gt_has_alert"], cfg["incidents"]["gap_minutes"])

    def in_test(items):
        return [f for f in items if pd.Timestamp(f["window_start"]) >= test_start]

    rows = [evaluate(name, in_test(items), test_feat, minutes, 0, test_incidents) for name, items in sets]
    n_flagged = int(flagged_mask(in_test(findings), test_feat.index, minutes).sum())
    return {"from": str(test_start), "real_incidents": len(test_incidents),
            "windows_flagged_share": round(n_flagged / len(test_feat), 4), "rows": rows}


def run_validation(cfg=None) -> dict:
    cfg = cfg or load_config()
    minutes = cfg["features"]["window_minutes"]
    warmup = warmup_windows(cfg)

    with open(cfg["paths"]["verified"], "r", encoding="utf-8") as f:
        findings = json.load(f)["findings"]
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")

    incidents = group_incidents(feat["gt_has_alert"].iloc[warmup:], cfg["incidents"]["gap_minutes"])
    # Share of ALL windows the Doctor flagged (the noise level an engineer would see).
    n_flagged = int(flagged_mask(findings, feat.index, minutes).sum())

    sets = [
        ("Doctor (all flagged)", findings),
        ("Skeptic: confirmed + downgraded", [f for f in findings if f["verdict"] in ("confirmed", "downgraded")]),
        ("Skeptic: confirmed only", [f for f in findings if f["verdict"] == "confirmed"]),
    ]
    rows = [evaluate(n, s, feat, minutes, warmup, incidents) for n, s in sets]

    doctor_false, confirmed_false = rows[0]["false_episodes"], rows[2]["false_episodes"]
    confirmed = rows[2]["episodes"]
    result = {
        "real_incidents": len(incidents),
        "alert_windows": int(feat["gt_has_alert"].iloc[warmup:].sum()),
        "windows": int(len(feat)),
        "windows_flagged": n_flagged,
        "windows_flagged_share": round(n_flagged / len(feat), 4),
        "rows": rows,
        "false_alarm_reduction": round((doctor_false - confirmed_false) / doctor_false, 3) if doctor_false else 0.0,
        "lines_per_confirmed_anomaly": int(feat["n_lines"].sum() / confirmed) if confirmed else 0,
        "test_range": evaluate_test_range(cfg, findings, feat, minutes, sets),
    }
    with open(cfg["paths"]["validation"], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    for r in rows:
        log.info(r)
    for r in result["test_range"]["rows"]:
        log.info(f"TEST range only: {r}")
    log.info(f"false alarms removed by the Skeptic: {result['false_alarm_reduction']:.0%}")
    result["agent"] = "validation"
    return result


if __name__ == "__main__":
    run_validation()
