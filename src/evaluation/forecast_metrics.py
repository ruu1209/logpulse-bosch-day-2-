# src/evaluation/forecast_metrics.py
# How we grade an early warning system, written so a person on call would agree with it.
#
# The rules (the same for our model and for both baselines):
#   * A model gives a score to every 5 minute window. A window "fires an alert" when its
#     score is above a threshold.
#   * After an alert fires, the next alerts are silenced for `cooldown` minutes (one page,
#     then quiet), so a slow build up does not page the engineer twelve times.
#   * The threshold is chosen on the VALIDATION range so that the number of alerts per day
#     matches the alert budget (1, 3 or 5 per day). It is never tuned on the TEST range.
#   * An incident counts as WARNED if an alert fired within `horizon` minutes BEFORE its onset.
#     Lead time = onset time minus the moment the alert fired (the end of its window),
#     measured from the FIRST alert, so it is never negative.
#   * Every other alert is a FALSE ALARM.
#   * Windows inside an ongoing incident never fire and are never scored: predicting an
#     incident that is already happening is not useful.

import numpy as np
import pandas as pd


def fire_alerts(scores: np.ndarray, eligible: np.ndarray, threshold: float,
                cooldown_windows: int) -> np.ndarray:
    """Return True for each window where an alert fires (score high, not in cooldown)."""
    alerts = np.zeros(len(scores), dtype=bool)
    next_allowed = 0                                   # first window allowed to fire again
    candidates = np.where(eligible & (scores >= threshold))[0]
    for i in candidates:                               # walk forward in time
        if i >= next_allowed:
            alerts[i] = True
            next_allowed = i + cooldown_windows        # silence the next windows
    return alerts


def alerts_per_day(alerts: np.ndarray, n_days: float) -> float:
    return float(alerts.sum() / n_days) if n_days > 0 else 0.0


def choose_threshold(scores, eligible, budget_per_day, cooldown_windows, n_days) -> float:
    """Lowest threshold whose alerts per day stay within the budget (searched on validation)."""
    pool = np.unique(scores[eligible])
    if len(pool) == 0:
        return float("inf")
    # Try thresholds from many quantiles of the scores, from high to low.
    candidates = np.unique(np.quantile(pool, np.linspace(0.5, 1.0, 401)))[::-1]
    best = float(candidates[0])
    for thr in candidates:
        fired = fire_alerts(scores, eligible, thr, cooldown_windows)
        if alerts_per_day(fired, n_days) <= budget_per_day:
            best = float(thr)                          # still within budget, try lower
        else:
            break                                      # too many alerts, stop
    return best


def score_alerts(alerts: np.ndarray, windows: pd.DatetimeIndex, onsets: pd.Series,
                 window_minutes: int, horizon_minutes: int, n_days: float) -> dict:
    """Grade a set of alerts against the real incident onsets.

    windows: start time of each window (same order as alerts)
    onsets : onset time of each incident to grade (Series indexed by incident id)
    """
    fired_at = windows[alerts] + pd.Timedelta(minutes=window_minutes)   # alert time = end of window
    horizon = pd.Timedelta(minutes=horizon_minutes)
    fired_sorted = np.sort(fired_at.to_numpy())

    warned, leads = {}, []
    for inc_id, onset in onsets.items():
        # First alert in the period [onset - horizon, onset]
        lo = np.searchsorted(fired_sorted, (onset - horizon).to_datetime64(), side="left")
        hi = np.searchsorted(fired_sorted, onset.to_datetime64(), side="right")
        if hi > lo:
            lead = (onset - pd.Timestamp(fired_sorted[lo])).total_seconds() / 60
            warned[inc_id] = round(lead, 1)
            leads.append(lead)
        else:
            warned[inc_id] = None

    # An alert is useful if an onset follows within the horizon; otherwise it is a false alarm.
    onset_sorted = np.sort(onsets.to_numpy())
    useful = 0
    for t in fired_sorted:
        k = np.searchsorted(onset_sorted, t, side="left")
        if k < len(onset_sorted) and onset_sorted[k] - t <= horizon.to_timedelta64():
            useful += 1
    false_alarms = len(fired_sorted) - useful

    leads = np.array(leads)
    return {
        "incidents": int(len(onsets)),
        "warned": int(len(leads)),
        "recall": round(len(leads) / len(onsets), 3) if len(onsets) else 0.0,
        "median_lead_minutes": round(float(np.median(leads)), 1) if len(leads) else None,
        "lead_q1": round(float(np.quantile(leads, 0.25)), 1) if len(leads) else None,
        "lead_q3": round(float(np.quantile(leads, 0.75)), 1) if len(leads) else None,
        "alerts": int(len(fired_sorted)),
        "alerts_per_day": round(len(fired_sorted) / n_days, 2) if n_days else 0.0,
        "false_alarms": int(false_alarms),
        "false_alarms_per_day": round(false_alarms / n_days, 2) if n_days else 0.0,
        "alert_precision": round(useful / len(fired_sorted), 3) if len(fired_sorted) else 0.0,
        "per_incident_lead": warned,                   # incident id -> lead minutes or None
    }


def _prepare(predictions: pd.DataFrame, split: dict, horizon_minutes: int, window_minutes: int) -> dict:
    """The pieces both functions below need: windows, scores, which windows may fire, the two ranges."""
    train_end, val_end, end = (pd.Timestamp(split[k]) for k in ("train_end", "val_end", "end"))
    df = predictions.sort_values("window")
    windows = pd.DatetimeIndex(df["window"])
    # Usable windows: not inside an incident, and the whole horizon is inside the data.
    # (Same rule as the Forecaster's grading, so the alerts here are exactly the graded alerts.)
    label_known = (windows + pd.Timedelta(minutes=horizon_minutes)) <= end
    return {"windows": windows, "val_end": val_end,
            "scores": df[f"prob_{horizon_minutes}"].to_numpy(),
            "eligible": ~df["gt_in_incident"].to_numpy(dtype=bool) & np.asarray(label_known),
            "is_val": np.asarray((windows >= train_end) & (windows < val_end)),
            "is_test": np.asarray(windows >= val_end),
            "cooldown": max(1, horizon_minutes // window_minutes),
            "val_days": (val_end - train_end).total_seconds() / 86400,
            "test_days": (end - val_end).total_seconds() / 86400}


def evaluate_budget(predictions: pd.DataFrame, onsets: pd.Series, split: dict, budget_per_day: float,
                    horizon_minutes: int, window_minutes: int) -> dict:
    """Grade the saved forecasts at ANY alert budget (used by the dashboard's budget slider).

    Same rules as the Forecaster: threshold chosen on the validation range, used once on the test range.
    predictions: predictions.parquet (window, split, prob_<H>, gt_in_incident)
    onsets     : incident onset times, indexed by incident id
    split      : forecast_eval.json "split" (train_end, val_end, end as text)
    """
    d = _prepare(predictions, split, horizon_minutes, window_minutes)
    val, test = d["is_val"], d["is_test"]
    thr = choose_threshold(d["scores"][val], d["eligible"][val], budget_per_day, d["cooldown"], d["val_days"])
    alerts = fire_alerts(d["scores"][test], d["eligible"][test], thr, d["cooldown"])
    result = score_alerts(alerts, d["windows"][test], onsets[onsets >= d["val_end"]], window_minutes,
                          horizon_minutes, d["test_days"])
    result["threshold"] = round(float(thr), 5)
    result["alert_times"] = d["windows"][test][alerts] + pd.Timedelta(minutes=window_minutes)
    return result


def alert_windows(predictions: pd.DataFrame, split: dict, threshold: float, horizon_minutes: int,
                  window_minutes: int) -> pd.DatetimeIndex:
    """Start times of the windows where an alert FIRES at this threshold (validation and test ranges,
    each fired on its own, exactly like the grading). These are the alerts an engineer would get."""
    d = _prepare(predictions, split, horizon_minutes, window_minutes)
    fired = []
    for part in (d["is_val"], d["is_test"]):
        alerts = fire_alerts(d["scores"][part], d["eligible"][part], threshold, d["cooldown"])
        fired.append(d["windows"][part][alerts])
    return fired[0].append(fired[1])
