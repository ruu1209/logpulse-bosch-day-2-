# src/day2/forecaster_agent.py
# Agent: the FORECASTER. Answers one question for every 5 minute window:
#   "Will a NEW incident start within the next H minutes?"   (H = 30 and 60, see config)
#
# How it works, in plain words:
#   1. Build features for each window from the PAST only (this window and the hours before it):
#      volumes, severe lines, new event types, precursor events found by the Detective,
#      the busiest midplane, the Doctor's anomaly score, the Skeptic's last verdict,
#      time since the last FATAL line, hour of day.
#   2. Target = 1 if an incident ONSET happens within H minutes after the window ends.
#      Windows inside an ongoing incident are left out: warning about an incident that is
#      already happening is useless.
#   3. Strict time split (never random): first 60% of time trains the model, the next 20%
#      (validation) calibrates the probabilities and picks the alert thresholds, the last
#      20% (test) is used ONCE for the final numbers.
#   4. Model: gradient boosted trees (sklearn HistGradientBoostingClassifier) with class
#      weights, because only a few windows come right before an onset.
#   5. Risk levels: High = what fits the alert budget (default 3 alerts per day),
#      Medium = the next band (3 x budget), Low = the rest. Chosen on validation only.
#   6. Every prediction stores its probability, level, 3 plain English reasons, the numbers
#      behind them, and (for High) a time to failure ESTIMATE.
#   7. Compared with two simple baselines at the same alert budget:
#      "severe lines in the last 30 minutes" and "an incident happened in the last 6 hours".
#
# LABELS: this is the only agent trained on the BGL labels, and only on the TRAIN range.
# No label is ever a model INPUT (the "time since last FATAL line" feature uses log levels,
# not labels). The "recent incident" baseline uses labels because that is what it means.

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S
from src.common.storage import read_json, write_json, write_parquet
from src.common.timesplit import time_split, describe
from src.day1.doctor_agent import rolling_zscores, warmup_windows
from src.evaluation import forecast_metrics as FM

log = get_logger("forecaster")

# Day 1 window features used as they are (the current window).
BASE_COLS = ["n_lines", "n_severe", "severe_rate", "n_warning", "n_events", "n_new_events",
             "event_entropy", "top_event_share", "n_midplanes", "top_midplane_share", "n_nodes"]
ROLL_SUM_COLS = ["n_lines", "n_severe", "n_warning", "n_new_events"]   # summed over the past
ROLL_MAX_COLS = ["n_lines", "n_severe"]                                # peak over the past
FATAL_LEVELS = ["FATAL", "FAILURE"]   # the two worst log levels
MAX_GAP_MINUTES = 7 * 24 * 60         # "time since last FATAL line" is capped at one week
TOP_REASON_FEATURES = 15              # reasons are picked from the 15 most important features
FAR_ABOVE_NORMAL = 0.90               # "far above normal" = higher than 90% of training windows

# Plain English names, so reasons read like a sentence.
BASE_TEXT = {
    "n_lines": "log lines", "n_severe": "severe lines", "severe_rate": "share of severe lines",
    "n_warning": "warning lines", "n_events": "different event types",
    "n_new_events": "never seen event types", "event_entropy": "mix of event types",
    "top_event_share": "share of the most common event", "n_midplanes": "active midplanes",
    "top_midplane_share": "share of the busiest midplane", "n_nodes": "active nodes",
}


# ----------------------------------------------------------------------------------------
# 1) Loading inputs
# ----------------------------------------------------------------------------------------

def load_lines(cfg) -> pd.DataFrame:
    """Line level columns needed for precursor counts, midplane counts and FATAL times."""
    cols = [S.COL_TIMESTAMP, S.COL_EVENT_ID, S.COL_MIDPLANE, S.COL_LEVEL]
    return pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas(strings_to_categorical=True)


def load_precursors(cfg):
    """Top precursor event ids and their text, found by the Detective on the TRAIN range."""
    path = cfg["paths"]["precursors"]
    if not path.exists():
        log.warning("precursors.json not found: running WITHOUT precursor features")
        return [], {}
    top = read_json(path)["top"][: cfg["forecaster"]["top_precursors"]]
    return [int(p["event_id"]) for p in top], {int(p["event_id"]): p["event"] for p in top}


def load_episodes(cfg):
    """End time and verdict of every Doctor/Skeptic anomaly, as numbers (2, 1, 0)."""
    code = {S.CONFIRMED: 2, S.DOWNGRADED: 1, S.REJECTED: 0}
    findings = read_json(cfg["paths"]["verified"])["findings"]
    eps = sorted((pd.Timestamp(f["window_end"]), code.get(f["verdict"], 0)) for f in findings)
    return eps


# ----------------------------------------------------------------------------------------
# 2) Features (past only). A pure function: give it data up to time T, it never looks later.
# ----------------------------------------------------------------------------------------

def steps(minutes_span: int, window_minutes: int) -> int:
    """How many 5 minute windows make a time span (60 minutes -> 12 windows)."""
    return max(1, int(minutes_span // window_minutes))


def build_feature_table(win: pd.DataFrame, lines: pd.DataFrame, precursor_ids: list,
                        episodes: list, cfg: dict) -> pd.DataFrame:
    """One row of PAST ONLY features per window.

    win     : Day 1 window features, indexed by window start (a full 5 minute grid)
    lines   : log lines (timestamp, event_id, midplane, level), sorted by time
    episodes: list of (end time, verdict code) of Doctor/Skeptic anomalies
    Every column at window t uses only data that exists by the END of window t.
    """
    minutes = cfg["features"]["window_minutes"]
    freq = f"{minutes}min"
    fc = cfg["forecaster"]
    X = pd.DataFrame(index=win.index)

    # (a) the current window, straight from Day 1
    for col in BASE_COLS:
        X[col] = win[col].astype(float)

    # (b) rolling sums and peaks over the last 30 min, 1 h, 3 h, 6 h (includes this window)
    for m in fc["rolling_minutes"]:
        k = steps(m, minutes)
        for col in ROLL_SUM_COLS:
            X[f"{col}_sum_{m}m"] = win[col].rolling(k, min_periods=1).sum()
        for col in ROLL_MAX_COLS:
            X[f"{col}_max_{m}m"] = win[col].rolling(k, min_periods=1).max()

    # (c) trend: slope of severe lines over the last hour (least squares line through 12 points)
    k = steps(fc["slope_minutes"], minutes)
    x = np.arange(k) - (k - 1) / 2                     # centred positions 0..11
    weights = x / (x ** 2).sum()                       # slope = sum(weights * values)
    X["severe_slope_60m"] = (win["n_severe"].rolling(k, min_periods=k)
                             .apply(lambda y: float((weights * y).sum()), raw=True).fillna(0.0))

    # (d) precursor events: how often each top precursor appeared in the last 60 minutes
    line_window = lines[S.COL_TIMESTAMP].dt.floor(freq)
    k_pre = steps(cfg["detective"]["precursor_minutes"], minutes)
    if precursor_ids:
        pre = lines[lines[S.COL_EVENT_ID].isin(precursor_ids)]
        counts = (pre.groupby([line_window[pre.index], pre[S.COL_EVENT_ID]]).size()
                  .unstack(fill_value=0)
                  .reindex(index=win.index, columns=precursor_ids, fill_value=0))
        for eid in precursor_ids:
            X[f"precursor_{eid}_60m"] = counts[eid].rolling(k_pre, min_periods=1).sum()

    # (e) where: severe lines on the single busiest midplane, and how many midplanes are active
    sev = lines[lines[S.COL_LEVEL].isin(S.SEVERE_LEVELS) & (lines[S.COL_MIDPLANE] != "unknown")]
    per_mid = sev.groupby([line_window[sev.index], sev[S.COL_MIDPLANE]], observed=True).size()
    busiest = per_mid.groupby(level=0).max().reindex(win.index, fill_value=0).astype(float)
    X["max_midplane_severe"] = busiest
    X["max_midplane_severe_60m"] = busiest.rolling(k_pre, min_periods=1).max()
    X["active_midplanes_max_60m"] = win["n_midplanes"].rolling(k_pre, min_periods=1).max()

    # (f) the Doctor's anomaly score (its rolling robust z score uses only the past)
    d = cfg["doctor"]
    z, _ = rolling_zscores(win, d["zscore_floors"], d["baseline_active_windows"], d["min_baseline_windows"])
    X["doctor_z"] = z.max(axis=1).fillna(0.0)

    # (g) the Skeptic's verdict on the last anomaly that had ENDED by this window's start,
    #     if it ended within the last hour (2 confirmed, 1 downgraded, 0 none / rejected).
    #     We wait for the episode to end because its verdict needs its full length.
    starts = win.index.to_numpy()
    if episodes:
        ends = np.array([e for e, _ in episodes], dtype="datetime64[ns]")
        codes = np.array([c for _, c in episodes])
        pos = np.searchsorted(ends, starts, side="right") - 1
        known = pos >= 0
        age = np.where(known, (starts - ends[np.maximum(pos, 0)]) / np.timedelta64(1, "m"), np.inf)
        X["skeptic_last_verdict_60m"] = np.where(known & (age <= 60), codes[np.maximum(pos, 0)], 0)
    else:
        X["skeptic_last_verdict_60m"] = 0

    # (h) minutes since the last FATAL or FAILURE line seen before this window ended
    fatal = lines.loc[lines[S.COL_LEVEL].isin(FATAL_LEVELS), S.COL_TIMESTAMP].to_numpy()
    w_end = starts + np.timedelta64(minutes, "m")
    pos = np.searchsorted(fatal, w_end, side="left") - 1
    gap = np.where(pos >= 0, (w_end - fatal[np.maximum(pos, 0)]) / np.timedelta64(1, "m"), MAX_GAP_MINUTES)
    X["minutes_since_last_fatal"] = np.minimum(gap, MAX_GAP_MINUTES)

    # (i) time of day and day of week (systems have daily and weekly rhythms)
    X["hour_of_day"] = win.index.hour
    X["day_of_week"] = win.index.dayofweek

    assert not any(c.startswith("gt_") for c in X.columns), "labels must never be features"
    return X


def describe_feature(name: str, event_text: dict) -> str:
    """Turn a column name into plain English for the reasons."""
    if name in BASE_TEXT:
        return f"{BASE_TEXT[name]} in this 5 min window"
    if name.startswith("precursor_"):
        eid = int(name.split("_")[1])
        return f"precursor event '{event_text.get(eid, eid)[:60]}' in the last 60 min"
    for col, text in BASE_TEXT.items():
        if name.startswith(col + "_sum_"):
            return f"{text} in the last {name.rsplit('_', 1)[1].rstrip('m')} min"
        if name.startswith(col + "_max_"):
            return f"highest {text} in one 5 min window over the last {name.rsplit('_', 1)[1].rstrip('m')} min"
    return {
        "severe_slope_60m": "how fast severe lines rose over the last hour (per 5 min)",
        "max_midplane_severe": "severe lines on the busiest midplane in this window",
        "max_midplane_severe_60m": "most severe lines on one midplane in a 5 min window, last 60 min",
        "active_midplanes_max_60m": "most active midplanes in a 5 min window, last 60 min",
        "doctor_z": "Doctor anomaly score (robust z)",
        "skeptic_last_verdict_60m": "Skeptic verdict of an anomaly in the last hour (2 confirmed, 1 downgraded)",
        "minutes_since_last_fatal": "minutes since the last FATAL line",
        "hour_of_day": "hour of day",
        "day_of_week": "day of week",
    }.get(name, name)


# ----------------------------------------------------------------------------------------
# 3) Target: does a NEW incident start within H minutes after this window?
# ----------------------------------------------------------------------------------------

def incident_masks(windows: pd.DatetimeIndex, incidents: pd.DataFrame, minutes: int):
    """Which windows are inside an incident, and which window each onset falls in."""
    freq = f"{minutes}min"
    pos_of = pd.Series(np.arange(len(windows)), index=windows)
    in_incident = np.zeros(len(windows), dtype=bool)
    onset_flag = np.zeros(len(windows), dtype=bool)
    for start, end in zip(incidents["start"], incidents["end"]):
        a = pos_of.get(pd.Timestamp(start).floor(freq))
        b = pos_of.get(pd.Timestamp(end).floor(freq))
        if a is None or b is None:
            continue
        in_incident[a:b + 1] = True
        onset_flag[a] = True
    return in_incident, onset_flag


def make_target(onset_flag: np.ndarray, horizon: int, minutes: int) -> np.ndarray:
    """y[i] = 1 if an onset falls in one of the next H/5 windows (i+1 ... i+H/5)."""
    k = steps(horizon, minutes)
    csum = np.concatenate([[0], np.cumsum(onset_flag)])
    i = np.arange(len(onset_flag))
    return (csum[np.minimum(i + k + 1, len(onset_flag))] - csum[i + 1]) > 0


# ----------------------------------------------------------------------------------------
# 4) Train, calibrate, choose thresholds, evaluate (one horizon at a time)
# ----------------------------------------------------------------------------------------

def train_model(X_train, y_train, fc):
    model = HistGradientBoostingClassifier(
        max_iter=fc["max_iter"], learning_rate=fc["learning_rate"],
        max_leaf_nodes=fc["max_leaf_nodes"], l2_regularization=fc["l2_regularization"],
        class_weight="balanced",        # positives are rare, so give them more weight
        early_stopping=False,           # its internal split is random; we keep time order clean
        random_state=fc["random_seed"])
    return model.fit(X_train, y_train)


class CalibratedModel:
    """The trained trees plus a calibration curve fitted on the VALIDATION range.

    The trees give a score between 0 and 1, but with class weights that score is not an
    honest probability. The calibration curve maps "score -> real share of windows that
    were followed by an incident" on validation data, so 0.3 means about 30%.
    We use a sigmoid (Platt) curve: it is smooth and keeps the ORDER of the scores, so an
    alert threshold can still hit any alert budget. (An isotonic step curve squashed many
    scores onto the same value, and budgets of 1, 3 and 5 alerts a day all fired the same.)
    """

    def __init__(self, model, curve=None):
        self.model = model        # HistGradientBoostingClassifier
        self.curve = curve        # LogisticRegression on the raw score, or None

    def predict_proba(self, X):
        raw = raw_score(self.model, X)
        p = self.curve.predict_proba(raw.reshape(-1, 1))[:, 1] if self.curve is not None else raw
        return np.column_stack([1 - p, p])             # same shape as sklearn models


def raw_score(model, X) -> np.ndarray:
    """The trees' score for 'incident coming'. If training saw only one class (tiny test
    data), the trees cannot score, so we return the constant they learned."""
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        return np.full(len(X), float(bool(model.classes_[0])))
    return proba[:, 1]


def calibrate(model, X_val, y_val) -> CalibratedModel:
    """Fit the calibration curve on validation only (never on test)."""
    if len(np.unique(y_val)) < 2:
        log.warning("validation has one class only: probabilities NOT calibrated")
        return CalibratedModel(model)
    curve = LogisticRegression()                       # one input (the raw score), one output
    curve.fit(raw_score(model, X_val).reshape(-1, 1), y_val)
    return CalibratedModel(model, curve)


def days_between(a, b) -> float:
    return (b - a).total_seconds() / 86400


def budget_results(scores, eligible, windows, ranges, onsets_val, onsets_test, horizon, cfg):
    """For each alert budget: threshold on validation, then grade on test."""
    minutes = cfg["features"]["window_minutes"]
    cooldown = steps(horizon, minutes)
    val_mask, test_mask = ranges["val"], ranges["test"]
    out = {}
    for budget in cfg["forecaster"]["budgets_per_day"]:
        thr = FM.choose_threshold(scores[val_mask], eligible[val_mask], budget, cooldown, ranges["val_days"])
        val_alerts = FM.fire_alerts(scores[val_mask], eligible[val_mask], thr, cooldown)
        test_alerts = FM.fire_alerts(scores[test_mask], eligible[test_mask], thr, cooldown)
        res = FM.score_alerts(test_alerts, windows[test_mask], onsets_test, minutes, horizon, ranges["test_days"])
        res["threshold"] = round(float(thr), 5)
        val_res = FM.score_alerts(val_alerts, windows[val_mask], onsets_val, minutes, horizon, ranges["val_days"])
        res["validation_recall"] = val_res["recall"]
        res["validation_per_incident_lead"] = val_res["per_incident_lead"]
        out[str(budget)] = res
    return out


RANDOM_RUNS = 30   # random alarm baseline: average over 30 different random seeds


def random_baseline(eligible, windows, ranges, onsets_val, onsets_test, horizon, cfg) -> dict:
    """What an alarm that fires at RANDOM moments (same budget, same cooldown) would score on test.
    Returns, per budget, the average and the 95% range over RANDOM_RUNS seeds."""
    runs = {str(b): [] for b in cfg["forecaster"]["budgets_per_day"]}
    for seed in range(RANDOM_RUNS):
        scores = np.random.default_rng(seed).random(len(windows))
        for budget, res in budget_results(scores, eligible, windows, ranges, onsets_val, onsets_test,
                                          horizon, cfg).items():
            runs[budget].append(res)
    out = {}
    for budget, results in runs.items():
        warned = np.array([r["warned"] for r in results])
        leads = [r["median_lead_minutes"] for r in results if r["median_lead_minutes"] is not None]
        out[budget] = {
            "runs": RANDOM_RUNS, "incidents": results[0]["incidents"],
            "warned": round(float(warned.mean()), 1),
            "warned_low": int(np.percentile(warned, 2.5)), "warned_high": int(np.percentile(warned, 97.5)),
            "recall": round(float(warned.mean()) / results[0]["incidents"], 3),
            "median_lead_minutes": round(float(np.median(leads)), 1) if leads else None,
            "alerts_per_day": round(float(np.mean([r["alerts_per_day"] for r in results])), 2),
            "false_alarms_per_day": round(float(np.mean([r["false_alarms_per_day"] for r in results])), 2),
            "alert_precision": round(float(np.mean([r["alert_precision"] for r in results])), 3),
        }
    return out


def per_category(per_incident_lead: dict, incidents: pd.DataFrame) -> dict:
    """Recall per incident category and per main alert type (are we only catching one kind?)."""
    inc = incidents.set_index("incident_id").loc[list(per_incident_lead)]
    inc = inc.assign(warned=[per_incident_lead[i] is not None for i in inc.index])
    result = {}
    for col in ("category", "top_alert_type"):
        g = inc.groupby(col)["warned"].agg(["size", "sum"])
        result[col] = {k: {"incidents": int(r["size"]), "warned": int(r["sum"]),
                           "recall": round(float(r["sum"] / r["size"]), 3)} for k, r in g.iterrows()}
    has_dtlb = inc["alert_types"].apply(lambda t: "KERNDTLB" in list(t))
    result["contains_KERNDTLB"] = {
        "incidents": int(has_dtlb.sum()), "warned": int(inc.loc[has_dtlb, "warned"].sum())}
    return result


# ----------------------------------------------------------------------------------------
# 5) Reasons: global importance + "far above normal" in this window
# ----------------------------------------------------------------------------------------

def make_reasons(X: pd.DataFrame, rows: np.ndarray, train_mask: np.ndarray,
                 important: list, event_text: dict, n_reasons: int):
    """For each window in rows: 3 plain English reasons and the numbers behind them."""
    feats = important[:TOP_REASON_FEATURES]
    texts = [describe_feature(f, event_text) for f in feats]
    ref = X.loc[train_mask, feats].to_numpy()
    medians = np.median(ref, axis=0)
    sorted_ref = np.sort(ref, axis=0)                  # each column sorted, for percentiles
    values = X.loc[rows, feats].to_numpy()
    # Percentile of each value among training windows (0.95 = higher than 95% of them).
    pct = np.column_stack([np.searchsorted(sorted_ref[:, j], values[:, j], side="right")
                           for j in range(len(feats))]) / max(len(ref), 1)

    reasons, evidence = [], []
    for v, p in zip(values, pct):                      # one window at a time
        high = [j for j in range(len(feats)) if p[j] >= FAR_ABOVE_NORMAL and v[j] > medians[j]]
        high.sort(key=lambda j: -p[j])                 # most unusual first
        picked = high[:n_reasons]
        r = [f"{texts[j]}: {v[j]:g} (normal about {medians[j]:g})" for j in picked]
        e = [f"{feats[j]}={v[j]:g}; training median {medians[j]:g}; higher than {p[j]:.0%} of training windows"
             for j in picked]
        for j in range(len(feats)):                    # not enough unusual signals: say what the model weighs
            if len(r) >= n_reasons:
                break
            if j not in picked:
                r.append(f"model weighs {texts[j]} (now {v[j]:g})")
                e.append(f"{feats[j]}={v[j]:g}; one of the most important features overall")
        reasons.append(r)
        evidence.append(e)
    return reasons, evidence


# ----------------------------------------------------------------------------------------
# 6) Main
# ----------------------------------------------------------------------------------------

def run_forecaster(cfg=None) -> dict:
    cfg = cfg or load_config()
    fc = cfg["forecaster"]
    minutes = cfg["features"]["window_minutes"]
    started = time.time()

    # ---- Load ----
    win = pd.read_parquet(cfg["paths"]["features"]).set_index("window").sort_index()
    windows = win.index
    incidents = pd.read_parquet(cfg["paths"]["incidents"])
    bounds = time_split(cfg)
    log.info(f"Split: {describe(bounds)}")
    lines = load_lines(cfg)
    precursor_ids, event_text = load_precursors(cfg)
    catalog = read_json(cfg["paths"]["templates"])
    for e in catalog["events"]:
        event_text.setdefault(int(e["event_id"]), e["representative"])

    # ---- Features (cached for the dashboard and the no lookahead test) ----
    X = build_feature_table(win, lines, precursor_ids, load_episodes(cfg), cfg)
    write_parquet(X.reset_index(), cfg["paths"]["forecast_features"])
    feature_cols = list(X.columns)
    log.info(f"{len(feature_cols)} features for {len(X):,} windows")

    # ---- Which windows can be used ----
    in_incident, onset_flag = incident_masks(windows, incidents, minutes)
    after_warmup = np.arange(len(windows)) >= warmup_windows(cfg)
    is_train = windows < bounds["train_end"]
    is_val = (windows >= bounds["train_end"]) & (windows < bounds["val_end"])
    is_test = windows >= bounds["val_end"]
    onsets = incidents.set_index("incident_id")["start"]
    onsets_val = onsets[(onsets >= bounds["train_end"]) & (onsets < bounds["val_end"])]
    onsets_test = onsets[onsets >= bounds["val_end"]]
    ranges = {"val": is_val, "test": is_test,
              "val_days": days_between(bounds["train_end"], bounds["val_end"]),
              "test_days": days_between(bounds["val_end"], bounds["end"])}

    # The "recent incident" baseline: score rises when a labelled alert happened recently.
    alert_times = pq.read_table(cfg["paths"]["parsed"], columns=[S.COL_TIMESTAMP],
                                filters=[(S.COL_IS_ALERT, "=", True)])[S.COL_TIMESTAMP].to_numpy()
    w_end = windows.to_numpy() + np.timedelta64(minutes, "m")
    pos = np.searchsorted(alert_times, w_end, side="left") - 1
    since_alert = np.where(pos >= 0, (w_end - alert_times[np.maximum(pos, 0)]) / np.timedelta64(1, "m"), np.inf)
    recent_window = fc["baseline_recent_incident_hours"] * 60
    recent_score = np.clip(1 - since_alert / recent_window, 0, None)   # 1 = just now, 0 = over 6 h ago
    severe_score = X["n_severe_sum_30m"].to_numpy()                    # severe lines, last 30 min

    evaluation = {"split": {k: str(v) for k, v in bounds.items()},
                  "split_text": describe(bounds),
                  "test_days": round(ranges["test_days"], 1),
                  "validation_days": round(ranges["val_days"], 1),
                  "test_incidents": int(len(onsets_test)),
                  "validation_incidents": int(len(onsets_val)),
                  "n_features": len(feature_cols),
                  "precursor_features": len(precursor_ids),
                  "horizons": {}}
    probs, levels, model_dir = {}, {}, Path(cfg["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    importance = []

    for horizon in fc["horizons_minutes"]:
        y = make_target(onset_flag, horizon, minutes)
        # Usable = not inside an incident, after the warm up, and the label is fully known.
        label_known = (windows + pd.Timedelta(minutes=minutes + horizon)) <= (bounds["end"] + pd.Timedelta(minutes=minutes))
        eligible = ~in_incident & after_warmup & label_known
        # Purge: a training window whose horizon reaches into validation would peek ahead.
        fits_train = (windows + pd.Timedelta(minutes=minutes + horizon)) <= bounds["train_end"]
        fits_val = (windows + pd.Timedelta(minutes=minutes + horizon)) <= bounds["val_end"]
        train_rows = eligible & is_train & fits_train
        val_rows = eligible & is_val & fits_val
        test_rows = eligible & is_test
        log.info(f"H={horizon} min: train {train_rows.sum():,} windows ({y[train_rows].mean():.1%} positive), "
                 f"validation {val_rows.sum():,}, test {test_rows.sum():,} ({y[test_rows].mean():.1%} positive)")

        if len(np.unique(y[train_rows])) < 2:
            log.warning("TRAIN range has one class only (tiny test data?): the model cannot learn")
        trees = train_model(X[train_rows], y[train_rows], fc)
        model = calibrate(trees, X[val_rows], y[val_rows])
        p = model.predict_proba(X)[:, 1]
        probs[horizon] = p

        h = {"positives_share_test": round(float(y[test_rows].mean()), 4)}
        if y[test_rows].any():
            h["pr_auc"] = round(float(average_precision_score(y[test_rows], p[test_rows])), 4)
            h["pr_auc_severe_baseline"] = round(float(average_precision_score(y[test_rows], severe_score[test_rows])), 4)
            h["pr_auc_recent_baseline"] = round(float(average_precision_score(y[test_rows], recent_score[test_rows])), 4)
        h["budgets"] = budget_results(p, eligible, windows, ranges, onsets_val, onsets_test, horizon, cfg)
        h["baselines"] = {
            "severe_count": budget_results(severe_score, eligible, windows, ranges, onsets_val, onsets_test, horizon, cfg),
            "recent_incident": budget_results(recent_score, eligible, windows, ranges, onsets_val, onsets_test, horizon, cfg),
        }
        # Random alarm: same budget, random scores. Lead time is NOT a skill on its own: a random alert
        # that lands in the hour before an onset also gives about 30 min of lead (the middle of the hour).
        h["baselines"]["random"] = random_baseline(eligible, windows, ranges, onsets_val, onsets_test, horizon, cfg)
        # The plain rule with no budget: alert whenever an incident happened in the last 6 hours.
        rule_alerts = FM.fire_alerts(recent_score[is_test], eligible[is_test], 1e-9, steps(horizon, minutes))
        h["baselines"]["recent_incident_rule_no_budget"] = FM.score_alerts(
            rule_alerts, windows[is_test], onsets_test, minutes, horizon, ranges["test_days"])

        # Risk levels from the validation thresholds.
        default = str(fc["default_budget"])
        hi_thr = h["budgets"][default]["threshold"]
        cooldown = steps(horizon, minutes)
        med_thr = FM.choose_threshold(p[is_val], eligible[is_val],
                                      fc["default_budget"] * fc["medium_budget_multiplier"], cooldown, ranges["val_days"])
        h["thresholds"] = {"high": hi_thr, "medium": round(float(min(med_thr, hi_thr)), 5)}
        levels[horizon] = np.where(p >= hi_thr, "High", np.where(p >= h["thresholds"]["medium"], "Medium", "Low"))
        h["per_category"] = per_category(h["budgets"][default]["per_incident_lead"],
                                         incidents[incidents["incident_id"].isin(onsets_test.index)])

        # Time to failure ESTIMATE: how long before onset our High alerts came on validation.
        val_leads = [v for v in h["budgets"][default]["validation_per_incident_lead"].values() if v is not None]
        if val_leads:
            h["tte_estimate_minutes"] = {f"q{int(q * 100)}": round(float(np.quantile(val_leads, q)), 1)
                                         for q in fc["tte_quantiles"]}

        if horizon == fc["main_horizon"]:
            main_train_rows = train_rows
            # Which features matter most overall (measured on validation, never on test).
            # Measured on the trees: calibration only rescales scores, it keeps their order.
            if y[val_rows].any() and len(trees.classes_) == 2:
                imp = permutation_importance(trees, X[val_rows], y[val_rows], scoring="average_precision",
                                             n_repeats=3, random_state=fc["random_seed"])
                order = np.argsort(-imp.importances_mean)
                importance = [{"feature": feature_cols[i], "text": describe_feature(feature_cols[i], event_text),
                               "importance": round(float(imp.importances_mean[i]), 4)} for i in order]
            else:
                log.warning("no positive windows in validation: feature importance skipped")
        joblib.dump({"model": model, "features": feature_cols, "horizon": horizon,
                     "thresholds": h["thresholds"]}, model_dir / f"forecaster_{horizon}min.joblib")
        evaluation["horizons"][str(horizon)] = h

    evaluation["feature_importance"] = importance[:20]

    # ---- Predictions for the VALIDATION and TEST ranges (what the dashboard shows) ----
    main = fc["main_horizon"]
    rows = ~is_train
    important = [f["feature"] for f in importance if f["importance"] > 0] or feature_cols
    reasons, evid = make_reasons(X, windows[rows], main_train_rows, important, event_text,
                                 fc["reasons_per_prediction"])
    pred = pd.DataFrame({"window": windows[rows]})
    pred["prediction_id"] = [S.prediction_id(w) for w in pred["window"]]
    pred["split"] = np.where(is_test[rows], "test", "validation")
    for horizon in fc["horizons_minutes"]:
        # Full precision on purpose: rounding makes many windows tie, and then the dashboard's
        # budget slider can not reproduce the thresholds in forecast_eval.json.
        pred[f"prob_{horizon}"] = probs[horizon][rows]
        pred[f"level_{horizon}"] = levels[horizon][rows]
    pred["reasons"] = reasons
    pred["evidence"] = evid
    pred["top_midplane"] = win["top_midplane"].to_numpy()[rows]
    tte = evaluation["horizons"][str(main)].get("tte_estimate_minutes", {})
    is_high = pred[f"level_{main}"] == "High"
    for name, q in (("low", "q25"), ("mid", "q50"), ("high", "q75")):
        pred[f"tte_minutes_{name}"] = np.where(is_high, tte.get(q, np.nan), np.nan)
    # Labels, for grading and the dashboard overlay only:
    for horizon in fc["horizons_minutes"]:
        pred[f"gt_onset_{horizon}"] = make_target(onset_flag, horizon, minutes)[rows]
    pred["gt_in_incident"] = in_incident[rows]
    write_parquet(pred, cfg["paths"]["predictions"])

    # Drop the long per incident maps from the saved JSON summary? No: the Time Machine uses them.
    write_json(evaluation, cfg["paths"]["forecast_eval"])

    h = evaluation["horizons"][str(main)]
    b = h["budgets"][str(fc["default_budget"])]
    summary = {"agent": "forecaster", "features": len(feature_cols),
               "test_incidents": int(len(onsets_test)),
               "pr_auc": h.get("pr_auc"), "recall_at_default_budget": b["recall"],
               "median_lead_minutes": b["median_lead_minutes"],
               "false_alarms_per_day": b["false_alarms_per_day"],
               "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_forecaster()
