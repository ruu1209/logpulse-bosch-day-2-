import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.sentinel import ERROR_LEVELS, WINDOW, fetch_lines, save_parquet

LOOKBACK = 288  # 24 hours of 5-minute windows
WARMUP = 12
MAD_FLOOR = 1.0  # most windows are empty, so MAD is often 0; never divide by less than 1 line
Z_THRESHOLD = 3.5
IF_PERCENTILE = 99
FEATURES = ["total", "errors", "error_rate", "unique_templates", "new_templates"]
RATE_RATIO, RATE_DELTA = 1.5, 0.05
COVERAGE_MIN_RATIO = 2.0
EPISODE_GAP = pd.Timedelta("60min")
LEAD = pd.Timedelta("60min")
SEV_RANK = {"FATAL": 0, "FAILURE": 1, "SEVERE": 2, "ERROR": 3}
METRIC = "error-like lines per 5-min window"
CHECKS = ["a_agree", "b_persist", "c_rate_rose", "d_errors"]


def robust_z(win, threshold):
    x = win["errors"].astype(float)
    past = x.shift(1).rolling(LOOKBACK, min_periods=WARMUP)
    med = past.median()
    mad = past.apply(lambda a: np.nanmedian(np.abs(a - np.nanmedian(a))), raw=True)
    scale = (1.4826 * mad).clip(lower=MAD_FLOOR)
    win["baseline"] = med
    win["z_score"] = (x - med) / scale
    win["z_flag"] = (win["z_score"] >= threshold).fillna(False)
    err_sum = win["errors"].shift(1).rolling(LOOKBACK, min_periods=WARMUP).sum()
    tot_sum = win["total"].shift(1).rolling(LOOKBACK, min_periods=WARMUP).sum()
    win["baseline_error_rate"] = (err_sum / tot_sum.replace(0, np.nan)).fillna(0.0)
    return win


def isolation_forest(win):
    train = (win["split"] == "train").to_numpy()
    X = win[FEATURES].to_numpy(dtype=float)
    model = IsolationForest(n_estimators=200, random_state=42).fit(X[train])
    score = -model.score_samples(X)
    thr = float(np.percentile(score[train], IF_PERCENTILE))
    win["iforest_score"] = score
    win["if_flag"] = score > thr
    return win, thr


def flagged_run_length(flagged):
    # how many flagged windows in a row end at this one (looks backwards only)
    run_id = (flagged != flagged.shift()).cumsum()
    return np.where(flagged, flagged.groupby(run_id).cumcount() + 1, 0)


def record_check(c, name, passed, value, threshold, reason):
    c[f"{name}_result"] = np.where(passed, "PASS", "FAIL")
    c[f"{name}_value"] = list(value)
    c[f"{name}_threshold"] = threshold
    c[f"{name}_reason"] = list(reason)


def skeptic(win, z_thr, if_thr):
    flagged = win["z_flag"] | win["if_flag"]
    win["run_len"] = flagged_run_length(flagged)
    c = win[flagged].copy()

    agree = c["z_flag"] & c["if_flag"]
    record_check(c, "a_agree", agree,
                 [f"z={z:.2f}, iforest={s:.3f}" for z, s in zip(c["z_score"].fillna(0), c["iforest_score"])],
                 f"z>={z_thr} AND iforest>{if_thr:.3f}",
                 np.where(agree, "both detectors flagged this window",
                          np.where(c["z_flag"], "only the z-score flagged it", "only Isolation Forest flagged it")))

    persists = c["run_len"] >= 2
    record_check(c, "b_persist", persists, c["run_len"].astype(str), ">= 2 consecutive flagged windows",
                 [f"{n} consecutive flagged window(s) up to and including this one" for n in c["run_len"]])

    base_rate = c["baseline_error_rate"]
    rate_needed = np.maximum(RATE_RATIO * base_rate, base_rate + RATE_DELTA)
    rate_rose = (c["error_rate"] >= rate_needed) & (c["errors"] > 0)
    record_check(c, "c_rate_rose", rate_rose,
                 [f"{r:.1%}" for r in c["error_rate"]], [f">={t:.1%}" for t in rate_needed],
                 [f"error rate {r:.1%} vs 24h baseline {b:.1%}" + (" (rose)" if rose else " (volume, not rate)")
                  for r, b, rose in zip(c["error_rate"], base_rate, rate_rose)])

    has_errors = c["errors"] >= 1
    record_check(c, "d_errors", has_errors, c["errors"].astype(str), ">= 1 error-like line",
                 [f"{e} error-like lines, {f} FATAL" if e else "no FATAL/ERROR/SEVERE/FAILURE lines"
                  for e, f in zip(c["errors"], c["fatal"])])

    c["checks_passed"] = agree.astype(int) + persists.astype(int) + rate_rose.astype(int) + has_errors.astype(int)
    confirm = agree | (persists & rate_rose)
    c["verdict"] = np.where(confirm, "CONFIRM", np.where(c["checks_passed"] >= 1, "WATCH", "REJECT"))
    c.loc[(c["verdict"] == "REJECT") & (c["fatal"] > 0), "verdict"] = "WATCH"
    c["reasons"] = [[f"{k[0]}) {c.at[i, k + '_result']}: {c.at[i, k + '_reason']}" for k in CHECKS]
                    for i in c.index]
    win["verdict"] = c["verdict"].reindex(win.index).fillna("")
    return c


def attach_evidence(c, df, data_path):
    w = df["timestamp"].dt.floor(WINDOW)
    sel = df[w.isin(set(c["window_start"]))].assign(w=w)
    sel = sel.assign(rank=sel["level"].astype(str).map(SEV_RANK).fillna(9))
    s = sel.sort_values(["w", "rank", "line_no"])
    ev = (pd.concat([s.drop_duplicates(["w", "template_id"]), s])
            .drop_duplicates("evidence_id").groupby("w", sort=False).head(3))
    raw = fetch_lines(data_path, ev["line_no"])
    ev = ev.assign(raw=ev["line_no"].map(raw))
    ev_ids = ev.groupby("w")["evidence_id"].agg(list)
    ev_lines = ev.groupby("w")["raw"].agg(list)
    errs = sel[sel["level"].isin(ERROR_LEVELS)]
    nodes = (errs.groupby(["w", "node"], observed=True).size().rename("n").reset_index()
                 .sort_values(["w", "n"], ascending=[True, False]).groupby("w").head(3))
    tmpl = (sel.groupby(["w", "template"], observed=True).size().rename("n").reset_index()
               .sort_values(["w", "n"], ascending=[True, False]).groupby("w").head(3))
    top_nodes = nodes.groupby("w").apply(lambda g: [f"{a} ({b})" for a, b in zip(g["node"], g["n"])])
    top_tmpl = tmpl.groupby("w").apply(lambda g: [f"{a} ({b})" for a, b in zip(g["template"], g["n"])])
    k = c["window_start"]
    c["evidence_ids"] = k.map(ev_ids)
    c["evidence_lines"] = k.map(ev_lines)
    c["top_nodes"] = k.map(top_nodes)
    c["top_templates"] = k.map(top_tmpl)
    for col in ["evidence_ids", "evidence_lines", "top_nodes", "top_templates"]:
        c[col] = c[col].apply(lambda v: v if isinstance(v, list) else [])
    return c


def anomalies_table(c):
    out = pd.DataFrame({
        "time_start": c["window_start"], "time_end": c["window_end"], "metric": METRIC,
        "baseline": c["baseline"], "observed": c["errors"], "z_score": c["z_score"],
        "iforest_score": c["iforest_score"], "verdict": c["verdict"], "reasons": c["reasons"],
        "evidence_ids": c["evidence_ids"], "top_nodes": c["top_nodes"], "top_templates": c["top_templates"],
        "evidence_lines": c["evidence_lines"], "split": c["split"], "total_lines": c["total"],
        "error_rate": c["error_rate"], "baseline_error_rate": c["baseline_error_rate"], "fatal": c["fatal"],
        "checks_passed": c["checks_passed"],
    })
    for k in CHECKS:
        for f in ["result", "value", "threshold", "reason"]:
            out[f"{k}_{f}"] = c[f"{k}_{f}"].astype(str)
    return out.reset_index(drop=True)


def episodes(df):
    t = df.loc[df["label"] != "-", "timestamp"].sort_values().reset_index(drop=True)
    if t.empty:
        return pd.DataFrame(columns=["start", "end", "alert_lines"])
    eid = (t.diff() > EPISODE_GAP).cumsum()
    return t.groupby(eid).agg(start="min", end="max", alert_lines="size").reset_index(drop=True)


def early_signals(df, t_train_end, data_path, min_count=20, top=10):
    tr = df[df["timestamp"] < t_train_end]
    t0 = tr["timestamp"].min()
    eps = episodes(tr)
    starts = eps["start"].to_numpy()
    normal = tr[tr["label"] == "-"]
    nt = normal["timestamp"].to_numpy()
    i = np.searchsorted(starts, nt, side="right")
    has_next = i < len(starts)
    nxt = np.where(has_next, starts[np.minimum(i, len(starts) - 1)], np.datetime64("NaT"))
    lead = nxt - nt
    in_pre = has_next & (lead <= LEAD.to_timedelta64())
    pre_hours = float(sum(min(LEAD, s - t0) / pd.Timedelta("1h") for s in eps["start"]))
    train_hours = (t_train_end - t0) / pd.Timedelta("1h")
    other_hours = train_hours - pre_hours
    pre = normal[in_pre].assign(episode=i[in_pre], lead_min=lead[in_pre] / np.timedelta64(1, "m"))
    pre_counts = pre.groupby("template_id").agg(
        pre_count=("line_no", "size"), episodes_with_signal=("episode", "nunique"),
        median_minutes_before=("lead_min", "median"))
    other_counts = normal[~in_pre].groupby("template_id").size().rename("other_count")
    sig = pre_counts.join(other_counts, how="left").fillna({"other_count": 0})
    sig = sig[sig["pre_count"] >= min_count].copy()
    sig["rate_pre_per_hour"] = sig["pre_count"] / pre_hours
    sig["rate_other_per_hour"] = sig["other_count"] / other_hours
    sig["ratio"] = sig["rate_pre_per_hour"] / ((sig["other_count"] + 1) / other_hours)  # +1 avoids dividing by zero
    by_ratio = sig.sort_values("ratio", ascending=False).head(top).assign(ranking="by_ratio")
    by_cov = (sig[sig["ratio"] >= COVERAGE_MIN_RATIO]
              .sort_values(["episodes_with_signal", "ratio"], ascending=False).head(top)
              .assign(ranking="by_episode_coverage"))
    sig = pd.concat([by_ratio, by_cov]).reset_index()
    tmpl = df.drop_duplicates("template_id").set_index("template_id")["template"].astype(str)
    sig.insert(1, "template", sig["template_id"].map(tmpl))
    ex = (pre[pre["template_id"].isin(sig["template_id"])].sort_values("line_no")
             .drop_duplicates(["template_id", "episode"]).groupby("template_id").head(2))
    raw = fetch_lines(data_path, ex["line_no"])
    ex = ex.assign(raw=ex["line_no"].map(raw))
    sig["example_ids"] = sig["template_id"].map(ex.groupby("template_id")["evidence_id"].agg(list))
    sig["example_lines"] = sig["template_id"].map(ex.groupby("template_id")["raw"].agg(list))
    sig["episodes_total"] = len(eps)
    meta = {"train_episodes": int(len(eps)), "pre_window_hours": round(pre_hours, 1),
            "other_train_hours": round(other_hours, 1), "min_count": min_count,
            "coverage_min_ratio": COVERAGE_MIN_RATIO}
    return sig, meta


def window_scores(flag, truth, days):
    tp = int((flag & truth).sum())
    fp = int((flag & ~truth).sum())
    fn = int((~flag & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"alarms": tp + fp, "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "false_alarms_per_day": round(fp / days, 2) if days else None}


def episode_scores(win, eps, verdicts):
    alarm = win[win["verdict"].isin(verdicts)]
    leads, during = [], 0
    for start, end in zip(eps["start"], eps["end"]):
        # only windows that finished before the episode began count as a warning
        before = alarm[(alarm["window_start"] >= start - LEAD) & (alarm["window_end"] <= start)]
        if len(before):
            leads.append((start - before["window_start"].min()) / pd.Timedelta("1min"))
        if ((alarm["window_end"] > start) & (alarm["window_start"] <= end)).any():
            during += 1
    # chance level: how often a random test window has an alarm in the hour before it
    has_alarm = win["verdict"].isin(verdicts).astype(int)
    chance = has_alarm.rolling(int(LEAD / pd.Timedelta(WINDOW))).max().shift(1)[win["split"] == "test"].mean()
    return {
        "episodes_with_alarm_in_60min_before": len(leads),
        "share": round(len(leads) / len(eps), 3) if len(eps) else 0.0,
        "median_lead_minutes": round(float(np.median(leads)), 1) if leads else None,
        "episodes_with_alarm_during_episode": during,
        "chance_share_random_time": round(float(chance), 3),
    }


def evaluate(win, df, t_train_end):
    w = df.loc[df["label"] != "-", "timestamp"].dt.floor(WINDOW).value_counts()
    win["alert_lines"] = win["window_start"].map(w).fillna(0).astype(int)
    test = win[win["split"] == "test"]
    truth = test["alert_lines"] > 0
    days = len(test) * 5 / 1440
    flags = {
        "z-score alone": test["z_flag"],
        "Isolation Forest alone": test["if_flag"],
        "either detector (before Skeptic)": test["z_flag"] | test["if_flag"],
        "Skeptic CONFIRM": test["verdict"] == "CONFIRM",
        "Skeptic CONFIRM or WATCH": test["verdict"].isin(["CONFIRM", "WATCH"]),
    }
    windows = {k: window_scores(v.to_numpy(), truth.to_numpy(), days) for k, v in flags.items()}

    eps = episodes(df)
    eps = eps[eps["start"] >= t_train_end].reset_index(drop=True)
    episode = {"test_episodes": int(len(eps))}
    for name, verdicts in {"CONFIRM or WATCH": ["CONFIRM", "WATCH"], "CONFIRM": ["CONFIRM"]}.items():
        episode[name] = episode_scores(win, eps, verdicts)
    return {"test_days": round(days, 2), "test_windows": int(len(test)),
            "abnormal_test_windows": int(truth.sum()),
            "abnormal_share": round(float(truth.mean()), 3) if len(test) else 0.0,
            "window_level": windows, "episode_level": episode}


def run(sent, z_threshold=Z_THRESHOLD, out="outputs"):
    out = Path(out)
    f = sent["files"]
    n = sent["lines_read"]
    df = pd.read_parquet(f["structured_logs"])
    win = pd.read_parquet(f["windows"])
    t_train_end = pd.Timestamp(sent["eda"]["train_end"])

    win = robust_z(win, z_threshold)
    win, if_thr = isolation_forest(win)
    c = skeptic(win, z_threshold, if_thr)
    c = attach_evidence(c, df, sent["data_path"])
    anomalies = anomalies_table(c)
    signals, sig_meta = early_signals(df, t_train_end, sent["data_path"])
    ev = evaluate(win, df, t_train_end)

    vc = anomalies["verdict"].value_counts()
    verdicts = {v: int(vc.get(v, 0)) for v in ["CONFIRM", "WATCH", "REJECT"]}
    vt = anomalies[anomalies["split"] == "test"]["verdict"].value_counts()
    ev.update({"run": sent["label"], "lines_read": n, "z_threshold": z_threshold,
               "iforest_threshold_p99_train": round(if_thr, 4), "iforest_features": FEATURES,
               "candidates": int(len(anomalies)), "verdicts_all": verdicts,
               "verdicts_test": {v: int(vt.get(v, 0)) for v in ["CONFIRM", "WATCH", "REJECT"]},
               "early_signals": sig_meta})
    files = {"anomalies": out / "anomalies.parquet", "early_signals": out / "early_signals.parquet",
             "windows_scored": out / "windows_scored.parquet", "evaluation": out / "evaluation.json"}
    save_parquet(anomalies, files["anomalies"], n)
    save_parquet(signals, files["early_signals"], n)
    save_parquet(win, files["windows_scored"], n)
    files["evaluation"].write_text(json.dumps(ev, indent=2))

    top = (anomalies[anomalies["verdict"] == "CONFIRM"].sort_values("z_score", ascending=False).head(5))
    return {
        "files": {k: str(v) for k, v in files.items()},
        "verdicts": verdicts,
        "evaluation": ev,
        "top_confirmed": [
            {"time_start": str(r.time_start), "observed": int(r.observed),
             "baseline": None if pd.isna(r.baseline) else float(r.baseline),
             "z_score": None if pd.isna(r.z_score) else round(float(r.z_score), 2),
             "iforest_score": round(float(r.iforest_score), 3), "evidence_ids": list(r.evidence_ids),
             "top_nodes": list(r.top_nodes),
             "top_templates": list(r.top_templates)}
            for r in top.itertuples()],
        "top_signals": [
            {"ranking": r.ranking, "template": r.template, "ratio": round(float(r.ratio), 1),
             "pre_count": int(r.pre_count),
             "other_count": int(r.other_count), "episodes_with_signal": int(r.episodes_with_signal),
             "episodes_total": int(r.episodes_total), "example_ids": list(r.example_ids)}
            for r in signals.itertuples()],
    }
