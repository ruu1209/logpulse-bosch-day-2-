# src/day1/findings.py
# Step 5 of Day 1: summarise and share the insights.
# Takes the Skeptic's confirmed anomalies, attaches real log lines as evidence,
# ranks affected parts of the system, counts which early signals fired most,
# and writes findings.json. Day 2 starts from this file.

import json
import time
from collections import Counter
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S

log = get_logger("findings")

TOP_N = 20           # how many confirmed anomalies get full evidence
EVIDENCE_LINES = 5   # how many log lines to attach to each one


def get_evidence(parsed_path, peak: pd.Timestamp, minutes: int) -> list:
    """Pick a few real log lines from the peak window. Severe lines first, one per event type."""
    cols = [S.COL_TIMESTAMP, S.COL_NODE, S.COL_LEVEL, S.COL_EVENT_ID, S.COL_CONTENT]
    # Only read rows inside the window, not the whole file.
    table = pq.read_table(parsed_path, columns=cols, filters=[
        (S.COL_TIMESTAMP, ">=", peak.to_pydatetime()),
        (S.COL_TIMESTAMP, "<", (peak + pd.Timedelta(minutes=minutes)).to_pydatetime()),
    ])
    df = table.to_pandas()
    if df.empty:
        return []
    df["severe"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    df = df.sort_values(["severe", S.COL_TIMESTAMP], ascending=[False, True])
    df = df.drop_duplicates(S.COL_EVENT_ID).head(EVIDENCE_LINES)   # one example per event type
    return [f"{r[S.COL_TIMESTAMP]} | {r[S.COL_NODE]} | {r[S.COL_LEVEL]} | {str(r[S.COL_CONTENT])[:160]}"
            for _, r in df.iterrows()]


def run_findings(cfg=None) -> dict:
    cfg = cfg or load_config()
    minutes = cfg["features"]["window_minutes"]
    started = time.time()

    with open(cfg["paths"]["verified"], "r", encoding="utf-8") as f:
        verified = json.load(f)
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    name_of = {e["event_id"]: e["representative"] for e in catalog["events"]}
    with open(cfg["paths"]["eda_summary"], "r", encoding="utf-8") as f:
        eda = json.load(f)

    confirmed = [x for x in verified["findings"] if x["verdict"] == S.CONFIRMED]

    # ---- Top confirmed anomalies, each with metrics and real log lines as proof ----
    top = []
    for x in confirmed[:TOP_N]:
        peak = pd.Timestamp(x["peak_window"])
        row = feat.loc[peak]
        x["evidence"] = get_evidence(cfg["paths"]["parsed"], peak, minutes)
        x["peak_metrics"] = {
            "n_lines": int(row["n_lines"]),
            "n_severe": int(row["n_severe"]),
            "severe_rate": round(float(row["severe_rate"]), 3),
            "n_new_events": int(row["n_new_events"]),
            "n_midplanes": int(row["n_midplanes"]),
            "top_event": name_of.get(int(row["top_event"]), "none"),
        }
        top.append(x)

    # ---- Which parts of the system are affected most? ----
    scopes = Counter(x["scope"] for x in confirmed)
    affected = [{"scope": s, "anomalies": n} for s, n in scopes.most_common(10)]

    # ---- Which early signals fired most? (the first word of each reason is the feature name) ----
    signals = Counter(r.split(" ")[0] for x in confirmed for r in x["reasons"] if " = " in r)

    # ---- Which event types were behind the confirmed anomalies? ----
    events = Counter(name_of.get(int(feat.loc[pd.Timestamp(x["peak_window"]), "top_event"]), "none")
                     for x in confirmed)

    findings = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {k: eda[k] for k in ("total_lines", "first_timestamp", "last_timestamp",
                                        "days", "n_nodes", "n_events")},
        "pipeline": verified["summary"],
        "top_findings": top,
        "affected_scopes": affected,
        "early_signals": dict(signals.most_common()),
        "triggering_events": [{"event": e, "anomalies": n} for e, n in events.most_common(8)],
        # What Day 2 (correlation and prediction) will read.
        "day2_handoff": {
            "files": [cfg["paths"][k].name for k in ("parsed", "features", "templates", "verified")],
            "confirmed_windows": [{"start": x["window_start"], "end": x["window_end"],
                                   "scope": x["scope"], "peak_window": x["peak_window"]}
                                  for x in confirmed],
        },
    }
    with open(cfg["paths"]["findings"], "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2)

    result = {"agent": "findings", "confirmed": len(confirmed),
              "with_evidence": len(top), "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {result}")
    return result


if __name__ == "__main__":
    run_findings()
