# src/day1/eda.py
# Step 3 of Day 1: discover key events and baseline metrics.
# Writes small summary files that the dashboard reads, so the UI never loads 4.7M rows.
# Also saves three plots as PNGs in data/processed/eda_plots/.

import json
import time

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S

log = get_logger("eda")


def save_plots(daily, level_counts, top_events, out_dir):
    """Three simple plots for the reviewer."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: log volume per day, all lines vs severe lines
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily["day"], daily["lines"], label="all lines")
    ax.plot(daily["day"], daily["severe_lines"], label="severe lines")
    ax.set_yscale("log")
    ax.set_title("Log volume per day")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "daily_volume.png", dpi=120)
    plt.close(fig)

    # Plot 2: how many lines per severity level
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(level_counts.keys()), list(level_counts.values()))
    ax.set_yscale("log")
    ax.set_title("Lines per severity level")
    fig.tight_layout()
    fig.savefig(out_dir / "level_distribution.png", dpi=120)
    plt.close(fig)

    # Plot 3: the 10 most frequent events
    top = top_events[:10]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh([e["representative"][:60] for e in top], [e["lines"] for e in top])
    ax.invert_yaxis()
    ax.set_title("Top 10 events by line count")
    fig.tight_layout()
    fig.savefig(out_dir / "top_events.png", dpi=120)
    plt.close(fig)


def run_eda(cfg=None) -> dict:
    cfg = cfg or load_config()
    start = time.time()

    # Load only the columns we need. Text columns become categories to save memory.
    cols = [S.COL_LABEL, S.COL_IS_ALERT, S.COL_TIMESTAMP, S.COL_NODE, S.COL_RACK,
            S.COL_COMPONENT, S.COL_LEVEL, S.COL_EVENT_ID]
    df = pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas(strings_to_categorical=True)

    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    name_of = {e["event_id"]: e["representative"] for e in catalog["events"]}

    severe = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)

    # ---- Dataset overview (Step 1 of Day 1) ----
    first, last = df[S.COL_TIMESTAMP].min(), df[S.COL_TIMESTAMP].max()
    level_counts = {str(k): int(v) for k, v in df[S.COL_LEVEL].value_counts().items()}
    component_counts = {str(k): int(v) for k, v in df[S.COL_COMPONENT].value_counts().head(10).items()}
    alert_types = {str(k): int(v) for k, v in
                   df.loc[df[S.COL_IS_ALERT], S.COL_LABEL].value_counts().head(10).items() if v > 0}

    # ---- Key events (Step 3) ----
    lines_per_event = df[S.COL_EVENT_ID].value_counts()
    severe_per_event = df.loc[severe, S.COL_EVENT_ID].value_counts()

    def event_row(eid):
        eid = int(eid)
        return {"event_id": eid, "representative": name_of.get(eid, ""),
                "lines": int(lines_per_event.get(eid, 0)),
                "severe_lines": int(severe_per_event.get(eid, 0))}

    top_events = [event_row(e) for e in lines_per_event.head(15).index]
    top_severe_events = [event_row(e) for e in severe_per_event.head(10).index]

    # ---- Baseline metrics per day (Step 3) ----
    tmp = pd.DataFrame({"day": df[S.COL_TIMESTAMP].dt.floor("D"),
                        "severe": severe, "alert": df[S.COL_IS_ALERT]})
    daily = tmp.groupby("day").agg(lines=("severe", "size"),
                                   severe_lines=("severe", "sum"),
                                   alert_lines=("alert", "sum")).reset_index()
    daily["error_rate"] = daily["severe_lines"] / daily["lines"]
    daily.to_parquet(cfg["paths"]["daily_metrics"], index=False)

    summary = {
        "total_lines": int(len(df)),
        "first_timestamp": str(first),
        "last_timestamp": str(last),
        "days": int((last - first).days),
        "n_nodes": int(df[S.COL_NODE].nunique()),
        "n_racks": int(df[S.COL_RACK].nunique()),
        "n_components": int(df[S.COL_COMPONENT].nunique()),
        "n_templates": int(catalog["total_templates"]),
        "n_events": int(catalog["total_events"]),
        "level_counts": level_counts,
        "component_counts": component_counts,
        "alert_lines": int(df[S.COL_IS_ALERT].sum()),
        "alert_share": round(float(df[S.COL_IS_ALERT].mean()), 4),
        "alert_types": alert_types,
        "top_events": top_events,
        "top_severe_events": top_severe_events,
    }
    with open(cfg["paths"]["eda_summary"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_plots(daily, level_counts, top_events, cfg["paths"]["processed_dir"] / "eda_plots")

    log.info(f"{summary['total_lines']:,} lines, {summary['days']} days, "
             f"{summary['n_nodes']:,} nodes, {summary['n_events']} events, "
             f"alert share {summary['alert_share']:.1%} ({time.time() - start:.1f}s)")
    return summary


if __name__ == "__main__":
    run_eda()
