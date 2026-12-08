# src/day2/run_day2.py
# Runs the whole multi agent workflow (LangGraph, see src/orchestrator/graph.py) in batch mode,
# records what every agent did and how long it took, and prepares the Time Machine index.
#
#   python -m src.day2.run_day2                     # run whatever is out of date
#   python -m src.day2.run_day2 --from forecaster   # force the Forecaster and every agent after it
#
# Agents whose saved outputs are newer than their inputs are reused, not recomputed.

import argparse
import time

import pandas as pd

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.storage import read_json, write_json
from src.orchestrator.graph import AGENTS, KIND, run_batch

log = get_logger("day2")


def build_replay_index(cfg) -> dict:
    """List of TEST incidents for the Time Machine, with what our forecast did for each."""
    incidents = pd.read_parquet(cfg["paths"]["incidents"])
    test = incidents[incidents["split"] == "test"]
    ev = read_json(cfg["paths"]["forecast_eval"])
    h = str(cfg["forecaster"]["main_horizon"])
    leads = ev["horizons"][h]["budgets"][str(cfg["forecaster"]["default_budget"])]["per_incident_lead"]
    items = []
    for _, r in test.iterrows():
        items.append({
            "incident_id": r["incident_id"], "onset": str(r["start"]), "end": str(r["end"]),
            "category": r["category"], "top_alert_type": r["top_alert_type"],
            "n_alert_lines": int(r["n_alert_lines"]), "midplanes": list(r["midplanes"])[:5],
            "warned_at_default_budget": leads.get(r["incident_id"]) is not None,
            "lead_minutes": leads.get(r["incident_id"]),
        })
    return {"horizon_minutes": int(h), "default_budget": cfg["forecaster"]["default_budget"],
            "incidents": items}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="force_from", default=None, choices=AGENTS,
                        help="force this agent and every agent after it to run again")
    args = parser.parse_args()
    cfg = load_config()

    t0 = time.time()
    state = run_batch(args.force_from)
    write_json(build_replay_index(cfg), cfg["paths"]["replay_index"])

    # Add the Day 2 agents to run_summary.json, next to the Day 1 steps (Home shows all).
    path = cfg["paths"]["run_summary"]
    summary = read_json(path) if path.exists() else {"steps": []}
    summary["agents"] = [{
        "agent": a,
        "kind": KIND[a],
        "seconds": state["timings"].get(a),
        "reused_cached_outputs": a in state["skipped"],
        "result": {k: v for k, v in state["summaries"].get(a, {}).items()
                   if isinstance(v, (int, float, str, bool)) or v is None},
    } for a in AGENTS]
    summary["day2_seconds"] = round(time.time() - t0, 1)
    write_json(summary, path)
    log.info(f"Day 2 finished in {summary['day2_seconds']} s; reused: {state['skipped']}")


if __name__ == "__main__":
    main()
