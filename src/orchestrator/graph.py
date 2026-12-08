# src/orchestrator/graph.py
# The multi agent workflow, built with LangGraph.
#
#   Reader -> Doctor -> Skeptic -> Detective -> Forecaster -> Recommender -> Advisor
#
# The STATE that flows between agents holds only small things: the mode, the replay time,
# which steps to force, and each agent's short summary. Never dataframes: every agent
# reads and writes its own files in data/processed/ (see docs/DATA_CONTRACTS.md).
#
# Two modes:
#   batch  : run the pipeline. A heavy agent is SKIPPED when its saved outputs are newer
#            than its inputs (so the demo never recomputes), unless --from forces it.
#   replay : "what did the system know at time T?". Every agent only uses data up to T,
#            by slicing the saved outputs by time (fast, nothing is retrained).
#            Used by the Time Machine page.

import time
from functools import lru_cache
from typing import TypedDict

import pandas as pd
from langgraph.graph import StateGraph, START, END

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.storage import read_json

log = get_logger("graph")

# The agents in order. Each has: the files it reads, the files it writes.
AGENTS = ["reader", "doctor", "skeptic", "detective", "forecaster", "recommender", "advisor"]
FILES = {
    "reader": (["raw_log"], ["parsed", "templates", "eda_summary", "features"]),
    "doctor": (["features"], ["candidates"]),
    "skeptic": (["candidates"], ["verified", "findings", "validation"]),
    "detective": (["verified", "parsed"], ["incidents", "correlations", "precursors", "evidence_graphs"]),
    "forecaster": (["precursors", "incidents", "verified"], ["forecast_features", "predictions", "forecast_eval"]),
    "recommender": (["predictions", "forecast_eval", "correlations"], ["recovery_stats", "recommendations"]),
    "advisor": ([], []),
}
# What kind of intelligence each agent uses (shown in the README and on Home).
KIND = {
    "reader": "rules + Drain3 + pretrained MiniLM embeddings",
    "doctor": "statistics + unsupervised ML (Isolation Forest)",
    "skeptic": "rules",
    "detective": "statistics + graph",
    "forecaster": "supervised ML (gradient boosted trees)",
    "recommender": "rules (playbook) + statistics learned from past incidents",
    "advisor": "LLM (local Ollama by default) with a rule based fallback",
}


class PipelineState(TypedDict, total=False):
    mode: str            # "batch" or "replay"
    at_time: str         # replay time (text), only in replay mode
    force_from: str      # batch: rerun this agent and everything after it
    summaries: dict      # agent name -> its small summary dict
    timings: dict        # agent name -> seconds
    skipped: list        # agents whose cached outputs were reused


# ----------------------------------------------------------------------------------------
# Batch mode helpers
# ----------------------------------------------------------------------------------------

def is_fresh(cfg, agent: str) -> bool:
    """True when every output exists and is newer than every input."""
    inputs, outputs = FILES[agent]
    out_paths = [cfg["paths"][k] for k in outputs]
    if not outputs or not all(p.exists() for p in out_paths):
        return False
    in_times = [cfg["paths"][k].stat().st_mtime for k in inputs if cfg["paths"][k].exists()]
    return min(p.stat().st_mtime for p in out_paths) >= max(in_times, default=0)


def run_agent_batch(cfg, agent: str) -> dict:
    """Run one agent for real. Imports happen here so each agent loads only what it needs."""
    if agent == "reader":
        from src.day1.reader_agent import run_reader
        from src.day1.template_miner import run_template_miner
        from src.day1.semantic_merge import run_semantic_merge
        from src.day1.eda import run_eda
        from src.day1.features import build_features
        out = {}
        for step in (run_reader, run_template_miner, run_semantic_merge, run_eda, build_features):
            out.update({k: v for k, v in step(cfg).items() if isinstance(v, (int, float, str))})
        return out
    if agent == "doctor":
        from src.day1.doctor_agent import run_doctor
        return run_doctor(cfg)
    if agent == "skeptic":
        from src.day1.skeptic_agent import run_skeptic
        from src.day1.findings import run_findings
        from src.evaluation.metrics import run_validation
        out = run_skeptic(cfg)
        run_findings(cfg)
        val = run_validation(cfg)
        out["false_alarm_reduction"] = val["false_alarm_reduction"]
        return out
    if agent == "detective":
        from src.day2.incidents import build_incidents
        from src.day2.detective_agent import run_detective
        out = build_incidents(cfg)
        out.update(run_detective(cfg))
        return out
    if agent == "forecaster":
        from src.day2.forecaster_agent import run_forecaster
        return run_forecaster(cfg)
    if agent == "recommender":
        from src.day2.recommender_agent import run_recommender
        return run_recommender(cfg)
    if agent == "advisor":
        from src.day2.advisor_agent import Advisor
        reply = Advisor(cfg).answer("what is going on with my logs?")
        return {"mode": reply["mode"], "evidence_ids": len(reply["evidence_ids"]),
                "answer_preview": reply["answer"][:160]}
    raise ValueError(agent)


# ----------------------------------------------------------------------------------------
# Replay mode helpers: slice saved outputs by time (cached in memory, so stepping is fast)
# ----------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _replay_data():
    """Load the saved outputs once. Replay only ever SLICES them by time."""
    cfg = load_config()
    p = cfg["paths"]
    data = {
        "cfg": cfg,
        "features": pd.read_parquet(p["features"], columns=["window", "n_lines", "n_severe"]).set_index("window"),
        "anomalies": pd.DataFrame(read_json(p["verified"])["findings"]),
        "incidents": pd.read_parquet(p["incidents"]),
        "predictions": pd.read_parquet(p["predictions"]).set_index("window"),
        # Preventive actions exist only for windows where an alert fired (see the Recommender).
        "alert_actions": [r for r in read_json(p["recommendations"])["items"] if r["kind"] == "preventive"],
    }
    data["anomalies"]["window_start"] = pd.to_datetime(data["anomalies"]["window_start"])
    data["anomalies"]["window_end"] = pd.to_datetime(data["anomalies"]["window_end"])
    return data


def run_agent_replay(agent: str, at_time: pd.Timestamp) -> dict:
    """What this agent knew at at_time. Nothing after at_time is looked at."""
    d = _replay_data()
    cfg = d["cfg"]
    minutes = cfg["features"]["window_minutes"]
    # A window is known once it has ENDED.
    known_windows = d["features"].loc[: at_time - pd.Timedelta(minutes=minutes)]
    recent = pd.Timedelta(hours=cfg["orchestrator"]["replay_rewind_hours"])

    if agent == "reader":
        last_hour = known_windows.loc[at_time - pd.Timedelta(hours=1):]
        return {"lines_seen": int(known_windows["n_lines"].sum()),
                "lines_last_hour": int(last_hour["n_lines"].sum()),
                "severe_last_hour": int(last_hour["n_severe"].sum())}
    if agent == "doctor":
        a = d["anomalies"]
        seen = a[a["window_start"] <= at_time]
        return {"anomalies_so_far": int(len(seen)),
                "anomalies_last_6h": int((seen["window_start"] >= at_time - recent).sum())}
    if agent == "skeptic":
        a = d["anomalies"]
        done = a[(a["window_end"] <= at_time) & (a["window_start"] >= at_time - recent)]
        last = done.sort_values("window_end").tail(1)
        return {"verdicts_last_6h": done["verdict"].value_counts().to_dict(),
                "last_anomaly": (last["anomaly_id"].iloc[0] if len(last) else None),
                "last_verdict": (last["verdict"].iloc[0] if len(last) else None)}
    if agent == "detective":
        inc = d["incidents"]
        started = inc[inc["start"] <= at_time]
        last = started.tail(1)
        return {"incidents_so_far": int(len(started)),
                "last_incident": (last["incident_id"].iloc[0] if len(last) else None),
                "minutes_since_last_incident_start": (
                    round((at_time - last["start"].iloc[0]).total_seconds() / 60, 1) if len(last) else None)}
    if agent == "forecaster":
        row = latest_prediction(at_time)
        if row is None:
            return {"prediction_id": None, "note": "no prediction before this time"}
        h = cfg["forecaster"]["main_horizon"]
        return {"prediction_id": row["prediction_id"], "window": str(row.name),
                f"prob_{h}": float(row[f"prob_{h}"]), f"level_{h}": row[f"level_{h}"],
                "reasons": list(row["reasons"]), "top_midplane": row["top_midplane"]}
    if agent == "recommender":
        # Actions of the latest ALERT that fired in the last horizon (an alert is known once its
        # 5 minute window has ended). No alert in that hour = nothing to do yet.
        horizon = pd.Timedelta(minutes=cfg["forecaster"]["main_horizon"])
        step = pd.Timedelta(minutes=minutes)
        recent = [r for r in d["alert_actions"]
                  if at_time - horizon <= pd.Timestamp(r["time"]) + step <= at_time]
        latest = max((r["time"] for r in recent), default=None)
        recs = sorted((r for r in recent if r["time"] == latest), key=lambda r: r["rank"])
        return {"recommendations": recs, "alert_window": latest}
    if agent == "advisor":
        from src.day2.advisor_agent import Advisor
        reply = Advisor(cfg).answer("what should I do now?", as_of=at_time)
        return {"answer": reply["answer"], "mode": reply["mode"], "evidence_ids": reply["evidence_ids"]}
    raise ValueError(agent)


def latest_prediction(at_time: pd.Timestamp):
    """The newest forecast whose window had ended by at_time (None if there is none)."""
    preds = _replay_data()["predictions"]
    minutes = _replay_data()["cfg"]["features"]["window_minutes"]
    known = preds.loc[: at_time - pd.Timedelta(minutes=minutes)]
    return known.iloc[-1] if len(known) else None


# ----------------------------------------------------------------------------------------
# The graph
# ----------------------------------------------------------------------------------------

def make_node(agent: str):
    """Build the function LangGraph calls for one agent."""
    def node(state: PipelineState) -> dict:
        t0 = time.time()
        summaries = dict(state.get("summaries", {}))
        skipped = list(state.get("skipped", []))
        if state.get("mode") == "replay":
            summaries[agent] = run_agent_replay(agent, pd.Timestamp(state["at_time"]))
        else:
            cfg = load_config()
            force_from = state.get("force_from")
            forced = force_from is not None and AGENTS.index(agent) >= AGENTS.index(force_from)
            if not forced and is_fresh(cfg, agent):
                skipped.append(agent)                  # outputs are up to date: reuse them
                summaries[agent] = {"cached": True}
                log.info(f"{agent}: outputs up to date, reused")
            else:
                log.info(f"=== {agent} ===")
                summaries[agent] = run_agent_batch(cfg, agent)
        timings = dict(state.get("timings", {}))
        timings[agent] = round(time.time() - t0, 2)
        return {"summaries": summaries, "timings": timings, "skipped": skipped}
    return node


@lru_cache(maxsize=1)
def build_graph():
    """Wire the seven agents in order and compile the LangGraph app."""
    graph = StateGraph(PipelineState)
    for agent in AGENTS:
        graph.add_node(agent, make_node(agent))
    graph.add_edge(START, AGENTS[0])
    for a, b in zip(AGENTS, AGENTS[1:]):
        graph.add_edge(a, b)
    graph.add_edge(AGENTS[-1], END)
    return graph.compile()


def run_batch(force_from: str = None) -> PipelineState:
    return build_graph().invoke({"mode": "batch", "force_from": force_from,
                                 "summaries": {}, "timings": {}, "skipped": []})


def run_replay(at_time) -> PipelineState:
    """Everything the agents knew at at_time (used by the Time Machine)."""
    return build_graph().invoke({"mode": "replay", "at_time": str(pd.Timestamp(at_time)),
                                 "summaries": {}, "timings": {}, "skipped": []})
