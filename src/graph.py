import json
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src import pathologist, sentinel


class FlowState(TypedDict, total=False):
    config: dict
    sentinel: dict
    pathologist: dict
    route: str
    agents: dict
    findings: dict


def _agent(name, fn):
    def node(state):
        agents = dict(state.get("agents", {}))
        t = time.time()
        try:
            update = fn(state)
            agents[name] = {"status": "ok", "runtime_s": round(time.time() - t, 2)}
        except Exception as e:
            traceback.print_exc()
            update = {}
            agents[name] = {"status": "error", "runtime_s": round(time.time() - t, 2),
                            "error": f"{type(e).__name__}: {e}"}
        update["agents"] = agents
        return update
    return node


def _sentinel(state):
    c = state["config"]
    return {"sentinel": sentinel.run(c["data"], c["max_lines"], c["full"], c["out"])}


def _pathologist(state):
    if not state.get("sentinel"):
        raise RuntimeError("Sentinel output missing; Pathologist skipped")
    c = state["config"]
    return {"pathologist": pathologist.run(state["sentinel"], c["z_threshold"], c["out"])}


def _router(state):
    v = (state.get("pathologist") or {}).get("verdicts", {})
    return {"route": "detailed" if v.get("CONFIRM") else "review" if v.get("WATCH") else "normal"}


def _incidents(anoms, verdict):
    a = anoms.sort_values("time_start").reset_index(drop=True)
    a["incident"] = (a["time_start"] != a["time_end"].shift()).cumsum()
    a["incident_windows"] = a.groupby("incident")["time_start"].transform("size")
    a["incident_start"] = a.groupby("incident")["time_start"].transform("min")
    a["incident_end"] = a.groupby("incident")["time_end"].transform("max")
    a = a[a["verdict"] == verdict]
    return a.sort_values("observed", ascending=False).drop_duplicates("incident")


def _findings(mode):
    def build(state):
        c = state["config"]
        out = Path(c["out"])
        s = state.get("sentinel") or {}
        p = state.get("pathologist") or {}
        top, node_counts = [], Counter()
        if p:
            anoms = pd.read_parquet(p["files"]["anomalies"])
            verdict = "CONFIRM" if mode == "detailed" else "WATCH"
            for r in _incidents(anoms, verdict).head(5).itertuples():
                top.append({"window": f"{r.time_start} to {r.time_end}", "verdict": r.verdict,
                            "incident": f"{r.incident_start} to {r.incident_end} ({r.incident_windows} windows)",
                            "observed": int(r.observed),
                            "baseline": None if pd.isna(r.baseline) else float(r.baseline),
                            "z_score": None if pd.isna(r.z_score) else round(float(r.z_score), 1),
                            "iforest_score": round(float(r.iforest_score), 3), "split": r.split,
                            "checks": list(r.reasons), "top_nodes": list(r.top_nodes),
                            "evidence": [f"{i}  {line}" for i, line in zip(r.evidence_ids, r.evidence_lines)]})
            conf = anoms[anoms["verdict"] == "CONFIRM"]
            node_counts = Counter(n.split(" (")[0] for lst in conf["top_nodes"] for n in lst)
        findings = {
            "run": s.get("label"), "lines_read": s.get("lines_read"), "route": mode,
            "agents": state.get("agents", {}),
            "dataset": s.get("eda", {}),
            "verdicts": p.get("verdicts", {}),
            "top_anomalies": top,
            "top_signals": p.get("top_signals", []),
            "evaluation": p.get("evaluation", {}),
            "confirm_nodes": {"distinct": len(node_counts), "most_common": node_counts.most_common(5)},
            "files": {**s.get("files", {}), **p.get("files", {})},
        }
        paths = {"findings_json": str(out / "findings.json"), "summary_md": str(out / "summary.md")}
        Path(paths["findings_json"]).write_text(json.dumps(findings, indent=2, default=str))
        Path(paths["summary_md"]).write_text(summary_md(findings), encoding="utf-8")
        return {"findings": paths}
    return build


def _pct(x):
    return f"{x:.1%}"


def _lead_verdict(m, n):
    if m["share"] <= m["chance_share_random_time"]:
        return (f"That is not better than chance: the detectors react during episodes "
                f"({m['episodes_with_alarm_during_episode']} of {n} had an alarm during the episode) rather than "
                f"before them, so they do not yet give early warning.")
    if n < 30:
        return f"That is above chance, but with only {n} episodes it is weak evidence."
    return "That is above chance."


def summary_md(f):
    lines = [f"# LogPulse Day 1 summary ({f['run'] or 'no data processed'})", ""]
    if any(a.get("status") != "ok" for a in f["agents"].values()):
        lines += ["**Some agents failed; the numbers below cover only what completed.**", ""]
    lines += dataset_section(f["dataset"], f["run"])
    lines += anomaly_section(f)
    lines += signal_section(f["top_signals"], f["evaluation"])
    lines += evaluation_section(f["evaluation"])
    lines += day2_section(f)
    lines += ["", "## Agent run", ""]
    lines += [f"- **{k}**: {a.get('status')} in {a.get('runtime_s')} s" + (f" ({a['error']})" if a.get("error") else "")
              for k, a in f["agents"].items()]
    return "\n".join(lines + [""])


def dataset_section(e, run):
    if not e:
        return []
    lvl = e["level_counts"]
    return ["## Dataset explored", "",
            f"BGL (BlueGene/L supercomputer logs, Loghub), {run}: {e['parsed_lines']:,} lines parsed, "
            f"{e['quarantined_lines']:,} quarantined, {e.get('repaired_lines_missing_type', 0):,} repaired "
            f"(missing type field). Time span {e['time_start'][:16]} to {e['time_end'][:16]} "
            f"({e['time_range_days']} days), {e['unique_nodes']:,} distinct nodes. "
            f"The first 60% of the time range (until {e['train_end'][:16]}) is training, the last 40% is test.", "",
            "## Key patterns", "",
            f"- Severity is skewed: FATAL {lvl.get('FATAL', 0):,} lines vs INFO {lvl.get('INFO', 0):,}. "
            f"{e['fatal_labelled_normal']:,} of {e['fatal_lines']:,} FATAL lines are labelled normal, so a FATAL "
            f"level alone does not mean an alert.",
            f"- Alerts: {e['alert_lines']:,} alert lines vs {e['normal_lines']:,} normal; categories "
            + ", ".join(f"{k} {n:,}" for k, n in e["alert_categories"].items()) + ".",
            f"- Bursty traffic: {e['empty_windows']:,} of {e['windows']:,} five-minute windows are empty.",
            f"- Drain3 reduces {e['parsed_lines']:,} lines to {e['templates']:,} templates "
            f"({e['compression_lines_per_template']} lines per template). Most frequent: "
            + "; ".join(f"`{t}` ({n:,})" for t, n in list(e["top_templates"].items())[:3]) + ".",
            "- Nodes with most FATAL/ERROR/SEVERE/FAILURE lines: "
            + ", ".join(f"{k} ({n:,})" for k, n in e["top_error_nodes"].items()) + ".", ""]


def anomaly_section(f):
    v = f["verdicts"]
    if not v:
        return []
    title = {"detailed": "Top confirmed anomalies", "review": "WATCH items for review (no CONFIRM)",
             "normal": "Anomalies"}[f["route"]]
    lines = [f"## {title}", "",
             f"The detectors flagged {sum(v.values())} windows; the Skeptic returned CONFIRM {v.get('CONFIRM', 0)}, "
             f"WATCH {v.get('WATCH', 0)}, REJECT {v.get('REJECT', 0)}. Back-to-back windows are grouped into "
             f"incidents and the strongest window of each is shown.", ""]
    if not f["top_anomalies"]:
        lines += ["No anomalies were found in this run.", ""]
    for i, a in enumerate(f["top_anomalies"], 1):
        lines += [f"**{i}. {a['window']}** ({a['split']}, incident {a['incident']}): {a['observed']:,} error-like "
                  f"lines vs a 24 h baseline median of {a['baseline']}; z = {a['z_score']}, "
                  f"Isolation Forest score {a['iforest_score']}. Top nodes: {', '.join(a['top_nodes'])}.", "",
                  "Checks: " + "; ".join(a["checks"]), "", "```"] + [x[:200] for x in a["evidence"]] + ["```", ""]
    return lines


def signal_section(signals, ev):
    if not signals:
        return []
    es = ev["early_signals"]
    lines = ["## Early signals (training period only)", "",
             f"{es['train_episodes']} alert episodes in training. For each template we compare how often it "
             f"appears in normal lines during the 60 minutes before an episode vs the rest of training "
             f"(minimum {es['min_count']} occurrences).", ""]
    for ranking, title in [("by_ratio", "Highest ratio"),
                           ("by_episode_coverage", f"Precede the most episodes (ratio >= {es['coverage_min_ratio']})")]:
        rows = [t for t in signals if t["ranking"] == ranking][:5]
        if not rows:
            continue
        lines += [f"**{title}**", "", "| Template | Ratio | Before | Elsewhere | Episodes preceded |",
                  "|---|---|---|---|---|"]
        lines += [f"| `{t['template'][:80]}` | x{t['ratio']} | {t['pre_count']:,} | {t['other_count']:,} | "
                  f"{t['episodes_with_signal']}/{t['episodes_total']} |" for t in rows]
        lines.append("")
    top_ratio = [t for t in signals if t["ranking"] == "by_ratio"]
    widest = max(t["episodes_with_signal"] for t in top_ratio)
    lines += [f"The top-{len(top_ratio)} templates by ratio each precede at most {widest} of "
              f"{es['train_episodes']} episodes, so a high ratio often reflects one episode rather than a general "
              f"warning. The coverage ranking shows which templates recur before many episodes.", ""]
    return lines


def evaluation_section(ev):
    if not ev.get("window_level"):
        return []
    wl, el = ev["window_level"], ev["episode_level"]
    before, after = wl["either detector (before Skeptic)"], wl["Skeptic CONFIRM"]
    cw = el["CONFIRM or WATCH"]
    lines = ["## How well it works (test period)", "",
             f"Test period: {ev['test_days']} days, {ev['abnormal_test_windows']:,} of {ev['test_windows']:,} windows "
             f"({_pct(ev['abnormal_share'])}) contain alert lines.", "",
             "| Detector | Precision | Recall | F1 | False alarms/day |", "|---|---|---|---|---|"]
    for k, m in wl.items():
        lines.append(f"| {k} | {m['precision']} | {m['recall']} | {m['f1']} | {m['false_alarms_per_day']} |")
    lines += ["", f"The Skeptic changes false alarms per day from {before['false_alarms_per_day']} to "
                  f"{after['false_alarms_per_day']} and recall from {before['recall']} to {after['recall']}.",
              f"Early warning: {cw['episodes_with_alarm_in_60min_before']} of {el['test_episodes']} test episodes "
              f"had a CONFIRM or WATCH alarm in the 60 minutes before they started "
              f"(median lead {cw['median_lead_minutes']} min). At a random time the chance of such an alarm is "
              f"{_pct(cw['chance_share_random_time'])}. " + _lead_verdict(cw, el["test_episodes"]), ""]
    return lines


def day2_section(f):
    lines = ["## What to investigate on Day 2", ""]
    cn = f.get("confirm_nodes", {})
    if cn.get("distinct"):
        lines.append(f"- Correlation across nodes: CONFIRM windows name {cn['distinct']} distinct nodes in their top-3 "
                     "lists; most frequent " + ", ".join(f"{n} ({k})" for n, k in cn["most_common"]) +
                     ". Check whether failures spread within a rack/midplane (R..-M..) and in what order.")
    if f["top_signals"]:
        cov = [t for t in f["top_signals"] if t["ranking"] == "by_episode_coverage"] or f["top_signals"]
        t = cov[0]
        lines.append(f"- Prediction: use counts of the early-signal templates in the trailing hour as features "
                     f"(e.g. `{t['template'][:60]}`: x{t['ratio']}, before {t['episodes_with_signal']} of "
                     f"{t['episodes_total']} training episodes) and test whether they beat the chance rate.")
    if f["dataset"] and "full" not in (f["run"] or ""):
        lines.append("- Re-run on the full file (`python run_day1.py --full`) to get many more test episodes.")
    return lines


def build_graph():
    g = StateGraph(FlowState)
    g.add_node("sentinel", _agent("sentinel", _sentinel))
    g.add_node("pathologist", _agent("pathologist", _pathologist))
    g.add_node("router", _agent("router", _router))
    for mode in ["detailed", "review", "normal"]:
        g.add_node(f"findings_{mode}", _agent(f"findings_{mode}", _findings(mode)))
        g.add_edge(f"findings_{mode}", END)
    g.add_edge(START, "sentinel")
    g.add_edge("sentinel", "pathologist")
    g.add_edge("pathologist", "router")
    g.add_conditional_edges("router", lambda s: s.get("route", "normal"),
                            {m: f"findings_{m}" for m in ["detailed", "review", "normal"]})
    return g.compile()


def run_flow(config):
    final = build_graph().invoke({"config": config, "agents": {}})
    fj = (final.get("findings") or {}).get("findings_json")
    if fj and Path(fj).exists():
        # the findings node writes its files before its own runtime is known, so store the final statuses here
        data = json.loads(Path(fj).read_text())
        data["agents"] = final["agents"]
        Path(fj).write_text(json.dumps(data, indent=2, default=str))
        Path(final["findings"]["summary_md"]).write_text(summary_md(data), encoding="utf-8")
    return final
