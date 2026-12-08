import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import streamlit as st

OUT = Path("outputs")
RUN_FIRST = "No results yet. Run: python run_day1.py"
st.set_page_config(page_title="LogPulse Day 1", layout="wide")


def load_json(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_parquet(name, mtime):
    # mtime is only part of the cache key, so a new run is picked up without restarting the app
    return pd.read_parquet(OUT / name)


def parquet(name):
    p = OUT / name
    return load_parquet(name, p.stat().st_mtime) if p.exists() else None


def chart(path):
    p = Path(path).with_suffix(".json")
    if p.exists():
        st.plotly_chart(pio.from_json(p.read_text(encoding="utf-8")), width="stretch")


def string_array(values):
    return pa.array(list(values), type=pa.string())


@st.cache_data
def explore(mtime, t0, t1, components, levels):
    f = (ds.field("timestamp") >= pd.Timestamp(t0)) & (ds.field("timestamp") <= pd.Timestamp(t1))
    if components:
        f &= pc.is_in(ds.field("component").cast("string"), string_array(components))
    if levels:
        f &= pc.is_in(ds.field("level").cast("string"), string_array(levels))
    cols = ["evidence_id", "timestamp", "node", "component", "level", "message", "template_id", "label"]
    return ds.dataset(OUT / "structured_logs.parquet").to_table(filter=f, columns=cols).to_pandas()


eda = load_json("eda.json")
if eda is None:
    st.error(RUN_FIRST)
    st.stop()

st.title("LogPulse: BGL early warnings (Day 1)")
st.caption(f"Run: **{eda['run']}** · {eda['time_start']} to {eda['time_end']} · "
           f"train = first 60% of time (until {eda['train_end']}), test = last 40%")

evaluation = load_json("evaluation.json")
anoms = parquet("anomalies.parquet")
signals = parquet("early_signals.parquet")
findings = load_json("findings.json")
tab_names = ["Exploration", "Anomalies", "Early Signals", "Evaluation", "Agents", "Log Explorer"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))

with tabs["Exploration"]:
    c = st.columns(4)
    c[0].metric("Lines read", f"{eda['lines_read']:,}")
    c[1].metric("Parsed", f"{eda['parsed_lines']:,}")
    c[2].metric("Quarantined", f"{eda['quarantined_lines']:,}")
    c[3].metric("Time range (days)", eda["time_range_days"])
    c = st.columns(4)
    c[0].metric("Unique nodes", f"{eda['unique_nodes']:,}")
    c[1].metric("Drain3 templates", f"{eda['templates']:,}")
    c[2].metric("Lines per template", eda["compression_lines_per_template"])
    c[3].metric("5-min windows", f"{eda['windows']:,}")
    c = st.columns(4)
    c[0].metric("Alert lines (label)", f"{eda['alert_lines']:,}")
    c[1].metric("Normal lines (label)", f"{eda['normal_lines']:,}")
    c[2].metric("FATAL lines", f"{eda['fatal_lines']:,}")
    c[3].metric("FATAL labelled normal", f"{eda['fatal_labelled_normal']:,}")
    st.info(f"{eda['fatal_labelled_normal']:,} of {eda['fatal_lines']:,} FATAL lines carry the normal label, and "
            f"{eda['alert_lines_not_error_like']:,} alert lines are not FATAL/ERROR/SEVERE/FAILURE. "
            "Severity alone is not the same as an alert.")
    chart(eda["charts"]["volume_hourly"])
    left, right = st.columns(2)
    with left:
        chart(eda["charts"]["level_counts"])
        st.dataframe(pd.Series(eda["component_counts"], name="lines").rename_axis("component"))
    with right:
        chart(eda["charts"]["top_error_nodes"])
        st.dataframe(pd.Series(eda["alert_categories"], name="lines").rename_axis("alert category"))
    chart(eda["charts"]["top_templates"])
    cat = parquet("template_catalog.parquet")
    if cat is not None:
        st.subheader("Template catalog")
        st.dataframe(cat, height=300)

CHECKS = {"a_agree": "a) detectors agree", "b_persist": "b) persists >= 2 windows",
          "c_rate_rose": "c) error rate rose", "d_errors": "d) error-like lines present"}

with tabs["Anomalies"]:
    if anoms is None:
        st.warning(RUN_FIRST)
    else:
        vc = anoms["verdict"].value_counts()
        c = st.columns(4)
        c[0].metric("Candidate windows", len(anoms))
        for col, v in zip(c[1:], ["CONFIRM", "WATCH", "REJECT"]):
            col.metric(v, int(vc.get(v, 0)))
        st.caption("Candidate = flagged by the robust z-score or Isolation Forest. Verdict: CONFIRM if (a), or (b) and (c); "
                   "WATCH if at least one check passes; REJECT otherwise; windows with FATAL lines are never rejected.")
        pick = st.multiselect("Verdict", ["CONFIRM", "WATCH", "REJECT"], default=["CONFIRM", "WATCH"])
        view = anoms[anoms["verdict"].isin(pick)].sort_values("time_start")
        table = view[["time_start", "split", "verdict", "observed", "baseline", "z_score", "iforest_score",
                      "error_rate", "baseline_error_rate"] + [f"{k}_result" for k in CHECKS]].rename(
            columns={f"{k}_result": v for k, v in CHECKS.items()})
        table["top_nodes"] = view["top_nodes"].apply(lambda x: ", ".join(x))
        st.dataframe(table, height=320)
        if len(view):
            when = st.selectbox("Inspect window", view["time_start"].astype(str).tolist())
            r = view[view["time_start"].astype(str) == when].iloc[0]
            st.markdown(f"**{r['verdict']}** · {r['time_start']} to {r['time_end']} · {r['metric']}: "
                        f"observed **{r['observed']}** vs 24h baseline median **{r['baseline']}** · "
                        f"z = {r['z_score']:.2f} · iforest = {r['iforest_score']:.3f}")
            st.dataframe(pd.DataFrame([{"check": v, "measured": r[f"{k}_value"], "threshold": r[f"{k}_threshold"],
                                        "result": r[f"{k}_result"], "reason": r[f"{k}_reason"]}
                                       for k, v in CHECKS.items()]), hide_index=True)
            st.markdown("**Evidence lines**")
            st.code("\n".join(f"{i}  {line}" for i, line in zip(r["evidence_ids"], r["evidence_lines"])), language=None)
            st.markdown("**Top templates:** " + " | ".join(r["top_templates"]))

with tabs["Early Signals"]:
    if signals is None:
        st.warning(RUN_FIRST)
    else:
        es = evaluation["early_signals"]
        st.markdown(f"Training period only. {es['train_episodes']} alert episodes (new episode after 60 min without "
                    f"alerts). Template counts among **normal** lines in the 60 min before each episode start "
                    f"({es['pre_window_hours']} h in total) are compared with the rest of training "
                    f"({es['other_train_hours']} h). Ratio = rate before / rate elsewhere (+1 smoothing), "
                    f"minimum {es['min_count']} occurrences.")
        cols = ["template", "ratio", "pre_count", "other_count", "episodes_with_signal", "episodes_total",
                "median_minutes_before"]
        for ranking, title in [("by_ratio", "Top 10 by ratio"),
                               ("by_episode_coverage",
                                f"Top 10 by episodes preceded (ratio >= {es.get('coverage_min_ratio', 2)})")]:
            part = signals[signals["ranking"] == ranking] if "ranking" in signals else signals
            st.subheader(title)
            st.dataframe(part[cols], hide_index=True)
            for r in part.itertuples():
                with st.expander(f"x{r.ratio:.1f} · {r.episodes_with_signal}/{r.episodes_total} episodes · {r.template}"):
                    st.code("\n".join(f"{i}  {line}" for i, line in zip(r.example_ids, r.example_lines)),
                            language=None)

with tabs["Evaluation"]:
    if evaluation is None:
        st.warning(RUN_FIRST)
    else:
        ev = evaluation
        st.markdown(f"Test period: **{ev['test_days']} days**, {ev['test_windows']:,} windows, "
                    f"**{ev['abnormal_test_windows']:,}** contain alert lines ({ev['abnormal_share']:.1%}). "
                    f"A window counts as abnormal if it contains any alert line. Labels are used only here.")
        wl = pd.DataFrame(ev["window_level"]).T
        st.dataframe(wl)
        before, after = ev["window_level"]["either detector (before Skeptic)"], ev["window_level"]["Skeptic CONFIRM"]
        st.subheader("Before / after Skeptic")
        c = st.columns(4)
        for col, key, label in zip(c, ["alarms", "precision", "recall", "false_alarms_per_day"],
                                   ["Alarms", "Precision", "Recall", "False alarms / day"]):
            col.metric(label, after[key], delta=round(after[key] - before[key], 3),
                       delta_color="inverse" if key in ("alarms", "false_alarms_per_day") else "normal")
        st.caption("Delta is Skeptic CONFIRM minus 'either detector'.")
        st.subheader("Episode level")
        el = ev["episode_level"]
        st.markdown(f"{el['test_episodes']} alert episodes start in the test period.")
        st.dataframe(pd.DataFrame({k: v for k, v in el.items() if isinstance(v, dict)}).T)
        st.caption("chance_share_random_time = share of test windows that have an alarm in the 60 minutes before "
                   "them, i.e. the hit rate you would expect if episodes started at random times.")
        ws = parquet("windows_scored.parquet")
        if ws is not None:
            t = ws[ws["split"] == "test"]
            fig = px.line(t, x="window_start", y="errors", title="Test period: error-like lines per 5-min window")
            for v, color in [("CONFIRM", "red"), ("WATCH", "orange")]:
                pts = t[t["verdict"] == v]
                fig.add_scatter(x=pts["window_start"], y=pts["errors"], mode="markers", name=v,
                                marker=dict(color=color, size=7))
            pts = t[t["alert_lines"] > 0]
            fig.add_scatter(x=pts["window_start"], y=[0] * len(pts), mode="markers", name="window has alert lines",
                            marker=dict(symbol="line-ns-open", size=12, color="gray"))
            st.plotly_chart(fig, width="stretch")

with tabs["Agents"]:
    if findings is None:
        st.warning(RUN_FIRST)
    else:
        agents, route = findings["agents"], findings["route"]
        color = {"ok": "#c8e6c9", "error": "#ffcdd2"}

        def box(name, label):
            a = agents.get(name)
            fill = color.get(a["status"], "#eeeeee") if a else "#eeeeee"
            extra = f"\\n{a['status']} · {a['runtime_s']} s" if a else "\\nnot run"
            return f'{name} [label="{label}{extra}", fillcolor="{fill}"];'

        dot = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fontname="Helvetica"];',
               'START [shape=circle, fillcolor="#eeeeee"]; END [shape=doublecircle, fillcolor="#eeeeee"];',
               box("sentinel", "Sentinel agent\\nparse · Drain3 · windows · EDA"),
               box("pathologist", "Pathologist agent\\ndetectors · Skeptic · signals · eval"),
               box("router", f"Router\\nroute = {route}"),
               box("findings_detailed", "Findings: detailed\\n(CONFIRM found)"),
               box("findings_review", "Findings: review\\n(WATCH only)"),
               box("findings_normal", "Findings: normal\\n(no anomalies)"),
               "START -> sentinel -> pathologist -> router;"]
        for m in ["detailed", "review", "normal"]:
            style = "penwidth=3" if m == route else "style=dashed, color=gray"
            dot += [f"router -> findings_{m} [{style}];", f"findings_{m} -> END;"]
        dot.append("}")
        st.graphviz_chart("\n".join(dot))
        st.dataframe(pd.DataFrame(agents).T, width="stretch")
        st.caption("Shared state holds summaries and file paths only, never raw log lines.")
        summary = OUT / "summary.md"
        if summary.exists():
            st.markdown(summary.read_text(encoding="utf-8"))


with tabs["Log Explorer"]:
    if not (OUT / "structured_logs.parquet").exists():
        st.warning(RUN_FIRST)
    else:
        t0, t1 = pd.Timestamp(eda["time_start"]).floor("h"), pd.Timestamp(eda["time_end"]).ceil("h")
        c = st.columns(2)
        start = c[0].date_input("From", t0.date(), min_value=t0.date(), max_value=t1.date())
        end = c[1].date_input("To (inclusive)", t0.date() + pd.Timedelta("1D") if t1 - t0 > pd.Timedelta("1D")
                              else t1.date(), min_value=t0.date(), max_value=t1.date())
        c = st.columns(4)
        comps = c[0].multiselect("Component", list(eda["component_counts"]))
        levels = c[1].multiselect("Level", list(eda["level_counts"]))
        node = c[2].text_input("Node starts with", placeholder="e.g. R30-M0 or R30-M0-N9-C:J16-U01")
        text = c[3].text_input("Message contains")
        mtime = (OUT / "structured_logs.parquet").stat().st_mtime
        rows = explore(mtime, str(pd.Timestamp(start)), str(pd.Timestamp(end) + pd.Timedelta("1D")),
                       tuple(comps), tuple(levels))
        if node:
            rows = rows[rows["node"].astype(str).str.startswith(node)]
        if text:
            rows = rows[rows["message"].str.contains(text, case=False, regex=False)]
        st.markdown(f"**{len(rows):,}** matching lines ({eda['run']}); showing the first 1,000.")
        st.dataframe(rows.head(1000), hide_index=True, height=480)
