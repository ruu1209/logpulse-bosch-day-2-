# app/Home.py
# Home page: the business story in three numbers, the funnel from raw log lines to a few
# warnings, how our forecast compares with two simple baselines, and what every agent did.
# Run from the project root:  streamlit run app/Home.py
# Every number here is read from saved files; nothing heavy runs inside the UI.

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from style import SERIES, NEUTRAL, tidy
from utils import get_cfg, headline_numbers, load_json, load_json_optional

st.set_page_config(page_title="LogPulse", layout="wide")
cfg = get_cfg()
H, BUDGET = cfg["forecaster"]["main_horizon"], cfg["forecaster"]["default_budget"]

st.title("LogPulse: fewer alerts, earlier warnings, clear next steps")
st.caption("Seven agents read 7 months of logs from the Blue Gene/L supercomputer (BGL). "
           "They cut the noise, warn before incidents start, and say what to do. "
           "All data can stay on premise: the Advisor runs on a local LLM by default.")

hn = headline_numbers()

# ---------------- The three headline numbers ----------------
st.subheader("The three numbers")
c1, c2, c3 = st.columns(3)
if "lead" in hn:
    c1.metric("Warning before an incident starts", f"{hn['lead']:.0f} min",
              help=f"Median lead time on the TEST range (last 20% of time, never used for tuning), "
                   f"at {BUDGET} alerts per day, horizon {H} min.")
    c1.caption(f"{hn['warned']} of {hn['incidents']} test incidents warned ({hn['recall']:.0%}). "
               f"The rest came with no warning.")
c2.metric("Raw log lines per confirmed anomaly", f"{hn['raw_lines'] / hn['confirmed']:,.0f}",
          help="4.7 million raw lines became a short list of confirmed anomalies.")
c2.caption(f"{hn['raw_lines']:,} lines -> {hn['confirmed']:,} confirmed anomalies"
           + (f" -> about {hn['alerts_per_day']:.1f} forecast alerts per day" if "alerts_per_day" in hn else ""))
c3.metric("False alarms per day (test range)", f"{hn['skeptic_false_per_day']:.2f}",
          delta=f"{hn['skeptic_false_per_day'] - hn['doctor_false_per_day']:+.2f} vs Doctor alone",
          delta_color="inverse")
c3.caption(f"Doctor alone: {hn['doctor_false_per_day']:.2f} per day. After the Skeptic's checks: "
           f"{hn['skeptic_false_per_day']:.2f} per day (confirmed anomalies only).")

# ---------------- Funnel ----------------
st.subheader("From raw lines to a few warnings")
val = load_json("validation")
eda = load_json("eda_summary")
rows = {r["name"]: r for r in val["rows"]}
feature_step = next((s for s in load_json("run_summary")["steps"] if s["step"] == "features"), {"result": {}})
stages = [("Raw log lines", eda["total_lines"]),
          ("5 minute windows with logs", int(feature_step["result"].get("windows_with_logs", 0))),
          ("Anomalies flagged by the Doctor", rows["Doctor (all flagged)"]["episodes"]),
          ("Confirmed by the Skeptic", rows["Skeptic: confirmed only"]["episodes"])]
fig = go.Figure(go.Bar(x=[v for _, v in stages], y=[s for s, _ in stages], orientation="h",
                       marker_color=[NEUTRAL, NEUTRAL, SERIES["model"], SERIES["model"]],
                       text=[f"{v:,}" for _, v in stages], textposition="outside",
                       hovertemplate="%{y}: %{x:,}<extra></extra>"))
fig.update_xaxes(type="log", title_text="count (log scale)")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(tidy(fig, height=260), width="stretch")
st.caption("Log scale: each step is many times smaller than the one before.")

# ---------------- Forecast vs baselines ----------------
ev = load_json_optional("forecast_eval")
st.subheader(f"Early warning: our forecast vs two simple rules ({H} min ahead, test range)")
if ev is None:
    st.info("Run Day 2 first: python -m src.day2.run_day2")
else:
    h = ev["horizons"][str(H)]
    table = []
    for b in map(str, cfg["forecaster"]["budgets_per_day"]):
        for name, src in [("Our forecast", h["budgets"]),
                          ("Baseline: severe lines in last 30 min", h["baselines"]["severe_count"]),
                          ("Baseline: incident in last 6 hours", h["baselines"]["recent_incident"])]:
            r = src[b]
            table.append({"Alert budget per day": int(b), "Method": name,
                          "Incidents warned": f"{r['warned']} of {r['incidents']} ({r['recall']:.0%})",
                          "Median lead (min)": r["median_lead_minutes"],
                          "False alarms per day": r["false_alarms_per_day"],
                          "Alerts that were right": f"{r['alert_precision']:.0%}"})
        rnd = h["baselines"].get("random", {}).get(b)
        if rnd:
            table.append({"Alert budget per day": int(b), "Method": "Baseline: random alarm (30 runs)",
                          "Incidents warned": f"{rnd['warned']:.0f} of {rnd['incidents']} ({rnd['recall']:.0%}), "
                                              f"range {rnd['warned_low']} to {rnd['warned_high']}",
                          "Median lead (min)": rnd["median_lead_minutes"],
                          "False alarms per day": rnd["false_alarms_per_day"],
                          "Alerts that were right": f"{rnd['alert_precision']:.0%}"})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption(f"Thresholds are chosen on the validation range to match each alert budget, then used once "
               f"on the test range ({ev['test_days']} days, {ev['test_incidents']} incidents). "
               f"PR AUC {h.get('pr_auc')} vs a base rate of {h['positives_share_test']}: the ranking is weak "
               f"overall, the value is in the few top warnings. A random alarm also shows about 30 min of lead time, "
               f"so lead time alone proves nothing; the comparison that matters is incidents warned per alert. "
               f"See the Risk page for details.")

# ---------------- Agents ----------------
st.subheader("The agents and what they did on the last run")
run = load_json("run_summary")
if "agents" in run:
    st.dataframe(pd.DataFrame([{
        "Agent": a["agent"].capitalize(), "Technique": a["kind"],
        "Seconds": a["seconds"], "Reused saved output": a["reused_cached_outputs"],
        "What it produced": ", ".join(f"{k}={v}" for k, v in a["result"].items() if k != "cached")[:180],
    } for a in run["agents"]]), hide_index=True, width="stretch")
st.markdown("**Day 1 pipeline steps**")
st.dataframe(pd.DataFrame([{"Step": s["label"], "Seconds": s["seconds"],
                            "What it produced": ", ".join(f"{k}={v}" for k, v in s["result"].items())}
                           for s in run["steps"]]), hide_index=True, width="stretch")

st.info("Honest limits: every BGL alert line is FATAL or FAILURE, so detecting alerts by severity partly "
        "measures the labels themselves. The real value is warning BEFORE the onset, which is harder: "
        "most test incidents still come without warning. BGL has no CPU or memory data, so error rate, "
        "new event types and severity mix stand in for them.")
