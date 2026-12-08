# app/pages/2_Anomalies.py
# Anomalies page: Day 1 steps 4 and 5 (early anomalies with evidence, Doctor vs Skeptic).

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import load_json, load_parquet

st.set_page_config(page_title="Anomalies", layout="wide")
st.title("Anomalies: the Doctor flags, the Skeptic checks")

verified = load_json("verified")
findings = load_json("findings")
feat = load_parquet("features")
all_items = verified["findings"]

# ---------------- Funnel ----------------
s = verified["summary"]
a, b, c, d = st.columns(4)
a.metric("Flagged by the Doctor", s["candidates"])
b.metric("Confirmed", s["confirmed"])
c.metric("Downgraded", s["downgraded"])
d.metric("Rejected as noise", s["rejected"])

# ---------------- Timeline ----------------
st.header("Timeline")
metric = st.selectbox("Metric to plot", ["n_lines", "n_severe", "severe_rate", "n_new_events", "event_entropy"])
series = feat.set_index("window")[metric].resample("1h").max()   # hourly maximum keeps the chart light

fig = go.Figure()
fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines", name=metric,
                         line=dict(color="#9aa0a6", width=1)))
colors = {"confirmed": "#d62728", "downgraded": "#ff7f0e", "rejected": "#7f7f7f"}
indexed = feat.set_index("window")
for verdict, color in colors.items():
    peaks = [pd.Timestamp(x["peak_window"]) for x in all_items if x["verdict"] == verdict]
    if peaks:
        fig.add_trace(go.Scatter(x=peaks, y=indexed.loc[peaks, metric], mode="markers",
                                 name=verdict, marker=dict(color=color, size=9)))
fig.update_layout(height=420, margin=dict(t=20))
st.plotly_chart(fig)
st.caption("Each dot is the worst window of one anomaly. The Skeptic removes the grey dots.")

# ---------------- Table ----------------
st.header("All anomalies")
chosen = st.multiselect("Show verdicts", list(colors.keys()), default=["confirmed", "downgraded"])
rows = [x for x in all_items if x["verdict"] in chosen]
table = pd.DataFrame([{
    "Worst window": x["peak_window"], "Where": x["scope"], "Score": x["score"],
    "Verdict": x["verdict"], "Detectors": " + ".join(x["detectors"]),
    "Why flagged": "; ".join(x["reasons"]),
} for x in rows])
st.dataframe(table, hide_index=True)

# ---------------- Detail with evidence ----------------
st.header("Look inside one anomaly")
if rows:
    labels = [f"{x['peak_window']} | {x['verdict']} | {x['scope']} | score {x['score']}" for x in rows]
    pick = rows[labels.index(st.selectbox("Pick an anomaly", labels))]

    st.markdown("**Why the Doctor flagged it**")
    for r in pick["reasons"]:
        st.write("- " + r)

    st.markdown(f"**What the Skeptic decided: {pick['verdict']}**")
    for n in pick["skeptic_notes"]:
        st.write("- " + n)

    # Evidence is stored only for the top confirmed anomalies.
    stored = {f["peak_window"]: f for f in findings["top_findings"]}
    found = stored.get(pick["peak_window"])
    if found:
        st.markdown("**Evidence: real log lines from the worst window**")
        st.code("\n".join(found["evidence"]), language="text")
        st.markdown("**Metrics in that window**")
        st.json(found["peak_metrics"])
    else:
        st.caption("Log lines are stored only for the top confirmed anomalies.")
else:
    st.info("Pick at least one verdict above.")
