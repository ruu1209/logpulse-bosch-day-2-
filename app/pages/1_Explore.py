# app/pages/1_Explore.py
# Explore page: Day 1 steps 1 to 3 (ingest, parse and structure, key events and metrics).

import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st

from utils import load_json, load_parquet, get_path

st.set_page_config(page_title="Explore the logs", layout="wide")
st.title("Explore the logs")

eda = load_json("eda_summary")
catalog = load_json("templates")

# ---------------- Step 1: ingest and explore ----------------
st.header("1. The dataset")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Log lines", f"{eda['total_lines']:,}")
c2.metric("Days covered", eda["days"])
c3.metric("Nodes", f"{eda['n_nodes']:,}")
c4.metric("Racks", eda["n_racks"])

left, right = st.columns(2)
with left:
    st.markdown("**Lines per severity level** (log scale)")
    levels = eda["level_counts"]
    st.plotly_chart(px.bar(x=list(levels.keys()), y=list(levels.values()), log_y=True,
                           labels={"x": "level", "y": "lines"}))
with right:
    st.markdown("**Busiest software components**")
    comps = eda["component_counts"]
    st.plotly_chart(px.bar(x=list(comps.keys()), y=list(comps.values()),
                           labels={"x": "component", "y": "lines"}))

# ---------------- Step 2: parse and structure ----------------
st.header("2. From raw line to structured data")
st.write("The Reader splits each line into fields, masks the parts that change every time "
         "(numbers, addresses, node ids) and maps the message to a template and an event.")

# Read only the first few thousand rows, not the whole file.
cols = ["timestamp", "node", "level", "content", "clean_content", "template_id", "event_id"]
batch = next(pq.ParquetFile(get_path("parsed")).iter_batches(batch_size=5000, columns=cols))
sample = batch.to_pandas().sample(8, random_state=1)
template_text = {t["template_id"]: t["template"] for t in catalog["templates"]}
sample["template"] = sample["template_id"].map(template_text)
st.dataframe(sample[["timestamp", "node", "level", "content", "clean_content", "template", "event_id"]], hide_index=True)

st.markdown("**Meaning merge (MiniLM + DBSCAN)**")
m1, m2 = st.columns(2)
m1.metric("Templates from Drain3", f"{eda['n_templates']:,}")
m2.metric("Events after merging", f"{eda['n_events']:,}")
merged = [e for e in catalog["events"] if e["n_templates"] > 1]
merged.sort(key=lambda e: -e["n_templates"])
if merged:
    st.caption("Events that were made by merging several templates:")
    st.dataframe(pd.DataFrame(merged[:10])[["event_id", "representative", "n_templates",
                                            "line_count", "severe_share"]], hide_index=True)
else:
    st.caption("No templates were merged with the current eps setting.")

# ---------------- Step 3: key events and metrics ----------------
st.header("3. Key events and baseline metrics")
top = pd.DataFrame(eda["top_events"])
top["event"] = top["representative"].str.slice(0, 70)
fig = px.bar(top.head(10), x="lines", y="event", orientation="h")
fig.update_yaxes(autorange="reversed")
st.markdown("**Most frequent events**")
st.plotly_chart(fig)

st.markdown("**Events with the most severe lines**")
severe = pd.DataFrame(eda["top_severe_events"])
st.dataframe(severe[["event_id", "representative", "severe_lines", "lines"]], hide_index=True)

daily = load_parquet("daily_metrics")
st.markdown("**Log volume per day** (log scale)")
st.plotly_chart(px.line(daily, x="day", y=["lines", "severe_lines"], log_y=True))
st.markdown("**Share of severe lines per day**")
st.plotly_chart(px.line(daily, x="day", y="error_rate"))
