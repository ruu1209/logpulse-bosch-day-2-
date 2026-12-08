# app/pages/3_Incidents.py
# Incidents page: every real incident, and for one incident what the Detective found
# (timeline, root cause candidate, spread, blast radius) and what the Recommender suggests.
# Incidents come from the BGL labels, so this page EXPLAINS past problems; nothing here is graded.

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from style import INK_SOFT, NEUTRAL, STATUS, tidy
from utils import get_cfg, load_parquet

from src.day2.evidence_store import EvidenceStore

st.set_page_config(page_title="Incidents", layout="wide")
st.title("Incidents: what happened, where it spread, what to do")
st.caption("An incident is a burst of real alert lines (from the BGL labels). The Detective builds its "
           "timeline and a root cause CANDIDATE; the Recommender suggests actions from the playbook.")


@st.cache_resource
def get_store():
    """One Evidence Store for the whole page (it re-reads files only when they change)."""
    return EvidenceStore(get_cfg())


store = get_store()
incidents = load_parquet("incidents")

# ---------------- Summary ----------------
a, b, c, d = st.columns(4)
a.metric("Incidents", len(incidents))
for col, split in zip((b, c, d), ("train", "validation", "test")):
    col.metric(f"{split.capitalize()} range", int((incidents["split"] == split).sum()))

by_cat = incidents.groupby(["category", "split"]).size().unstack(fill_value=0)
by_cat = by_cat.reindex(columns=["train", "validation", "test"], fill_value=0)
by_cat = (by_cat / by_cat.sum() * 100).round(0)     # share of each range, in %
fig = go.Figure()
for category, row in by_cat.iterrows():
    fig.add_trace(go.Bar(name=category, y=[s.capitalize() for s in row.index], x=row.values,
                         orientation="h", hovertemplate=f"{category}: %{{x:.0f}}%<extra></extra>"))
fig.update_layout(barmode="stack")
st.plotly_chart(tidy(fig, height=220, x_title="share of incidents in that range (%)"), width="stretch")
st.caption("Distribution shift: the train range is mostly kernel incidents, the test range mostly "
           "application / job incidents. The Forecaster learns one kind and is tested on another.")

# ---------------- Pick an incident ----------------
st.header("Look inside one incident")
f1, f2 = st.columns(2)
split = f1.selectbox("Range", ["test", "validation", "train", "all"])
categories = sorted(incidents["category"].unique())
chosen = f2.multiselect("Category", categories, default=categories)
rows = incidents if split == "all" else incidents[incidents["split"] == split]
rows = rows[rows["category"].isin(chosen)].sort_values("start", ascending=False)
if rows.empty:
    st.info("No incident matches these filters.")
    st.stop()

labels = [f"{r.incident_id} | {r.start:%Y-%m-%d %H:%M} | {r.category} | {r.top_alert_type} | "
          f"{r.n_alert_lines} alert lines" for r in rows.itertuples()]
incident_id = st.selectbox("Incident (newest first)", labels).split(" | ")[0]
inc = store.get_incident(incident_id)
timeline = store.get_timeline(incident_id)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Duration", f"{inc['duration_minutes']:.1f} min")
m2.metric("Alert lines", f"{inc['n_alert_lines']:,}")
m3.metric("Midplanes touched", inc["n_midplanes"])
m4.metric("Nodes touched", inc["n_nodes"])
st.write(f"**{incident_id}** started {inc['start']} on {inc.get('first_midplane')}, "
         f"category {inc['category']}, main alert type {inc['top_alert_type']}.")

# ---------------- Root cause candidate ----------------
st.subheader("Root cause candidate")
root = (timeline or {}).get("root_cause_candidate")
if root:
    st.write(f"**{root['event']}** on {root['midplane']}, first seen {root['first_seen']} "
             f"({root['minutes_before_onset']} min before the onset), confidence {root['confidence']}.")
    st.caption(root.get("why", ""))
    if not root.get("minutes_before_onset"):
        st.warning("This candidate appeared right at the onset, so it mostly re-describes the incident. "
                   "That is true for most BGL incidents: the log rarely shows a cause before the alerts.")
else:
    st.info("The Detective found no root cause candidate for this incident.")

# ---------------- Timeline chart ----------------
st.subheader("Timeline: event types around the onset")
events = pd.DataFrame((timeline or {}).get("timeline") or [])
if events.empty:
    st.info("No timeline for this incident (correlations.json missing?).")
else:
    events["label"] = events["event"].str.slice(0, 60)
    fig = go.Figure()
    for severe, color, name in [(False, NEUTRAL, "other events"), (True, STATUS["High"], "severe events")]:
        part = events[events["severe"] == severe]
        fig.add_trace(go.Scatter(
            x=part["minutes_from_start"], y=part["label"], mode="markers", name=name,
            marker=dict(color=color, size=8 + 2 * (part["count"].clip(upper=200) ** 0.4)),
            customdata=part[["count", "midplane", "level"]],
            hovertemplate="%{y}<br>%{x} min from onset<br>%{customdata[0]} lines on "
                          "%{customdata[1]}, worst level %{customdata[2]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK_SOFT, dash="dot"))
    fig.update_layout(hovermode="closest")
    st.plotly_chart(tidy(fig, height=max(300, 22 * len(events)), x_title="minutes from onset (0 = onset)"),
                    width="stretch")
    st.caption("Each dot is one event type, placed where it was first seen. Bigger dot = more lines. "
               "Left of the dotted line = before the incident started.")

# ---------------- Spread and blast radius ----------------
s1, s2 = st.columns(2)
with s1:
    st.subheader("How it spread")
    spread = pd.DataFrame((timeline or {}).get("spread_path") or [])
    if spread.empty:
        st.info("No spread path recorded.")
    else:
        st.dataframe(spread.rename(columns={"midplane": "Midplane", "first_severe_at": "First severe line",
                                            "lag_minutes": "Minutes after the first"}),
                     hide_index=True, width="stretch", height=240)
with s2:
    st.subheader("Blast radius")
    blast = (timeline or {}).get("blast_radius") or {}
    if blast:
        st.write(f"{blast.get('racks')} rack(s), {blast.get('midplanes')} midplane(s), "
                 f"{blast.get('node_cards')} node card(s), {blast.get('nodes')} node(s).")
        st.caption("Racks: " + ", ".join(blast.get("rack_list") or [])[:400])
    else:
        st.info("No blast radius recorded.")

# ---------------- Recommendations ----------------
st.subheader("What to do (Recommender)")
recs = store.get_recommendations(incident_id)
if not recs:
    st.info("No recommendations for this incident.")
for rec in recs:
    with st.container(border=True):
        st.markdown(f"**{rec['rank']}. {rec['action']}**")
        st.write(f"Urgency: {rec['urgency']} | confidence {rec['confidence']} | "
                 f"expected recovery about {rec['expected_recovery_minutes']} min | {rec['source']}")
        st.caption(rec["why"])
st.caption("Recovery time is a proxy: BGL has no repair tickets, so it is how long similar alert bursts "
           "lasted in the TRAIN range.")
