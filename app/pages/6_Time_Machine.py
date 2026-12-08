# app/pages/6_Time_Machine.py
# Time Machine: pick a real TEST incident, rewind to before it started, and step forward in
# 5 minute steps. At each moment every agent only knows the data up to that moment
# (src.orchestrator.graph.run_replay slices the saved outputs by time; nothing is retrained).
# This shows honestly whether, and how early, LogPulse would have warned.

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from style import INK_SOFT, SERIES, STATUS, level_label, tidy
from utils import get_cfg, load_json, load_parquet

from src.orchestrator.graph import run_replay

st.set_page_config(page_title="Time Machine", layout="wide")
cfg = get_cfg()
H = cfg["forecaster"]["main_horizon"]
STEP = cfg["orchestrator"]["replay_step_minutes"]
REWIND = cfg["orchestrator"]["replay_rewind_hours"] * 60
st.title("Time Machine: what did LogPulse know, and when?")
st.caption("Pick a real incident from the TEST range (never used for training or tuning), rewind, and "
           "step forward. Each agent sees only what had happened up to the chosen moment.")

index = load_json("replay_index")
ev = load_json("forecast_eval")
predictions = load_parquet("predictions")
threshold = ev["horizons"][str(H)]["budgets"][str(index["default_budget"])]["threshold"]

# ---------------- Pick an incident ----------------
items = sorted(index["incidents"], key=lambda i: (not i["warned_at_default_budget"], i["onset"]))
n_warned = sum(i["warned_at_default_budget"] for i in items)
st.write(f"At {index['default_budget']} alerts per day, the Forecaster warned **{n_warned} of {len(items)}** "
         f"test incidents within {H} min before the onset. Warned ones are listed first.")


def label(i: dict) -> str:
    warn = f"warned {i['lead_minutes']:.0f} min ahead" if i["warned_at_default_budget"] else "no warning"
    return f"{i['incident_id']} | {i['onset'][:16]} | {i['category']} | {warn}"


pick = items[[label(i) for i in items].index(st.selectbox("Test incident", [label(i) for i in items]))]
onset = pd.Timestamp(pick["onset"])
offset = st.slider("Minutes relative to the onset (negative = before it started)",
                   -REWIND, 30, -30, step=STEP)
at_time = onset + pd.Timedelta(minutes=offset)
st.markdown(f"### It is now {at_time:%Y-%m-%d %H:%M}  ({abs(offset)} min {'before' if offset < 0 else 'after'} "
            f"the onset)")


@st.cache_data(show_spinner="Replaying the agents...")
def replay(at: str) -> dict:
    """What every agent knew at this time (cached, so stepping back and forth is instant)."""
    return run_replay(at)["summaries"]


s = replay(str(at_time))

# ---------------- What each agent knew ----------------
c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.markdown("**Reader**: log lines")
    st.write(f"{s['reader']['lines_last_hour']:,} lines in the last hour, "
             f"{s['reader']['severe_last_hour']:,} of them severe.")
with c2.container(border=True):
    st.markdown("**Doctor + Skeptic**: anomalies")
    verdicts = s["skeptic"]["verdicts_last_6h"]
    st.write(f"{s['doctor']['anomalies_last_6h']} flagged in the last 6 hours"
             + (f" ({', '.join(f'{v} {k}' for k, v in verdicts.items())})." if verdicts else "."))
with c3.container(border=True):
    st.markdown("**Detective**: incidents so far")
    d = s["detective"]
    mins = d["minutes_since_last_incident_start"]
    st.write(f"Last one: {d['last_incident']}, started {mins / 60:.1f} hours ago." if mins is not None
             else "No incident yet.")

f = s["forecaster"]
with st.container(border=True):
    st.markdown("**Forecaster**: risk of a new incident in the next hour")
    if f.get("prediction_id"):
        level = f[f"level_{H}"]
        fired = f[f"prob_{H}"] >= threshold
        st.markdown(f"{level_label(level)} | {f[f'prob_{H}']:.1%} | most likely near {f['top_midplane']} | "
                    + ("**ALERT FIRED** (above the alert threshold)" if fired else "below the alert threshold"))
        for reason in f["reasons"]:
            st.caption("- " + reason)
    else:
        st.write("No forecast yet at this time.")

recs = s["recommender"]["recommendations"]
with st.container(border=True):
    st.markdown("**Recommender**: what to do")
    if recs:
        st.caption(f"For the alert at {s['recommender']['alert_window']} (actions are written only when an "
                   f"alert fires, about {index['default_budget']} per day).")
    for rec in recs[:2]:
        st.write(f"{rec['rank']}. {rec['action']} (urgency {rec['urgency']}, confidence {rec['confidence']})")
    if not recs:
        st.write("No alert in the last hour, so nothing to do yet.")

with st.container(border=True):
    st.markdown("**Advisor**: \"what should I do now?\"")
    st.write(s["advisor"]["answer"])
    st.caption(f"Answered by: {s['advisor']['mode']}")

# ---------------- Risk leading up to now ----------------
known = predictions[(predictions["window"] >= at_time - pd.Timedelta(minutes=REWIND)) &
                    (predictions["window"] + pd.Timedelta(minutes=cfg["features"]["window_minutes"]) <= at_time)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=known["window"] + pd.Timedelta(minutes=5), y=known[f"prob_{H}"] * 100,
                         mode="lines", name="Forecast (known at that time)", line=dict(color=SERIES["model"]),
                         hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
fig.add_hline(y=threshold * 100, line=dict(color=STATUS["High"], dash="dash"),
              annotation_text=f"alert threshold ({index['default_budget']}/day)", annotation_font_color=INK_SOFT)
fig.add_vline(x=onset, line=dict(color=STATUS["High"], dash="dot"))
fig.add_annotation(x=onset, y=1, yref="paper", text="real onset (the agents cannot see this)",
                   showarrow=False, font=dict(color=INK_SOFT, size=11))
fig.update_xaxes(range=[onset - pd.Timedelta(minutes=REWIND), onset + pd.Timedelta(minutes=30)])
st.plotly_chart(tidy(fig, height=320, y_title=f"chance of a new incident within {H} min (%)"), width="stretch")
if pick["warned_at_default_budget"]:
    st.success(f"An alert fired {pick['lead_minutes']} min before {pick['incident_id']} started.")
else:
    st.warning(f"No alert fired in the {H} min before {pick['incident_id']} started. Most test incidents "
               f"look like this: the log gives no early sign the model can use.")
