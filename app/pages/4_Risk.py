# app/pages/4_Risk.py
# Risk page: how well the Forecaster warns BEFORE an incident starts, at an alert budget you choose.
# The slider re-grades the saved forecasts with the same rules as the Forecaster
# (threshold chosen on the validation range, used once on the test range), so at 3 alerts per day
# it shows exactly the numbers in forecast_eval.json.

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from style import INCIDENT_BAND, INK_SOFT, NEUTRAL, SERIES, STATUS, tidy
from utils import get_cfg, load_json, load_parquet

from src.evaluation.forecast_metrics import evaluate_budget

st.set_page_config(page_title="Risk", layout="wide")
cfg = get_cfg()
WINDOW = cfg["features"]["window_minutes"]
st.title("Risk: warnings before an incident starts")
st.caption("Every 5 minutes the Forecaster gives the chance that a NEW incident starts within the next "
           "30 or 60 minutes. An engineer only accepts a few alerts per day, so we grade it at an alert "
           "budget: the threshold is set on the validation range to give that many alerts per day.")

ev = load_json("forecast_eval")
predictions = load_parquet("predictions")
incidents = load_parquet("incidents")
onsets = incidents.set_index("incident_id")["start"]

c1, c2 = st.columns([1, 2])
horizon = c1.radio("Horizon (minutes ahead)", cfg["forecaster"]["horizons_minutes"][::-1], horizontal=True)
budget = c2.slider("Alert budget: alerts per day you accept", 1, 10, cfg["forecaster"]["default_budget"])
h = ev["horizons"][str(horizon)]


@st.cache_data
def grade(budget: int, horizon: int) -> dict:
    """Re-grade the saved forecasts at one budget (cached: moving the slider back is instant)."""
    return evaluate_budget(predictions, onsets, ev["split"], budget, horizon, WINDOW)


r = grade(budget, horizon)

# ---------------- Headline numbers at this budget ----------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Test incidents warned", f"{r['warned']} of {r['incidents']}", f"{r['recall']:.0%}", delta_color="off")
m2.metric("Median warning time", f"{r['median_lead_minutes']} min" if r["median_lead_minutes"] else "none")
m3.metric("False alarms per day", r["false_alarms_per_day"])
m4.metric("Alerts that were right", f"{r['alert_precision']:.0%}")
st.caption(f"Test range: {ev['test_days']} days, {ev['test_incidents']} incidents, threshold "
           f"{r['threshold']:.4f}. One incident = {1 / r['incidents']:.1%} of recall, so small "
           f"differences are noise.")

# ---------------- Model vs baselines across budgets ----------------
st.subheader("Our forecast vs two simple rules")
budgets = list(range(1, 11))
fig = go.Figure()
fig.add_trace(go.Scatter(x=budgets, y=[grade(b, horizon)["recall"] * 100 for b in budgets],
                         mode="lines+markers", name="Our forecast", line=dict(color=SERIES["model"]),
                         hovertemplate="%{x} alerts/day: %{y:.0f}% warned<extra></extra>"))
for key, name, color in [("severe_count", "Severe lines in last 30 min", SERIES["severe_baseline"]),
                         ("recent_incident", "Incident in last 6 hours", SERIES["recent_baseline"])]:
    base = h["baselines"][key]
    xs = sorted(int(b) for b in base)
    fig.add_trace(go.Scatter(x=xs, y=[base[str(b)]["recall"] * 100 for b in xs], mode="markers",
                             name=f"Baseline: {name}", marker=dict(color=color, size=10, symbol="diamond"),
                             hovertemplate="%{x} alerts/day: %{y:.0f}% warned<extra></extra>"))
rnd = h["baselines"].get("random")
if rnd:
    xs = sorted(int(b) for b in rnd)
    mid = [rnd[str(b)]["warned"] / rnd[str(b)]["incidents"] * 100 for b in xs]
    lo = [rnd[str(b)]["warned_low"] / rnd[str(b)]["incidents"] * 100 for b in xs]
    hi = [rnd[str(b)]["warned_high"] / rnd[str(b)]["incidents"] * 100 for b in xs]
    fig.add_trace(go.Scatter(x=xs, y=mid, mode="markers", name="Baseline: random alarm (95% range)",
                             marker=dict(color=NEUTRAL, size=9),
                             error_y=dict(type="data", symmetric=False, color=NEUTRAL,
                                          array=[h_ - m for h_, m in zip(hi, mid)],
                                          arrayminus=[m - l for m, l in zip(mid, lo)]),
                             hovertemplate="%{x} alerts/day: %{y:.0f}% warned by chance<extra></extra>"))
fig.add_vline(x=budget, line=dict(color=INK_SOFT, dash="dot"))
fig.update_layout(hovermode="closest")
st.plotly_chart(tidy(fig, height=320, x_title="alerts per day", y_title="test incidents warned (%)"),
                width="stretch")
st.caption(f"Baselines were graded at 1, 3 and 5 alerts per day only. The grey bars show what alerts at "
           f"random moments get by chance; a random alert also gets about 30 min of lead time, so lead time "
           f"alone proves nothing. PR AUC over all windows: forecast "
           f"{h.get('pr_auc')}, severe lines {h.get('pr_auc_severe_baseline')}, recent incident "
           f"{h.get('pr_auc_recent_baseline')}, base rate {h['positives_share_test']}. The ranking is weak "
           f"overall; the value is only in the few highest scores.")

# ---------------- Risk over time ----------------
st.subheader("Risk over time (test range)")
test = predictions[predictions["split"] == "test"].sort_values("window")
test_onsets = incidents[incidents["split"] == "test"].sort_values("start")
warned = [i for i, lead in r["per_incident_lead"].items() if lead is not None]
default_day = (onsets[warned[0]] if warned else test_onsets["start"].iloc[0]).date()
day = st.date_input("Day to show", default_day, min_value=test["window"].min().date(),
                    max_value=test["window"].max().date())
start = pd.Timestamp(day) - pd.Timedelta(hours=6)
end = pd.Timestamp(day) + pd.Timedelta(days=1)
part = test[(test["window"] >= start) & (test["window"] < end)]

fig = go.Figure()
fig.add_trace(go.Scatter(x=part["window"] + pd.Timedelta(minutes=WINDOW), y=part[f"prob_{horizon}"] * 100,
                         mode="lines", name="Forecast", line=dict(color=SERIES["model"]),
                         hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
fig.add_hline(y=r["threshold"] * 100, line=dict(color=STATUS["High"], dash="dash"),
              annotation_text=f"alert threshold at {budget}/day", annotation_font_color=INK_SOFT)
alerts = r["alert_times"][(r["alert_times"] >= start) & (r["alert_times"] < end)]
if len(alerts):
    at = part.set_index(part["window"] + pd.Timedelta(minutes=WINDOW))[f"prob_{horizon}"]
    fig.add_trace(go.Scatter(x=alerts, y=at.reindex(alerts).to_numpy() * 100, mode="markers",
                             name="Alert fired", marker=dict(color=STATUS["High"], size=10, symbol="triangle-up")))
for inc in test_onsets[(test_onsets["start"] >= start) & (test_onsets["start"] < end)].itertuples():
    fig.add_vrect(x0=inc.start, x1=max(inc.end, inc.start + pd.Timedelta(minutes=WINDOW)),
                  fillcolor=INCIDENT_BAND, line_width=0)
    fig.add_annotation(x=inc.start, y=1, yref="paper", text=inc.incident_id, showarrow=False,
                       font=dict(color=INK_SOFT, size=11))
st.plotly_chart(tidy(fig, height=340, y_title=f"chance of a new incident within {horizon} min (%)"),
                width="stretch")
st.caption("Red bands are real incidents (labels, shown only to grade). A triangle before a band is a "
           "warning in time; a triangle with no band after it is a false alarm. Low percentages are normal: "
           "incidents are rare.")

# ---------------- Which incidents get warned ----------------
s1, s2 = st.columns(2)
with s1:
    st.subheader(f"Warned per category (at {cfg['forecaster']['default_budget']}/day)")
    rows = [{"Category": k, "Incidents": v["incidents"], "Warned": v["warned"], "Share": f"{v['recall']:.0%}"}
            for k, v in h["per_category"]["category"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Categories with 1 or 2 incidents say little either way.")
with s2:
    st.subheader("What the model looks at most")
    imp = pd.DataFrame(ev["feature_importance"]).head(8)
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["text"], orientation="h",
                           marker_color=SERIES["model"], hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(tidy(fig, height=300, x_title="drop in PR AUC when the feature is shuffled"),
                    width="stretch")
    st.caption("Small numbers: no single feature carries the forecast, which matches the weak overall ranking.")
