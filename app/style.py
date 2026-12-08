# app/style.py
# One shared look for every chart in the dashboard, so all pages read as one system.
#
# Rules we follow (from a data visualisation checklist):
#   * colour follows the THING, never its rank: the model is always blue, the
#     "severe count" baseline always orange, the "recent incident" baseline always aqua
#   * risk levels use the reserved status colours and ALWAYS come with a text label
#     (High / Medium / Low), so colour is never the only signal
#   * thin marks (2 px lines), faint grid, one y axis per chart, hover tooltips on
#   * text is always grey or black ink, never the series colour

import plotly.graph_objects as go

# Categorical slots, in fixed order (validated colour blind safe as a set).
SERIES = {
    "model": "#257de0",            # our Forecaster / our agents
    "severe_baseline": "#f47230",  # baseline 1: severe lines above a threshold
    "recent_baseline": "#00b894",  # baseline 2: an incident happened in the last 6 hours
    "volume": "#6a4ce2",           # log volume
}
# Status colours: reserved for risk and verdicts, never used for a data series.
STATUS = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#0aac23",
          "confirmed": "#dc3c3d", "downgraded": "#f18a59", "rejected": "#9c9c9c"}
ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}   # icon + label, never colour alone

INK = "#191919"          # primary text
INK_SOFT = "#666666"     # axis titles, legends, captions
GRID = "#e7e7e7"         # hairline gridlines
AXIS = "#c2c2c2"         # baseline / axis line
NEUTRAL = "#9c9c9c"      # context data (e.g. all log volume behind highlights)
INCIDENT_BAND = "rgba(220, 60, 61, 0.12)"   # light wash marking real incidents


def tidy(fig: go.Figure, height: int = 360, y_title: str = None, x_title: str = None) -> go.Figure:
    """Apply the shared look to any plotly figure."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_SOFT)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=INK_SOFT),
                     title_text=x_title, title_font=dict(color=INK_SOFT))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK_SOFT),
                     title_text=y_title, title_font=dict(color=INK_SOFT))
    fig.update_traces(selector=dict(type="scatter"), line=dict(width=2))
    return fig


def level_label(level: str) -> str:
    """'High' -> '🔴 High' (icon and word together)."""
    return f"{ICON.get(level, '')} {level}".strip()
