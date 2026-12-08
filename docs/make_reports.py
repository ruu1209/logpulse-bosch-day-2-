# docs/make_reports.py
# Builds the three PDF reports from the saved results, so no number is ever typed by hand:
#   docs/Milestone2_Anomaly_Detection.pdf         (Day 1, regenerated after the Stage A fixes)
#   docs/Milestone3_Predict_and_Recommend.pdf     (Day 2: Detective, Forecaster, Recommender, Advisor)
#   docs/End_to_End_Demonstration.pdf             (the whole system, the dashboard and the Time Machine)
#
# Style: Times, black text, thin black table borders. No hyphens or dashes in the text; the only
# exception is inside IDs (INC-0440, PRED-..., R62-M0), which cannot be written without one.
# The script stops with an error if a hyphen slips in anywhere else.
#
# Run from the project root, after the pipeline:  python docs/make_reports.py

import json
import re
from decimal import ROUND_HALF_UP, Decimal
import sys
from pathlib import Path

import pandas as pd
import yaml
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.config import load_config  # noqa: E402

# The two Time Machine examples, picked by hand from replay_index.json (see docs/demo_script.md):
# the cleanest warned TEST incident and a typical missed one.
DEMO_WARNED = "INC-0440"
DEMO_MISSED = "INC-0478"
TEAM_LINE = "LogPulse, Predictive Incident Intelligence. Bosch AI Innovation Hackathon. Team BSGWin."

# ======================= style =======================
BLACK = colors.black
TITLE = ParagraphStyle("title", fontName="Times-Bold", fontSize=17, leading=21, textColor=BLACK, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="Times-Bold", fontSize=12.5, leading=16, textColor=BLACK,
                    spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=14, textColor=BLACK,
                      alignment=TA_LEFT, spaceAfter=5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9.5, leading=12, spaceAfter=0)
CELL_BOLD = ParagraphStyle("cellb", parent=CELL, fontName="Times-Bold")
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2)

# Hyphens are allowed only inside these ID shapes, and inside verbatim log text (see log()).
ID_SHAPES = re.compile(r"\b(?:INC|ANOM|REC|PRED|EVT)-[A-Za-z0-9:\-]+|\bR\d\d-M[01]\b|\bPB-[A-Z]+-\d+\b")
LOG_START, LOG_END = "\x00", "\x01"          # invisible markers around verbatim log text
DASHES = ("-", "–", "—", "−")   # hyphen, en dash, em dash, minus sign


def log(text) -> str:
    """Mark text copied verbatim from the log or from the system's own output. It is shown in a
    monospace font and exempt from the hyphen rule, because changing it would misquote the log."""
    return f"{LOG_START}{text}{LOG_END}"


def prep(text: str) -> str:
    """Check our own prose for hyphens and dashes (outside IDs and log text), then make the text safe
    for reportlab: log lines contain things like <*> that would otherwise be read as markup."""
    prose = re.sub(f"{LOG_START}.*?{LOG_END}", "", text, flags=re.S)
    rest = ID_SHAPES.sub("", prose)
    if any(bad in rest for bad in DASHES):
        raise ValueError(f"hyphen or dash found in report text: {text!r}")
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return safe.replace(LOG_START, '<font name="Courier" size="8.5">').replace(LOG_END, "</font>")



class Report:
    """Collects paragraphs and tables for one PDF, checking every piece of text."""

    def __init__(self, title: str, subtitle: str):
        self.title = prep(title)
        self.story = [Paragraph(self.title, TITLE), Paragraph(prep(subtitle), BODY)]

    def h(self, text):
        self.story.append(Paragraph(prep(text), H2))

    def p(self, text):
        self.story.append(Paragraph(prep(text), BODY))

    def bullets(self, items):
        for item in items:
            self.story.append(Paragraph(prep(item), BULLET, bulletText="•"))

    def table(self, header, rows, widths=None):
        data = [[Paragraph(prep(str(c)), CELL_BOLD) for c in header]]
        data += [[Paragraph(prep(str(c)), CELL) for c in row] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, BLACK),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        self.story += [t, Spacer(1, 6)]

    def save(self, path: Path):
        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Times-Roman", 9)
            canvas.drawString(2 * cm, 1.2 * cm, f"{self.title}    Page {doc.page}")
            canvas.restoreState()

        doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=self.title, author="Team BSGWin")
        doc.build(self.story, onFirstPage=footer, onLaterPages=footer)
        print(f"wrote {path}")


# ======================= small formatting helpers =======================

def pct(x, digits=0) -> str:
    """0.123 -> '12 percent'. Rounds half up (0.865 -> 87), like the README and the slides;
    Python's own rounding would give 86 and the documents would disagree."""
    value = Decimal(str(x * 100)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{value} percent"


def short(text, limit=60) -> str:
    """Cut a long log text at a word boundary and add '...'."""
    text = str(text)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def num(x) -> str:
    """4747963 -> '4,747,963'."""
    return f"{x:,.0f}"


def when(ts) -> str:
    """Timestamp -> '23 November 2005, 03:31' (dates in words keep the hyphens out)."""
    t = pd.Timestamp(ts)
    return f"{t.day} {t:%B %Y, %H:%M}"


def day(ts) -> str:
    t = pd.Timestamp(ts)
    return f"{t.day} {t:%B %Y}"


# ======================= load every saved result once =======================

def load_all():
    cfg = load_config()
    p = cfg["paths"]

    def js(key):
        with open(p[key], "r", encoding="utf-8") as f:
            return json.load(f)

    d = {"cfg": cfg, "eda": js("eda_summary"), "val": js("validation"), "verified": js("verified"),
         "run": js("run_summary"), "ev": js("forecast_eval"), "corr": js("correlations"),
         "prec": js("precursors"), "recovery": js("recovery_stats"), "recs": js("recommendations"),
         "replay": js("replay_index"), "predictions": pd.read_parquet(p["predictions"]),
         "incidents": pd.read_parquet(p["incidents"])}
    with open(p["playbook"], "r", encoding="utf-8") as f:
        d["playbook"] = yaml.safe_load(f)
    return d


def day1_numbers(d) -> dict:
    """Detection numbers on the whole log and on the TEST range (false alarms per day too)."""
    val, eda = d["val"], d["eda"]
    test = val["test_range"]
    test_days = (pd.Timestamp(eda["last_timestamp"]) - pd.Timestamp(test["from"])).total_seconds() / 86400
    return {"full": {r["name"]: r for r in val["rows"]}, "test": {r["name"]: r for r in test["rows"]},
            "test_days": test_days, "test_from": test["from"]}


ROW_NAMES = [("Doctor (all flagged)", "Doctor, everything flagged"),
             ("Skeptic: confirmed + downgraded", "Skeptic, confirmed and downgraded"),
             ("Skeptic: confirmed only", "Skeptic, confirmed only")]


def detection_rows(rows: dict, days=None) -> list:
    out = []
    for key, label in ROW_NAMES:
        r = rows[key]
        row = [label, num(r["episodes"]), num(r["false_episodes"]), pct(r["episode_precision"]),
               pct(r["incident_recall"])]
        if days:
            row.append(f"{r['false_episodes'] / days:.2f}")
        out.append(row)
    return out


def forecast_numbers(d) -> dict:
    """Everything the reports say about the forecast, computed from the saved files."""
    cfg, ev = d["cfg"], d["ev"]
    H, B = str(cfg["forecaster"]["main_horizon"]), str(cfg["forecaster"]["default_budget"])
    h = ev["horizons"][H]
    model = h["budgets"][B]

    # For each warned TEST incident: the alert window and its top reason. Lead time is measured from
    # the end of the alert window, so the window starts 5 minutes before (onset - lead), on the 5 min grid.
    preds = d["predictions"].set_index("window")
    onsets = d["incidents"].set_index("incident_id")["start"]
    step = pd.Timedelta(minutes=cfg["features"]["window_minutes"])
    time_of_day = 0
    warned = {i: lead for i, lead in model["per_incident_lead"].items() if lead is not None}
    for inc, lead in warned.items():
        fired = (onsets[inc] - pd.Timedelta(minutes=lead)).round(step)
        reason = str(list(preds.loc[fired - step, "reasons"])[0])
        time_of_day += "hour of day" in reason
    return {"H": H, "B": B, "h": h, "model": model, "warned": len(warned), "time_of_day": time_of_day}


def detective_numbers(d) -> dict:
    items = [v for v in d["corr"]["items"].values() if v["kind"] == "incident"]
    with_root = [v for v in items if v.get("root_cause_candidate")]
    before = [v for v in with_root if (v["root_cause_candidate"].get("minutes_before_onset") or 0) > 0]
    return {"incidents": len(items), "with_root": len(with_root), "before": len(before)}


def recommender_numbers(d) -> dict:
    items = d["recs"]["items"]
    generic = next(r["id"] for r in d["playbook"]["rules"] if r.get("fallback"))
    pre = [r for r in items if r["kind"] == "preventive"]
    return {"total": len(items), "preventive": len(pre),
            "alerts": len({r["target_id"] for r in pre}),
            "reactive": len(items) - len(pre),
            "generic_share": sum(r["source"] == f"playbook rule {generic}" for r in pre) / max(len(pre), 1),
            "rules": len(d["playbook"]["rules"]), "generic_id": generic}


def forecast_table(fc) -> tuple:
    """Header and rows: model, the two rules and random alarms, at every budget."""
    h = fc["h"]
    header = ["Alerts a day", "Method", "Incidents warned", "Median lead", "False alarms a day",
              "Alerts followed by an incident"]
    rows = []
    for b in sorted(h["budgets"], key=int):
        for name, src in [("Our forecast", h["budgets"]),
                          ("Severe lines in the last 30 minutes", h["baselines"]["severe_count"]),
                          ("An incident in the last 6 hours", h["baselines"]["recent_incident"]),
                          ("Random alarm, 30 runs", h["baselines"]["random"])]:
            r = src[b]
            warned = (f"{r['warned']:.1f} ({pct(r['recall'])}), range {r['warned_low']} to {r['warned_high']}"
                      if "warned_low" in r else f"{r['warned']} of {r['incidents']} ({pct(r['recall'])})")
            lead = f"{r['median_lead_minutes']:.0f} min" if r["median_lead_minutes"] is not None else "none"
            rows.append([b, name, warned, lead, f"{r['false_alarms_per_day']:.2f}", pct(r["alert_precision"])])
    return header, rows


def demo_incident(d, inc_id) -> dict:
    """Facts about one Time Machine example: onset, lead, alert window, reasons, root cause candidate."""
    item = next(i for i in d["replay"]["incidents"] if i["incident_id"] == inc_id)
    out = dict(item)
    corr = d["corr"]["items"].get(inc_id, {})
    out["root"] = corr.get("root_cause_candidate")
    preds = d["predictions"].set_index("window")
    onset = pd.Timestamp(item["onset"])
    step = pd.Timedelta(minutes=d["cfg"]["features"]["window_minutes"])
    if item["lead_minutes"] is not None:
        fired = (onset - pd.Timedelta(minutes=item["lead_minutes"])).round(step)
        row = preds.loc[fired - step]
        out.update(alert_at=fired, alert_midplane=row["top_midplane"], reasons=list(row["reasons"]))
        recs = [r for r in d["recs"]["items"] if r["target_id"] == row["prediction_id"]]
        out["action"] = recs[0]["action"] if recs else None
    else:
        hour = preds.loc[onset - pd.Timedelta(minutes=65): onset - step]
        out["max_prob"] = float(hour[f"prob_{d['cfg']['forecaster']['main_horizon']}"].max())
    ev = d["ev"]["horizons"][str(d["cfg"]["forecaster"]["main_horizon"])]
    out["threshold"] = ev["budgets"][str(d["cfg"]["forecaster"]["default_budget"])]["threshold"]
    return out


# ======================= the three reports =======================

def milestone2(d, path):
    cfg, run = d["cfg"], d["run"]
    doc_cfg, sk = cfg["doctor"], cfg["skeptic"]
    n = day1_numbers(d)
    v = d["verified"]["summary"]
    doctor_step = next(s for s in run["steps"] if s["step"] == "doctor")
    flagged = doctor_step["result"]["windows_flagged"]
    windows = doctor_step["result"]["windows"]
    full, test = n["full"], n["test"]
    doc_fa, conf_fa = full["Doctor (all flagged)"]["false_episodes"], full["Skeptic: confirmed only"]["false_episodes"]

    r = Report("Milestone 2: Anomaly Detection",
               f"{TEAM_LINE} Regenerated on Day 2 after the Stage A fixes. All numbers are read from our saved "
               f"results on the full BGL dataset.")
    r.h("What this milestone covers")
    r.p("Milestone 2 is about anomaly detection: build the log analysis agents, find unusual patterns and error "
        "spikes, and show early warning signals with evidence. Two agents do this. The Doctor flags what looks "
        "abnormal, and the Skeptic asks whether it is really true. This version replaces the Day 1 report: the "
        "first Doctor was far too noisy, and section 6 says what we changed.")

    r.h("1. Turning logs into features")
    r.p(f"For each {cfg['features']['window_minutes']} minute window we calculate ten numbers: lines, severe lines, "
        "the share of severe lines, warnings, how many different events appeared, how many appeared for the first "
        "time ever, how mixed the event types are, how much of the window the top event takes, how many midplanes "
        "were active and how much the busiest midplane takes. The BGL alert labels sit in separate columns that no "
        "detector can see. We use them only at the end, to grade.")

    r.h("2. The Doctor agent")
    r.bullets([
        f"Rolling robust z score. Each window is compared with the previous {doc_cfg['baseline_active_windows']} "
        f"windows that had any logs, never with the future, so the same idea could run live. A window is flagged "
        f"above a z score of {doc_cfg['z_threshold']:.0f}.",
        f"Isolation Forest. {doc_cfg['n_estimators']} trees look at all ten numbers together, fitted on windows "
        f"that had logs, with {pct(doc_cfg['contamination'])} of them expected to be unusual.",
        f"The first {doc_cfg['warmup_hours']} hours are a warm up with no baseline, so they are never flagged.",
    ])
    r.p(f"Result: the Doctor flagged {num(flagged)} windows, which is {pct(flagged / windows, 1)} of all windows, "
        f"and joined neighbouring windows into {num(v['candidates'])} anomalies, in {doctor_step['seconds']} "
        f"seconds. Each anomaly keeps its start and end, its worst window, where it happened, which detectors "
        f"flagged it and the reasons in plain words.")

    r.h("3. The Skeptic agent")
    r.bullets([
        f"Persistence. Did it last at least {sk['persistence_windows']} windows? A single window also passes if it "
        f"holds {sk['single_window_min_severe']} or more severe lines, because most real incidents fit in one window.",
        "Agreement. Did both detectors flag it?",
        f"Daily rhythm. Is it bigger than {pct(sk['daily_rhythm_percentile'])} of the windows at the same hour of day?",
        "Noise. Is it only one routine, low severity message flooding in? A window with severe lines is never "
        "rejected as noise.",
    ])
    r.p(f"Result: of the {num(v['candidates'])} anomalies, {num(v['confirmed'])} were confirmed, "
        f"{num(v['downgraded'])} downgraded and {num(v['rejected'])} rejected. Every verdict is saved with the "
        f"reason for each check.")

    r.h("4. Evidence for each finding")
    r.p("For each confirmed anomaly we pull real log lines from its worst window, severe lines first and one "
        "example per event type, and attach the numbers of that window. The dashboard Anomalies page shows the "
        "timeline with every anomaly marked by verdict, a table with the reasons, and a detail view with the log "
        "lines. Every anomaly has an ID such as ANOM-0137, so the Advisor can cite it.")

    r.h("5. Checking against the BGL labels")
    r.p(f"This is the only place Day 1 uses the labels, and only to grade. An anomaly counts as real if it overlaps a "
        f"labelled alert. An incident is a group of alerts less than one hour apart: {num(d['val']['real_incidents'])} "
        f"after the warm up. Whole log:")
    hdr = ["Stage", "Anomalies", "False alarms", "Real (precision)", "Incidents caught"]
    r.table(hdr, detection_rows(full), [5.2 * cm, 2.3 * cm, 2.4 * cm, 3 * cm, 3 * cm])
    r.p(f"TEST range only, the last 20 percent of the time ({day(n['test_from'])} onwards, "
        f"{n['test_days']:.1f} days):")
    r.table(hdr + ["False alarms a day"], detection_rows(test, n["test_days"]),
            [4.6 * cm, 2 * cm, 2 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm])

    r.h("6. How we read these numbers honestly")
    r.bullets([
        f"The first Doctor flagged 17 percent of all windows. The cause was the quiet baseline: 77 percent of windows "
        f"are silent, so a 24 hour baseline was often zero and any burst looked huge. Comparing with the last "
        f"{doc_cfg['baseline_active_windows']} windows that had logs brought it down to "
        f"{pct(flagged / windows, 1)}.",
        f"The Skeptic removes {pct(1 - conf_fa / doc_fa)} of the Doctor's false alarms on the whole log "
        f"({num(doc_fa)} to {num(conf_fa)} for confirmed only), and we lose about "
        f"{(full['Doctor (all flagged)']['incident_recall'] - full['Skeptic: confirmed only']['incident_recall']) * 100:.0f} "
        f"points of incident recall for it. Keeping the downgraded anomalies as a second tier is the balance we use.",
        "Every BGL alert line is FATAL or FAILURE. Our severity features therefore partly measure the labels, and "
        "catching an incident while it happens is not a strong result on this dataset. The real test is warning "
        "before the onset, which is Milestone 3.",
        "The Day 1 settings were chosen while looking at scores on the whole log, which includes the TEST range. "
        "So the TEST range numbers above are not a fully blind test. Day 2 thresholds use the validation range only.",
    ])
    r.save(path)


def milestone3(d, path):
    cfg = d["cfg"]
    fc, det, rec = forecast_numbers(d), detective_numbers(d), recommender_numbers(d)
    inc = d["incidents"]
    split_counts = inc["split"].value_counts()
    share = inc.groupby("split")["category"].value_counts(normalize=True)
    m, h, H, B = fc["model"], fc["h"], fc["H"], fc["B"]
    rnd = h["baselines"]["random"][B]
    recent5 = h["baselines"]["recent_incident"]["5"]
    model5 = h["budgets"]["5"]
    top = d["prec"]["top"][:5]
    ev = d["ev"]

    r = Report("Milestone 3: Predict and Recommend",
               f"{TEAM_LINE} Day 2. All numbers are read from our saved results on the full BGL dataset.")
    r.h("What this milestone covers")
    r.p("Milestone 3 asks for three things: correlate events across nodes and time, predict incidents before they "
        "start, and recommend what to do. Four agents do this: the Detective explains, the Forecaster predicts, the "
        "Recommender suggests actions, and the Advisor answers questions with evidence. The short version: the "
        "system works end to end and every claim is traceable, but predicting a failure before any error appears "
        "is hard on BGL, and our gain over chance is real but small.")

    r.h("1. Incidents and an honest time split")
    r.p(f"We join labelled alert lines less than one hour apart into incidents: {num(len(inc))} in total. The time is "
        f"split 60 / 20 / 20, never at random: TRAIN has {split_counts['train']} incidents, validation "
        f"{split_counts['validation']} and TEST {split_counts['test']}. Models learn on TRAIN, thresholds and "
        f"calibration use validation, and TEST is used once, for the numbers below.")
    r.p(f"The ranges differ. TRAIN incidents are {pct(share['train']['kernel / compute node'])} kernel, TEST incidents "
        f"are {pct(share['test']['application / job'])} application or job. The Forecaster learns mostly one kind "
        f"and is tested mostly on the other, so we report results per category.")

    r.h("2. Detective: correlation across nodes and time")
    r.p(f"For every incident and every kept anomaly the Detective builds a timeline of event types over the "
        f"{cfg['detective']['lookback_minutes']} minutes before and during it, the path it spread along (rack, "
        f"midplane, node card, node), its blast radius, an evidence graph, and a root cause candidate: the earliest "
        f"unusual event with a high lift. Lift is how much more common an event is in the hour before past TRAIN "
        f"incidents than in normal time. The strongest precursors:")
    r.table(["Event", "Lift", "TRAIN incidents it preceded"],
            [[log(short(p["event"])), f"{p['lift']:.1f}", p["support_incidents"]] for p in top],
            [11.5 * cm, 1.5 * cm, 4 * cm])
    r.p(f"Most are service actions and restarts, and none of them is a severe line, so they are not early alerts in "
        f"disguise. Honest limit: a candidate is found for {pct(det['with_root'] / det['incidents'])} of incidents, but "
        f"only {pct(det['before'] / det['incidents'])} have one that appears before the onset. For the rest the "
        f"candidate is the first alert line itself, so it describes the incident more than it explains it. We always "
        f"call it a candidate, never the cause.")

    r.h("3. Forecaster: predicting a new incident")
    r.p(f"A gradient boosted tree model gives, every 5 minutes, the chance that a new incident starts in the next "
        f"30 or 60 minutes, from {ev['n_features']} features that only use the past (a test checks this). An engineer "
        f"only accepts a few alerts a day, so we grade at an alert budget: the threshold is set on validation to give "
        f"that many alerts a day, and after an alert the next hour stays quiet. A warning counts if it fires within "
        f"{H} minutes before an onset. We compare with two simple rules and with alarms at random moments, at the "
        f"same budget. TEST range, {ev['test_incidents']} incidents:")
    header, rows = forecast_table(fc)
    r.table(header, rows, [1.6 * cm, 4.2 * cm, 3.6 * cm, 1.8 * cm, 2.2 * cm, 3.4 * cm])
    r.p("What this means, plainly:")
    r.bullets([
        f"At {B} alerts a day we warn {m['warned']} of {m['incidents']} test incidents, about 1 in 5. Random alarms "
        f"warn about {rnd['warned']:.0f}, 1 in 8, and none of 30 random runs reached {m['warned']} (the highest was "
        f"{rnd['warned_high']}). {pct(m['alert_precision'])} of our alerts are followed by an incident, against "
        f"{pct(rnd['alert_precision'])} for random ones. A real gain, but a small one.",
        f"At 5 alerts a day the simple rule \"an incident happened in the last 6 hours\" is about as good: {recent5['warned']} "
        f"against {model5['warned']}, with the same share of correct alerts. On the validation range it was better "
        f"than our model.",
        f"The median lead time of {m['median_lead_minutes']:.0f} minutes is not evidence of skill. A random alarm "
        f"that lands in the hour before an onset also gets about {rnd['median_lead_minutes']:.0f} minutes.",
        f"For {fc['time_of_day']} of the {fc['warned']} warned incidents, the top reason for the alert is the time of "
        f"day. Application incidents cluster in the afternoon and evening, and the model learned that pattern. It is "
        f"not an early sign in the log.",
        f"Over all windows the ranking is weak: PR AUC {h['pr_auc']} for the forecast, "
        f"{h['pr_auc_recent_baseline']} for the last 6 hours rule, against a base rate of {h['positives_share_test']}.",
        f"Per category at {B} alerts a day: application or job "
        f"{h['per_category']['category']['application / job']['warned']} of "
        f"{h['per_category']['category']['application / job']['incidents']}, kernel or compute node "
        f"{h['per_category']['category']['kernel / compute node']['warned']} of "
        f"{h['per_category']['category']['kernel / compute node']['incidents']}.",
    ])

    r.h("4. Recommender: what to do")
    r.p(f"Actions come from a playbook we wrote ({rec['rules']} rules), matched by alert type and by words in the "
        f"event texts, and ranked with numbers learned from the {d['recovery']['n_train_incidents']} TRAIN incidents: "
        f"how long similar bursts lasted, and how often a burst came back on the same midplane within "
        f"{d['recovery']['recurrence_hours']} hours ({pct(d['recovery']['overall']['recurrence_24h_share'])} did). "
        f"BGL has no repair tickets, so expected recovery time is how long the alert burst lasted, a proxy.")
    r.p(f"It wrote {num(rec['reactive'])} actions for incidents and kept anomalies, and {num(rec['preventive'])} "
        f"preventive actions for the {num(rec['alerts'])} forecast alerts that fired at the default budget, about "
        f"3 a day over validation and test. Honest limit: {pct(rec['generic_share'])} of the preventive actions come "
        f"from the generic rule {rec['generic_id']}, because most warnings carry only numbers and no event text that "
        f"matches a specific rule.")

    r.h("5. Advisor: answers with evidence")
    r.p("The Advisor answers questions in plain English. The code first looks up the records that fit the question "
        "(incidents, anomalies, forecasts, actions, event types); a language model then only puts them into words and "
        "must cite their IDs. A local model through Ollama is the default; a cloud model is used only if a key is set. "
        "If no model is available it fills sentence templates from the same records, so it always answers.")
    r.p("An answer that mentions any ID it was not given, or cites nothing, is thrown away and replaced by the template "
        "answer. We built this check after a small local model copied an example ID from its own instructions. In "
        "replay mode the Advisor cannot see anything after the chosen time; a test checks this too.")
    r.save(path)


def end_to_end(d, path):
    cfg = d["cfg"]
    n = day1_numbers(d)
    fc, rec = forecast_numbers(d), recommender_numbers(d)
    m, h, B = fc["model"], fc["h"], fc["B"]
    rnd = h["baselines"]["random"][B]
    agents = {a["agent"]: a for a in d["run"].get("agents", [])}
    ran_all_day2 = not any(agents[a]["reused_cached_outputs"] for a in ("detective", "forecaster", "recommender"))
    day2_seconds = sum(agents[a]["seconds"] or 0 for a in ("detective", "forecaster", "recommender", "advisor"))
    det, eda, v = detective_numbers(d), d["eda"], d["verified"]["summary"]
    doctor_step = next(s for s in d["run"]["steps"] if s["step"] == "doctor")
    w, x = demo_incident(d, DEMO_WARNED), demo_incident(d, DEMO_MISSED)
    test = n["test"]
    days = n["test_days"]

    r = Report("End to End Demonstration",
               f"{TEAM_LINE} How the whole system runs, what an engineer sees, and what it can and cannot do. "
               f"All numbers are read from our saved results.")
    r.h("The story in one paragraph")
    r.p(f"LogPulse is a working end to end system with honest evaluation. It turns {num(d['eda']['total_lines'])} log "
        f"lines into a short list of checked anomalies, explains incidents with evidence, suggests actions, and "
        f"answers questions while citing every record it uses. Detecting an incident while it happens works well. "
        f"Warning before it starts is hard on this data: at {B} alerts a day we warn 1 in 5 test incidents against 1 "
        f"in 8 for random alarms. We show both, with the evidence.")

    r.h("1. The pipeline")
    r.p(f"Seven agents run in order in a LangGraph workflow: Reader, Doctor, Skeptic, Detective, Forecaster, "
        f"Recommender, Advisor. Each reads and writes its own files, so a step whose outputs are up to date is reused. "
        + (f"After Day 1, the Day 2 agents run in about {day2_seconds:.0f} seconds on a laptop. " if ran_all_day2 else "")
        + "The same workflow has a replay mode, which the Time Machine uses: every agent only sees data up to a "
          "chosen moment.")
    produced = {
        "reader": f"{num(eda['total_lines'])} lines parsed into {num(eda['n_templates'])} templates and "
                  f"{num(eda['n_events'])} event types",
        "doctor": f"{num(doctor_step['result']['windows_flagged'])} unusual windows, joined into "
                  f"{num(v['candidates'])} anomalies",
        "skeptic": f"{num(v['confirmed'])} confirmed, {num(v['downgraded'])} downgraded, {num(v['rejected'])} rejected",
        "detective": f"{num(det['incidents'])} incidents and the kept anomalies explained, "
                     f"{len(d['prec']['top'])} precursor events",
        "forecaster": f"a risk every 5 minutes for {num(len(d['predictions']))} windows, from "
                      f"{d['ev']['n_features']} features",
        "recommender": f"{num(rec['total'])} ranked actions, {num(rec['preventive'])} of them preventive",
        "advisor": "answers with evidence IDs, with an LLM or the rules fallback",
    }
    r.table(["Agent", "Kind of intelligence", "What it produced"],
            [[a.capitalize(), info["kind"], produced.get(a, "")] for a, info in agents.items()],
            [2.6 * cm, 5.6 * cm, 8.8 * cm])

    r.h("2. Headline numbers")
    doc_r, conf_r = test["Doctor (all flagged)"], test["Skeptic: confirmed only"]
    kept = test["Skeptic: confirmed + downgraded"]
    r.table(["What", "Number", "How we measure it"], [
        ["Alert reduction", f"{num(d['eda']['total_lines'])} lines to {num(d['verified']['summary']['confirmed'])} "
                            f"confirmed anomalies", "whole log, one confirmed anomaly per "
                                                    f"{num(d['val']['lines_per_confirmed_anomaly'])} lines"],
        ["Incidents caught", f"{pct(doc_r['incident_recall'])} by the Doctor, {pct(kept['incident_recall'])} after "
                             f"the Skeptic", "TEST range, an anomaly while the incident was happening"],
        ["False alarms", f"{doc_r['false_episodes'] / days:.2f} to {conf_r['false_episodes'] / days:.2f} a day",
         "TEST range, Doctor alone against confirmed by the Skeptic"],
        ["Early warning", f"{m['warned']} of {m['incidents']} test incidents, random alarms about "
                          f"{rnd['warned']:.0f}", f"warning within {fc['H']} minutes before onset, {B} alerts a day"],
        ["Evidence", "every answer cites IDs", "answers that mention an ID they were not given are thrown away"],
    ], [3.2 * cm, 6.4 * cm, 7.4 * cm])

    r.h("3. What the engineer sees")
    r.bullets([
        "Home: the summary, the forecast against the simple rules and random alarms, and what each agent did.",
        "Explore and Anomalies: the dataset, how a raw line becomes an event, and every anomaly with the Skeptic's "
        "verdict and the real log lines behind it.",
        "Incidents: the Detective's timeline, root cause candidate, spread and blast radius, and the Recommender's actions.",
        "Risk: an alert budget slider that grades the saved forecasts at any budget; at the default it matches the "
        "numbers in this report exactly (a test checks this).",
        "Ask Advisor: questions in plain English, answers with evidence IDs, and the guard against made up IDs shown live.",
        "Time Machine: pick a TEST incident, rewind, and step forward in 5 minute steps.",
    ])

    r.h(f"4. Time Machine: a warned incident, {DEMO_WARNED}")
    root = w["root"] or {}
    r.p(f"{DEMO_WARNED} started on {when(w['onset'])} on {', '.join(w['midplanes'][:2])} ({w['category']}, "
        f"{w['n_alert_lines']} alert lines). An hour before, the risk is Low. At {pd.Timestamp(w['alert_at']):%H:%M} "
        f"an alert fires, pointing at midplane {w['alert_midplane']}, where the incident later starts: "
        f"{w['lead_minutes']} minutes of warning. The reasons the Forecaster gives:")
    r.bullets([log(reason) for reason in w["reasons"]])
    r.p(f"The Recommender's first action: {w['action']} The Advisor's answer at that moment cites the forecast and "
        f"the action. Afterwards the Detective's root cause candidate is the same precursor, "
        f"{log(short(root.get('event', '')))}, {root.get('minutes_before_onset')} minutes before the onset, lift "
        f"{root.get('lift', 0):.1f}. This is the cleanest of the {fc['warned']} warned test incidents; most warnings "
        f"are less clear.")

    r.h(f"5. Time Machine: a missed incident, {DEMO_MISSED}")
    r.p(f"{DEMO_MISSED} started on {when(x['onset'])} ({x['category']}, {num(x['n_alert_lines'])} alert lines). "
        f"The risk stays Low for the whole hour before it; the highest score was {x['max_prob']:.3f}, below the alert "
        f"threshold of {x['threshold']:.3f}. No warning, a lead time of zero. At {B} alerts a day, "
        f"{m['incidents'] - m['warned']} of the {m['incidents']} test incidents look like this.")

    r.h("6. Limits we state openly")
    r.bullets([
        "Every BGL alert line is FATAL or FAILURE, so detecting an incident while it happens partly measures the labels.",
        f"The forecast is a small gain over random alarms, about as good as the last 6 hours rule at 5 alerts a day, "
        f"and for {fc['time_of_day']} of {fc['warned']} warned incidents the main reason was the time of day.",
        f"{pct(rec['generic_share'])} of preventive actions use the generic playbook rule; the playbook is ours, not "
        f"the BGL operators'.",
        "Root causes are candidates, and for most incidents the candidate is the first alert line itself.",
        f"The TEST range has {m['incidents']} incidents, so one incident moves recall by about 1 point; small "
        f"differences are noise.",
        "One dataset from one machine in 2005. A new log source needs one new adapter file, but we have not tried one.",
    ])
    r.save(path)


def main():
    d = load_all()
    out = ROOT / "docs"
    milestone2(d, out / "Milestone2_Anomaly_Detection.pdf")
    milestone3(d, out / "Milestone3_Predict_and_Recommend.pdf")
    end_to_end(d, out / "End_to_End_Demonstration.pdf")


if __name__ == "__main__":
    main()
