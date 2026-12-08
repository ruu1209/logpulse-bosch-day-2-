# src/day2/advisor_agent.py
# Stage F: the Advisor. Answers an engineer's question in plain English, with evidence.
#
# What it does, in order:
#   1. GATHER: reads the question with simple rules (IDs like INC-0042, times, rack names,
#      words like "risk" or "what should I do") and asks the Evidence Store for the records
#      that fit. Every lookup is written down in tool_calls, so you can see what it did.
#   2. ANSWER: if nothing was found, it says "I don't have evidence for that." and stops.
#      Otherwise either
#        - an LLM writes the answer from those records only (Ollama, Anthropic or OpenAI), or
#        - "rules" mode fills in sentence templates (no LLM, no internet, never fails).
#   3. CHECK: an LLM answer may only mention IDs it was given and must cite at least one.
#      If not, or if the LLM fails in any other way, the rules answer is used instead
#      (the demo never dies, and an invented ID never reaches the engineer).
#
# Why the LLM never searches by itself: a small model invents things. Here the code picks
# the evidence, the LLM only puts it into words, and every fact can be traced to a file.
#
# Replay ("time machine"): answer(question, as_of=T) uses a store that cannot see past T.
#
# Which brain answers (first one set wins):
#   Advisor(provider=...)  >  env LOGPULSE_LLM_PROVIDER  >  config.yaml llm.provider
#   auto = Ollama if it runs and has the model, else Anthropic / OpenAI if their key is set
#   in .env, else rules. A cloud provider is only used when you put its key in .env yourself.
#
# Run:  python -m src.day2.advisor_agent "what is going on?"
#       python -m src.day2.advisor_agent "tell me about INC-0042" --as-of "2005-11-14 10:35" --provider rules
#       python -m src.day2.advisor_agent --selftest

import argparse
import json
import os
import re

import pandas as pd
import requests
from dotenv import load_dotenv

from src.common.config import load_config
from src.common.logger import get_logger
from src.day2.evidence_store import EvidenceStore, time_text

log = get_logger("advisor")
load_dotenv()          # reads .env if it exists (API keys, provider choice); fine if it does not

NO_EVIDENCE = "I don't have evidence for that."
PROVIDERS = ["ollama", "anthropic", "openai"]   # the order "auto" tries them in

# ---------- Settings that are not in config.yaml ----------
MAX_LIST_ITEMS = 5          # long lists inside a record (timeline, reasons) are cut to 5 for the LLM
MAX_TEXT_CHARS = 300        # long texts inside a record are cut to 300 characters for the LLM
TOP_RISKS_SHOWN = 3         # "what is the risk?" also shows the 3 riskiest forecasts of the last hour
NEARBY_SHOWN = 3            # "what about R23?" shows at most 3 incidents and 3 anomalies there
ANTHROPIC_MAX_TOKENS = 4000 # room for the model's short thinking plus a short answer

# ---------- Patterns that find things in the question ----------
ID_PATTERN = re.compile(r"\b(REC-[A-Z]+-[0-9T:\-]+-\d|INC-\d{4}|ANOM-\d{4}|"
                        r"PRED-\d{4}-\d\d-\d\dT\d\d:\d\d|EVT-\d+)\b", re.IGNORECASE)
TIME_PATTERN = re.compile(r"\b(\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?)\b")
SCOPE_PATTERN = re.compile(r"\b(R\d\d(?:-M[01])?)\b", re.IGNORECASE)   # a rack R23 or midplane R23-M0
QUOTED_PATTERN = re.compile(r"[\"']([^\"']{3,})[\"']")                  # text in quotes = search event types

# Words that show what the engineer wants (matched as whole words, any case).
WORDS = {
    "risk": r"risk|predict\w*|forecast\w*|likely|chance|next|upcoming|coming|will|probabilit\w*|danger\w*",
    "action": r"do|should|action\w*|fix\w*|recommend\w*|suggest\w*|steps?|handle|mitigat\w*|prevent\w*",
    "status": r"going on|status|overview|now|happening|summary|summari[sz]e|logs?|health\w*|current\w*|today",
    "cause": r"why|cause\w*|root|reason\w*|explain\w*|origin",
    "incident": r"incidents?|failures?|outages?|crash\w*|problems?|issues?",
    "anomaly": r"anomal\w*|unusual|strange|weird|spikes?|bursts?",
}


def wants(question: str, topic: str) -> bool:
    """True when the question contains one of the words for this topic."""
    return re.search(rf"\b({WORDS[topic]})\b", question, re.IGNORECASE) is not None


# ======================= 1) GATHER the evidence =======================

class Gatherer:
    """Collects records from the store for one question, without repeats, logging every lookup."""

    def __init__(self, store: EvidenceStore):
        self.store = store
        self.records = []          # what the answer may use
        self.tool_calls = []       # what was looked up, e.g. "get_incident('INC-0042')"
        self._seen = set()         # (id, record type) already added

    def call(self, name: str, *args, **kwargs):
        """Call one store method by name and write the call down."""
        shown = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items() if v is not None]
        text = f"{name}({', '.join(shown)})"
        if text not in self.tool_calls:          # the same lookup is listed once
            self.tool_calls.append(text)
        return getattr(self.store, name)(*args, **kwargs)

    def add(self, found) -> None:
        """Add one record or a list of records (None and empty are ignored)."""
        for rec in found if isinstance(found, list) else [found]:
            if not rec or not rec.get("id"):
                continue
            key = (rec["id"], rec.get("record", rec.get("kind")))
            if key not in self._seen:
                self._seen.add(key)
                self.records.append(rec)

    def about(self, some_id: str) -> None:
        """Everything about one ID: the record, its Detective timeline and its actions."""
        rec = self.call("get", some_id)
        self.add(rec)
        if rec and rec.get("kind") in ("incident", "anomaly"):
            self.add(self.call("get_timeline", rec["id"]))
            self.add(self.call("get_recommendations", rec["id"]))
        elif rec and rec.get("kind") == "prediction":
            self.add(self.call("get_recommendations", rec["id"]))

    def risk(self, scope=None, at_time=None) -> None:
        """The latest forecast (optionally for one rack / midplane) and what to do about it."""
        rec = self.call("get_risk", at_time=at_time, scope=scope)
        self.add(rec)
        if rec:
            self.add(self.call("get_recommendations", rec["id"])[:1])
        if not scope:
            # An alert in the last hour (with its actions) matters even if the newest forecast is calmer.
            alert = self.call("recent_alert_actions", at_time=at_time)
            if alert:
                self.add(self.call("get", alert[0]["target_id"]))
                self.add(alert[:2])

    def latest_incident(self) -> None:
        """The incident going on now, or else the most recent one, with timeline and actions."""
        ongoing = self.call("ongoing_incidents")
        latest = ongoing[-1]["id"] if ongoing else self.call("overview").get("latest_incident_id")
        if latest:
            self.about(latest)


def gather(question: str, store: EvidenceStore) -> Gatherer:
    """Pick the records that answer the question. Simple rules, no LLM."""
    g = Gatherer(store)
    q = question.strip()

    # a) IDs named in the question: look each one up.
    ids = [m.upper() for m in ID_PATTERN.findall(q)]
    for some_id in ids:
        g.about(some_id)

    # b) A time named in the question: what happened in that 5 minute window, and the risk then.
    times = TIME_PATTERN.findall(q)
    for t in times:
        g.add(g.call("explain_window", t))
        g.risk(at_time=t)

    # c) A rack or midplane named: recent incidents and anomalies there, and its risk.
    scopes = [s.upper() for s in SCOPE_PATTERN.findall(q)]
    for scope in scopes:
        g.add(g.call("incidents_at", scope)[:NEARBY_SHOWN])
        g.add(g.call("anomalies_at", scope)[:NEARBY_SHOWN])
        g.risk(scope=scope)

    # d) Text in quotes: which event types contain it (and are they known precursors?).
    for text in QUOTED_PATTERN.findall(q):
        g.add(g.call("search_events", text)[:NEARBY_SHOWN])

    # e) Questions with no ID, time or place: use the words to decide what to look up.
    named_something = bool(ids or times or scopes)
    if not named_something:
        if wants(q, "status"):
            g.add(g.call("overview"))
            g.add(g.call("ongoing_incidents"))
            g.risk()
        if wants(q, "risk"):
            g.risk()
            g.add(g.call("top_risks", n=TOP_RISKS_SHOWN))
        if wants(q, "cause") or wants(q, "incident"):
            g.latest_incident()
        if wants(q, "anomaly"):
            latest = g.call("overview").get("latest_kept_anomaly_id")
            if latest:
                g.about(latest)
        if wants(q, "action"):
            # What to do: the ongoing incident if there is one, else the latest forecast.
            ongoing = g.call("ongoing_incidents")
            if ongoing:
                g.about(ongoing[-1]["id"])
            else:
                g.risk()
            g.add(g.call("overview"))
    return g


# ======================= 2a) the RULES answer (no LLM) =======================

def pct(value) -> str:
    """0.123 -> '12%' (None -> 'unknown')."""
    return f"{value:.0%}" if isinstance(value, (int, float)) else "unknown"


def first(values, default=""):
    """First item of a list, or default."""
    return values[0] if values else default


def sentence(rec: dict) -> str:
    """One plain English sentence (or two) for one record, ending with its citation."""
    rid = rec["id"]
    kind = rec.get("record") or rec.get("kind")      # "timeline" records reuse the incident's id
    if kind == "incident":
        if rec.get("status") == "ongoing":
            text = (f"{rid} started at {rec.get('start')} ({rec.get('category')}, main alert type "
                    f"{rec.get('top_alert_type')}, first seen on {rec.get('first_midplane')}) and is still going on")
        else:
            text = (f"{rid} ran from {rec.get('start')} to {rec.get('end')} ({rec.get('duration_minutes')} min, "
                    f"{rec.get('category')}, main alert type {rec.get('top_alert_type')}) and touched "
                    f"{rec.get('n_midplanes')} midplane(s) and {rec.get('n_nodes')} node(s)")
    elif kind == "timeline":
        root = rec.get("root_cause_candidate")
        if not root:
            return f"The Detective found no root cause candidate for {rid} [{rid}]."
        when = root.get("minutes_before_onset")
        timing = "right at the onset" if not when else f"{when} min before the onset"
        lift = f", lift {root['lift']}" if root.get("lift") is not None else ""
        text = (f"Root cause candidate for {rid}: '{root.get('event')}' on {root.get('midplane')}, "
                f"{timing} (confidence {root.get('confidence')}{lift}); "
                f"this is a candidate, not a proven cause")
    elif kind == "anomaly":
        text = (f"{rid} on {rec.get('scope')} from {rec.get('window_start')}: the Skeptic says "
                f"{rec.get('verdict')} ({first(rec.get('reasons'), 'no reason given')})")
    elif kind == "prediction":
        level, prob = rec.get("level_60"), rec.get("prob_60")
        text = (f"Forecast for the window at {rec.get('window')}: {level} risk, a {pct(prob)} chance of a new "
                f"incident within 60 min, most likely near {rec.get('top_midplane')}")
        if rec.get("reasons"):
            text += f" (top reason: {first(rec['reasons'])})"
        age = rec.get("minutes_before_asked_time") or 0
        if age > 60:   # get_risk(scope=...) gives the latest forecast pointing there, which can be old
            text += f"; note this forecast is {age / 60 / 24:.1f} days older than the evidence time"
        text += "; incidents are rare, so the level matters more than the percentage"
    elif kind == "recommendation":
        text = (f"Suggested action ({rec.get('urgency')}, confidence {rec.get('confidence')}): "
                f"{rec.get('action')}")
    elif kind == "event":
        text = f"Event type {rid} '{rec.get('event')}' appears in {rec.get('line_count')} lines"
        if rec.get("lift") is not None:
            text += f"; it is {rec['lift']} times more common in the hour before past incidents"
    elif kind == "window":
        f = rec.get("features") or {}
        text = (f"The 5 minute window at {rec.get('window')} had {f.get('n_lines', 'no')} log lines, "
                f"{f.get('n_severe', 0)} of them severe")
        if f.get("top_event_text"):
            text += f", mostly '{f['top_event_text']}'"
    elif kind == "overview":
        text = (f"Up to {rec.get('time')}: {rec.get('incidents_so_far')} incidents so far, "
                f"{rec.get('incidents_last_24h', 0)} in the last 24 hours, and "
                f"{rec.get('anomalies_kept_last_24h', 0)} anomalies kept by the Skeptic in the last 24 hours")
    else:
        text = f"Record {rid}"
    return f"{text} [{rid}]."


def rules_answer(records: list, evidence_time) -> str:
    """Template answer: one sentence per record, then the evidence time."""
    lines = [sentence(r) for r in records]
    if evidence_time:
        lines.append(f"Evidence time: {evidence_time}.")
    return " ".join(lines)


# ======================= 2b) the LLM answer =======================

def shorten(value):
    """Make a record small enough for the LLM: cut long lists and long texts."""
    if isinstance(value, dict):
        return {k: shorten(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [shorten(v) for v in value[:MAX_LIST_ITEMS]]
    if isinstance(value, str) and len(value) > MAX_TEXT_CHARS:
        return value[:MAX_TEXT_CHARS] + "..."
    return value


def build_user_message(question: str, records: list, evidence_time) -> str:
    """The question plus the evidence records as JSON."""
    evidence = json.dumps([shorten(r) for r in records], indent=1, default=str)
    return f"Question: {question}\nEvidence time: {evidence_time}\n\nEVIDENCE:\n{evidence}"


def citation_problem(answer: str, allowed_ids: list):
    """Why an LLM answer can not be trusted, or None when it is fine.
    Any ID-shaped text (with or without brackets) must be one we gave it, and it must cite at least one."""
    mentioned = {m.upper() for m in ID_PATTERN.findall(answer)}
    made_up = sorted(mentioned - set(allowed_ids))
    if made_up:
        return f"mentions ids that are not in the evidence: {made_up}"
    if not any(f"[{i}]" in answer for i in allowed_ids):
        return "cites no evidence"
    return None


class LLM:
    """Talks to one provider. Every method raises an exception when something goes wrong."""

    def __init__(self, cfg):
        llm = cfg["llm"]
        self.timeout = llm["timeout_seconds"]
        self.temperature = llm["temperature"]
        # Settings in .env win over config.yaml.
        self.ollama_url = os.getenv("OLLAMA_URL") or llm["ollama_url"]
        self.models = {"ollama": os.getenv("OLLAMA_MODEL") or llm["ollama_model"],
                       "anthropic": os.getenv("ANTHROPIC_MODEL") or llm["anthropic_model"],
                       "openai": os.getenv("OPENAI_MODEL") or llm["openai_model"]}

    def ready(self, provider: str) -> bool:
        """Can this provider be used right now? Cheap check, never raises."""
        try:
            if provider == "ollama":
                # Ollama must be running AND have the model downloaded.
                tags = requests.get(f"{self.ollama_url}/api/tags", timeout=2).json()
                names = [m.get("name", "") for m in tags.get("models", [])]
                model = self.models["ollama"]
                return any(n == model or n == f"{model}:latest" for n in names)
            if provider == "anthropic":
                import anthropic  # noqa: F401  (only checks the package is installed)
                return bool(os.getenv("ANTHROPIC_API_KEY"))
            if provider == "openai":
                import openai  # noqa: F401
                return bool(os.getenv("OPENAI_API_KEY"))
        except Exception:
            return False
        return False

    def ask(self, provider: str, system: str, user: str) -> str:
        """Send the prompt and return the answer text."""
        if provider == "ollama":
            reply = requests.post(f"{self.ollama_url}/api/chat", timeout=self.timeout, json={
                "model": self.models["ollama"], "stream": False,
                "options": {"temperature": self.temperature},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            reply.raise_for_status()
            return reply.json()["message"]["content"]

        if provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic(timeout=self.timeout)       # reads ANTHROPIC_API_KEY
            response = client.beta.messages.create(
                model=self.models["anthropic"],
                max_tokens=ANTHROPIC_MAX_TOKENS,
                output_config={"effort": "low"},                      # a short factual answer needs little thinking
                # If a safety check declines, the API retries on a fallback model by itself.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=system,
                messages=[{"role": "user", "content": user}])
            if response.stop_reason == "refusal":
                raise RuntimeError("the model declined to answer")
            return "".join(b.text for b in response.content if b.type == "text")

        if provider == "openai":
            import openai
            client = openai.OpenAI(timeout=self.timeout)              # reads OPENAI_API_KEY
            response = client.chat.completions.create(
                model=self.models["openai"], temperature=self.temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return response.choices[0].message.content
        raise ValueError(f"unknown provider {provider}")


# ======================= 3) the Advisor =======================

class Advisor:
    """Answers questions from the Evidence Store, with an LLM if one is available."""

    def __init__(self, cfg=None, store=None, provider=None):
        self.cfg = cfg or load_config()
        self.store = store or EvidenceStore(self.cfg)
        self.provider = (provider or os.getenv("LOGPULSE_LLM_PROVIDER") or self.cfg["llm"]["provider"]).lower()
        self.llm = LLM(self.cfg)
        with open(self.cfg["paths"]["advisor_prompt"], "r", encoding="utf-8") as f:
            self.system_prompt = f.read()

    def pick_provider(self):
        """'rules', one named provider, or for 'auto' the first one that is ready (else None)."""
        if self.provider == "rules":
            return None
        candidates = PROVIDERS if self.provider == "auto" else [self.provider]
        return next((p for p in candidates if self.llm.ready(p)), None)

    def store_at(self, as_of):
        """The store to use: the given one, or a new one that cannot see past as_of."""
        if as_of is None or time_text(as_of) == time_text(self.store.as_of):
            return self.store
        return EvidenceStore(self.cfg, as_of=as_of)

    def answer(self, question: str, as_of=None) -> dict:
        """Answer one question. Always returns answer, mode, evidence_ids, evidence, tool_calls."""
        store = self.store_at(as_of)
        found = gather(question, store)
        records = found.records[: self.cfg["llm"]["max_evidence_items"]]
        evidence_ids = list(dict.fromkeys(r["id"] for r in records))    # unique, in order
        evidence_time = store.latest_time()
        result = {"question": question, "as_of": time_text(as_of), "evidence_time": evidence_time,
                  "evidence_ids": evidence_ids, "evidence": records, "tool_calls": found.tool_calls}

        # Nothing found: say so honestly, whatever the provider.
        if not records:
            missing = f" Missing data: {'; '.join(store.notes)}." if store.notes else ""
            result.update(answer=(f"{NO_EVIDENCE} I can answer about incidents (INC-0042), anomalies "
                                  f"(ANOM-0137), risk forecasts, racks or midplanes (R23-M0), a time "
                                  f"(2005-11-14 10:35) or what to do now.{missing}"),
                          mode="rules (no evidence found)")
            return result

        provider = self.pick_provider()
        if provider is None:
            reason = "chosen" if self.provider == "rules" else f"no LLM ready for '{self.provider}'"
            result.update(answer=rules_answer(records, evidence_time), mode=f"rules ({reason})")
            return result

        try:
            text = self.llm.ask(provider, self.system_prompt,
                                build_user_message(question, records, evidence_time))
            problem = citation_problem(text or "", evidence_ids)
            if problem:
                raise ValueError(f"answer rejected, it {problem}")
            result.update(answer=text.strip(), mode=f"llm ({provider} {self.llm.models[provider]})")
        except Exception as error:
            # Any LLM problem (offline, timeout, bad key, invented id): fall back to the rules answer.
            log.warning(f"{provider} failed ({type(error).__name__}: {error}); using rules")
            result.update(answer=rules_answer(records, evidence_time),
                          mode=f"rules (fallback: {provider} failed, {type(error).__name__})")
        return result


# ======================= self test and command line =======================

def selftest(cfg=None) -> bool:
    """Ask a few questions on the real outputs in rules mode and check the promises hold."""
    cfg = cfg or load_config()
    store = EvidenceStore(cfg)
    advisor = Advisor(cfg, store, provider="rules")
    incidents = store.list_incidents(split="test")
    if not incidents:
        log.error("no test incidents found: run the Detective first")
        return False
    target = incidents[len(incidents) // 2]
    # Replay 5 minutes before that incident: it must not be cited yet.
    before = time_text(pd.Timestamp(target["start"]) - pd.Timedelta(minutes=5))

    checks = []
    r = advisor.answer(f"tell me about {target['id']}")
    checks.append(("cites the incident asked about", target["id"] in r["evidence_ids"]))
    r = advisor.answer("what is the weather in Paris?")
    checks.append(("no evidence for an unrelated question", r["answer"].startswith(NO_EVIDENCE)))
    r = advisor.answer("what should I do now?", as_of=before)
    checks.append(("replay never cites the future incident", target["id"] not in r["evidence_ids"]))
    checks.append(("replay gives some evidence", len(r["evidence_ids"]) > 0))
    r = advisor.answer("what is the risk on R23?")
    checks.append(("scope question runs", "answer" in r))
    for question in ["what is going on with my logs?", "why did the last incident happen?"]:
        r = advisor.answer(question)
        ok = all(store.get(i) is not None for i in r["evidence_ids"] if not i.startswith("EVT-"))
        checks.append((f"every id cited for '{question}' exists", ok))

    for name, ok in checks:
        log.info(f"{'PASS' if ok else 'FAIL'}  {name}")
    return all(ok for _, ok in checks)


def main():
    parser = argparse.ArgumentParser(description="Ask the LogPulse Advisor a question")
    parser.add_argument("question", nargs="?", default="what is going on with my logs?")
    parser.add_argument("--as-of", default=None, help="replay time, e.g. '2005-11-14 10:35'")
    parser.add_argument("--provider", default=None, help="auto | ollama | anthropic | openai | rules")
    parser.add_argument("--selftest", action="store_true", help="check the Advisor on the real outputs")
    args = parser.parse_args()

    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    reply = Advisor(provider=args.provider).answer(args.question, as_of=args.as_of)
    print(f"\n[{reply['mode']}]  evidence time {reply['evidence_time']}\n")
    print(reply["answer"])
    print(f"\nEvidence: {', '.join(reply['evidence_ids']) or 'none'}")
    print(f"Lookups:  {'; '.join(reply['tool_calls']) or 'none'}")


if __name__ == "__main__":
    main()
