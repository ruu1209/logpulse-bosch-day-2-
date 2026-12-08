# app/pages/5_Ask_Advisor.py
# Ask the Advisor: plain English questions, answered only from saved evidence, with citations.
# Every answer shows which brain wrote it (LLM or rules), the records it used and the lookups it made.

import streamlit as st

from utils import get_cfg

from src.day2.advisor_agent import Advisor, citation_problem
from src.day2.evidence_store import EvidenceStore

st.set_page_config(page_title="Ask the Advisor", layout="wide")
st.title("Ask the Advisor")
st.caption("The Advisor looks up records first (incidents, anomalies, forecasts, actions), then answers "
           "from those records only and cites them like [INC-0042]. With no LLM available it still "
           "answers, from sentence templates (rules mode).")

EXAMPLES = ["What is going on with my logs?", "What should I do now?",
            "Why did the last incident happen?", "What is the risk on R23-M0?",
            "Tell me about INC-0500", "What happened at 2005-12-26 06:10?"]


@st.cache_resource
def get_advisor(provider: str):
    """One Advisor per provider choice (the store inside re-reads files only when they change)."""
    cfg = get_cfg()
    return Advisor(cfg, EvidenceStore(cfg), provider=provider)


with st.sidebar:
    provider = st.selectbox("Who writes the answer", ["auto", "rules", "ollama", "anthropic", "openai"],
                            help="auto = local Ollama if it runs, else a cloud LLM only if its key is in "
                                 ".env, else rules. rules never calls an LLM.")
    replay = st.checkbox("Ask as if it were an earlier time (replay)")
    as_of = st.text_input("Time", "2005-12-26 06:05") if replay else None
    if replay:
        st.caption("In replay the Advisor cannot see anything after this time.")

if "question" not in st.session_state:
    st.session_state.question = EXAMPLES[0]
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, width="stretch"):
        st.session_state.question = example

question = st.text_input("Your question", key="question")
if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Looking up evidence..."):
        st.session_state.reply = get_advisor(provider).answer(question, as_of=as_of)

reply = st.session_state.get("reply")
if reply:
    st.markdown(f"**Q:** {reply['question']}")
    with st.container(border=True):
        st.markdown(reply["answer"])
    st.caption(f"Answered by: {reply['mode']}  |  evidence time: {reply['evidence_time']}"
               + (f"  |  replay at {reply['as_of']}" if reply.get("as_of") else ""))

    st.subheader(f"Evidence used ({len(reply['evidence'])} records)")
    for rec in reply["evidence"]:
        title = f"{rec['id']}  ({rec.get('record', rec.get('kind'))}, from {rec.get('source_file')})"
        with st.expander(title):
            st.json(rec, expanded=False)
    with st.expander("Lookups the Advisor made"):
        for call in reply["tool_calls"]:
            st.code(call, language="python")

# ---------------- The made up ID guard, shown on purpose ----------------
st.subheader("The guard against made up evidence")
st.caption("An LLM answer is only shown if every ID it mentions was really given to it, and it cites at least "
           "one. Otherwise it is thrown away and the rules answer is used. Below, the SAME check runs on a "
           "sample answer we typed ourselves, which slips in an incident that does not exist.")
given = (reply or {}).get("evidence_ids") or ["INC-0440", "PRED-2005-11-23T03:10"]
fake = st.text_area("Sample LLM answer (typed by us, edit it)",
                    f"Risk is High near R62-M0 [{given[-1]}]. The same thing happened in INC-9999, "
                    f"so restart the node.")
problem = citation_problem(fake, given)
st.write(f"IDs the Advisor was given: {', '.join(given)}")
if problem:
    st.error(f"Rejected: the answer {problem}. The engineer would see the rules answer instead.")
else:
    st.success("Accepted: every ID in this answer is in the evidence.")
