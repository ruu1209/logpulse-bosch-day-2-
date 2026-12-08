# tests/test_advisor.py
# Tests the Advisor (src/day2/advisor_agent.py) in "rules" mode: the template answers that
# need no LLM, so the demo still works with no internet and no API key.
#
# Why: the Advisor is the part judges talk to. It must
#   - always return the same four keys: answer, mode, evidence_ids, evidence,
#   - cite real ids it found in the Evidence Store (never invent one),
#   - say "I don't have evidence for that." when the question has nothing to do with the logs,
#   - in replay mode (as_of = T), never cite something that happens after T.
# The data is the tiny set from conftest.py (day2_outputs): INC-0001 at 15:45, INC-0002 at 17:20.
#
# If evidence_store.py or advisor_agent.py is not written yet, every test here is SKIPPED.

import pandas as pd
import pytest

from src.common import schemas as S

evidence_store = pytest.importorskip("src.day2.evidence_store")
advisor_agent = pytest.importorskip("src.day2.advisor_agent")
if not hasattr(evidence_store, "EvidenceStore") or not hasattr(advisor_agent, "Advisor"):
    pytest.skip("EvidenceStore or Advisor is not written yet", allow_module_level=True)
EvidenceStore = evidence_store.EvidenceStore
Advisor = advisor_agent.Advisor

# INC-0001 ends at 15:52, INC-0002 starts at 17:20, so 16:30 is between them.
AS_OF = pd.Timestamp("2005-06-03 16:30:00")
NO_EVIDENCE = "I don't have evidence for that."


@pytest.fixture
def store(day2_outputs):
    """An Evidence Store reading the tiny Day 2 files in tmp_path."""
    return EvidenceStore(cfg=day2_outputs)


@pytest.fixture
def advisor(day2_outputs, store):
    """An Advisor forced into rules mode (no LLM is called)."""
    return Advisor(cfg=day2_outputs, store=store, provider="rules")


def id_exists(store, id_: str) -> bool:
    """True if the id is a known kind and, for incidents and anomalies, really in the store."""
    if id_.startswith("INC-"):
        return store.get_incident(id_) is not None
    if id_.startswith("ANOM-"):
        return store.get_anomaly(id_) is not None
    return any(id_.startswith(prefix) for prefix in S.ID_PREFIXES)


def test_answer_has_the_four_keys(advisor):
    """Every answer is a dict with answer, mode, evidence_ids and evidence."""
    result = advisor.answer("tell me about INC-0001")
    for key in ["answer", "mode", "evidence_ids", "evidence"]:
        assert key in result


def test_mode_says_rules(advisor):
    """With provider='rules' the answer says it came from the rules fallback."""
    result = advisor.answer("tell me about INC-0001")
    assert "rules" in result["mode"]


def test_question_about_incident_cites_it(advisor):
    """Asking about INC-0001 cites INC-0001 and names it in the answer."""
    result = advisor.answer("tell me about INC-0001")
    assert "INC-0001" in result["evidence_ids"]
    assert "INC-0001" in result["answer"]


def test_every_cited_id_exists(advisor, store):
    """The Advisor only cites ids that are really in the Evidence Store."""
    result = advisor.answer("tell me about INC-0001")
    assert len(result["evidence_ids"]) >= 1
    for id_ in result["evidence_ids"]:
        assert id_exists(store, id_), f"cited an id that does not exist: {id_}"


def test_unrelated_question_has_no_evidence(advisor):
    """A question about the weather gets the honest 'no evidence' answer."""
    result = advisor.answer("what is the weather in Paris?")
    assert result["answer"].startswith(NO_EVIDENCE)
    assert "rules" in result["mode"]


def test_replay_does_not_cite_the_future(advisor):
    """Replay at 16:30 must not cite INC-0002, which starts at 17:20."""
    result = advisor.answer("tell me about INC-0002", as_of=AS_OF)
    assert "INC-0002" not in result["evidence_ids"]


def test_llm_answer_with_invented_id_is_rejected():
    """An LLM answer that mentions an id we did not give it (even without brackets) is not trusted."""
    allowed = ["INC-0001", "REC-INC-0001-1"]
    assert advisor_agent.citation_problem("INC-0001 was a kernel burst [INC-0001].", allowed) is None
    assert advisor_agent.citation_problem("Like INC-0042, it was a burst [INC-0001].", allowed) is not None
    assert advisor_agent.citation_problem("It was a kernel burst.", allowed) is not None   # cites nothing
