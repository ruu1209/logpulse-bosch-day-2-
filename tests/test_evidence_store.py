# tests/test_evidence_store.py
# Tests the Evidence Store (src/day2/evidence_store.py): the one place the Advisor and the
# dashboard look things up by ID (INC-0001, ANOM-0001, PRED-..., REC-...).
#
# Why: the Advisor must only say things it can back with a real record. So the store must
#   - give back the right record for an ID, with "id" and "source_file" (where it came from),
#   - give None for an ID that does not exist (never a made up record),
#   - not crash when an output file is missing (e.g. the Detective has not run yet),
#   - in replay mode (as_of = T), hide everything after T, so a replay never sees the future.
# The data is the tiny set from conftest.py (day2_outputs): INC-0001 at 15:45, INC-0002 at 17:20.
#
# If evidence_store.py is not written yet, every test here is SKIPPED, not failed.

import pandas as pd
import pytest

from src.common import schemas as S

evidence_store = pytest.importorskip("src.day2.evidence_store")
if not hasattr(evidence_store, "EvidenceStore"):
    pytest.skip("src/day2/evidence_store.py has no EvidenceStore yet", allow_module_level=True)
EvidenceStore = evidence_store.EvidenceStore

# INC-0001 ends at 15:52, INC-0002 starts at 17:20, so 16:30 is between them.
AS_OF = pd.Timestamp("2005-06-03 16:30:00")


def time_of_prediction(prediction_id: str) -> pd.Timestamp:
    """PRED-2005-06-03T15:40 -> Timestamp 2005-06-03 15:40."""
    return pd.Timestamp(prediction_id[len("PRED-"):])


@pytest.fixture
def store(day2_outputs):
    """An Evidence Store reading the tiny Day 2 files in tmp_path."""
    return EvidenceStore(cfg=day2_outputs)


def test_incident_round_trip(store):
    """get_incident('INC-0001') returns the record with that same id."""
    assert store.get_incident("INC-0001")["id"] == "INC-0001"
    assert store.get_incident("INC-0002")["id"] == "INC-0002"


def test_anomaly_round_trip(store):
    """get_anomaly('ANOM-0001') returns the record with that same id."""
    assert store.get_anomaly("ANOM-0001")["id"] == "ANOM-0001"
    assert store.get_anomaly("ANOM-0002")["id"] == "ANOM-0002"


def test_records_keep_the_fields_from_the_file(store):
    """The incident and anomaly records carry the values written to the files."""
    assert store.get_incident("INC-0001")["top_alert_type"] == "KERNDTLB"
    assert store.get_anomaly("ANOM-0001")["verdict"] == S.CONFIRMED


def test_records_name_their_source_file(store):
    """Every record says which file it came from, so the Advisor can cite it."""
    assert "incidents" in str(store.get_incident("INC-0001")["source_file"])
    assert "verified" in str(store.get_anomaly("ANOM-0001")["source_file"])


def test_unknown_ids_give_none(store):
    """An id that does not exist gives None, never a made up record."""
    assert store.get_incident("INC-9999") is None
    assert store.get_anomaly("ANOM-9999") is None
    assert not store.get_recommendations("INC-9999")


def test_kind_of_each_id(store):
    """kind_of tells what an id points to, using the prefixes in schemas.py."""
    assert store.kind_of("INC-0001") == "incident"
    assert store.kind_of("ANOM-0001") == "anomaly"
    assert store.kind_of("PRED-2005-06-03T15:40") == "prediction"
    assert store.kind_of("REC-INC-0001-1") == "recommendation"


def test_list_incidents_and_split_filter(store):
    """list_incidents gives both incidents; split='test' gives only INC-0002."""
    assert len(store.list_incidents()) == 2
    assert len(store.list_incidents(split="test")) == 1


def test_recommendations_for_an_incident(store):
    """get_recommendations('INC-0001') includes the action REC-INC-0001-1."""
    recs = store.get_recommendations("INC-0001")
    rec_ids = [r.get("rec_id", r.get("id")) for r in recs]
    assert "REC-INC-0001-1" in rec_ids


def test_risk_for_one_window(store):
    """The forecast for the 15:40 window is made when that window ends, at 15:45.
    So at 15:45 it is the latest forecast, and at 15:40 it does not exist yet (no lookahead)."""
    risk = store.get_risk(at_time=pd.Timestamp("2005-06-03 15:45"))
    assert risk["id"] == "PRED-2005-06-03T15:40"
    risk = store.get_risk(at_time=pd.Timestamp("2005-06-03 15:40"))
    assert risk["id"] == "PRED-2005-06-03T15:35"


def test_top_risks_puts_highest_first(store):
    """The riskiest window (17:15, prob 0.90) comes first."""
    top = store.top_risks(n=2)
    assert 1 <= len(top) <= 2
    assert top[0]["id"] == "PRED-2005-06-03T17:15"


def test_search_events_finds_text(store):
    """Searching 'parity' finds the parity event; nonsense finds nothing."""
    hits = store.search_events("parity")
    assert len(hits) >= 1
    assert "parity" in str(hits[0]).lower()
    assert len(store.search_events("words that appear nowhere")) == 0


def test_timeline_without_correlations_file_does_not_crash(store):
    """correlations.json is missing on purpose; asking for a timeline must not raise."""
    store.get_timeline("INC-0001")


def test_explain_window_does_not_crash(store):
    """explain_window works with only the tiny files present (no features, no parsed log)."""
    store.explain_window(pd.Timestamp("2005-06-03 15:40"))


def test_empty_folder_does_not_crash(cfg):
    """With no output files at all, the store is simply empty."""
    empty = EvidenceStore(cfg=cfg)
    assert empty.get_incident("INC-0001") is None
    assert empty.get_anomaly("ANOM-0001") is None
    assert empty.get_timeline("INC-0001") is None
    assert len(empty.list_incidents()) == 0


def test_as_of_hides_later_incident(day2_outputs):
    """Replay at 16:30 sees INC-0001 (15:45) but not INC-0002 (17:20)."""
    replay = EvidenceStore(cfg=day2_outputs, as_of=AS_OF)
    assert replay.get_incident("INC-0001") is not None
    assert replay.get_incident("INC-0002") is None
    assert len(replay.list_incidents()) == 1


def test_as_of_hides_later_anomaly(day2_outputs):
    """Replay at 16:30 sees ANOM-0001 (15:45) but not ANOM-0002 (17:20)."""
    replay = EvidenceStore(cfg=day2_outputs, as_of=AS_OF)
    assert replay.get_anomaly("ANOM-0001") is not None
    assert replay.get_anomaly("ANOM-0002") is None


def test_as_of_hides_later_predictions(day2_outputs):
    """Replay at 16:30 only ranks forecasts made at or before 16:30."""
    replay = EvidenceStore(cfg=day2_outputs, as_of=AS_OF)
    top = replay.top_risks(n=10)
    assert len(top) >= 1
    for record in top:
        assert time_of_prediction(record["id"]) <= AS_OF
