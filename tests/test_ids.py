# tests/test_ids.py
# Tests the stable IDs from src/common/schemas.py (INC-0042, ANOM-0137, PRED-..., REC-...).
#
# Why: every agent, the Advisor and the dashboard refer to things by these IDs. If one
# file wrote "INC-42" and another "INC-0042", the Advisor could not find the evidence it cites.

import pandas as pd

from src.common import schemas as S


def test_incident_id():
    """Incident 42 becomes INC-0042 (four digits, zero padded)."""
    assert S.incident_id(42) == "INC-0042"
    assert S.incident_id(1) == "INC-0001"


def test_anomaly_id():
    """Anomaly 137 becomes ANOM-0137."""
    assert S.anomaly_id(137) == "ANOM-0137"


def test_prediction_id():
    """The forecast for the window starting 2005-11-14 10:35 is PRED-2005-11-14T10:35."""
    assert S.prediction_id(pd.Timestamp("2005-11-14 10:35")) == "PRED-2005-11-14T10:35"


def test_recommendation_id():
    """The second action for INC-0042 is REC-INC-0042-2."""
    assert S.recommendation_id("INC-0042", 2) == "REC-INC-0042-2"
    assert S.recommendation_id("PRED-2005-11-14T10:35", 1) == "REC-PRED-2005-11-14T10:35-1"


def test_zero_padding_keeps_text_order_equal_to_time_order():
    """Sorted as text, INC-0009 still comes before INC-0010."""
    ids = [S.incident_id(10), S.incident_id(9), S.incident_id(100)]
    assert sorted(ids) == ["INC-0009", "INC-0010", "INC-0100"]


def test_id_prefixes_name_every_kind():
    """ID_PREFIXES knows the four kinds of ID."""
    assert S.ID_PREFIXES == {"INC-": "incident", "ANOM-": "anomaly",
                             "PRED-": "prediction", "REC-": "recommendation"}


def test_every_id_maps_to_exactly_one_kind():
    """Each made ID starts with exactly one known prefix, and it is the right kind."""
    made = {
        S.incident_id(42): "incident",
        S.anomaly_id(137): "anomaly",
        S.prediction_id(pd.Timestamp("2005-11-14 10:35")): "prediction",
        S.recommendation_id("INC-0042", 1): "recommendation",
    }
    for id_, kind in made.items():
        matches = [k for prefix, k in S.ID_PREFIXES.items() if id_.startswith(prefix)]
        assert matches == [kind]
