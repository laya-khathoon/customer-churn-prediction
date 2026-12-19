import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SAMPLE_CUSTOMER, count_at_risk, predict_many  # noqa: E402


class _IdentityPreprocessor:
    def transform(self, frame):
        return frame


class _ProbabilityModel:
    """Returns the next probabilities from a list, one per row of the frame."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)

    def predict_proba(self, frame):
        count = len(frame)
        chosen = self.probabilities[:count]
        del self.probabilities[:count]
        return np.array([[1 - probability, probability] for probability in chosen])


def _model_data(probabilities, threshold=0.5):
    return {"preprocessor": _IdentityPreprocessor(),
            "model": _ProbabilityModel(probabilities), "threshold": threshold}


def _rows(count):
    return pd.concat([SAMPLE_CUSTOMER] * count, ignore_index=True)


def test_one_result_per_row_in_order():
    results = predict_many(_rows(3), _model_data([0.1, 0.45, 0.9]))
    assert [item["churn_probability"] for item in results] == [0.1, 0.45, 0.9]
    assert [item["row"] for item in results] == [1, 2, 3]


def test_each_result_carries_the_decision_and_the_risk_band():
    results = predict_many(_rows(2), _model_data([0.2, 0.75]))
    assert results[0]["will_churn"] is False and results[0]["risk"] == "Low"
    assert results[1]["will_churn"] is True and results[1]["risk"] == "High"


def test_a_bad_row_names_its_row_number():
    bad = _rows(2)
    bad.loc[1, "Contract"] = "Three year"
    with pytest.raises(ValueError, match="Row 2"):
        predict_many(bad, _model_data([0.1, 0.2]))


def test_empty_input_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        predict_many(_rows(1).iloc[0:0], _model_data([]))


def test_non_dataframe_is_refused():
    with pytest.raises(ValueError, match="DataFrame"):
        predict_many([{"gender": "Male"}], _model_data([]))


def test_count_at_risk_summarises_a_batch():
    results = predict_many(_rows(4), _model_data([0.1, 0.35, 0.7, 0.95]))
    assert count_at_risk(results) == {"customers": 4, "high_risk": 2,
                                      "predicted_churn": 2}


def test_count_at_risk_handles_no_results():
    assert count_at_risk([]) == {"customers": 0, "high_risk": 0,
                                 "predicted_churn": 0}
