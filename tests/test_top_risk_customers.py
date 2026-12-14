"""The retention call list: highest churn probability first."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import top_risk_customers  # noqa: E402


RESULTS = [
    {"row": 1, "churn_probability": 0.20, "risk": "Low"},
    {"row": 2, "churn_probability": 0.90, "risk": "High"},
    {"row": 3, "churn_probability": 0.55, "risk": "Medium"},
    {"row": 4, "churn_probability": 0.75, "risk": "High"},
]


def test_highest_probability_comes_first():
    assert [item["row"] for item in top_risk_customers(RESULTS)] == [2, 4, 3, 1]


def test_limit_keeps_only_the_top_rows():
    assert [item["row"] for item in top_risk_customers(RESULTS, limit=2)] == [2, 4]


def test_ties_keep_their_original_row_order():
    tied = [
        {"row": 1, "churn_probability": 0.8, "risk": "High"},
        {"row": 2, "churn_probability": 0.8, "risk": "High"},
    ]
    assert [item["row"] for item in top_risk_customers(tied)] == [1, 2]


def test_empty_results_give_an_empty_list():
    assert top_risk_customers([]) == []


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "3"])
def test_a_bad_limit_is_refused(limit):
    with pytest.raises(ValueError):
        top_risk_customers(RESULTS, limit=limit)
