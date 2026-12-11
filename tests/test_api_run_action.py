"""Offline tests for the Vercel adapter in api/index.py."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from api.index import run_action  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "customer_churn.csv")


def _customer():
    frame = pd.read_csv(DATA)
    row = frame.drop(columns=["Churn"]).iloc[0].to_dict()
    return {key: value.item() if hasattr(value, "item") else value for key, value in row.items()}


def test_health_reports_the_model_shape():
    payload = run_action({"action": "health"})
    assert payload["status"] == "ok"
    assert payload["trees"] > 0
    assert 0.0 <= payload["threshold"] <= 1.0


def test_predict_returns_a_probability_and_a_verdict():
    payload = run_action({"customer": _customer()})
    assert 0.0 <= payload["probability"] <= 1.0
    assert payload["percentage"] == round(payload["probability"] * 100, 2)
    assert isinstance(payload["prediction"], bool)
    assert payload["risk"] in {"HIGH RISK", "MEDIUM RISK", "LOW RISK"}
    assert payload["verdict"].startswith("The model predicts")


def test_a_payload_that_is_not_an_object_is_refused():
    with pytest.raises(ValueError, match="JSON object"):
        run_action(["customer"])


def test_an_unknown_action_is_refused():
    with pytest.raises(ValueError, match="Unknown action"):
        run_action({"action": "train"})


def test_a_missing_customer_object_is_refused():
    with pytest.raises(ValueError, match="Missing customer"):
        run_action({"action": "predict"})
