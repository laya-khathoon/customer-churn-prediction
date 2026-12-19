"""predict_many does the expensive work once for the whole batch."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SAMPLE_CUSTOMER, predict_customer, predict_many  # noqa: E402


class _CountingPreprocessor:
    def __init__(self):
        self.calls = 0
        self.rows = []

    def transform(self, frame):
        self.calls += 1
        self.rows.append(len(frame))
        return frame


class _CountingModel:
    def __init__(self):
        self.calls = 0

    def predict_proba(self, frame):
        self.calls += 1
        probabilities = np.linspace(0.05, 0.95, len(frame))
        return np.array([[1 - p, p] for p in probabilities])


def _batch(count):
    return pd.concat([SAMPLE_CUSTOMER] * count, ignore_index=True)


def test_the_preprocessor_and_the_model_run_once_for_the_batch():
    preprocessor = _CountingPreprocessor()
    model = _CountingModel()
    model_data = {"preprocessor": preprocessor, "model": model, "threshold": 0.5}

    results = predict_many(_batch(50), model_data)

    assert len(results) == 50
    assert preprocessor.calls == 1
    assert preprocessor.rows == [50]
    assert model.calls == 1


class _FixedModel:
    """Gives every row the same probability, so one row and many rows agree."""

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, frame):
        return np.array([[1 - self.probability, self.probability]] * len(frame))


def test_a_batch_matches_one_row_at_a_time():
    preprocessor = _CountingPreprocessor()
    model = _FixedModel(0.42)
    model_data = {"preprocessor": preprocessor, "model": model, "threshold": 0.5}
    batch = _batch(4)

    together = predict_many(batch, model_data)
    alone = [predict_customer(batch.iloc[[position]], model_data)
             for position in range(len(batch))]

    for position, result in enumerate(together):
        probability, prediction = alone[position]
        assert result["churn_probability"] == pytest.approx(probability)
        assert result["will_churn"] is prediction
        assert result["row"] == position + 1


def test_a_bad_row_is_named_before_any_predicting_happens():
    preprocessor = _CountingPreprocessor()
    model = _CountingModel()
    model_data = {"preprocessor": preprocessor, "model": model, "threshold": 0.5}
    batch = _batch(3)
    batch.loc[2, "PaymentMethod"] = "PayPal"

    with pytest.raises(ValueError, match="Row 3: PaymentMethod must be one of"):
        predict_many(batch, model_data)

    assert preprocessor.calls == 0
    assert model.calls == 0
