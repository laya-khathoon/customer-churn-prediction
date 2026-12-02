import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import REQUIRED_COLUMNS, predict_customer  # noqa: E402


class _IdentityPreprocessor:
    def transform(self, frame):
        return frame


class _FixedModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, _):
        return np.array([[1 - self.probability, self.probability]])


def _customer():
    return pd.DataFrame([{column: 0 for column in REQUIRED_COLUMNS}])


def _model_data(probability, threshold):
    return {"preprocessor": _IdentityPreprocessor(),
            "model": _FixedModel(probability), "threshold": threshold}


def test_probability_is_returned_unchanged():
    probability, _ = predict_customer(_customer(), _model_data(0.63, 0.5))
    assert probability == 0.63


def test_prediction_flips_around_the_threshold():
    assert predict_customer(_customer(), _model_data(0.6, 0.5))[1] is True
    assert predict_customer(_customer(), _model_data(0.6, 0.7))[1] is False


def test_probability_equal_to_threshold_predicts_churn():
    assert predict_customer(_customer(), _model_data(0.5, 0.5))[1] is True
