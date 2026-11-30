import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import split_features_target  # noqa: E402


def test_churn_column_is_removed_from_features():
    df = pd.DataFrame({"tenure": [1, 2], "Churn": ["No", "Yes"]})
    X, y = split_features_target(df)
    assert "Churn" not in X.columns
    assert list(X.columns) == ["tenure"]


def test_yes_and_no_become_one_and_zero():
    df = pd.DataFrame({"tenure": [1, 2, 3], "Churn": ["No", "Yes", "No"]})
    _, y = split_features_target(df)
    assert y.tolist() == [0, 1, 0]


def test_original_frame_is_not_changed():
    df = pd.DataFrame({"tenure": [1], "Churn": ["Yes"]})
    split_features_target(df)
    assert "Churn" in df.columns
