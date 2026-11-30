import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import NUMERICAL_FEATURES, categorical_features_for  # noqa: E402


def test_numerical_columns_are_left_out():
    X = pd.DataFrame(columns=["gender", "tenure", "Contract", "MonthlyCharges"])
    assert categorical_features_for(X) == ["gender", "Contract"]


def test_all_numerical_gives_empty_list():
    X = pd.DataFrame(columns=NUMERICAL_FEATURES)
    assert categorical_features_for(X) == []


def test_column_order_is_kept():
    X = pd.DataFrame(columns=["b", "a", "tenure", "c"])
    assert categorical_features_for(X) == ["b", "a", "c"]
