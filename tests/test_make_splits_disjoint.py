import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import make_splits  # noqa: E402


def _data(rows=200):
    X = pd.DataFrame({"tenure": range(rows)})
    y = pd.Series([1 if i % 4 == 0 else 0 for i in range(rows)])
    return X, y


def test_rows_never_appear_in_two_splits():
    X, y = _data()
    X_train, X_val, X_test, *_ = make_splits(X, y)
    train, val, test = set(X_train.index), set(X_val.index), set(X_test.index)
    assert not train & val
    assert not train & test
    assert not val & test
    assert len(train | val | test) == len(X)


def test_same_random_state_gives_same_split():
    X, y = _data()
    first = make_splits(X, y, random_state=1)[2].index.tolist()
    second = make_splits(X, y, random_state=1)[2].index.tolist()
    assert first == second
