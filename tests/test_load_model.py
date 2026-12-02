import os
import sys

import joblib
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import load_model  # noqa: E402


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "no_model.pkl"))


def test_round_trip_returns_the_saved_object(tmp_path):
    saved = {"preprocessor": "prep", "model": "mdl", "threshold": 0.4}
    path = tmp_path / "churn_model.pkl"
    joblib.dump(saved, path)
    assert load_model(str(path)) == saved


def test_default_path_is_the_repo_model():
    import predict
    assert predict.load_model.__defaults__ == ("models/churn_model.pkl",)
