import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from web_model import build_features  # noqa: E402

MODEL = {
    "numerical": {"columns": ["tenure"], "median": [0.0], "mean": [0.0], "scale": [1.0]},
    "categorical": {"columns": ["Contract"], "mode": ["Month-to-month"],
                    "categories": [["Month-to-month", "One year", "Two year"]]},
}


def test_known_category_is_one_hot():
    assert build_features({"tenure": 0, "Contract": "One year"}, MODEL) == [0.0, 0.0, 1.0, 0.0]


def test_missing_category_uses_the_mode():
    assert build_features({"tenure": 0}, MODEL)[1:] == [1.0, 0.0, 0.0]


def test_empty_string_uses_the_mode():
    assert build_features({"tenure": 0, "Contract": ""}, MODEL)[1:] == [1.0, 0.0, 0.0]


def test_unknown_category_is_all_zeros():
    assert build_features({"tenure": 0, "Contract": "Lifetime"}, MODEL)[1:] == [0.0, 0.0, 0.0]
