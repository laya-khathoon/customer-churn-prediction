import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from web_model import build_features  # noqa: E402

MODEL = {
    "numerical": {"columns": ["tenure"], "median": [10.0], "mean": [10.0], "scale": [2.0]},
    "categorical": {"columns": ["Contract"], "mode": ["Month-to-month"],
                    "categories": [["Month-to-month", "One year"]]},
}


def test_value_is_scaled_with_mean_and_scale():
    assert build_features({"tenure": 14, "Contract": "One year"}, MODEL)[0] == 2.0


def test_missing_number_uses_the_median():
    assert build_features({"Contract": "One year"}, MODEL)[0] == 0.0


def test_text_instead_of_a_number_uses_the_median():
    assert build_features({"tenure": "abc", "Contract": "One year"}, MODEL)[0] == 0.0


def test_nan_uses_the_median():
    assert build_features({"tenure": float("nan"), "Contract": "One year"}, MODEL)[0] == 0.0
