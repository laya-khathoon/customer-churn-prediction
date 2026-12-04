"""Offline tests for risk_level in src/predict.py."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import risk_level  # noqa: E402


@pytest.mark.parametrize(
    "probability, expected",
    [(0.0, "Low"), (0.29, "Low"), (0.30, "Medium"), (0.59, "Medium"),
     (0.60, "High"), (1.0, "High")],
)
def test_bands(probability, expected):
    assert risk_level(probability) == expected


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_out_of_range_probability_is_refused(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        risk_level(bad)
