"""Offline tests for the SeniorCitizen check in src/predict.py."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SAMPLE_CUSTOMER, validate_customer  # noqa: E402


@pytest.mark.parametrize("good", [0, 1])
def test_zero_and_one_are_allowed(good):
    row = SAMPLE_CUSTOMER.copy()
    row["SeniorCitizen"] = good
    validate_customer(row)


@pytest.mark.parametrize("bad", [2, -1, 0.5, "Yes", "1", None, True])
def test_other_values_are_refused(bad):
    row = SAMPLE_CUSTOMER.copy()
    row["SeniorCitizen"] = [bad]
    with pytest.raises(ValueError, match="SeniorCitizen must be 0 or 1"):
        validate_customer(row)
