"""Offline tests for the allowed-values check in src/predict.py."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import CHOICES, SAMPLE_CUSTOMER, validate_customer  # noqa: E402


def test_every_allowed_value_passes():
    for column, allowed in CHOICES.items():
        for value in allowed:
            row = SAMPLE_CUSTOMER.copy()
            row[column] = value
            validate_customer(row)


@pytest.mark.parametrize("column, bad", [
    ("gender", "male"),
    ("gender", "Other"),
    ("Contract", "Monthly"),
    ("Contract", "2 year"),
    ("InternetService", "Fibre"),
    ("InternetService", None),
])
def test_unknown_values_are_refused(column, bad):
    row = SAMPLE_CUSTOMER.copy()
    row[column] = [bad]
    with pytest.raises(ValueError, match=f"{column} must be one of"):
        validate_customer(row)


def test_the_error_lists_what_is_allowed():
    row = SAMPLE_CUSTOMER.copy()
    row["Contract"] = ["Monthly"]
    with pytest.raises(ValueError, match="Month-to-month, One year, Two year"):
        validate_customer(row)
