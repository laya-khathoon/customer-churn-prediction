"""Offline tests for the Yes/No check in src/predict.py."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SAMPLE_CUSTOMER, YES_NO_COLUMNS, validate_customer  # noqa: E402


def test_sample_customer_passes():
    validate_customer(SAMPLE_CUSTOMER)


@pytest.mark.parametrize("column", YES_NO_COLUMNS)
@pytest.mark.parametrize("good", ["Yes", "No"])
def test_yes_and_no_are_allowed(column, good):
    row = SAMPLE_CUSTOMER.copy()
    row[column] = good
    validate_customer(row)


@pytest.mark.parametrize("column", YES_NO_COLUMNS)
@pytest.mark.parametrize("bad", ["yes", "Y", "NO", "", None, 1, True])
def test_anything_else_is_refused(column, bad):
    row = SAMPLE_CUSTOMER.copy()
    row[column] = [bad]
    with pytest.raises(ValueError, match=f"{column} must be 'Yes' or 'No'"):
        validate_customer(row)


def test_the_error_shows_the_bad_value():
    row = SAMPLE_CUSTOMER.copy()
    row["Partner"] = ["maybe"]
    with pytest.raises(ValueError, match="'maybe'"):
        validate_customer(row)
