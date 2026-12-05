"""Offline tests for validate_numbers in src/predict.py."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SAMPLE_CUSTOMER, validate_customer, validate_numbers  # noqa: E402


def _with(column, value):
    row = SAMPLE_CUSTOMER.copy()
    row[column] = [value]
    return row


def test_sample_customer_passes():
    validate_numbers(SAMPLE_CUSTOMER)
    validate_customer(SAMPLE_CUSTOMER)


@pytest.mark.parametrize("column", ["tenure", "MonthlyCharges", "TotalCharges"])
def test_negative_value_is_refused(column):
    with pytest.raises(ValueError, match=f"{column} cannot be negative"):
        validate_numbers(_with(column, -1))


@pytest.mark.parametrize("value", ["abc", None, float("nan"), float("inf")])
def test_non_numbers_are_refused(value):
    with pytest.raises(ValueError, match="MonthlyCharges"):
        validate_numbers(_with("MonthlyCharges", value))


def test_numbers_given_as_text_are_accepted():
    validate_numbers(_with("tenure", "12"))
    validate_numbers(_with("MonthlyCharges", "80.5"))


def test_blank_total_charges_is_allowed_for_new_customers():
    validate_numbers(_with("TotalCharges", " "))


def test_blank_tenure_is_not_allowed():
    with pytest.raises(ValueError, match="tenure"):
        validate_numbers(_with("tenure", " "))


def test_validate_customer_runs_the_number_checks():
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_customer(_with("tenure", -5))
