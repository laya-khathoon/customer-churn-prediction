"""Tests for the validation branches that guard the web and CLI inputs."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import (  # noqa: E402
    SAMPLE_CUSTOMER,
    validate_choices,
    validate_numbers,
    validate_senior_citizen,
    validate_yes_no,
)


def _with(column, value):
    row = SAMPLE_CUSTOMER.copy()
    row[column] = [value]
    return row


def test_an_infinite_charge_is_refused():
    with pytest.raises(ValueError, match="finite number"):
        validate_numbers(_with("MonthlyCharges", float("inf")))


def test_text_in_a_number_column_is_refused():
    with pytest.raises(ValueError, match="must be a number"):
        validate_numbers(_with("tenure", "many"))


def test_a_boolean_senior_citizen_is_refused():
    with pytest.raises(ValueError, match="SeniorCitizen must be 0 or 1"):
        validate_senior_citizen(_with("SeniorCitizen", True))


def test_a_senior_citizen_value_other_than_zero_or_one_is_refused():
    with pytest.raises(ValueError, match="SeniorCitizen must be 0 or 1"):
        validate_senior_citizen(_with("SeniorCitizen", 2))


def test_lowercase_yes_is_refused():
    with pytest.raises(ValueError, match="must be 'Yes' or 'No'"):
        validate_yes_no(_with("Partner", "yes"))


def test_an_unknown_contract_lists_the_allowed_values():
    with pytest.raises(ValueError, match="Month-to-month"):
        validate_choices(_with("Contract", "Three year"))
