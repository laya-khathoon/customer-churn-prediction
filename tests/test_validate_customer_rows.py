import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import SAMPLE_CUSTOMER, validate_customer  # noqa: E402


def test_two_rows_are_rejected():
    two = pd.concat([SAMPLE_CUSTOMER, SAMPLE_CUSTOMER], ignore_index=True)
    with pytest.raises(ValueError, match="exactly one"):
        validate_customer(two)


def test_extra_columns_are_allowed():
    row = SAMPLE_CUSTOMER.copy()
    row["customerID"] = "0001-ABCD"
    validate_customer(row)


def test_valid_sample_passes_and_returns_nothing():
    assert validate_customer(SAMPLE_CUSTOMER) is None
