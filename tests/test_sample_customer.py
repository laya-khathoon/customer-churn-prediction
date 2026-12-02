import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import REQUIRED_COLUMNS, SAMPLE_CUSTOMER, validate_customer  # noqa: E402


def test_sample_has_exactly_one_row():
    assert len(SAMPLE_CUSTOMER) == 1


def test_sample_covers_every_required_column():
    assert set(REQUIRED_COLUMNS) <= set(SAMPLE_CUSTOMER.columns)


def test_sample_passes_validation():
    validate_customer(SAMPLE_CUSTOMER)  # must not raise
