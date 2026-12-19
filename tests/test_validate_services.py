"""The service fields and PaymentMethod are checked against the dataset's values."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import (  # noqa: E402
    SAMPLE_CUSTOMER,
    SERVICE_CHOICES,
    validate_customer,
    validate_services,
)


def _with(column, value):
    customer = SAMPLE_CUSTOMER.copy()
    customer.loc[0, column] = value
    return customer


def test_the_sample_customer_passes():
    validate_services(SAMPLE_CUSTOMER)
    validate_customer(SAMPLE_CUSTOMER)


def test_a_lowercase_no_is_refused_and_the_field_is_named():
    with pytest.raises(ValueError, match="OnlineSecurity must be one of Yes, No, No internet service"):
        validate_services(_with("OnlineSecurity", "no"))


def test_an_invented_payment_method_is_refused():
    with pytest.raises(ValueError, match="PaymentMethod must be one of Electronic check"):
        validate_services(_with("PaymentMethod", "PayPal"))


def test_no_phone_service_is_allowed_for_multiple_lines_only():
    validate_services(_with("MultipleLines", "No phone service"))

    with pytest.raises(ValueError, match="OnlineBackup must be one of"):
        validate_services(_with("OnlineBackup", "No phone service"))


def test_no_internet_service_is_allowed_for_the_internet_fields():
    for column in ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"):
        validate_services(_with(column, "No internet service"))


def test_every_service_field_is_covered():
    assert set(SERVICE_CHOICES) == {
        "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "PaymentMethod",
    }


def test_a_missing_field_is_left_to_the_required_columns_check():
    customer = SAMPLE_CUSTOMER.drop(columns=["StreamingTV"])

    with pytest.raises(ValueError, match="Missing customer fields: StreamingTV"):
        validate_customer(customer)
