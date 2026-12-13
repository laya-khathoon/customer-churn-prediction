"""The web page's risk labels use the same bands as src/predict.py."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from api.index import HIGH_RISK_FROM, LOW_RISK_BELOW, risk_label  # noqa: E402
from src.predict import HIGH_RISK_FROM as PREDICT_HIGH  # noqa: E402
from src.predict import LOW_RISK_BELOW as PREDICT_LOW  # noqa: E402
from src.predict import risk_level  # noqa: E402


def test_the_two_modules_share_the_same_bands():
    assert LOW_RISK_BELOW == PREDICT_LOW
    assert HIGH_RISK_FROM == PREDICT_HIGH


def test_the_low_band_ends_below_thirty_percent():
    assert risk_label(0.0) == "LOW RISK"
    assert risk_label(0.299) == "LOW RISK"


def test_the_medium_band_starts_at_thirty_percent():
    assert risk_label(0.30) == "MEDIUM RISK"
    assert risk_label(0.599) == "MEDIUM RISK"


def test_the_high_band_starts_at_sixty_percent():
    assert risk_label(0.60) == "HIGH RISK"
    assert risk_label(1.0) == "HIGH RISK"


def test_every_label_agrees_with_the_streamlit_helper():
    for probability in (0.0, 0.1, 0.29, 0.3, 0.45, 0.59, 0.6, 0.8, 1.0):
        with_label = risk_label(probability).split()[0].capitalize()
        assert with_label == risk_level(probability), probability
