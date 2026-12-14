"""Counting the three risk bands, with every band always present."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predict import risk_band_counts  # noqa: E402


def test_counts_each_band():
    results = [
        {"risk": "Low"}, {"risk": "Low"}, {"risk": "Medium"}, {"risk": "High"},
    ]
    assert risk_band_counts(results) == {"Low": 2, "Medium": 1, "High": 1}


def test_empty_bands_are_still_reported():
    assert risk_band_counts([{"risk": "High"}]) == {"Low": 0, "Medium": 0, "High": 1}


def test_no_results_gives_three_zeros():
    assert risk_band_counts([]) == {"Low": 0, "Medium": 0, "High": 0}
    assert risk_band_counts(None) == {"Low": 0, "Medium": 0, "High": 0}


def test_an_unknown_band_is_ignored_not_counted():
    assert risk_band_counts([{"risk": "Unknown"}, {"risk": "Low"}]) == {
        "Low": 1, "Medium": 0, "High": 0,
    }


def test_bands_agree_with_the_risk_level_function():
    from predict import risk_level

    results = [{"risk": risk_level(p)} for p in (0.1, 0.5, 0.7, 0.95)]
    assert risk_band_counts(results) == {"Low": 1, "Medium": 1, "High": 2}
