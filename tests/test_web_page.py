"""The ChurnIQ page is one HTML file; these tests guard its shell."""
import pathlib
import re
import unittest

PAGE = (pathlib.Path(__file__).resolve().parents[1]
        / "public" / "index.html").read_text(encoding="utf-8")


class ChurnPageTests(unittest.TestCase):
    def test_result_region_is_announced(self):
        self.assertIn('aria-live="polite"', PAGE)

    def test_errors_are_announced(self):
        self.assertIn('role="alert"', PAGE)

    def test_button_reports_when_it_is_busy(self):
        self.assertIn("aria-busy", PAGE)

    def test_reduced_motion_is_honoured(self):
        self.assertIn("prefers-reduced-motion: reduce", PAGE)

    def test_every_control_has_a_label_for_it(self):
        labelled = set(re.findall(r'<label for="([A-Za-z]+)"', PAGE))
        controls = set(re.findall(r'<(?:select|input) id="([A-Za-z]+)"', PAGE))
        self.assertEqual(controls - labelled, set())

    def test_the_form_covers_every_field_the_api_expects(self):
        fields = re.search(r'const FIELDS = \[(.*?)\];', PAGE).group(1)
        for name in ("gender", "tenure", "Contract", "MonthlyCharges"):
            self.assertIn(f'"{name}"', fields)


if __name__ == "__main__":
    unittest.main()
