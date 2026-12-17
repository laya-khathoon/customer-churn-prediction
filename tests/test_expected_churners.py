"""The expected number of churners in a batch."""
import unittest

from src.predict import expected_churners


class ExpectedChurnersTests(unittest.TestCase):
    def test_probabilities_are_added_up(self):
        results = [{"churn_probability": 0.5}, {"churn_probability": 0.25}]
        self.assertEqual(expected_churners(results), 0.75)

    def test_an_empty_batch_expects_nobody(self):
        self.assertEqual(expected_churners([]), 0.0)

    def test_none_is_treated_as_an_empty_batch(self):
        self.assertEqual(expected_churners(None), 0.0)

    def test_certain_churners_count_as_whole_customers(self):
        results = [{"churn_probability": 1.0}, {"churn_probability": 1.0}]
        self.assertEqual(expected_churners(results), 2.0)

    def test_it_differs_from_the_count_over_the_line(self):
        # Ten customers at 40% each: none is over the 60% line, yet four leave
        # on average.
        results = [{"churn_probability": 0.4, "risk": "Medium",
                    "will_churn": 0} for _ in range(10)]
        self.assertEqual(expected_churners(results), 4.0)

    def test_a_missing_probability_does_not_break_the_total(self):
        results = [{"churn_probability": 0.5}, {}]
        self.assertEqual(expected_churners(results), 0.5)

    def test_the_total_is_rounded_to_two_decimals(self):
        results = [{"churn_probability": 0.3333} for _ in range(3)]
        self.assertEqual(expected_churners(results), 1.0)


if __name__ == "__main__":
    unittest.main()
