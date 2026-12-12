import unittest
from bench.scoring import score, leading_label


class ScoringTests(unittest.TestCase):
    def test_leading_label(self):
        self.assertEqual(score("quality", " (B) The second option", ["B"]), 1)
        self.assertIsNone(leading_label("quality", "Berlin"))
        self.assertIsNone(leading_label("boolq", "yesterday"))

    def test_yes_and_no_hotpot_special_rule(self):
        self.assertEqual(score("hotpot", "yes indeed", ["yes"]), 0)
        self.assertEqual(score("hotpot", "YES.", ["yes"]), 1)

    def test_best_reference_overlap(self):
        self.assertEqual(score("qasper", "red car", ["truck", "a red car"]), 1)
        self.assertEqual(score("qasper", "", ["red car"]), 0)
