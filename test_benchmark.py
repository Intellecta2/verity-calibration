import unittest
from itertools import combinations
import numpy as np
from benchmark import audit, load, split


class CalibrationTests(unittest.TestCase):
    def test_features_disjoint(self):
        white, red = load()
        groups = [set(map(tuple, rows[:, :-1])) for rows in (*split(white, 0), red)]
        for a, b in combinations(groups, 2):
            self.assertFalse(a & b)
        self.assertEqual(sum(map(len, groups)), 5316)

    def test_confidence_ties(self):
        scores = audit(np.array([0, 1, 0, 1]), np.array([0., 1., .5, .5]), .9)
        self.assertEqual(scores["coverage"], .5)
        self.assertEqual(scores["risk"], 0)
        self.assertEqual(scores["brier"], .125)
        self.assertEqual(scores["ece"], 0)

    def test_abstention(self):
        self.assertIsNone(audit(np.array([1, 0]), np.array([.6, .4]), .8)["risk"])
