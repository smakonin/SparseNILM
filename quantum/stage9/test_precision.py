"""Test the Table 15 budget rule without requiring the companion archive."""
from fractions import Fraction
import unittest

from check_precision import GROUPS, POLICIES, decisions


class PrecisionLimits(unittest.TestCase):
    def setUp(self):
        # All tests use the same fixed-21 baseline of one error per axis.
        self.grid = {(group, policy): {1: (1, 1, 1), 20: (1, 1, 1)}
                     for group in GROUPS for policy in POLICIES}
        self.key = ('four', 'hold2')

    def row(self):
        return next(r for r in decisions(self.grid) if tuple(r[:2]) == self.key)

    def test_rounding_must_not_hide_a_destination_error(self):
        self.grid[self.key] = {1: (1, 1 + Fraction(1, 10**12), 0), 2: (1, 1, 1)}
        self.assertEqual(self.row()[2:6], [1, 2, 2, 1])

    def test_separate_passes_need_not_be_a_joint_pass(self):
        self.grid[self.key] = {1: (2, 1, 0), 2: (1, 2, 0), 3: (1, 1, 1)}
        self.assertEqual(self.row()[2:6], [2, 1, 3, 1])

    def test_no_factor_meets_the_limits(self):
        self.grid[self.key] = {f: (2, 2, 0) for f in range(1, 81)}
        self.assertEqual(self.row()[2:10], [None, None, None, 0, '', '', '', ''])

    def test_inconsistent_saved_decision(self):
        self.grid[self.key] = {1: (1, 2, 1)}
        with self.assertRaisesRegex(ValueError, 'Stored acceptance disagrees'):
            self.row()
