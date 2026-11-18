"""
Unit tests for evaluator.py. Run from the project folder with:
    python -m unittest -v
"""
import random
import unittest
from itertools import combinations

from evaluator import cards, high_rank5, low_value, low_winner, high_winner, describe

WORST_PAIR = high_rank5(cards("Ac Ad Kh Qs Jc"))   # the highest (worst-for-low) one-pair hand


class TestLowball(unittest.TestCase):

    def test_1_seven_five_is_the_nuts(self):
        """7-5-4-3-2 mixed suits beats EVERY other 5-card hand (checked on all 2,598,960)."""
        best = high_rank5(cards("7c 5d 4h 3s 2c"))
        for hand in combinations(range(52), 5):
            self.assertLessEqual(best, high_rank5(hand))

    def test_2_six_low_is_a_straight(self):
        """6-5-4-3-2 is a straight, so it loses (for low) to any one-pair hand."""
        self.assertGreater(high_rank5(cards("6c 5d 4h 3s 2c")), WORST_PAIR)

    def test_3_wheel_is_a_straight(self):
        """PROJECT RULE: A-5-4-3-2 is a straight, so it also loses to any one-pair hand."""
        self.assertGreater(high_rank5(cards("Ac 5d 4h 3s 2c")), WORST_PAIR)

    def test_4_flush_is_bad(self):
        """7-5-4-3-2 all one suit is a flush, so it loses to any one-pair hand."""
        self.assertGreater(high_rank5(cards("7c 5c 4c 3c 2c")), WORST_PAIR)

    def test_5_report_example(self):
        """Board 2c 3d 4s 8h 9h: 5s6d makes 8-5-4-3-2 low, KcKd makes 9-8-4-3-2 low.
        5s6d wins in lowball AND in high (2-6 straight beats a pair of kings)."""
        board = cards("2c 3d 4s 8h 9h")
        five_six, kings = cards("5s 6d"), cards("Kc Kd")
        self.assertEqual(describe(low_value(five_six + board)), "high card 8-5-4-3-2")
        self.assertEqual(describe(low_value(kings + board)), "high card 9-8-4-3-2")
        self.assertEqual(low_winner(five_six, kings, board), +1)
        self.assertEqual(high_winner(five_six, kings, board), +1)

    def test_6_random_sanity(self):
        """On random deals, the low value never beats 7-5-4-3-2 and is always one of the 21 subsets."""
        rng = random.Random(0)
        best = high_rank5(cards("7c 5d 4h 3s 2c"))
        for _ in range(2000):
            seven = rng.sample(range(52), 7)
            v = low_value(seven)
            self.assertLessEqual(best, v)
            self.assertIn(v, [high_rank5(c) for c in combinations(seven, 5)])


if __name__ == "__main__":
    unittest.main()
