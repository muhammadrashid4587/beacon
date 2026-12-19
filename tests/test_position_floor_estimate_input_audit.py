"""Position / FloorEstimate constructor input audit (beacon 0.153.0).

BatteryTelemetry was audited in v0.152.0, but the two result
types floors.py hands every caller validated nothing: a nan or
string coordinate, a bool floor (silently floor 1) and a
floor_confidence of 2 or nan constructed a Position no estimate
could have produced, and a FloorEstimate could name a floor its
own scores never heard, claim a confidence of 7 or nan, carry
empty scores, or alias the caller's dict so mutating it
afterwards rewrote the frozen estimate. Both constructors now
validate the whole input first and raise ValueError, a
FloorEstimate must agree with its own scores, and the scores
are copied.
"""

import math
import unittest

from beacon import Beacon, FloorEstimate, Position, estimate_floor

BAD_NUMBERS = (True, False, "1.0", None, [1.0], {"v": 1.0},
               math.nan, math.inf, -math.inf, 10 ** 400)
BAD_FLOORS = (True, False, 1.0, "1", None, [1], math.nan)


class PositionAuditTest(unittest.TestCase):
    def test_bad_numbers_rejected_everywhere(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "x"):
                    Position(bad, 0.0, 0, 1.0)
                with self.assertRaisesRegex(ValueError, "y"):
                    Position(0.0, bad, 0, 1.0)
                with self.assertRaisesRegex(
                        ValueError, "floor_confidence"):
                    Position(0.0, 0.0, 0, bad)

    def test_bad_floor_rejected(self):
        for bad in BAD_FLOORS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "floor"):
                    Position(0.0, 0.0, bad, 1.0)

    def test_whole_constructor_checked_before_ranges(self):
        # Was a floor_confidence range error (or nothing at
        # all), hiding the nan coordinate beside it.
        with self.assertRaisesRegex(ValueError, "x"):
            Position(math.nan, 0.0, 0, 2.0)
        with self.assertRaisesRegex(ValueError, "floor"):
            Position(0.0, 0.0, True, 2.0)
        with self.assertRaisesRegex(
                ValueError, "floor_confidence must be in"):
            Position(0.0, 0.0, 0, 1.5)
        with self.assertRaisesRegex(
                ValueError, "floor_confidence must be in"):
            Position(0.0, 0.0, 0, -0.1)

    def test_normal_positions_unchanged(self):
        position = Position(3, -2, -1, 0)
        self.assertEqual(position, Position(3.0, -2.0, -1, 0.0))
        self.assertEqual(hash(position),
                         hash(Position(3.0, -2.0, -1, 0.0)))
        # 0 confidence is the hysteresis case: a kept floor no
        # heard beacon voted for. 1 is a unanimous vote.
        self.assertEqual(Position(0.0, 0.0, 2, 1).floor_confidence,
                         1.0)
        self.assertEqual(
            Position(1e308, -1e308, 0, 0.5).x, 1e308)


class FloorEstimateAuditTest(unittest.TestCase):
    def test_bad_numbers_and_floors_rejected(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "confidence"):
                    FloorEstimate(0, bad, {0: 1.0})
                with self.assertRaisesRegex(ValueError, "scores"):
                    FloorEstimate(0, 1.0, {0: bad})
        for bad in BAD_FLOORS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "floor"):
                    FloorEstimate(bad, 1.0, {0: 1.0})
                if not isinstance(bad, list):  # unhashable key
                    with self.assertRaisesRegex(
                            ValueError, "scores"):
                        FloorEstimate(0, 1.0, {bad: 1.0})

    def test_bad_scores_container_rejected(self):
        for bad in (None, [], [(0, 1.0)], "scores", {}, 1.0):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "scores"):
                    FloorEstimate(0, 1.0, bad)

    def test_whole_constructor_checked_before_consistency(self):
        # A nan score beside an out-of-range confidence names
        # the score, not the range.
        with self.assertRaisesRegex(ValueError, "scores"):
            FloorEstimate(0, 7.0, {0: math.nan})
        with self.assertRaisesRegex(
                ValueError, "confidence must be in"):
            FloorEstimate(0, 0.0, {0: 1.0})
        with self.assertRaisesRegex(
                ValueError, "confidence must be in"):
            FloorEstimate(0, 1.5, {0: 1.0})
        with self.assertRaisesRegex(
                ValueError, "must not be negative"):
            FloorEstimate(0, 1.0, {0: 1.0, 1: -0.5})

    def test_estimate_must_agree_with_its_scores(self):
        with self.assertRaisesRegex(ValueError, "not in scores"):
            FloorEstimate(5, 1.0, {0: 1.0})
        with self.assertRaisesRegex(
                ValueError, "highest scorer"):
            FloorEstimate(1, 0.25, {0: 3.0, 1: 1.0})
        with self.assertRaisesRegex(ValueError, "share"):
            FloorEstimate(0, 0.5, {0: 3.0, 1: 1.0})
        with self.assertRaisesRegex(ValueError, "positive"):
            FloorEstimate(0, 1.0, {0: 0.0, 1: 0.0})

    def test_scores_are_copied_not_aliased(self):
        scores = {0: 3, 1: 1}
        estimate = FloorEstimate(0, 0.75, scores)
        scores[1] = 99
        scores[2] = 99
        self.assertEqual(estimate.scores, {0: 3.0, 1: 1.0})
        self.assertEqual(estimate.confidence, 0.75)

    def test_normal_estimates_unchanged(self):
        # A tie may name either highest scorer.
        self.assertEqual(
            FloorEstimate(1, 0.5, {0: 1.0, 1: 1.0}).floor, 1)
        # A heard floor scoring zero beside the winner.
        self.assertEqual(
            FloorEstimate(0, 1, {0: 2, 1: 0}).confidence, 1.0)
        # Huge and tiny scores give their share, not nan from
        # an overflowed or underflowed sum.
        self.assertEqual(
            FloorEstimate(0, 0.5,
                          {0: 1e308, 1: 1e308}).confidence, 0.5)
        self.assertEqual(
            FloorEstimate(0, 0.75,
                          {0: 3e-320, 1: 1e-320}).confidence,
            0.75)

    def test_estimate_floor_output_still_constructs(self):
        beacons = [Beacon("A", 0, 0, floor=0),
                   Beacon("B", 20, 0, floor=0),
                   Beacon("C", 20, 12, floor=1),
                   Beacon("D", 0, 12, floor=1)]
        vote = estimate_floor(
            {"A": -60.0, "B": -70.0, "C": -80.0, "D": -85.0},
            beacons)
        self.assertEqual(vote.floor, 0)
        self.assertAlmostEqual(
            vote.confidence,
            vote.scores[0] / sum(vote.scores.values()))


if __name__ == "__main__":
    unittest.main()
