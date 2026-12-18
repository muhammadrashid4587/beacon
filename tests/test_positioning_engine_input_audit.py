"""PositioningEngine constructor input audit (beacon 0.141.0).

A string/dict/None layout and a non-Beacon entry crashed with
AttributeError/TypeError, a duplicated beacon id silently
overwrote the earlier beacon (three beacons with a repeated id
constructed an engine holding two), a bool path-loss exponent
estimated at n=1, an inf one pinned every distance to 1 m, a
string/zero/negative one only failed inside the first estimate,
a bool filter_window read as 1, a fractional/string one crashed
inside the moving-average filter, any window rode along
unchecked under the Kalman filter, and a bool
floor_switch_confidence read as 1.0 while a string one crashed
with TypeError. The constructor now validates the whole input
first and raises ValueError eagerly.
"""

import math
import unittest

from beacon import Beacon, PositioningEngine

BEACONS = [
    Beacon("A", 0.0, 0.0),
    Beacon("B", 20.0, 0.0),
    Beacon("C", 20.0, 12.0),
    Beacon("D", 0.0, 12.0),
]

FULL = {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}


class LayoutTest(unittest.TestCase):
    def test_bad_layout_rejected_eagerly(self):
        for beacons in ("ABCD", None, 4,
                        {b.id: b for b in BEACONS},
                        BEACONS[:3] + ["D"],
                        BEACONS[:3] + [None],
                        BEACONS[:2], []):
            with self.subTest(beacons=beacons):
                with self.assertRaises(ValueError):
                    PositioningEngine(beacons)

    def test_duplicate_id_rejected_not_overwritten(self):
        # Four entries, three ids: the second "A" used to
        # silently replace the first in the id dict.
        with self.assertRaises(ValueError):
            PositioningEngine(
                BEACONS[:3] + [Beacon("A", 1.0, 1.0)])
        # Three entries, two ids: below the checked minimum.
        with self.assertRaises(ValueError):
            PositioningEngine(
                [BEACONS[0], BEACONS[1], Beacon("A", 1.0, 1.0)])

    def test_tuple_layout_copied_and_still_estimates(self):
        layout = list(BEACONS)
        engine = PositioningEngine(tuple(layout))
        layout.clear()
        self.assertEqual(sorted(engine.beacons),
                         ["A", "B", "C", "D"])
        x, y = engine.estimate_raw(FULL)
        self.assertTrue(math.isfinite(x) and math.isfinite(y))


class ExponentTest(unittest.TestCase):
    def test_bad_exponent_rejected_eagerly(self):
        for exponent in (True, "2", math.nan, math.inf,
                         -math.inf, 0, -2.0):
            with self.subTest(exponent=exponent):
                with self.assertRaises(ValueError):
                    PositioningEngine(
                        BEACONS, path_loss_exponent=exponent)

    def test_int_and_none_exponent_still_estimate(self):
        for exponent in (None, 2, 2.0):
            with self.subTest(exponent=exponent):
                engine = PositioningEngine(
                    BEACONS, path_loss_exponent=exponent)
                x, y = engine.estimate_raw(FULL)
                self.assertTrue(
                    math.isfinite(x) and math.isfinite(y))


class FilterTest(unittest.TestCase):
    def test_bad_window_rejected_under_either_filter(self):
        for filter_name in ("kalman", "moving_average"):
            for window in (True, 1.5, "5", 0, -1,
                           math.nan, math.inf, None):
                with self.subTest(filter=filter_name,
                                  window=window):
                    with self.assertRaises(ValueError):
                        PositioningEngine(
                            BEACONS, filter=filter_name,
                            filter_window=window)

    def test_unknown_filter_rejected(self):
        for filter_name in ("particle", None, True, 4, ""):
            with self.subTest(filter=filter_name):
                with self.assertRaises(ValueError):
                    PositioningEngine(BEACONS, filter=filter_name)

    def test_valid_window_still_estimates(self):
        for filter_name in ("kalman", "moving_average"):
            with self.subTest(filter=filter_name):
                engine = PositioningEngine(
                    BEACONS, filter=filter_name, filter_window=1)
                x, y = engine.estimate(FULL)
                self.assertTrue(
                    math.isfinite(x) and math.isfinite(y))


class FloorSwitchConfidenceTest(unittest.TestCase):
    def test_bad_confidence_rejected_eagerly(self):
        for confidence in (True, "0.6", math.nan, math.inf,
                           0.0, -0.5, 1.5, None):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    PositioningEngine(
                        BEACONS,
                        floor_switch_confidence=confidence)

    def test_int_confidence_of_one_still_estimates(self):
        engine = PositioningEngine(
            BEACONS, floor_switch_confidence=1)
        position = engine.estimate_with_floor(FULL)
        self.assertEqual(position.floor, 0)
        self.assertTrue(math.isfinite(position.x))


if __name__ == "__main__":
    unittest.main()
