"""trilaterate input audit (beacon 0.149.0).

The ellipse helpers were audited in v0.148.0, but the solver
they describe still took its inputs on trust: a bool distance
or coordinate read as 1, a bytes beacon read as its byte
values, a string/None/dict/set container or entry crashed
with TypeError/KeyError, a nan/inf coordinate or distance was
misreported as a non-finite position, and an int too large
to convert crashed with OverflowError. The absolute
determinant threshold was scale-dependent too: a tiny but
determined layout read as collinear and huge finite inputs
overflowed into a non-finite misreport. Every input is now
validated whole first and raises ValueError, and the solve
runs centred and scaled so huge/tiny/offset layouts give
their representable position.
"""

import math
import unittest

from beacon.trilateration import trilaterate

BEACONS = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (0.0, 12.0)]
DISTANCES = [11.66, 11.66, 11.66, 11.66]
BAD_NUMBERS = (True, False, "2", None, [2.0], {"v": 2.0},
               math.nan, math.inf, -math.inf, 10 ** 400)


class TrilaterateAuditTest(unittest.TestCase):
    def test_bad_containers_rejected(self):
        for bad in (None, "abcd", 5, {"a": 1}, {1, 2, 3, 4},
                    (b for b in BEACONS)):
            with self.subTest(beacons=bad):
                with self.assertRaisesRegex(ValueError, "beacons"):
                    trilaterate(bad, DISTANCES)
        for bad in (None, "abcd", 5, {0: 1, 1: 2}, {1.0, 2.0}):
            with self.subTest(distances=bad):
                with self.assertRaisesRegex(ValueError, "distances"):
                    trilaterate(BEACONS, bad)

    def test_bad_beacon_entries_rejected(self):
        for bad in BAD_NUMBERS:
            with self.subTest(coord=bad):
                with self.assertRaises(ValueError):
                    trilaterate([(bad, 0.0)] + BEACONS[1:], DISTANCES)
                with self.assertRaises(ValueError):
                    trilaterate([(0.0, bad)] + BEACONS[1:], DISTANCES)
        for entry in (None, "ab", b"ab", 5, (), (0.0,),
                      (0.0, 0.0, 0.0), {"x": 0.0, "y": 0.0}):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(ValueError, "beacon"):
                    trilaterate([entry] + BEACONS[1:], DISTANCES)

    def test_bad_distances_rejected(self):
        for bad in BAD_NUMBERS + (-1.0,):
            with self.subTest(distance=bad):
                with self.assertRaises(ValueError):
                    trilaterate(BEACONS, [bad] + DISTANCES[1:])

    def test_whole_input_checked_despite_mismatch(self):
        # A bad entry past the shorter side is still named,
        # not hidden behind the length mismatch.
        with self.assertRaisesRegex(ValueError, "finite"):
            trilaterate(BEACONS, [1.0, math.nan])
        with self.assertRaisesRegex(ValueError, "same length"):
            trilaterate(BEACONS, DISTANCES[:3])
        with self.assertRaisesRegex(ValueError, "at least 3"):
            trilaterate(BEACONS[:2], DISTANCES[:2])
        with self.assertRaisesRegex(ValueError, "at least 3"):
            trilaterate([], [])

    def test_int_tuple_list_and_zero_distance_still_solve(self):
        got = trilaterate(tuple(BEACONS), tuple(DISTANCES))
        self.assertAlmostEqual(got[0], 10.0, places=6)
        self.assertAlmostEqual(got[1], 6.0, places=6)
        got = trilaterate([[0, 0], [20, 0], [0, 12]],
                          [0, 20, 12])
        self.assertAlmostEqual(got[0], 0.0, places=6)
        self.assertAlmostEqual(got[1], 0.0, places=6)

    def test_tiny_huge_and_offset_layouts_solve(self):
        tiny = [(0.0, 0.0), (1e-200, 0.0), (0.0, 1e-200)]
        point = (3e-201, 4e-201)
        got = trilaterate(
            tiny, [math.hypot(point[0] - x, point[1] - y)
                   for x, y in tiny])
        self.assertAlmostEqual(got[0] / point[0], 1.0, places=9)
        self.assertAlmostEqual(got[1] / point[1], 1.0, places=9)

        huge = [(0.0, 0.0), (1e308, 0.0), (1e308, 1e308),
                (0.0, 1e308)]
        got = trilaterate(huge, [math.hypot(5e307, 5e307)] * 4)
        self.assertAlmostEqual(got[0] / 5e307, 1.0, places=9)
        self.assertAlmostEqual(got[1] / 5e307, 1.0, places=9)

        offset = [(x + 1e9, y + 1e9) for x, y in BEACONS]
        point = (10.0 + 1e9, 6.0 + 1e9)
        got = trilaterate(
            offset, [math.hypot(point[0] - x, point[1] - y)
                     for x, y in offset])
        self.assertAlmostEqual(got[0], point[0], places=4)
        self.assertAlmostEqual(got[1], point[1], places=4)

    def test_collinear_and_coincident_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "collinear"):
            trilaterate([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
                        [5.0, 5.0, 15.0])
        with self.assertRaisesRegex(ValueError, "collinear"):
            trilaterate([(1.0, 1.0)] * 3, [1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "collinear"):
            trilaterate([(0.0, 0.0)] * 3, [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
