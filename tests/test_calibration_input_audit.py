"""fit_path_loss / calibrate_beacon input audit (beacon 0.151.0).

The samples were validated in v0.131.0, but the fit arithmetic
still ran unscaled: a flat survey at a huge RSSI overflowed the
mean to inf, fitted slope nan, and raised a plain "overflow"
ValueError, so calibrate_survey crashed instead of leaving that
beacon unchanged; a representable huge fit was rejected the same
way; a negative distance was reported before a later nan sample
was looked at; and calibrate_beacon leaked an inf distance when
finite positions on opposite sides of the float range overflowed
their difference. The fit now validates whole before sign checks,
runs scaled by a power of two, and derives an overflowing
distance in log space.
"""

import math
import unittest

from beacon import Beacon, calibrate_beacon, calibrate_survey
from beacon.calibration import fit_path_loss

BAD_NUMBERS = (True, False, "2", None, [2.0], {"v": 2.0},
               math.nan, math.inf, -math.inf, 10 ** 400)


class CalibrationAuditTest(unittest.TestCase):
    def test_bad_numbers_rejected_everywhere(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "distance_m"):
                    fit_path_loss([(bad, -59.0), (10.0, -79.0)])
                with self.assertRaisesRegex(ValueError, "rssi_dbm"):
                    fit_path_loss([(1.0, bad), (10.0, -79.0)])
                with self.assertRaisesRegex(ValueError, "position"):
                    calibrate_beacon(
                        Beacon("A", 0, 0),
                        [((bad, 0), -59.0), ((10, 0), -79.0)])
                with self.assertRaisesRegex(ValueError, "rssi_dbm"):
                    calibrate_beacon(
                        Beacon("A", 0, 0),
                        [((1, 0), bad), ((10, 0), -79.0)])

    def test_whole_list_checked_before_signs(self):
        # Was "distance must be positive" for sample 0, hiding
        # the nan in sample 1.
        with self.assertRaisesRegex(ValueError, "sample 1 rssi_dbm"):
            fit_path_loss([(-1.0, -59.0), (10.0, math.nan)])
        with self.assertRaisesRegex(
                ValueError, "distance must be positive"):
            fit_path_loss([(1.0, -59.0), (0.0, -79.0)])

    def test_normal_fit_and_clamp_still_work(self):
        self.assertEqual(
            fit_path_loss([(1, -59), (10, -79)]), (-59.0, 2.0))
        fitted = calibrate_beacon(
            Beacon("A", 0, 0),
            [((0.0, 0.0), -39.0), ((1.0, 0.0), -59.0),
             ((10.0, 0.0), -79.0)])
        self.assertAlmostEqual(fitted.rssi_at_1m, -59.0, places=6)
        self.assertAlmostEqual(
            fitted.path_loss_exponent, 2.0, places=6)

    def test_flat_or_rising_huge_rssi_is_unfittable(self):
        # Was a plain overflow ValueError (slope nan), which
        # calibrate_survey does not swallow.
        for samples in ([(1.0, 1e308), (10.0, 1e308)],
                        [(1.0, -1e308), (10.0, 1e308)]):
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(
                        ValueError, "does not decrease"):
                    fit_path_loss(samples)
        beacon = Beacon("A", 0, 0)
        steps = [{"true": (1, 0), "rssi": {"A": 1e308}},
                 {"true": (10, 0), "rssi": {"A": 1e308}}]
        self.assertEqual(calibrate_survey([beacon], steps), [beacon])

    def test_representable_huge_fit_solves(self):
        # Was rejected as overflow: intercept inf, exponent inf.
        self.assertEqual(
            fit_path_loss([(1.0, 1e308), (10.0, -1e308)]),
            (1e308, 2e307))

    def test_unrepresentable_fit_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "overflow"):
            fit_path_loss([(1.0, 1e308), (1.1, -1e308)])
        # A decrease below the smallest subnormal exponent is
        # unfittable, never a stored 0.0 exponent.
        with self.assertRaisesRegex(ValueError, "does not decrease"):
            fit_path_loss([(1.0, 0.0), (10.0, -5e-324)])

    def test_calibrate_across_float_range(self):
        # The distance from (1.7e308, 1.7e308) to its opposite
        # overflows float, but its log10 is ~308.83, so an
        # n=2 model there reads -59 - 20*308.83 dBm.
        beacon = Beacon("A", 1.7e308, 1.7e308)
        far_rssi = -59.0 - 20.0 * (
            math.log10(2.0 * math.sqrt(2.0) * 1.7)
            + 308.0)
        fitted = calibrate_beacon(
            beacon,
            [((-1.7e308, -1.7e308), far_rssi),
             ((1.7e308, 1.7e308), -39.0)])
        self.assertAlmostEqual(fitted.rssi_at_1m, -59.0, places=6)
        self.assertAlmostEqual(
            fitted.path_loss_exponent, 2.0, places=6)


if __name__ == "__main__":
    unittest.main()
