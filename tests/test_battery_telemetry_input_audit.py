"""BatteryTelemetry constructor input audit (beacon 0.152.0).

Beacon was audited in v0.131.0 and BatteryModel in v0.132.0,
but BatteryTelemetry was missed: a nan noise/quantum passed its
comparisons and crashed report() converting nan to int, an inf
quantum silently reported 0.0 for every level, a bool
noise/quantum read as 1.0, a string crashed with TypeError, an
int too large to convert crashed report() with OverflowError,
and a bool level reported a full cell. Extreme finite values
crashed too: a huge noise draw and a subnormal quantum both
overflowed round() on an inf ratio. Every field is now
validated whole first, level is checked before the rng is
touched, and the quantisation gives the clamped report the
extreme parameters represent.
"""

import math
import random
import unittest

from beacon import BatteryTelemetry

BAD_NUMBERS = (True, False, "0.02", None, [0.02], {"v": 0.02},
               math.nan, math.inf, -math.inf, 10 ** 400)


class BatteryTelemetryAuditTest(unittest.TestCase):
    def test_bad_numbers_rejected_everywhere(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "noise"):
                    BatteryTelemetry(noise=bad)
                with self.assertRaisesRegex(ValueError, "quantum"):
                    BatteryTelemetry(quantum=bad)
                with self.assertRaisesRegex(ValueError, "dropout"):
                    BatteryTelemetry(dropout=bad)
                with self.assertRaisesRegex(ValueError, "level"):
                    BatteryTelemetry().report(bad, random.Random(1))

    def test_whole_constructor_checked_before_ranges(self):
        # Was "noise must not be negative", hiding the nan
        # quantum that would crash the first report.
        with self.assertRaisesRegex(ValueError, "quantum"):
            BatteryTelemetry(noise=-1.0, quantum=math.nan)
        with self.assertRaisesRegex(
                ValueError, "noise must not be negative"):
            BatteryTelemetry(noise=-0.01)
        with self.assertRaisesRegex(
                ValueError, "quantum must be positive"):
            BatteryTelemetry(quantum=0)
        with self.assertRaisesRegex(
                ValueError, "dropout must be in"):
            BatteryTelemetry(dropout=1)
        with self.assertRaisesRegex(ValueError, "level must be in"):
            BatteryTelemetry().report(-0.1, random.Random(1))

    def test_rejected_report_consumes_no_randomness(self):
        telemetry = BatteryTelemetry(dropout=0.5)
        rng = random.Random(7)
        with self.assertRaises(ValueError):
            telemetry.report(math.nan, rng)
        self.assertEqual(rng.random(), random.Random(7).random())

    def test_normal_reports_unchanged(self):
        telemetry = BatteryTelemetry(noise=0, quantum=0.01,
                                     dropout=0)
        rng = random.Random(1)
        self.assertEqual(telemetry.report(0.876, rng), 0.88)
        self.assertEqual(telemetry.report(1, rng), 1.0)
        self.assertEqual(telemetry.report(0, rng), 0.0)
        # Banker's rounding at an exact half-quantum, as before.
        self.assertEqual(
            BatteryTelemetry(noise=0.0, quantum=0.5).report(
                0.25, rng), 0.0)
        self.assertEqual(
            BatteryTelemetry(noise=0.0, quantum=0.5).report(
                0.75, rng), 1.0)
        # A quantum above the whole range still quantises to 0.
        self.assertEqual(
            BatteryTelemetry(noise=0.0, quantum=3).report(
                1.0, rng), 0.0)

    def test_extreme_finite_parameters_report_clamped(self):
        # Was OverflowError: round() of an inf ratio (huge
        # noise draw, subnormal quantum) or of a huge int.
        for seed in range(20):
            reported = BatteryTelemetry(noise=1e308).report(
                0.5, random.Random(seed))
            self.assertIn(reported, (0.0, 1.0))
        self.assertEqual(
            BatteryTelemetry(noise=0.0, quantum=5e-324).report(
                0.876, random.Random(1)), 0.876)
        self.assertEqual(
            BatteryTelemetry(noise=0.0, quantum=1e-17).report(
                0.5, random.Random(1)), 0.5)
        self.assertEqual(
            BatteryTelemetry(noise=0.0, quantum=1e308).report(
                0.876, random.Random(1)), 0.0)


if __name__ == "__main__":
    unittest.main()
