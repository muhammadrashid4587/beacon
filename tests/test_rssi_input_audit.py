"""distance_to_rssi / rssi_to_distance input audit (beacon 0.150.0).

trilaterate was audited in v0.149.0, but the path-loss model
feeding it still took its inputs on trust: a bool
distance/RSSI/exponent read as 1, a string/None crashed with
TypeError, nan/inf inputs returned nan/inf/0.0, an int too
large to convert crashed rssi_to_distance with OverflowError,
and distance_to_rssi accepted a zero or negative exponent (a
flat or inverted model) that rssi_to_distance and Beacon both
reject. Extreme finite inputs overflowed the naive arithmetic
too: 1 m with a huge exponent returned nan (inf * log10(1)),
a huge RSSI gap over a huge exponent returned nan (inf / inf)
though the distance is ~1.58 m, and a genuinely
unrepresentable result raised OverflowError or returned inf.
All three inputs are now validated whole first and raise
ValueError, and the arithmetic runs scaled so representable
extremes give their value.
"""

import math
import unittest

from beacon.rssi import distance_to_rssi, rssi_to_distance

BAD_NUMBERS = (True, False, "2", None, [2.0], {"v": 2.0},
               math.nan, math.inf, -math.inf, 10 ** 400)


class RssiAuditTest(unittest.TestCase):
    def test_bad_numbers_rejected_everywhere(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "distance_m"):
                    distance_to_rssi(bad)
                with self.assertRaisesRegex(ValueError, "rssi_at_1m"):
                    distance_to_rssi(10.0, bad)
                with self.assertRaisesRegex(
                        ValueError, "path_loss_exponent"):
                    distance_to_rssi(10.0, -59.0, bad)
                with self.assertRaisesRegex(ValueError, "rssi_dbm"):
                    rssi_to_distance(bad)
                with self.assertRaisesRegex(ValueError, "rssi_at_1m"):
                    rssi_to_distance(-79.0, bad)
                with self.assertRaisesRegex(
                        ValueError, "path_loss_exponent"):
                    rssi_to_distance(-79.0, -59.0, bad)

    def test_whole_input_checked_before_signs(self):
        # A bad calibration constant is named even beside a
        # non-positive distance/exponent, not hidden behind it.
        with self.assertRaisesRegex(ValueError, "rssi_at_1m"):
            distance_to_rssi(-1.0, math.nan)
        with self.assertRaisesRegex(
                ValueError, "path_loss_exponent.*finite"):
            distance_to_rssi(-1.0, -59.0, "2")

    def test_non_positive_distance_and_exponent_rejected(self):
        for bad in (0.0, -1.0):
            with self.subTest(distance=bad):
                with self.assertRaisesRegex(
                        ValueError, "distance must be positive"):
                    distance_to_rssi(bad)
        # distance_to_rssi used to accept these: 0 gave a flat
        # model, negative an inverted one.
        for bad in (0.0, -2.0):
            with self.subTest(exponent=bad):
                with self.assertRaisesRegex(
                        ValueError, "path_loss_exponent must be positive"):
                    distance_to_rssi(10.0, -59.0, bad)
                with self.assertRaisesRegex(
                        ValueError, "path_loss_exponent must be positive"):
                    rssi_to_distance(-79.0, -59.0, bad)

    def test_normal_int_and_clamp_still_work(self):
        self.assertEqual(distance_to_rssi(1), -59.0)
        self.assertEqual(distance_to_rssi(10), -79.0)
        self.assertEqual(rssi_to_distance(-79), 10.0)
        self.assertEqual(rssi_to_distance(-59), 1.0)
        # Below MIN_DISTANCE_M the clamp still applies.
        self.assertEqual(distance_to_rssi(0.01), -39.0)
        self.assertAlmostEqual(
            rssi_to_distance(distance_to_rssi(7.5)), 7.5, places=12)
        self.assertEqual(distance_to_rssi(1e308), -6219.0)

    def test_representable_extremes_solve(self):
        # Was nan: 10 * 1e308 overflowed, times log10(1) == 0.
        self.assertEqual(distance_to_rssi(1.0, -59.0, 1e308), -59.0)
        # The product 10*log10(10)*3e307 overflows on its own
        # but cancels against a huge rssi_at_1m.
        self.assertAlmostEqual(
            distance_to_rssi(10.0, 1.7e308, 3e307) / -1.3e308,
            1.0, places=12)
        # Was nan: the gap 1e308 - (-1e308) overflowed to inf
        # over an overflowing denominator; the true exponent
        # of ten is 0.2.
        self.assertAlmostEqual(
            rssi_to_distance(-1e308, 1e308, 1e308), 10 ** 0.2,
            places=12)
        # A zero gap is 1 m whatever the (tiny) exponent.
        self.assertEqual(rssi_to_distance(-59.0, -59.0, 1e-308), 1.0)

    def test_unrepresentable_results_raise_value_error(self):
        # Were OverflowError / inf, not ValueError.
        with self.assertRaisesRegex(ValueError, "not representable"):
            rssi_to_distance(-10000.0)
        with self.assertRaisesRegex(ValueError, "not representable"):
            rssi_to_distance(-60.0, -59.0, 1e-308)
        with self.assertRaisesRegex(ValueError, "not representable"):
            distance_to_rssi(10.0, -59.0, 1e308)
        # Below the smallest subnormal still underflows to 0.0.
        self.assertEqual(rssi_to_distance(10000.0), 0.0)


if __name__ == "__main__":
    unittest.main()
