"""Filter constructor input audit (beacon 0.143.0).

A bool window read as a window of 1, a fractional, float, nan
or inf one crashed inside the deque with TypeError, a
string/None one crashed comparing it, and an int too large for
a deque crashed with OverflowError. The Kalman noises were
compared, not checked: a bool read as 1.0, a nan or inf
process/measurement noise passed the positivity comparison and
constructed, then poisoned the second update to (nan, nan),
while a string/None one crashed with TypeError and an int too
large to convert to float crashed with OverflowError building
the noise matrices. Both constructors now validate the whole
input first and raise ValueError eagerly.
"""

import math
import sys
import unittest

from beacon import KalmanFilter, MovingAverageFilter


class MovingAverageWindowTest(unittest.TestCase):
    def test_bad_window_rejected_eagerly(self):
        for window in (True, False, 1.5, 5.0, "5", None,
                       math.nan, math.inf, -math.inf, 0, -1,
                       sys.maxsize + 1):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    MovingAverageFilter(window=window)

    def test_boundary_windows_still_update(self):
        identity = MovingAverageFilter(window=1)
        self.assertEqual(identity.update((3.0, 4.0)), (3.0, 4.0))
        self.assertEqual(identity.update((5.0, 6.0)), (5.0, 6.0))
        average = MovingAverageFilter(window=3)
        average.update((0.0, 0.0))
        average.update((3.0, 0.0))
        self.assertEqual(average.update((6.0, 0.0)), (3.0, 0.0))
        # The default is unchanged.
        self.assertEqual(MovingAverageFilter().window, 5)


class KalmanNoiseTest(unittest.TestCase):
    def test_bad_noises_rejected_eagerly(self):
        for name in ("process_noise", "measurement_noise"):
            for value in (True, False, "0.1", None, math.nan,
                          math.inf, -math.inf, 0, 0.0, -1.0,
                          10 ** 400):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        KalmanFilter(**{name: value})

    def test_whole_input_rejected_atomically(self):
        # A good first noise does not rescue a bad second one,
        # and the error names the noise that is actually bad.
        with self.assertRaisesRegex(ValueError, "measurement_noise"):
            KalmanFilter(process_noise=0.1,
                         measurement_noise=math.nan)
        with self.assertRaisesRegex(ValueError, "process_noise"):
            KalmanFilter(process_noise=math.inf,
                         measurement_noise=1.0)

    def test_int_and_tiny_noises_still_update(self):
        kalman = KalmanFilter(process_noise=1, measurement_noise=2)
        self.assertEqual(kalman.update((0.0, 0.0)), (0.0, 0.0))
        x, y = kalman.update((1.0, 1.0))
        self.assertTrue(math.isfinite(x) and math.isfinite(y))
        tiny = KalmanFilter(process_noise=1e-12,
                            measurement_noise=1e-12)
        tiny.update((0.0, 0.0))
        x, y = tiny.update((1.0, 1.0))
        self.assertTrue(math.isfinite(x) and math.isfinite(y))
        # The defaults are unchanged.
        default = KalmanFilter()
        self.assertEqual(default.process_noise, 0.1)
        self.assertEqual(default.measurement_noise, 1.0)
        self.assertEqual(default.update((3.0, 4.0)), (3.0, 4.0))


if __name__ == "__main__":
    unittest.main()
