"""KalmanFilter.update per-step noise audit (beacon 0.145.0).

The constructor noises were audited in v0.143.0, but the
per-step overrides were still compared, not checked: a bool
measurement_noise read as 1.0, a nan or inf one passed the
positivity comparison and poisoned the state, the history and
every smoothed position after it to nan, a string/list one
crashed with TypeError and an int too large to convert crashed
with OverflowError. The covariance override was the same hole:
a bool or inf diagonal read as a variance (inf poisoning the
track to nan), a string entry crashed in the determinant, a
scalar covariance crashed on len(), an int too large to
convert crashed with OverflowError, a huge near-singular
covariance overflowed squaring its off-diagonal, and a
genuinely positive-definite tiny one was rejected because its
determinant underflowed to 0.0. Both overrides are now
validated whole before any state or history is touched, so a
rejected step leaves the filter exactly as it was.
"""

import math
import unittest

from beacon import KalmanFilter

BAD_SCALARS = (True, False, "1.0", [1.0], math.nan, math.inf,
               -math.inf, 0, 0.0, -1.0, 10 ** 400)

BAD_COVARIANCES = (
    5, "ab", {"a": 1}, [[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0],
                                      [0.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[1.0, 0.0], [0.0]], [[1.0, 0.0], "ab"], [[1.0, 0.0], 5],
    [[True, 0.0], [0.0, 1.0]], [[1.0, True], [True, 1.0]],
    [[math.inf, 0.0], [0.0, 1.0]],
    [[1.0, math.inf], [math.inf, 1.0]],
    [[1.0, math.nan], [math.nan, 1.0]],
    [[math.nan, 0.0], [0.0, 1.0]],
    [[1.0, "x"], ["x", 1.0]], [[None, 0.0], [0.0, 1.0]],
    [[10 ** 400, 0.0], [0.0, 1.0]],
    [[1.0, 0.5], [0.6, 1.0]],          # asymmetric
    [[1.0, 2.0], [2.0, 1.0]],          # not positive definite
    [[1.0, 1.0], [1.0, 1.0]],          # singular
    [[0.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, 1.0]],
    [[1e308, 1e308], [1e308, 1e308]],  # huge and singular
)


class PerStepScalarNoiseTest(unittest.TestCase):
    def test_bad_scalar_rejected_on_first_update(self):
        for value in BAD_SCALARS:
            with self.subTest(value=value):
                kalman = KalmanFilter()
                with self.assertRaisesRegex(
                        ValueError, "measurement_noise"):
                    kalman.update((0.0, 0.0),
                                  measurement_noise=value)
                # Nothing was initialised behind the rejection:
                # the next good update is still the first one.
                self.assertEqual(kalman.smooth(), [])
                self.assertEqual(kalman.update((3.0, 4.0)),
                                 (3.0, 4.0))

    def test_bad_scalar_rejected_atomically_mid_track(self):
        for value in BAD_SCALARS:
            with self.subTest(value=value):
                kalman = KalmanFilter()
                control = KalmanFilter()
                for position in ((0.0, 0.0), (1.0, 1.0)):
                    kalman.update(position)
                    control.update(position)
                with self.assertRaises(ValueError):
                    kalman.update((2.0, 2.0),
                                  measurement_noise=value)
                # State and history are exactly the control's:
                # the rejected step never happened.
                self.assertEqual(kalman.smooth(), control.smooth())
                self.assertEqual(kalman.velocity, control.velocity)
                self.assertEqual(kalman.update((2.0, 2.0)),
                                 control.update((2.0, 2.0)))
                self.assertEqual(kalman.smooth(), control.smooth())

    def test_int_and_tiny_scalar_still_update(self):
        for value in (1, 2, 1e-12, 100.0):
            with self.subTest(value=value):
                kalman = KalmanFilter()
                kalman.update((0.0, 0.0), measurement_noise=value)
                x, y = kalman.update((1.0, 1.0),
                                     measurement_noise=value)
                self.assertTrue(math.isfinite(x)
                                and math.isfinite(y))


class PerStepCovarianceTest(unittest.TestCase):
    def test_bad_covariance_rejected_atomically(self):
        for covariance in BAD_COVARIANCES:
            with self.subTest(covariance=covariance):
                kalman = KalmanFilter()
                control = KalmanFilter()
                for position in ((0.0, 0.0), (1.0, 1.0)):
                    kalman.update(position)
                    control.update(position)
                with self.assertRaisesRegex(
                        ValueError, "measurement_covariance"):
                    kalman.update(
                        (2.0, 2.0),
                        measurement_covariance=covariance)
                self.assertEqual(kalman.smooth(), control.smooth())
                self.assertEqual(kalman.update((2.0, 2.0)),
                                 control.update((2.0, 2.0)))

    def test_bad_covariance_rejected_on_first_update(self):
        kalman = KalmanFilter()
        with self.assertRaises(ValueError):
            kalman.update((0.0, 0.0),
                          measurement_covariance=[[math.inf, 0.0],
                                                  [0.0, 1.0]])
        self.assertEqual(kalman.smooth(), [])
        self.assertEqual(kalman.update((3.0, 4.0)), (3.0, 4.0))

    def test_tuple_int_and_tiny_covariance_still_update(self):
        # A tuple covariance with int entries is the scalar
        # override with that variance.
        scalar = KalmanFilter()
        matrix = KalmanFilter()
        for position in ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)):
            scalar.update(position, measurement_noise=4)
            matrix.update(position,
                          measurement_covariance=((4, 0), (0, 4)))
        self.assertEqual(scalar.smooth(), matrix.smooth())
        # A tiny diagonal covariance is positive definite even
        # though its determinant underflows to 0.0.
        tiny = KalmanFilter()
        tiny.update((0.0, 0.0))
        x, y = tiny.update(
            (1.0, 1.0),
            measurement_covariance=[[1e-200, 0.0], [0.0, 1e-200]])
        self.assertTrue(math.isfinite(x) and math.isfinite(y))
        # A negative off-diagonal is a legitimate covariance.
        tilted = KalmanFilter()
        tilted.update((0.0, 0.0))
        x, y = tilted.update(
            (1.0, 1.0),
            measurement_covariance=[[1.0, -0.5], [-0.5, 1.0]])
        self.assertTrue(math.isfinite(x) and math.isfinite(y))


class BothOverridesTest(unittest.TestCase):
    def test_both_valid_still_conflict(self):
        kalman = KalmanFilter()
        kalman.update((0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "cannot both"):
            kalman.update((1.0, 1.0), measurement_noise=4.0,
                          measurement_covariance=[[4.0, 0.0],
                                                  [0.0, 4.0]])
        self.assertEqual(len(kalman.smooth()), 1)

    def test_bogus_override_named_even_when_both_given(self):
        # The whole input is validated, including the override
        # that would lose the conflict: the error names the
        # one that is actually bad.
        kalman = KalmanFilter()
        kalman.update((0.0, 0.0))
        with self.assertRaisesRegex(ValueError,
                                    "measurement_noise"):
            kalman.update((1.0, 1.0), measurement_noise=math.nan,
                          measurement_covariance=[[4.0, 0.0],
                                                  [0.0, 4.0]])
        with self.assertRaisesRegex(
                ValueError, "measurement_covariance"):
            kalman.update((1.0, 1.0), measurement_noise=4.0,
                          measurement_covariance=[[math.inf, 0.0],
                                                  [0.0, 4.0]])
        self.assertEqual(len(kalman.smooth()), 1)


if __name__ == "__main__":
    unittest.main()
