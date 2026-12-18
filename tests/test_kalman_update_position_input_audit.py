"""KalmanFilter.update position audit (beacon 0.146.0).

The per-step noises were audited in v0.145.0, but the position
they weight was still taken on trust: a string "ab" was stored
as the state and returned as the first position, a three-tuple
was returned whole while only its first two entries were
tracked, a bool read as 1, a nan or inf coordinate poisoned
the state, the history and every smoothed position after it,
a None/scalar/dict crashed with TypeError/KeyError, a
one-tuple with IndexError, a string coordinate crashed on the
second update, and an int too large to convert crashed with
OverflowError there too. The position is now validated whole
— together with the noise overrides, before any state or
history is touched — so a rejected step leaves the filter
exactly as it was.
"""

import math
import unittest

from beacon import KalmanFilter

BAD_POSITIONS = (
    None, 5, 5.0, "ab", {"x": 1, "y": 2}, {1, 2},
    (), (1,), (1, 2, 3), [1], [1, 2, 3],
    (True, 2), (1, False), ("1", 2), (1, None), ([1], 2),
    (math.nan, 2), (1, math.nan),
    (math.inf, 2), (1, -math.inf),
    (10 ** 400, 2), (1, -(10 ** 400)),
)


class PositionAuditTest(unittest.TestCase):
    def test_bad_position_rejected_on_first_update(self):
        for position in BAD_POSITIONS:
            with self.subTest(position=position):
                kalman = KalmanFilter()
                with self.assertRaisesRegex(ValueError,
                                            "position"):
                    kalman.update(position)
                # Nothing was initialised behind the rejection:
                # the next good update is still the first one.
                self.assertEqual(kalman.smooth(), [])
                self.assertEqual(kalman.velocity, (0.0, 0.0))
                self.assertEqual(kalman.update((3.0, 4.0)),
                                 (3.0, 4.0))

    def test_bad_position_rejected_atomically_mid_track(self):
        for position in BAD_POSITIONS:
            with self.subTest(position=position):
                kalman = KalmanFilter()
                control = KalmanFilter()
                for good in ((0.0, 0.0), (1.0, 1.0)):
                    kalman.update(good)
                    control.update(good)
                with self.assertRaisesRegex(ValueError,
                                            "position"):
                    kalman.update(position)
                # State and history are exactly the control's:
                # the rejected step never happened, and the
                # smoothed track is not poisoned.
                self.assertEqual(kalman.smooth(),
                                 control.smooth())
                self.assertEqual(kalman.velocity,
                                 control.velocity)
                self.assertEqual(kalman.update((2.0, 2.0)),
                                 control.update((2.0, 2.0)))
                self.assertEqual(kalman.smooth(),
                                 control.smooth())

    def test_bad_position_and_bad_noise_both_rejected(self):
        # The whole input is validated before any mutation:
        # whichever part is bad, nothing is stored.
        kalman = KalmanFilter()
        kalman.update((0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "position"):
            kalman.update((math.nan, 0.0),
                          measurement_noise=math.nan)
        with self.assertRaisesRegex(ValueError,
                                    "measurement_noise"):
            kalman.update((1.0, 1.0),
                          measurement_noise=math.nan)
        with self.assertRaisesRegex(
                ValueError, "measurement_covariance"):
            kalman.update((1.0, 1.0),
                          measurement_covariance=[[math.inf, 0.0],
                                                  [0.0, 1.0]])
        self.assertEqual(len(kalman.smooth()), 1)
        x, y = kalman.update((1.0, 1.0))
        self.assertTrue(math.isfinite(x) and math.isfinite(y))

    def test_int_list_negative_and_tiny_positions_update(self):
        for position in ((3, 4), [3, 4], (-3.5, -4.5),
                         (1e-12, -1e-12), (0, 0)):
            with self.subTest(position=position):
                kalman = KalmanFilter()
                first = kalman.update(position)
                self.assertEqual(
                    first,
                    (float(position[0]), float(position[1])))
                x, y = kalman.update((1.0, 1.0))
                self.assertTrue(math.isfinite(x)
                                and math.isfinite(y))
                self.assertEqual(len(kalman.smooth()), 2)


if __name__ == "__main__":
    unittest.main()
