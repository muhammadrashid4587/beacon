"""MovingAverageFilter.update position audit (beacon 0.147.0).

The Kalman position was audited in v0.146.0, but the moving
average still appended its position before ever looking at
it: a three-tuple was stored whole while only its first two
entries were averaged, a bool read as 1, a nan or inf
coordinate poisoned every average until it aged out of the
window, and a string, None, scalar, dict or one-tuple crashed
with TypeError/KeyError/IndexError after the append — so the
bad entry stayed in the history, evicting a good one from a
full window and crashing or poisoning every later update
too — while an int too large to convert crashed with
OverflowError the same way. The position is now validated
whole, with the same check the Kalman update uses, before
the history is touched, so a rejected step leaves the
filter exactly as it was.
"""

import math
import unittest

from beacon import MovingAverageFilter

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
                average = MovingAverageFilter(window=3)
                with self.assertRaisesRegex(ValueError,
                                            "position"):
                    average.update(position)
                # Nothing entered the history behind the
                # rejection: the next good update is still
                # the first one, averaged over itself alone.
                self.assertEqual(average.update((3.0, 4.0)),
                                 (3.0, 4.0))

    def test_bad_position_rejected_atomically_mid_track(self):
        for position in BAD_POSITIONS:
            with self.subTest(position=position):
                average = MovingAverageFilter(window=3)
                control = MovingAverageFilter(window=3)
                for good in ((0.0, 0.0), (2.0, 4.0)):
                    average.update(good)
                    control.update(good)
                with self.assertRaisesRegex(ValueError,
                                            "position"):
                    average.update(position)
                # History is exactly the control's: the
                # rejected step never happened and does not
                # poison or crash the next average.
                self.assertEqual(average.update((4.0, 8.0)),
                                 control.update((4.0, 8.0)))
                self.assertEqual(average.update((6.0, 12.0)),
                                 control.update((6.0, 12.0)))

    def test_bad_position_does_not_evict_from_full_window(self):
        # The old append-then-crash evicted the oldest good
        # entry from a full window even though the update
        # raised; the rejected step must evict nothing.
        for position in BAD_POSITIONS:
            with self.subTest(position=position):
                average = MovingAverageFilter(window=2)
                control = MovingAverageFilter(window=2)
                for good in ((0.0, 0.0), (2.0, 2.0)):
                    average.update(good)
                    control.update(good)
                with self.assertRaisesRegex(ValueError,
                                            "position"):
                    average.update(position)
                # Still the mean of both good entries, not
                # of the survivor plus the bad one.
                self.assertEqual(average.update((2.0, 2.0)),
                                 control.update((2.0, 2.0)))

    def test_int_list_negative_and_tiny_positions_update(self):
        for position in ((3, 4), [3, 4], (-3.5, -4.5),
                         (1e-12, -1e-12), (0, 0)):
            with self.subTest(position=position):
                average = MovingAverageFilter(window=3)
                first = average.update(position)
                self.assertEqual(
                    first,
                    (float(position[0]), float(position[1])))
                x, y = average.update((1.0, 1.0))
                self.assertTrue(math.isfinite(x)
                                and math.isfinite(y))


if __name__ == "__main__":
    unittest.main()
