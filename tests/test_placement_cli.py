"""CLI exposure for the placement advisor (beacon 0.118.0).

``objective="worst"`` and ``refine=True`` landed library-only in
v0.117.0; ``--placement`` prints the advised spots for the
default 20 x 12 m ward, ``--objective``/``--refine`` pass the
knobs through, and the score lines always report both the mean
and the worst 95% semi-major axis so a refined mean cannot hide
its 15.41 m worst point. Measured on the default ward, four
beacons: mean greedy 4.30 m mean / 11.16 m worst, worst greedy
4.40 / 10.68, worst + refine 4.88 / 8.82.

Room dimensions reached the CLI in v0.119.0
(``--room-width``/``--room-height``, each defaulting
independently to the ward's 20 m / 12 m): four beacons advise
to 2.29 m mean / 4.80 m worst in a 10 x 8 m room and
6.74 m / 37.06 m in a 30 x 20 m hall, so room size, not the
objective, is the dominant term — and a non-finite dimension
is rejected instead of gridding forever.
"""

import contextlib
import io
import unittest

from beacon import advise_placement
from beacon.cli import main


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestPlacementCli(unittest.TestCase):
    def test_default_is_mean_greedy_four_beacons(self):
        code, out, _ = _run(["--placement"])
        self.assertEqual(code, 0)
        self.assertIn("objective=mean, refined=no", out)
        self.assertIn("P1    9.0    5.0", out)
        self.assertIn("P4    9.0    1.0", out)
        self.assertIn("mean 95% semi-major: 4.30 m", out)
        self.assertIn("worst 95% semi-major: 11.16 m", out)
        self.assertIn("test points: 240 (0 degenerate)", out)

    def test_worst_objective_with_refine(self):
        code, out, _ = _run(["--placement", "--objective", "worst",
                             "--refine"])
        self.assertEqual(code, 0)
        self.assertIn("objective=worst, refined=yes", out)
        self.assertIn("mean 95% semi-major: 4.88 m", out)
        self.assertIn("worst 95% semi-major: 8.82 m", out)

    def test_beacon_count_is_honoured(self):
        code, out, _ = _run(["--placement",
                             "--placement-beacons", "3"])
        self.assertEqual(code, 0)
        self.assertIn("placement: 3 beacons", out)
        self.assertIn("P3", out)
        self.assertNotIn("P4", out)

    def test_too_few_beacons_is_an_error_not_a_layout(self):
        code, out, err = _run(["--placement",
                               "--placement-beacons", "2"])
        self.assertEqual(code, 2)
        self.assertIn("at least 3 beacons", err)
        self.assertNotIn("semi-major", out)

    def test_room_dimensions_size_the_room(self):
        code, out, _ = _run(["--placement", "--room-width", "10",
                             "--room-height", "8"])
        self.assertEqual(code, 0)
        self.assertIn("placement: 4 beacons, 10 x 8 m room", out)
        self.assertIn("P1    5.0    3.0", out)
        self.assertIn("mean 95% semi-major: 2.29 m", out)
        self.assertIn("worst 95% semi-major: 4.80 m at (7.5, 4.5)",
                      out)
        self.assertIn("test points: 80 (0 degenerate)", out)

    def test_room_dimensions_default_independently(self):
        # Width alone keeps the ward's 12 m height.
        code, out, _ = _run(["--placement", "--room-width", "10"])
        self.assertEqual(code, 0)
        self.assertIn("10 x 12 m room", out)

    def test_fractional_dimensions_print_as_given(self):
        code, out, _ = _run(["--placement", "--room-width", "15.5",
                             "--room-height", "9.5"])
        self.assertEqual(code, 0)
        self.assertIn("15.5 x 9.5 m room", out)
        self.assertIn("mean 95% semi-major: 3.31 m", out)
        self.assertIn("worst 95% semi-major: 12.86 m", out)

    def test_bad_room_dimensions_are_errors_not_layouts(self):
        for argv in (["--room-width", "0"], ["--room-height", "-3"],
                     ["--room-width", "inf"],
                     ["--room-height", "nan"],
                     ["--room-width", "2"]):
            with self.subTest(argv=argv):
                code, out, err = _run(["--placement"] + argv)
                self.assertEqual(code, 2)
                self.assertTrue(err.strip())
                self.assertNotIn("semi-major", out)

    def test_library_rejects_non_finite_dimensions(self):
        for width, height in ((float("inf"), 12.0),
                              (20.0, float("nan"))):
            with self.subTest(width=width, height=height):
                with self.assertRaises(ValueError):
                    advise_placement(width, height, 4)

    def test_knobs_without_placement_are_rejected(self):
        for argv in (["--objective", "worst"], ["--refine"],
                     ["--placement-beacons", "6"],
                     ["--room-width", "10"],
                     ["--room-height", "8"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main(argv)


if __name__ == "__main__":
    unittest.main()
