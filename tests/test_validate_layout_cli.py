"""CLI exposure for layout validation's noise (beacon 0.122.0).

``--validate-layout`` silently ignored ``--noise`` — the same
gap v0.121.0 closed for ``--placement`` — so every noise, ``inf``
and ``nan`` included, printed the 2 dB verdict (mean 6.30 m,
worst 8.32 m, ``ok``) and exited 0. The ellipse scales linearly
with the noise, so the verdict itself flips: the default four
corners read 3.15 / 4.16 m and ``ok`` at 1 dB, 6.30 / 8.32 and
``ok`` at 2 dB, still ``ok`` at 2.4 dB (7.56 / 9.99), then
``thin`` at 2.5 dB (7.87 / 10.41, over the 10 m limit) and
12.59 / 16.65 at 4 dB, exiting 1. A noise that is not positive
and finite is an error, not a verdict: the library used to
misreport it as ``cannot_triangulate``, blaming collinear
beacons for a bad sigma.
"""

import contextlib
import io
import unittest

from beacon import Beacon, validate_floor_layouts
from beacon.cli import main


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


CORNERS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]


class TestValidateLayoutCli(unittest.TestCase):
    def test_default_is_two_db_and_ok(self):
        code, out, _ = _run(["--validate-layout"])
        self.assertEqual(code, 0)
        self.assertIn("layout validation: noise 2 dB", out)
        self.assertIn("floor 0: ok (4 beacons, mean 95% error "
                      "6.30 m, worst 8.32 m)", out)

    def test_noise_scales_scores_and_flips_the_verdict(self):
        # --noise was silently ignored before v0.122.0: every
        # row below printed the 2 dB line and exited 0.
        for noise, status, mean, worst, code_want in (
                ("1", "ok", "3.15", "4.16", 0),
                ("2", "ok", "6.30", "8.32", 0),
                ("2.4", "ok", "7.56", "9.99", 0),
                ("2.5", "thin", "7.87", "10.41", 1),
                ("4", "thin", "12.59", "16.65", 1)):
            with self.subTest(noise=noise):
                code, out, _ = _run(["--validate-layout",
                                     "--noise", noise])
                self.assertEqual(code, code_want)
                self.assertIn(f"noise {noise} dB", out)
                self.assertIn(f"floor 0: {status} (4 beacons, "
                              f"mean 95% error {mean} m, worst "
                              f"{worst} m)", out)

    def test_thin_warning_names_the_limit(self):
        code, out, _ = _run(["--validate-layout", "--noise", "4"])
        self.assertEqual(code, 1)
        self.assertIn("above the 10.0 m limit", out)

    def test_bad_noise_is_an_error_not_a_verdict(self):
        for noise in ("0", "-1", "inf", "nan"):
            with self.subTest(noise=noise):
                code, out, err = _run(["--validate-layout",
                                       "--noise", noise])
                self.assertEqual(code, 2)
                self.assertIn("sigma_rssi_db must be positive "
                              "and finite", err)
                self.assertNotIn("floor 0", out)

    def test_library_rejects_bad_sigma_and_records_it(self):
        for sigma in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "positive and finite"):
                    validate_floor_layouts(
                        CORNERS, 20.0, 12.0, sigma_rssi_db=sigma)
        # Even a floor too thin to score does not mask a bad
        # sigma: it is a caller error, checked up front.
        with self.assertRaisesRegex(ValueError,
                                    "positive and finite"):
            validate_floor_layouts(
                CORNERS[:2], 20.0, 12.0, sigma_rssi_db=0.0)
        validation = validate_floor_layouts(
            CORNERS, 20.0, 12.0, sigma_rssi_db=4.0)
        self.assertEqual(validation.sigma_rssi_db, 4.0)
        self.assertFalse(validation.ok)
        self.assertEqual(validation.verdicts[0].status, "thin")
        default = validate_floor_layouts(CORNERS, 20.0, 12.0)
        self.assertEqual(default.sigma_rssi_db, 2.0)
        self.assertTrue(default.ok)


if __name__ == "__main__":
    unittest.main()
