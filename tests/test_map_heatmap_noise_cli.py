"""CLI exposure for the coverage heatmap's noise (beacon 0.123.0).

``--map-overlay --map-heatmap`` silently ignored ``--noise`` —
the same gap v0.121.0 closed for ``--placement`` and v0.122.0
for ``--validate-layout`` — so ``--noise 1`` and ``--noise 4``
rendered the identical 2 dB heatmap (mean 6.26 m, worst
7.78 m) and ``--noise nan`` exited 0. The library already took
``sigma_rssi_db`` on both renderers; the CLI never passed it.
The cells scale linearly with the noise and the worst cell
does not move: mean / worst 3.13 / 3.89 m at 1 dB, 6.26 /
7.78 m at 2 dB, 12.53 / 15.56 m at 4 dB, worst at (9, 1) m
throughout, on the static overlay and the replay alike. The
legend prints the noise and ``HeatmapSummary.sigma_rssi_db``
carries it, so a quoted heatmap keeps its assumption. A noise
that is not positive and finite is an error (exit 2) instead
of a ward of degenerate cells, which is what the library
reported before: every cell's ellipse is undefined at zero
noise, so the summary blamed the geometry. Without
``--map-heatmap`` the noise is unused — the per-point
ellipses come from the export — so it does not error there.
"""

import contextlib
import io
import os
import unittest

from beacon import Beacon, coverage_heatmap, heatmap_summary
from beacon.cli import main

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.join(HERE, "..", "examples",
                     "live-track-export.json")
CORNERS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestMapHeatmapNoiseCli(unittest.TestCase):
    def test_default_is_two_db(self):
        code, out, _ = _run(["--map-overlay", TRACK,
                             "--map-heatmap"])
        self.assertEqual(code, 0)
        self.assertIn("Coverage heatmap: mean 95% semi-major "
                      "6.26 m, worst 7.78 m at (9, 1) m — "
                      "60 cells, noise 2 dB", out)

    def test_noise_scales_cells_not_worst_point(self):
        # --noise was silently ignored before v0.123.0: every
        # row below rendered the 2 dB legend line.
        for noise, mean, worst in (("1", "3.13", "3.89"),
                                   ("2", "6.26", "7.78"),
                                   ("4", "12.53", "15.56")):
            with self.subTest(noise=noise):
                code, out, _ = _run(["--map-overlay", TRACK,
                                     "--map-heatmap",
                                     "--noise", noise])
                self.assertEqual(code, 0)
                self.assertIn(
                    f"Coverage heatmap: mean 95% semi-major "
                    f"{mean} m, worst {worst} m at (9, 1) m — "
                    f"60 cells, noise {noise} dB", out)
                self.assertEqual(
                    out.count("data-heatmap-cell="), 60)

    def test_replay_heatmap_honours_noise_too(self):
        code, out, _ = _run(["--map-overlay", TRACK,
                             "--map-replay", "--map-heatmap",
                             "--noise", "4"])
        self.assertEqual(code, 0)
        self.assertIn("mean 95% semi-major 12.53 m, worst "
                      "15.56 m at (9, 1) m — 60 cells, "
                      "noise 4 dB", out)

    def test_bad_noise_is_an_error_not_a_heatmap(self):
        for argv in ([], ["--map-replay"]):
            for noise in ("0", "-1", "inf", "nan"):
                with self.subTest(argv=argv, noise=noise):
                    code, out, err = _run(
                        ["--map-overlay", TRACK] + argv
                        + ["--map-heatmap", "--noise", noise])
                    self.assertEqual(code, 2)
                    self.assertIn("sigma_rssi_db must be "
                                  "positive and finite", err)
                    self.assertNotIn("<svg", out)

    def test_noise_without_heatmap_is_rejected(self):
        # The per-point ellipses come from the export, so the
        # assumed noise only matters with the heatmap on; since
        # v0.125.0 a non-default value there is rejected
        # instead of silently ignored (it used to render the
        # identical SVG at every sigma, nan included).
        code, out, err = _run(["--map-overlay", TRACK,
                               "--noise", "nan"])
        self.assertEqual(code, 2)
        self.assertIn("--noise does not affect --map-overlay",
                      err)
        self.assertNotIn("<svg", out)

    def test_library_rejects_bad_sigma_and_records_it(self):
        for sigma in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "positive and finite"):
                    coverage_heatmap(CORNERS,
                                     sigma_rssi_db=sigma)
                with self.assertRaisesRegex(
                        ValueError, "positive and finite"):
                    heatmap_summary([], sigma_rssi_db=sigma)
        # Even too few beacons does not mask a bad sigma: it is
        # a caller error, checked up front.
        with self.assertRaisesRegex(ValueError,
                                    "positive and finite"):
            coverage_heatmap(CORNERS[:2], sigma_rssi_db=0.0)
        summary = heatmap_summary(
            coverage_heatmap(CORNERS, sigma_rssi_db=4.0),
            sigma_rssi_db=4.0)
        self.assertEqual(summary.sigma_rssi_db, 4.0)
        self.assertAlmostEqual(summary.mean_semi_major,
                               12.53, places=2)
        self.assertEqual(summary.worst_point, (9.0, 1.0))
        default = heatmap_summary(coverage_heatmap(CORNERS))
        self.assertEqual(default.sigma_rssi_db, 2.0)
        self.assertAlmostEqual(default.mean_semi_major,
                               6.26, places=2)


if __name__ == "__main__":
    unittest.main()
