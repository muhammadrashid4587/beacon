"""Remaining --noise surfaces audit (0.125.0).

v0.121.0-v0.124.0 wired ``--noise`` into placement,
validate-layout, the map heatmap, drift-classify and the
drift sweep. The audit of what was left found three kinds of
gap. The default walk honoured the knob for its readings but
scored the per-step ellipses behind the smoothed summary at
the library's 2 dB default whatever walk was simulated, and
a bad sigma mirrored (-1) or crashed with a traceback after
the table header (inf/nan, exit 1). The deployment plan, the
replacement schedule and the map overlay without
``--map-heatmap`` ignored the knob entirely: ``0``, ``1``,
``4``, ``-1``, ``inf`` and ``nan`` all printed the identical
output, exit 0 -- there is no sigma on those surfaces to wire
it to (the forecast is the battery model's algebra, the
overlay's ellipses come from the export), so a non-default
value is now rejected instead. And the library entry points
underneath accepted bad sigmas of their own:
``simulate_walk`` / ``simulate_multifloor_walk`` mirrored a
negative ``noise_db`` and poisoned every reading at inf/nan,
``estimate_uncertainty`` misreported inf/nan as a degenerate
geometry, and ``--smoothing-noise-m inf``/``nan`` smoothed
the demo track to nan, exit 0.

Measured (seed 7, 40 steps): wiring the walk's sigma into
its ellipses moves the smoothed mean error 0.60 -> 0.53 m
at 0.5 dB, leaves 1 dB at 0.83 m and the 2 dB default
untouched at 1.29 m, and cuts 4 dB from 2.88 to 2.66 m
(worst 6.91 -> 5.63 m); the noiseless walk reads 0.52 m
against 0.51 m before (its steps carry no ellipse -- zero
noise is undefined there -- so the smoother falls back to
its measured scalar, as a degenerate step already did).
"""

import contextlib
import io
import os
import unittest

from beacon.cli import default_beacons, main
from beacon.engine import PositioningEngine
from beacon.export import smooth_track_rows
from beacon.simulate import (rectangular_walk, simulate_multifloor_walk,
                             simulate_walk, two_floor_walk)
from beacon.uncertainty import estimate_uncertainty

TRACK = os.path.join(os.path.dirname(__file__), "..",
                     "examples", "live-track-export.json")


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestDefaultWalkNoise(unittest.TestCase):
    def test_ellipse_sigma_follows_the_walk(self):
        # Before v0.125.0 the smoothed line was scored with
        # 2 dB ellipses at every noise: 2.88 m mean at 4 dB.
        for noise, smoothed in (("0", "mean error: 0.52 m"),
                                ("0.5", "mean error: 0.53 m"),
                                ("1", "mean error: 0.83 m"),
                                ("2", "mean error: 1.29 m"),
                                ("4", "mean error: 2.66 m")):
            with self.subTest(noise=noise):
                code, out, _ = _run(["--noise", noise])
                self.assertEqual(code, 0)
                self.assertIn(smoothed, out.splitlines()[-1])

    def test_bad_noise_is_an_error_not_a_traceback(self):
        for noise in ("-1", "inf", "nan"):
            with self.subTest(noise=noise):
                code, out, err = _run(["--noise", noise])
                self.assertEqual(code, 2)
                self.assertIn("--noise must be finite and "
                              "non-negative", err)
                self.assertEqual(out, "")

    def test_bad_smoothing_noise_is_an_error_not_nan(self):
        for noise in ("inf", "nan"):
            with self.subTest(noise=noise):
                with self.assertRaises(SystemExit) as caught:
                    with contextlib.redirect_stderr(io.StringIO()):
                        main(["--smoothing-noise-m", noise])
                self.assertEqual(caught.exception.code, 2)


class TestUnusedNoiseRejected(unittest.TestCase):
    def test_forecast_surfaces_reject_non_default_noise(self):
        for mode in ("--deployment-plan",
                     "--replacement-schedule"):
            for noise in ("0", "1", "4", "-1", "inf", "nan"):
                with self.subTest(mode=mode, noise=noise):
                    code, out, err = _run([mode, "--noise", noise])
                    self.assertEqual(code, 2)
                    self.assertIn(f"--noise does not affect {mode}",
                                  err)
                    self.assertEqual(out, "")
            # The default, typed or not, asks for nothing the
            # surface does not already assume.
            for argv in ([mode], [mode, "--noise", "2"]):
                code, out, _ = _run(argv)
                self.assertEqual(code, 0)
                self.assertTrue(out.strip())

    def test_map_without_heatmap_rejects_non_default_noise(self):
        for extra in ([], ["--map-replay"], ["--map-planner"],
                      ["--map-drift"]):
            for noise in ("0", "1", "4", "nan"):
                with self.subTest(extra=extra, noise=noise):
                    code, out, err = _run(
                        ["--map-overlay", TRACK] + extra
                        + ["--noise", noise])
                    self.assertEqual(code, 2)
                    self.assertIn("--noise does not affect "
                                  "--map-overlay", err)
                    self.assertIn("--map-heatmap", err)
                    self.assertNotIn("<svg", out)
        code, out, _ = _run(["--map-overlay", TRACK,
                             "--noise", "2"])
        self.assertEqual(code, 0)
        self.assertIn("<svg", out)
        # With the heatmap on the knob is wired (v0.123.0).
        code, out, _ = _run(["--map-overlay", TRACK,
                             "--map-heatmap", "--noise", "4"])
        self.assertEqual(code, 0)
        self.assertIn("noise 4 dB", out)


class TestLibraryBadSigma(unittest.TestCase):
    def test_simulator_rejects_bad_sigma(self):
        beacons = default_beacons()
        for sigma in (-1.0, float("inf"), float("nan")):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "finite and non-negative"):
                    simulate_walk(rectangular_walk(20, 12, 2),
                                  beacons, noise_db=sigma)
                with self.assertRaisesRegex(
                        ValueError, "finite and non-negative"):
                    simulate_multifloor_walk(
                        two_floor_walk(20, 12, 2), beacons,
                        noise_db=sigma)
        # Zero stays legal: a noiseless walk.
        steps = simulate_walk(rectangular_walk(20, 12, 2),
                              beacons, noise_db=0.0, seed=7)
        self.assertEqual(len(steps), 8)

    def test_uncertainty_rejects_bad_sigma_up_front(self):
        corners = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0),
                   (0.0, 12.0)]
        for sigma in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "positive and finite"):
                    estimate_uncertainty(
                        corners, (10.0, 6.0),
                        [11.7, 11.7, 11.7, 11.7],
                        sigma_rssi_db=sigma)
        # The engine surface carries the same rejection.
        engine = PositioningEngine(default_beacons())
        steps = simulate_walk(rectangular_walk(20, 12, 2),
                              default_beacons(), seed=7)
        with self.assertRaisesRegex(ValueError,
                                    "positive and finite"):
            engine.estimate_with_uncertainty(
                steps[0]["rssi"], sigma_rssi_db=float("nan"))

    def test_smoother_rejects_bad_scalar_sigma(self):
        rows = [{"x": float(i), "y": 0.0, "floor": 0}
                for i in range(4)]
        for sigma in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "positive and finite"):
                    smooth_track_rows(
                        rows, measurement_noise_m=sigma)


if __name__ == "__main__":
    unittest.main()
