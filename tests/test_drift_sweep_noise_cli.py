"""CLI/library noise for drift-classify and the sweep (0.124.0).

``--drift-sweep`` silently ignored ``--noise`` -- the same gap
v0.121.0-v0.123.0 closed for ``--placement``,
``--validate-layout`` and ``--map-heatmap`` -- because the sweep
harness hardcoded its 2 dB: ``--noise 0``, ``1``, ``4``, ``inf``
and ``nan`` all printed the identical 2 dB table, exit 0.
``--drift-classify`` did honour the knob (seed 7, beacon A std
1.17 dB at 1 dB noise, 2.35 at 2, 4.69 at 4) but mishandled a
bad sigma: ``-1`` silently mirrored to 1 dB and ``inf``/``nan``
printed all-healthy verdicts over nan residuals, exit 0. Zero
stays legal on both paths -- a noiseless simulated walk, unlike
the ellipse paths where zero is undefined. The monitor still
expects its calibrated 2 dB, so the knob measures a ward
noisier (or quieter) than calibration: on two loops, seeds
1-20, the slow sag reads ``battery-sag`` 20/20 at 0 dB, 7/20
at 1 dB, 3/20 at 2 dB and 1/20 at 4 dB, and a healthy D reads
``healthy`` 20, 20, 17 and 1 of 20.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest

from beacon.cli import main
from beacon.sweep import (build_steps, format_sweep_table,
                          run_drift_sweep, run_walk)


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


SWEEP = ["--drift-sweep", "--sweep-loops", "1",
         "--sweep-seeds", "1-3", "--sweep-scenarios", "healthy"]


class TestSweepNoise(unittest.TestCase):
    def test_cli_noise_reaches_the_sweep(self):
        # --noise was silently ignored before v0.124.0: every
        # row below printed the 2 dB table.
        code, out, _ = _run(SWEEP)
        self.assertEqual(code, 0)
        self.assertIn("noise 2 dB", out)
        self.assertIn("healthy 3", out)
        code, out, _ = _run(SWEEP + ["--noise", "0"])
        self.assertEqual(code, 0)
        self.assertIn("noise 0 dB", out)
        self.assertIn("healthy 3", out)
        code, out, _ = _run(SWEEP + ["--noise", "4"])
        self.assertEqual(code, 0)
        self.assertIn("noise 4 dB", out)
        self.assertIn("noisy 2, moved 1", out)

    def test_cli_bad_noise_is_an_error_not_a_table(self):
        for noise in ("-1", "inf", "nan"):
            with self.subTest(noise=noise):
                code, out, err = _run(SWEEP + ["--noise", noise])
                self.assertEqual(code, 2)
                self.assertIn("--noise must be finite and "
                              "non-negative", err)
                self.assertNotIn("D verdicts", out)

    def test_sweep_json_carries_the_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sweep.json")
            code, _, _ = _run(SWEEP + ["--noise", "4",
                                       "--sweep-json", path])
            self.assertEqual(code, 0)
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        self.assertEqual(data["noise_db"], 4.0)
        self.assertEqual(data["cells"][0]["scenario"], "healthy")

    def test_library_noise_scales_the_walk(self):
        quiet = build_steps(7, 1, "healthy", noise_db=0.0)
        # A noiseless walk does not depend on the seed.
        self.assertEqual(
            quiet, build_steps(99, 1, "healthy", noise_db=0.0))
        one = build_steps(7, 1, "healthy", noise_db=1.0)
        two = build_steps(7, 1, "healthy", noise_db=2.0)
        # Same seed, same draws: the deviation from the
        # noiseless reading doubles with the sigma.
        for step0, step1, step2 in zip(quiet, one, two):
            for beacon_id in step0["rssi"]:
                self.assertAlmostEqual(
                    step2["rssi"][beacon_id]
                    - step0["rssi"][beacon_id],
                    2.0 * (step1["rssi"][beacon_id]
                           - step0["rssi"][beacon_id]))

    def test_library_rejects_bad_sigma_and_records_it(self):
        for sigma in (-1.0, float("inf"), float("nan")):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "finite and non-negative"):
                    build_steps(7, 1, "healthy", noise_db=sigma)
                with self.assertRaisesRegex(
                        ValueError, "finite and non-negative"):
                    run_walk(7, 1, "healthy", noise_db=sigma)
                with self.assertRaisesRegex(
                        ValueError, "finite and non-negative"):
                    run_drift_sweep([1], range(1, 2), ("healthy",),
                                    noise_db=sigma)
        result = run_drift_sweep([1], range(1, 4), ("healthy",),
                                 noise_db=4.0)
        self.assertEqual(result.noise_db, 4.0)
        self.assertEqual(result.to_dict()["noise_db"], 4.0)
        self.assertIn("noise 4 dB", format_sweep_table(result))
        self.assertEqual(
            run_drift_sweep([1], range(1, 2),
                            ("healthy",)).noise_db, 2.0)


class TestDriftClassifyNoise(unittest.TestCase):
    def test_noise_scales_the_residuals(self):
        for noise, std in (("0", "0.00"), ("1", "1.17"),
                           ("2", "2.35"), ("4", "4.69")):
            with self.subTest(noise=noise):
                code, out, _ = _run(["--drift-classify",
                                     "--seed", "7",
                                     "--noise", noise])
                self.assertEqual(code, 0)
                self.assertIn(f"noise {noise} dB", out)
                # Beacon A's row: std scales with the sigma.
                row = next(line for line in out.splitlines()
                           if line.strip().startswith("A "))
                self.assertIn(std, row)

    def test_bad_noise_is_an_error_not_a_verdict(self):
        # Before v0.124.0 -1 mirrored to 1 dB and inf/nan
        # printed all-healthy over nan residuals, exit 0.
        for extra in ([], ["--multifloor"],
                      ["--battery-degrade", "D"]):
            for noise in ("-1", "inf", "nan"):
                with self.subTest(extra=extra, noise=noise):
                    code, out, err = _run(
                        ["--drift-classify", "--seed", "7"]
                        + extra + ["--noise", noise])
                    self.assertEqual(code, 2)
                    self.assertIn("--noise must be finite and "
                                  "non-negative", err)
                    self.assertNotIn("healthy", out)


if __name__ == "__main__":
    unittest.main()
