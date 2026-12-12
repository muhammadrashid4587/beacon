"""CLI exposure for fingerprinting's k (beacon 0.120.0).

``FingerprintMap.locate(k=...)`` has existed since v0.6.0 but
was library-only; ``--fingerprint`` surveys the default ward
on a 2 m grid (60 cells) and locates a simulated walk, and
``--fingerprint-k`` passes the knob through (default 3, the
library default). Survey and walk both run at ``--noise``;
the walk is seeded ``seed + 1000`` so its noise is
independent of the survey's — one shared seed flatters
every k (k=3 mean error 1.88 m instead of 2.13 m over
seeds 1, 2, 3, 7, 11) because the walk replays the
survey's noise. Measured on that sweep at 2 dB: k=1
2.61 m, k=3 2.13 m, k=4 2.03 m, k=5 2.01 m, k=8 2.08 m —
the default sits near the optimum, and snapping to one
cell (k=1) is the expensive choice. A k past the cell
count caps at the map size, as in the library.
"""

import contextlib
import io
import unittest

from beacon.cli import main


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestFingerprintCli(unittest.TestCase):
    def test_default_is_k3_on_the_default_ward(self):
        code, out, _ = _run(["--fingerprint"])
        self.assertEqual(code, 0)
        self.assertIn("fingerprint: k=3, 60 survey cells "
                      "(2 m grid), 40 walk steps, "
                      "noise 2 dB, seed 7", out)
        self.assertIn("mean error: 2.18 m", out)
        self.assertIn("median error: 2.08 m", out)
        self.assertIn("worst error: 8.58 m", out)

    def test_k1_snaps_and_costs_mean_error(self):
        code, out, _ = _run(["--fingerprint",
                             "--fingerprint-k", "1"])
        self.assertEqual(code, 0)
        self.assertIn("k=1,", out)
        self.assertIn("mean error: 2.63 m", out)
        self.assertIn("worst error: 10.30 m", out)

    def test_k5_beats_the_default_on_the_default_seed(self):
        code, out, _ = _run(["--fingerprint",
                             "--fingerprint-k", "5"])
        self.assertEqual(code, 0)
        self.assertIn("mean error: 2.00 m", out)

    def test_k_past_the_map_caps_at_the_cell_count(self):
        code, out, _ = _run(["--fingerprint",
                             "--fingerprint-k", "61"])
        self.assertEqual(code, 0)
        self.assertIn("k=60 (capped from 61)", out)
        # Averaging the whole map drags every estimate
        # toward the ward centre.
        self.assertIn("mean error: 5.28 m", out)

    def test_seed_and_steps_are_honoured(self):
        code, out, _ = _run(["--fingerprint", "--seed", "11",
                             "--steps", "5"])
        self.assertEqual(code, 0)
        self.assertIn("20 walk steps, noise 2 dB, seed 11", out)

    def test_noiseless_run_is_nearly_exact(self):
        code, out, _ = _run(["--fingerprint", "--noise", "0"])
        self.assertEqual(code, 0)
        self.assertIn("noise 0 dB", out)
        self.assertIn("mean error: 0.21 m", out)

    def test_bad_knobs_are_errors_not_estimates(self):
        for argv in (["--fingerprint-k", "0"],
                     ["--fingerprint-k", "-2"],
                     ["--noise", "-1"],
                     ["--noise", "inf"],
                     ["--noise", "nan"],
                     ["--steps", "0"]):
            with self.subTest(argv=argv):
                code, out, err = _run(["--fingerprint"] + argv)
                self.assertEqual(code, 2)
                self.assertTrue(err.strip())
                self.assertNotIn("mean error", out)

    def test_k_without_fingerprint_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["--fingerprint-k", "5"])


if __name__ == "__main__":
    unittest.main()
