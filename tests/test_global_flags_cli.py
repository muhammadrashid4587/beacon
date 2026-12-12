"""Unused global-flag surfaces audit (0.126.0).

v0.125.0 audited ``--noise``; this audits the other
walk-shaping globals -- ``--steps``, ``--seed``, ``--filter``
and ``--smoothing-noise-m``. The placement, deployment-plan,
replacement-schedule, validate-layout, map-overlay and
drift-sweep surfaces simulate no walk (the sweep takes its
own ``--sweep-seeds``), so all four were silently ignored
there: any non-default value printed the identical output,
exit 0. The fingerprint and drift-classify walks honour
``--steps``/``--seed`` but run no position filter and no
smoother, so ``--filter moving_average`` and a valid
``--smoothing-noise-m`` were silently ignored there. There
is nothing to wire those knobs to on those surfaces, so a
non-default value is now rejected (exit 2), following the
``--noise`` pattern; the default, typed or not, stays
accepted. And ``--steps`` below 1, where steps are used, is
an error: before, the default walk crashed with IndexError
scoring zero steps and ``--drift-classify`` exited 0 with
all-uncertain verdicts over an empty walk (``--fingerprint``
already rejected it). The library walk builders reject
``steps_per_side`` below 1 the same way, instead of
silently returning an empty path.
"""

import contextlib
import io
import os
import unittest

from beacon.cli import main
from beacon.simulate import rectangular_walk, two_floor_walk

TRACK = os.path.join(os.path.dirname(__file__), "..",
                     "examples", "live-track-export.json")

# One non-default value per global flag.
NON_DEFAULT = (("--steps", "3"),
               ("--seed", "99"),
               ("--filter", "moving_average"),
               ("--smoothing-noise-m", "1.5"))
DEFAULTS = ["--steps", "10", "--seed", "7",
            "--filter", "kalman"]

# Surfaces that use none of the four globals. The drift sweep
# is kept tiny where it actually runs.
NO_WALK_SURFACES = (
    (["--placement"], "--placement"),
    (["--deployment-plan"], "--deployment-plan"),
    (["--replacement-schedule"], "--replacement-schedule"),
    (["--validate-layout"], "--validate-layout"),
    (["--map-overlay", TRACK], "--map-overlay"),
    (["--drift-sweep", "--sweep-loops", "1",
      "--sweep-seeds", "1-2"], "--drift-sweep"),
)


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestUnusedGlobalsRejected(unittest.TestCase):
    def test_no_walk_surfaces_reject_every_global(self):
        for argv, mode in NO_WALK_SURFACES:
            for flag, value in NON_DEFAULT:
                with self.subTest(mode=mode, flag=flag):
                    code, out, err = _run(argv + [flag, value])
                    self.assertEqual(code, 2)
                    self.assertIn(f"{flag} does not affect {mode}",
                                  err)
                    self.assertEqual(out, "")

    def test_map_variants_reject_too(self):
        # Heatmap/replay/planner/drift change what the overlay
        # draws, none of them simulates a walk.
        for extra in (["--map-heatmap"], ["--map-replay"],
                      ["--map-planner"], ["--map-drift"]):
            with self.subTest(extra=extra):
                code, out, err = _run(
                    ["--map-overlay", TRACK] + extra
                    + ["--seed", "99"])
                self.assertEqual(code, 2)
                self.assertIn("--seed does not affect "
                              "--map-overlay", err)
                self.assertNotIn("<svg", out)

    def test_every_offending_flag_is_named(self):
        code, out, err = _run(["--placement", "--steps", "3",
                               "--seed", "99",
                               "--filter", "moving_average"])
        self.assertEqual(code, 2)
        for flag in ("--steps", "--seed", "--filter"):
            self.assertIn(f"{flag} does not affect --placement",
                          err)
        self.assertEqual(out, "")

    def test_defaults_typed_or_not_stay_accepted(self):
        for argv, mode in NO_WALK_SURFACES:
            with self.subTest(mode=mode):
                code, out, _ = _run(argv + DEFAULTS)
                self.assertEqual(code, 0)
                self.assertTrue(out.strip())

    def test_fingerprint_and_drift_reject_filter_and_smoothing(self):
        for mode in ("--fingerprint", "--drift-classify"):
            for flag, value in (("--filter", "moving_average"),
                                ("--smoothing-noise-m", "1.5")):
                with self.subTest(mode=mode, flag=flag):
                    code, out, err = _run([mode, flag, value])
                    self.assertEqual(code, 2)
                    self.assertIn(f"{flag} does not affect {mode}",
                                  err)
                    self.assertEqual(out, "")

    def test_fingerprint_and_drift_still_honour_steps_and_seed(self):
        code, out, _ = _run(["--fingerprint", "--steps", "2",
                             "--seed", "3", "--filter", "kalman"])
        self.assertEqual(code, 0)
        self.assertIn("8 walk steps", out)
        self.assertIn("seed 3", out)
        code, out, _ = _run(["--drift-classify", "--steps", "2",
                             "--seed", "3", "--filter", "kalman"])
        self.assertEqual(code, 0)
        self.assertIn("seed 3", out)

    def test_default_walk_still_honours_every_global(self):
        code, out, _ = _run(["--steps", "2", "--seed", "3",
                             "--filter", "moving_average",
                             "--smoothing-noise-m", "1.5"])
        self.assertEqual(code, 0)
        self.assertIn("steps: 8", out)


class TestBadSteps(unittest.TestCase):
    def test_steps_below_one_is_an_error_where_used(self):
        surfaces = ([], ["--drift-classify"],
                    ["--drift-classify", "--multifloor"],
                    ["--fingerprint"])
        for argv in surfaces:
            for steps in ("0", "-1"):
                with self.subTest(argv=argv, steps=steps):
                    code, out, err = _run(
                        argv + ["--steps", steps])
                    self.assertEqual(code, 2)
                    self.assertIn("--steps must be at least 1",
                                  err)
                    self.assertEqual(out, "")

    def test_steps_below_one_on_unused_surface_is_unused(self):
        # --steps 0 on --placement is a non-default value the
        # surface cannot use, rejected as such, not honoured
        # as an empty walk.
        code, out, err = _run(["--placement", "--steps", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--steps does not affect --placement", err)
        self.assertEqual(out, "")

    def test_one_step_per_side_still_walks(self):
        code, out, _ = _run(["--steps", "1"])
        self.assertEqual(code, 0)
        self.assertIn("steps: 4", out)


class TestLibraryBadSteps(unittest.TestCase):
    def test_walk_builders_reject_steps_below_one(self):
        for steps in (0, -1):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(
                        ValueError, "steps_per_side must be "
                                    "at least 1"):
                    rectangular_walk(20, 12, steps)
                with self.assertRaisesRegex(
                        ValueError, "steps_per_side must be "
                                    "at least 1"):
                    two_floor_walk(20, 12, steps)
        self.assertEqual(len(rectangular_walk(20, 12, 1)), 4)
        self.assertEqual(len(two_floor_walk(20, 12, 1)), 8)


if __name__ == "__main__":
    unittest.main()
