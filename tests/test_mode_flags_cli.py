"""Mode-specific flag combination audit (0.127.0).

v0.125.0 audited ``--noise`` and v0.126.0 the other globals;
this audits the mode-specific flags. Dispatch was a precedence
chain, so a second mode flag was silently dropped
(``--placement --deployment-plan`` printed the placement,
``--validate-layout --map-overlay`` the verdict) and a
mode-specific flag on the wrong surface was silently ignored
wherever the chain reached a mode before its gate, or where it
had no gate at all: ``--long-window``, the ``--map-*`` family,
``--battery-levels``/``--drain-rate`` and ``--swap-lead-hours``
ran the default walk untouched, ``--battery-levels`` on a plain
``--map-overlay`` (no ``--map-planner``) and
``--replay-step-seconds`` on the static overlay rendered the
identical SVG, and ``--drift-sweep --battery-degrade D`` swept
without the degrade. Now exactly one mode may be selected and
every mode-specific flag must belong to it.

Invalid values inside a mode were audited too: a non-finite
``--drain-rate`` printed ``nan``/``0.0`` forecast hours, a
non-finite ``--swap-lead-hours`` read as "now", a non-finite
``--replay-step-seconds`` rendered an SVG with nan timing, a
non-finite ``--move-beacon`` displacement printed verdicts over
nan residuals, ``--long-window`` below the window (or a
multi-floor walk whose window outgrew the monitor's history)
crashed with a traceback, a duplicated ``--battery-levels``
beacon silently overwrote the first level, and a missing map
input / unwritable map or sweep-JSON output crashed instead of
exiting 2. The library entry points behind those flags
(``BatteryModel``, ``replacement_schedule``,
``render_track_replay``) reject the non-finite values of their
own, so the tracking CLIs sharing ``BatteryModel`` are covered
for ``--drain-rate`` too.
"""

import contextlib
import io
import itertools
import math
import os
import tempfile
import unittest

from beacon import BatteryModel, replacement_schedule
from beacon.cli import default_beacons, main
from beacon.deployment import plan_deployment
from beacon.map_overlay import load_track_for_overlay
from beacon.replay import render_track_replay

TRACK = os.path.join(os.path.dirname(__file__), "..",
                     "examples", "live-track-export.json")

# One argv per mode, kept tiny where the mode actually runs.
MODES = {
    "--fingerprint": ["--fingerprint", "--steps", "1"],
    "--placement": ["--placement"],
    "--deployment-plan": ["--deployment-plan"],
    "--replacement-schedule": ["--replacement-schedule"],
    "--drift-classify": ["--drift-classify", "--steps", "1"],
    "--drift-sweep": ["--drift-sweep", "--sweep-loops", "1",
                      "--sweep-seeds", "1-1",
                      "--sweep-scenarios", "healthy"],
    "--validate-layout": ["--validate-layout"],
    "--map-overlay": ["--map-overlay", TRACK],
}

# Every mode-specific flag, a non-default value for it, and the
# modes it belongs to. The planner inputs and the replay step
# belong to a sub-surface, so no plain mode base accepts them;
# those are pinned separately below.
MODE_FLAGS = (
    (["--fingerprint-k", "1"], {"--fingerprint"}),
    (["--objective", "worst"], {"--placement"}),
    (["--refine"], {"--placement"}),
    (["--placement-beacons", "5"], {"--placement"}),
    (["--room-width", "10"], {"--placement"}),
    (["--room-height", "10"], {"--placement"}),
    (["--multifloor"], {"--drift-classify"}),
    (["--battery-degrade", "D"], {"--drift-classify"}),
    (["--move-beacon", "D:1,0"], {"--drift-classify"}),
    (["--loops", "1"], {"--drift-classify"}),
    (["--long-window", "25"], {"--drift-classify"}),
    (["--sweep-loops", "2"], {"--drift-sweep"}),
    (["--sweep-seeds", "1-2"], {"--drift-sweep"}),
    (["--sweep-scenarios", "quiet"], {"--drift-sweep"}),
    (["--sweep-telemetry"], {"--drift-sweep"}),
    (["--sweep-json", "sweep.json"], {"--drift-sweep"}),
    (["--map-output", "map.svg"], {"--map-overlay"}),
    (["--map-floor", "0"], {"--map-overlay"}),
    (["--map-heatmap"], {"--map-overlay"}),
    (["--map-planner"], {"--map-overlay"}),
    (["--map-drift"], {"--map-overlay"}),
    (["--map-forecast"], {"--map-overlay"}),
    (["--map-replay"], {"--map-overlay"}),
    (["--map-smoothed", TRACK], {"--map-overlay"}),
    (["--replay-step-seconds", "0.5"], set()),
    (["--battery-levels", "A=0.5"],
     {"--deployment-plan", "--replacement-schedule"}),
    (["--drain-rate", "0.1"],
     {"--deployment-plan", "--replacement-schedule"}),
    (["--swap-lead-hours", "2"], {"--replacement-schedule"}),
)


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class TestModeCombinations(unittest.TestCase):
    def test_two_modes_are_an_error_not_a_precedence(self):
        for first, second in itertools.combinations(MODES, 2):
            with self.subTest(first=first, second=second):
                code, out, err = _run(MODES[first] + MODES[second])
                self.assertEqual(code, 2)
                self.assertIn("are separate modes; pick one", err)
                self.assertIn(first, err)
                self.assertIn(second, err)
                self.assertEqual(out, "")

    def test_mode_flags_rejected_off_their_surface(self):
        bases = dict(MODES)
        bases["<default>"] = ["--steps", "1"]
        for mode, base in bases.items():
            for flag_argv, owners in MODE_FLAGS:
                if mode in owners:
                    continue
                # The sweep base already sets its own flags;
                # appending a second value would test argparse
                # overwriting, not the gate.
                if mode == "--drift-sweep" and flag_argv[0] in (
                        "--sweep-loops", "--sweep-seeds",
                        "--sweep-scenarios"):
                    continue
                with self.subTest(mode=mode, flag=flag_argv[0]):
                    code, out, err = _run(base + flag_argv)
                    self.assertEqual(code, 2)
                    self.assertIn(f"{flag_argv[0]} needs", err)
                    self.assertEqual(out, "")

    def test_every_offending_flag_is_named(self):
        code, out, err = _run(
            ["--steps", "1", "--map-heatmap",
             "--long-window", "5", "--swap-lead-hours", "2"])
        self.assertEqual(code, 2)
        for flag in ("--map-heatmap", "--long-window",
                     "--swap-lead-hours"):
            self.assertIn(f"{flag} needs", err)
        self.assertEqual(out, "")

    def test_defaults_typed_or_not_stay_accepted(self):
        # A flag typed at its default asks for nothing, as with
        # the globals in v0.126.0.
        code, out, _ = _run(
            ["--steps", "1", "--drain-rate", "0.05",
             "--swap-lead-hours", "0", "--replay-step-seconds", "1",
             "--placement-beacons", "4", "--sweep-loops", "1,2,3,4,5",
             "--sweep-seeds", "1-100"])
        self.assertEqual(code, 0)
        self.assertIn("steps: 4", out)

    def test_presence_flags_rejected_even_at_effective_default(self):
        # --objective mean and --battery-levels A=1.0 ask for a
        # surface by being present, like --fingerprint-k 3.
        for flag_argv in (["--objective", "mean"],
                          ["--battery-levels", "A=1.0"],
                          ["--fingerprint-k", "3"],
                          ["--room-width", "20"]):
            with self.subTest(flag=flag_argv[0]):
                code, out, err = _run(["--steps", "1"] + flag_argv)
                self.assertEqual(code, 2)
                self.assertIn(f"{flag_argv[0]} needs", err)
                self.assertEqual(out, "")


class TestSubSurfaces(unittest.TestCase):
    def test_planner_inputs_need_a_planner_surface(self):
        for flag_argv in (["--battery-levels", "A=0.5"],
                          ["--drain-rate", "0.1"]):
            for extra in ([], ["--map-heatmap"], ["--map-replay"],
                          ["--map-drift"]):
                with self.subTest(flag=flag_argv[0], extra=extra):
                    code, out, err = _run(
                        ["--map-overlay", TRACK] + extra + flag_argv)
                    self.assertEqual(code, 2)
                    self.assertIn(f"{flag_argv[0]} needs", err)
                    self.assertEqual(out, "")
            with self.subTest(flag=flag_argv[0], extra="planner"):
                code, out, _ = _run(
                    ["--map-overlay", TRACK, "--map-planner"]
                    + flag_argv)
                self.assertEqual(code, 0)
                self.assertIn("<svg", out)

    def test_replay_step_needs_the_replay(self):
        code, out, err = _run(
            ["--map-overlay", TRACK,
             "--replay-step-seconds", "0.5"])
        self.assertEqual(code, 2)
        self.assertIn("--replay-step-seconds needs "
                      "--map-overlay --map-replay", err)
        self.assertEqual(out, "")
        code, out, _ = _run(
            ["--map-overlay", TRACK, "--map-replay",
             "--replay-step-seconds", "0.5"])
        self.assertEqual(code, 0)
        self.assertIn("<svg", out)

    def test_map_conflicts_still_rejected(self):
        for extra in (["--map-planner", "--map-replay"],
                      ["--map-planner", "--map-heatmap"],
                      ["--map-forecast"]):
            with self.subTest(extra=extra):
                code, out, _ = _run(["--map-overlay", TRACK] + extra)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")


class TestModeFlagsStillWork(unittest.TestCase):
    def test_each_flag_on_its_own_surface(self):
        cases = [
            ["--fingerprint", "--steps", "1",
             "--fingerprint-k", "1"],
            ["--placement", "--objective", "worst",
             "--room-width", "10", "--room-height", "10"],
            ["--deployment-plan", "--battery-levels", "A=0.5",
             "--drain-rate", "0.1"],
            ["--replacement-schedule", "--battery-levels", "A=0.5",
             "--drain-rate", "0.1", "--swap-lead-hours", "2"],
            ["--drift-classify", "--steps", "1", "--loops", "1",
             "--long-window", "25"],
            ["--drift-classify", "--steps", "1", "--multifloor",
             "--loops", "1"],
            ["--drift-classify", "--steps", "1",
             "--battery-degrade", "D"],
            ["--drift-classify", "--steps", "1",
             "--move-beacon", "D:1,0"],
            ["--validate-layout"],
            ["--map-overlay", TRACK, "--map-heatmap"],
            ["--map-overlay", TRACK, "--map-drift"],
            ["--map-overlay", TRACK, "--map-replay",
             "--map-forecast"],
            ["--map-overlay", TRACK, "--map-floor", "0"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                code, out, _ = _run(argv)
                self.assertEqual(code, 0)
                self.assertTrue(out.strip())

    def test_sweep_flags_on_the_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sweep.json")
            code, out, _ = _run(
                ["--drift-sweep", "--sweep-loops", "1",
                 "--sweep-seeds", "1-1",
                 "--sweep-scenarios", "healthy",
                 "--sweep-telemetry", "--sweep-json", path])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(path))


class TestInvalidValuesInMode(unittest.TestCase):
    def test_non_finite_drain_rate_is_an_error(self):
        for bad in ("inf", "-inf", "nan", "-0.1"):
            for argv in (["--deployment-plan"],
                         ["--replacement-schedule"],
                         ["--map-overlay", TRACK, "--map-planner"]):
                with self.subTest(bad=bad, argv=argv):
                    code, out, err = _run(
                        argv + [f"--drain-rate={bad}"])
                    self.assertEqual(code, 2)
                    self.assertIn("drain_rate_per_hour", err)
                    self.assertEqual(out, "")

    def test_non_finite_swap_lead_is_an_error(self):
        for bad in ("inf", "nan", "-1"):
            with self.subTest(bad=bad):
                code, out, err = _run(
                    ["--replacement-schedule",
                     "--swap-lead-hours", bad])
                self.assertEqual(code, 2)
                self.assertIn("lead_time_hours", err)
                self.assertEqual(out, "")

    def test_non_finite_replay_step_is_an_error(self):
        for bad in ("inf", "nan", "0", "-1"):
            with self.subTest(bad=bad):
                code, out, err = _run(
                    ["--map-overlay", TRACK, "--map-replay",
                     "--replay-step-seconds", bad])
                self.assertEqual(code, 2)
                self.assertIn("seconds_per_step", err)
                self.assertEqual(out, "")

    def test_non_finite_move_beacon_is_an_error(self):
        for bad in ("D:inf,0", "D:0,nan", "D:-inf,-inf"):
            with self.subTest(bad=bad):
                code, out, err = _run(
                    ["--drift-classify", "--steps", "1",
                     "--move-beacon", bad])
                self.assertEqual(code, 2)
                self.assertIn("--move-beacon", err)
                self.assertEqual(out, "")

    def test_long_window_below_window_is_an_error_not_a_crash(self):
        for bad in ("0", "1", "19", "-5"):
            with self.subTest(bad=bad):
                code, out, err = _run(
                    ["--drift-classify", "--steps", "1",
                     "--long-window", bad])
                self.assertEqual(code, 2)
                self.assertIn("--long-window", err)
                self.assertEqual(out, "")

    def test_long_window_past_old_history_cap_works(self):
        code, out, _ = _run(
            ["--drift-classify", "--steps", "1",
             "--long-window", "501"])
        self.assertEqual(code, 0)
        self.assertIn("drift classification", out)

    def test_multifloor_window_past_old_history_cap_works(self):
        # 8 * 63 = 504 readings per floor, past the monitor's
        # old 500-reading history: this crashed before.
        code, out, _ = _run(
            ["--drift-classify", "--multifloor", "--loops", "1",
             "--steps", "63"])
        self.assertEqual(code, 0)
        self.assertIn("drift classification", out)

    def test_duplicate_battery_level_is_an_error(self):
        for argv in (["--deployment-plan"],
                     ["--replacement-schedule"],
                     ["--map-overlay", TRACK, "--map-planner"]):
            with self.subTest(argv=argv):
                code, out, err = _run(
                    argv + ["--battery-levels", "A=0.5,A=0.9"])
                self.assertEqual(code, 2)
                self.assertIn("duplicate beacon", err)
                self.assertEqual(out, "")
        code, out, _ = _run(
            ["--deployment-plan", "--battery-levels",
             "A=0.5, B=0.6"])
        self.assertEqual(code, 0)
        self.assertIn("0.50", out)

    def test_missing_and_unwritable_paths_exit_2(self):
        missing = os.path.join(tempfile.gettempdir(),
                               "beacon-no-such-track.json")
        cases = [
            ["--map-overlay", missing],
            ["--map-overlay", TRACK, "--map-smoothed", missing],
            ["--map-overlay", TRACK, "--map-output",
             os.path.join(missing, "map.svg")],
            ["--drift-sweep", "--sweep-loops", "1",
             "--sweep-seeds", "1-1", "--sweep-scenarios", "healthy",
             "--sweep-json", os.path.join(missing, "sweep.json")],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                code, out, err = _run(argv)
                self.assertEqual(code, 2)
                self.assertTrue(err.strip())
                self.assertEqual(out, "")


class TestLibraryNonFinite(unittest.TestCase):
    def test_battery_model_rejects_non_finite(self):
        for kwargs in ({"drain_rate_per_hour": math.inf},
                       {"drain_rate_per_hour": math.nan},
                       {"max_rssi_loss_db": math.inf},
                       {"max_extra_noise_db": math.nan}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "finite"):
                    BatteryModel(**kwargs)
        # Zero drain stays legal: a beacon that never drains.
        self.assertEqual(
            BatteryModel(drain_rate_per_hour=0.0)
            .drain_rate_per_hour, 0.0)

    def test_replacement_schedule_rejects_non_finite_lead(self):
        plan = plan_deployment(
            {b.id: BatteryModel() for b in default_beacons()})
        for bad in (math.inf, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "finite"):
                    replacement_schedule(plan, lead_time_hours=bad)

    def test_replay_rejects_non_finite_step(self):
        rows = load_track_for_overlay(TRACK)
        for bad in (math.inf, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "finite"):
                    render_track_replay(
                        rows, default_beacons(),
                        seconds_per_step=bad)


if __name__ == "__main__":
    unittest.main()
