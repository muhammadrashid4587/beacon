"""Tests for the drift-classification sweep harness (beacon.sweep)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from beacon.cli import main
from beacon.sweep import (
    ALL_SCENARIOS,
    CANONICAL_SCENARIOS,
    build_steps,
    format_sweep_table,
    run_drift_sweep,
    run_walk,
    walk_path,
)


class WalkPathTest(unittest.TestCase):
    def test_loops_repeat_the_loop(self):
        one = walk_path(1)
        self.assertEqual(len(one), 40)
        self.assertEqual(walk_path(3), one + one + one)

    def test_loops_must_be_positive(self):
        with self.assertRaises(ValueError):
            walk_path(0)


class BuildStepsTest(unittest.TestCase):
    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            build_steps(1, 1, "not-a-scenario")

    def test_step_count_grows_with_loops(self):
        self.assertEqual(len(build_steps(1, 1, "healthy")), 40)
        self.assertEqual(len(build_steps(1, 4, "healthy")), 160)

    def test_quiet_starts_at_step_40(self):
        base = build_steps(7, 2, "healthy")
        quiet = build_steps(7, 2, "quiet")
        for i, (plain, changed) in enumerate(zip(base, quiet)):
            delta = changed["rssi"]["D"] - plain["rssi"]["D"]
            self.assertAlmostEqual(delta, -8.0 if i >= 40 else 0.0)

    def test_slow_sag_goes_dark_on_long_walks(self):
        # At 0.3/hr the level hits the 0.05 cutoff after ~95 steps,
        # so on five loops D is unheard for the tail of the walk —
        # the sweep measures a sag that ends in a dead beacon.
        steps = build_steps(7, 5, "slow-sag")
        heard = [i for i, step in enumerate(steps) if "D" in step["rssi"]]
        self.assertLess(max(heard), 120)
        self.assertGreater(max(heard), 80)

    def test_surviving_sag_is_heard_throughout(self):
        steps = build_steps(7, 5, "slow-sag-0.12")
        self.assertTrue(all("D" in step["rssi"] for step in steps))


class RunWalkTest(unittest.TestCase):
    def test_healthy_walk_has_valid_verdicts(self):
        walk = run_walk(7, 1, "healthy")
        self.assertEqual(set(walk.verdicts), {"A", "B", "C", "D"})
        self.assertIn(walk.verdict_d,
                      {"healthy", "battery-sag", "moved", "noisy",
                       "uncertain"})
        self.assertGreaterEqual(walk.restarts, 0)

    def test_noisy_walk_reads_noisy(self):
        # 5 dB of extra noise on D over two loops reads noisy on
        # 9 of the first 10 seeds (seed 7 reads moved).
        from collections import Counter
        tallies = Counter(run_walk(seed, 2, "noisy").verdict_d
                          for seed in range(1, 11))
        self.assertEqual(tallies["noisy"], 9)


class RunDriftSweepTest(unittest.TestCase):
    def test_tallies_sum_to_seed_count(self):
        result = run_drift_sweep([1], range(1, 4),
                                 ("healthy", "slow-sag"))
        self.assertEqual(len(result.cells), 2)
        for cell in result.cells:
            self.assertEqual(sum(cell.verdicts_d.values()), 3)
            self.assertEqual(cell.seeds, (1, 2, 3))

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            run_drift_sweep([1], range(1, 4), ("nope",))

    def test_table_lists_every_cell(self):
        result = run_drift_sweep([1], range(1, 4), ("healthy",))
        table = format_sweep_table(result)
        self.assertIn("healthy", table)
        self.assertIn("D verdicts", table)

    def test_json_round_trip(self):
        result = run_drift_sweep([1], range(1, 4), ("healthy",))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sweep.json")
            from beacon.sweep import write_sweep_json
            write_sweep_json(result, path)
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        self.assertEqual(data["cells"][0]["scenario"], "healthy")
        self.assertEqual(data["cells"][0]["n_seeds"], 3)


class DriftSweepCliTest(unittest.TestCase):
    def test_small_sweep_prints_table(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--drift-sweep", "--sweep-loops", "1",
                         "--sweep-seeds", "1-3",
                         "--sweep-scenarios", "healthy"])
        self.assertEqual(code, 0)
        self.assertIn("healthy", out.getvalue())

    def test_bad_loops_exits_nonzero(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--drift-sweep", "--sweep-loops", "0"])
        self.assertEqual(code, 2)

    def test_sweep_flags_need_drift_sweep(self):
        with self.assertRaises(SystemExit):
            main(["--sweep-loops", "4,5"])


class ScenariosTest(unittest.TestCase):
    def test_canonical_six_are_known(self):
        self.assertEqual(len(CANONICAL_SCENARIOS), 6)
        for name in CANONICAL_SCENARIOS:
            self.assertIn(name, ALL_SCENARIOS)


if __name__ == "__main__":
    unittest.main()
