"""Re-walk confirmation coverage: denser vs longer (v0.109.0).

v0.108.0 rejected recency-weighted edges and ended with the
only remedies left: walk it again, or report more often.
This version measured both remedies at the confirmation
level — the full ``confirm_battery_sag`` outcome, not just
the telemetry leg v0.106.0/v0.108.0 read — over the v0.105.0
re-walk cells, seeds 1-30, varying report stride (1, 2, 4, 8)
and re-walk length (two loops, three loops). No classifier
code moved; these tests pin the measured coverage so the
guidance in the README rests on walks, not assertion.

Headlines: at two loops, stride 4 already preserves the
late drain's confirmations (charge 0.36: 25 of 30 confirmed
at strides 1, 2 and 4, 14 at stride 8) but not the early
one's (charge 0.60: 14, 14, 11, 0). A third loop recovers
the early drain at every stride (28 of 30, stride 8
included, against 0 at two loops) and refutes the
stopped-bias step every time (30 of 30, against 29), and
the canonical saturating bias still never confirms. But
the third loop is not free: a sparse lying reporter whose
bias keeps drifting -0.45 from 0.85 confirms on 9 of 30
three-loop re-walks at stride 8, against 0 of 30 at two
loops — the longer walk grows the lie's evidence exactly
as it grows the drain's, the same amplification that
priced out the weighting, arrived at through time instead.
And where the beacon is already dying (charge 0.36) the
third loop adds nothing at all: the cell crosses its
cutoff inside the second loop, the beacon goes dark, and
the three-loop classification is the two-loop one.
"""

import random
import unittest

from beacon import (BatteryModel, BatteryTelemetry, DriftMonitor,
                    PositioningEngine, confirm_battery_sag)
from beacon.drift import DriftClassification
from beacon.simulate import simulate_walk
from beacon.sweep import build_steps, default_beacons, walk_path
from beacon.tracking import LiveTracker


def classification():
    return DriftClassification(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-2.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=2.0)


_CACHE = {}


def run_rewalk(key, steps, levels, seed, stride):
    """A fresh monitor on a re-walk reporting every ``stride`` steps.

    Reports are generated for every step and then masked, so
    a sparse walk's surviving reports are the dense walk's
    reports at those steps, noise draws included.
    """
    if key in _CACHE:
        return _CACHE[key]
    rng = random.Random(seed + 3000)
    telemetry = BatteryTelemetry()
    reports = []
    for i, level in enumerate(levels):
        if level is None or level <= 0.05:
            reports.append(None)
            continue
        reported = telemetry.report(
            max(0.0, min(1.0, level)), rng)
        if i % stride != 0:
            reports.append(None)
        else:
            reports.append({"D": reported}
                           if reported is not None else None)
    beacons = default_beacons()
    monitor = DriftMonitor(beacons)
    tracker = LiveTracker(PositioningEngine(beacons),
                          drift_monitor=monitor)
    for i, step in enumerate(steps):
        tracker.feed(step["rssi"], float(i),
                     battery=reports[i])
    result = monitor.classify("D")
    _CACHE[key] = result
    return result


def genuine(seed, loops, charge, stride):
    steps = simulate_walk(
        walk_path(loops), default_beacons(), noise_db=2.0,
        seed=seed + 500,
        batteries={"D": BatteryModel(
            initial=charge, drain_rate_per_hour=0.12)},
        step_seconds=120)
    levels = [step.get("battery", {}).get("D")
              for step in steps]
    return run_rewalk(
        ("genuine", seed, loops, charge, stride),
        steps, levels, seed, stride)


def step(seed, loops, levels, stride, name):
    steps = build_steps(seed + 500, loops, "healthy")
    for s in steps:
        s["rssi"]["D"] -= 3.0
    return run_rewalk(
        ("step", seed, loops, name, stride),
        steps, levels, seed, stride)


class RewalkCoverageTest(unittest.TestCase):

    def test_denser_reporting_recovers_the_early_drain(self):
        # Charge 0.60, two loops, seed 1: at stride 8 the
        # reports predict only 1.08 dB and the outcome is
        # inconclusive (0 of 30 confirmed at that density);
        # at stride 4 they predict 1.74 dB and it confirms
        # (11 of 30; 14 of 30 at strides 1 and 2).
        sparse = genuine(1, 2, 0.60, 8)
        result = confirm_battery_sag(classification(), sparse)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            sparse.battery_telemetry_loss_db, 1.08, places=2)
        denser = genuine(1, 2, 0.60, 4)
        result = confirm_battery_sag(classification(), denser)
        self.assertEqual(result.outcome, "confirmed")
        self.assertAlmostEqual(
            denser.battery_telemetry_loss_db, 1.74, places=2)

    def test_third_loop_recovers_the_sparse_early_drain(self):
        # Charge 0.60 at stride 8, seed 2: two loops predict
        # 1.01 dB, inconclusive; the third loop lets the
        # decline accumulate past the gate (2.46 dB) with the
        # RSSI corroborating, and it confirms. Over seeds
        # 1-30 that cell goes from 0 of 30 confirmed at two
        # loops to 28 of 30 at three (strides 1, 2 and 8
        # measured).
        two = genuine(2, 2, 0.60, 8)
        self.assertEqual(
            confirm_battery_sag(classification(), two).outcome,
            "inconclusive")
        three = genuine(2, 3, 0.60, 8)
        result = confirm_battery_sag(classification(), three)
        self.assertEqual(result.outcome, "confirmed")
        self.assertAlmostEqual(
            three.battery_telemetry_loss_db, 2.46, places=2)

    def test_third_loop_adds_nothing_once_the_beacon_is_dark(self):
        # Charge 0.36 crosses the 0.05 cutoff inside the
        # second loop and the beacon goes dark: no further
        # readings, no further reports. The three-loop
        # classification is the two-loop one, seed 1 at
        # stride 8 included (10 reports, span 1-73, 1.56 dB,
        # confirmed) — over seeds 1-30 the tallies are
        # identical at every stride (25 of 30 confirmed at
        # strides 1-4, 14 at stride 8), so for a dying
        # beacon the remedy is denser reporting on the walk
        # already taken, not a longer one.
        two = genuine(1, 2, 0.36, 8)
        three = genuine(1, 3, 0.36, 8)
        # Identical in every field of D's own evidence; the
        # peer-excess spread alone moves (4.56 to 4.36 dB,
        # v0.114.0), because the peers keep walking the
        # third loop D no longer hears.
        self.assertEqual(
            {k: v for k, v in two.to_dict().items()
             if k != "peer_excess_spread_db"},
            {k: v for k, v in three.to_dict().items()
             if k != "peer_excess_spread_db"})
        self.assertEqual(
            confirm_battery_sag(
                classification(), three).outcome,
            "confirmed")
        self.assertEqual(three.battery_report_count, 10)
        self.assertEqual(three.battery_report_last_seq, 73)

    def test_third_loop_refutes_the_stopped_bias_every_time(self):
        # Stopped bias at 0.20, seed 1, stride 8: refuted at
        # three loops (15 reports predicting 0.06 dB), as on
        # all 30 seeds and at stride 1 too — the one
        # two-loop inconclusive, a re-walk reading sag
        # against flat reports, does not survive the longer
        # walk. Refutation is stride-proof throughout: 29 of
        # 30 at two loops at every stride.
        levels = [0.20] * 120
        rewalk = step(1, 3, levels, 8, "stopped")
        result = confirm_battery_sag(classification(), rewalk)
        self.assertEqual(result.outcome, "refuted")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 0.06, places=2)

    def test_saturating_bias_never_confirms_at_any_coverage(self):
        # The canonical confounder: bias drifting -0.65 from
        # 0.20 saturates against zero, reports stop inside
        # the first loop, and no coverage confirms it — seed
        # 1 dense at three loops still predicts only 1.35 dB
        # (inconclusive, 30 of 30), and at stride 4 only
        # five reports survive, too few to compare at all.
        levels = [max(0.0, 0.20 - 0.65 * i / 79)
                  for i in range(120)]
        dense = step(1, 3, levels, 1, "drift65")
        result = confirm_battery_sag(classification(), dense)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            dense.battery_telemetry_loss_db, 1.35, places=2)
        sparse = step(1, 2, levels[:80], 4, "drift65")
        self.assertIsNone(sparse.battery_telemetry_loss_db)
        self.assertEqual(sparse.battery_report_count, 5)
        self.assertEqual(
            confirm_battery_sag(
                classification(), sparse).outcome,
            "inconclusive")

    def test_longer_walk_grows_the_lies_evidence_too(self):
        # A bias still drifting -0.45 from 0.85 at stride 8,
        # seed 1: two loops predict 1.00 dB, inconclusive;
        # three loops predict 2.57 dB, past the gate — here
        # the RSSI does not corroborate (healthy, mean
        # +0.85 dB) and the outcome stays inconclusive, but
        # over seeds 1-30 the corroboration leg passes on 9
        # of 30 three-loop walks against 0 of 30 at two
        # loops. Dense reporting confirms this lie already
        # at two loops (12 of 30); the longer sparse walk
        # catches up to the dense one rather than exceeding
        # it, which is the honest price of the recovery
        # above.
        levels = [max(0.0, 0.85 - 0.45 * i / 79)
                  for i in range(120)]
        two = step(1, 2, levels[:80], 8, "drift45")
        self.assertAlmostEqual(
            two.battery_telemetry_loss_db, 1.00, places=2)
        three = step(1, 3, levels, 8, "drift45")
        self.assertAlmostEqual(
            three.battery_telemetry_loss_db, 2.57, places=2)
        self.assertEqual(
            confirm_battery_sag(
                classification(), three).outcome,
            "inconclusive")


if __name__ == "__main__":
    unittest.main()
