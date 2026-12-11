"""Second-device re-walk confirmation of a sag verdict (v0.105.0).

Inside the consistent-fall band no statistic on the first walk
separates a genuine drain from a step under a drifting
reporting bias — spread and late decline (v0.103.0) and timing
alignment (v0.104.0) were each measured and rejected. The
re-walk is evidence the first walk does not contain: a drain
keeps draining, so a second device walking the ward later sees
reports predicting further loss with RSSI corroborating, while
a step sits at its level and its reports predict no further
loss once the bias stops or saturates. These tests pin the
rule's branches and the measured seed-1 walks on each side.
"""

import random
import unittest

from beacon import (BatteryModel, BatteryTelemetry, DriftMonitor,
                    PositioningEngine, confirm_battery_sag)
from beacon.drift import DriftClassification
from beacon.simulate import simulate_walk
from beacon.sweep import build_steps, default_beacons, walk_path
from beacon.tracking import LiveTracker


def classification(verdict="battery-sag", mean=-2.0,
                   telemetry=2.0, beacon_id="D"):
    return DriftClassification(
        id=beacon_id, floor=0, verdict=verdict,
        mean_residual_db=mean, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=telemetry)


class RewalkRuleTest(unittest.TestCase):
    def test_confirmed_by_verdict_or_mean(self):
        first = classification()
        by_verdict = confirm_battery_sag(
            first, classification(mean=0.3, telemetry=1.96))
        self.assertEqual(by_verdict.outcome, "confirmed")
        by_mean = confirm_battery_sag(
            first, classification(verdict="noisy", mean=-3.05,
                                  telemetry=2.84))
        self.assertEqual(by_mean.outcome, "confirmed")
        self.assertEqual(by_mean.to_dict()["outcome"],
                         "confirmed")
        self.assertEqual(
            by_mean.rewalk_battery_telemetry_loss_db, 2.84)

    def test_refuted_when_decline_stopped(self):
        result = confirm_battery_sag(
            classification(),
            classification(verdict="healthy", mean=-1.38,
                           telemetry=0.16))
        self.assertEqual(result.outcome, "refuted")

    def test_middle_band_is_inconclusive(self):
        # A one-loop genuine re-walk predicts about 1 dB and a
        # still-drifting bias saturating against zero about
        # 1.2 dB: the band between the bars decides neither.
        for telemetry in (0.5, 1.13, 1.35):
            result = confirm_battery_sag(
                classification(),
                classification(verdict="noisy", telemetry=telemetry))
            self.assertEqual(result.outcome, "inconclusive",
                             telemetry)

    def test_strong_telemetry_without_corroboration(self):
        result = confirm_battery_sag(
            classification(),
            classification(verdict="healthy", mean=-0.2,
                           telemetry=2.1))
        self.assertEqual(result.outcome, "inconclusive")

    def test_flat_reports_but_rewalk_reads_sag(self):
        result = confirm_battery_sag(
            classification(),
            classification(mean=-1.48, telemetry=-0.12))
        self.assertEqual(result.outcome, "inconclusive")

    def test_no_telemetry_is_inconclusive(self):
        result = confirm_battery_sag(
            classification(),
            classification(telemetry=None))
        self.assertEqual(result.outcome, "inconclusive")
        self.assertIsNone(
            result.rewalk_battery_telemetry_loss_db)

    def test_nothing_to_confirm_and_mismatched_beacon(self):
        result = confirm_battery_sag(
            classification(verdict="noisy"), classification())
        self.assertEqual(result.outcome, "inconclusive")
        with self.assertRaises(ValueError):
            confirm_battery_sag(
                classification(),
                classification(beacon_id="A"))


def run_rewalk(steps, levels, seed):
    """A fresh monitor on a second device's walk, with reports."""
    rng = random.Random(seed + 3000)
    telemetry = BatteryTelemetry()
    reports = []
    for level in levels:
        if level is None or level <= 0.05:
            reports.append(None)
            continue
        reported = telemetry.report(
            max(0.0, min(1.0, level)), rng)
        reports.append({"D": reported}
                       if reported is not None else None)
    beacons = default_beacons()
    monitor = DriftMonitor(beacons)
    tracker = LiveTracker(PositioningEngine(beacons),
                          drift_monitor=monitor)
    for i, step in enumerate(steps):
        tracker.feed(step["rssi"], float(i),
                     battery=reports[i])
    return monitor.classify("D")


def genuine_rewalk(seed, loops):
    # The state a four-loop 0.12-per-hour sag leaves behind:
    # charge 0.36, still draining at the same rate.
    steps = simulate_walk(
        walk_path(loops), default_beacons(), noise_db=2.0,
        seed=seed + 500,
        batteries={"D": BatteryModel(
            initial=0.36, drain_rate_per_hour=0.12)},
        step_seconds=120)
    levels = [step.get("battery", {}).get("D") for step in steps]
    return run_rewalk(steps, levels, seed)


def step_rewalk(seed, levels):
    steps = build_steps(seed + 500, 2, "healthy")
    for step in steps:
        step["rssi"]["D"] -= 3.0
    return run_rewalk(steps, levels, seed)


class RewalkMeasuredTest(unittest.TestCase):
    """Seed 1 of each measured cell (seeds 1-30 in the README)."""

    def test_genuine_drain_confirmed_on_two_loop_rewalk(self):
        rewalk = genuine_rewalk(1, 2)
        result = confirm_battery_sag(classification(), rewalk)
        self.assertEqual(result.outcome, "confirmed")
        self.assertGreaterEqual(
            result.rewalk_battery_telemetry_loss_db, 1.5)

    def test_genuine_drain_inconclusive_on_one_loop_rewalk(self):
        # One loop is too short: the reports predict only
        # about 1.1 dB of further loss, inside the middle
        # band — inconclusive, never refuted.
        rewalk = genuine_rewalk(1, 1)
        result = confirm_battery_sag(classification(), rewalk)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertLess(
            result.rewalk_battery_telemetry_loss_db, 1.5)

    def test_step_refuted_when_bias_stopped(self):
        rewalk = step_rewalk(1, [0.20] * 80)
        result = confirm_battery_sag(classification(), rewalk)
        self.assertEqual(result.outcome, "refuted")

    def test_step_not_confirmed_when_bias_keeps_drifting(self):
        # The bias keeps drifting down at its first-walk rate,
        # but the reported level saturates against zero, so
        # the predicted further loss stalls under the gate:
        # inconclusive, and crucially not confirmed.
        levels = [max(0.0, 0.20 - 0.65 * i / 79)
                  for i in range(80)]
        rewalk = step_rewalk(1, levels)
        result = confirm_battery_sag(classification(), rewalk)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertLess(
            result.rewalk_battery_telemetry_loss_db, 1.5)


if __name__ == "__main__":
    unittest.main()
