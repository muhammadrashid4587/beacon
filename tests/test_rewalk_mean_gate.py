"""Gating the re-walk mean leg on moved/spread/revisit (v0.111.0).

v0.110.0 ended by naming the candidate fix for the
moved-away fake: gate the confirmation's mean-residual leg
on the evidence the ``moved`` verdict already reads. This
version measured three gates on that leg — the re-walk not
reading ``moved``, a cap on its residual spread (raw or
detrended), and a revisit-delta requirement — over the
canonical cells and the v0.110.0 geometry variants, seeds
1-30 with seeds 31-60 held out. Only the first ships: a
``moved`` re-walk no longer corroborates through the mean
leg. It only turns confirmations inconclusive, so zero new
fakes by construction, and measured over seeds 1-60 it
removes 35 of 138 drifting-bias confirmations across the
canonical, offset-away, jitter, moved-away and noise-4
variants (canonical 21 to 17 of 60, moved-away 60 to 40)
at a cost of 18 of 399 genuine (canonical 76 to 74 of
120). The spread and revisit gates were rejected: the
genuine mean-leg walks are noisier than the fakes and
mostly carry no revisit delta at all, so both gates
punish the genuine cell harder than the fake. These tests
pin the shipped gate and the seed-level evidence for the
rejections.
"""

import random
import unittest

from beacon import (BatteryModel, BatteryTelemetry, Beacon,
                    DriftMonitor, PositioningEngine,
                    confirm_battery_sag)
from beacon.drift import DriftClassification
from beacon.simulate import simulate_walk
from beacon.sweep import default_beacons, walk_path
from beacon.tracking import LiveTracker


def classification(verdict="battery-sag", mean=-2.0,
                   telemetry=2.0):
    return DriftClassification(
        id="D", floor=0, verdict=verdict,
        mean_residual_db=mean, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=telemetry)


_CACHE = {}


def run_rewalk(seed, scenario, variant):
    key = (seed, scenario, variant)
    if key in _CACHE:
        return _CACHE[key]
    path = walk_path(2)
    beacons_sim = default_beacons()
    if variant == "moved-away":
        beacons_sim = [Beacon(b.id, -3.0, 15.0)
                       if b.id == "D" else b
                       for b in beacons_sim]
    if scenario == "genuine36":
        steps = simulate_walk(
            path, beacons_sim, noise_db=2.0, seed=seed + 500,
            batteries={"D": BatteryModel(
                initial=0.36, drain_rate_per_hour=0.12)},
            step_seconds=120)
        levels = [s.get("battery", {}).get("D")
                  for s in steps]
    else:  # drift45: 3 dB step, bias still drifting
        steps = simulate_walk(
            path, beacons_sim, noise_db=2.0, seed=seed + 500)
        for s in steps:
            s["rssi"]["D"] -= 3.0
        levels = [max(0.0, 0.85 - 0.45 * i / 79)
                  for i in range(len(steps))]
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
    result = monitor.classify("D")
    _CACHE[key] = result
    return result


def outcome(seed, scenario, variant):
    rewalk = run_rewalk(seed, scenario, variant)
    return confirm_battery_sag(classification(), rewalk), rewalk


class MeanGateRuleTest(unittest.TestCase):

    def test_moved_rewalk_does_not_corroborate_by_mean(self):
        # Strong telemetry and a deep mean, but the re-walk
        # reads moved: inconclusive, with the move named —
        # a displaced beacon reads that deep without
        # draining. The same numbers on a noisy re-walk
        # still confirm, and a moved re-walk whose mean
        # never reaches the gate is inconclusive either way.
        result = confirm_battery_sag(
            classification(),
            classification(verdict="moved", mean=-5.31,
                           telemetry=2.04))
        self.assertEqual(result.outcome, "inconclusive")
        self.assertIn("'moved'", result.reason)
        result = confirm_battery_sag(
            classification(),
            classification(verdict="noisy", mean=-5.31,
                           telemetry=2.04))
        self.assertEqual(result.outcome, "confirmed")
        result = confirm_battery_sag(
            classification(),
            classification(verdict="moved", mean=-0.2,
                           telemetry=2.04))
        self.assertEqual(result.outcome, "inconclusive")

    def test_gate_never_touches_refutation_or_sag_verdict(self):
        # Flat reports on a moved re-walk still refute
        # (refutation rests on the reports, v0.110.0), and
        # the sag-verdict leg is not the mean leg: it is
        # unchanged by construction.
        result = confirm_battery_sag(
            classification(),
            classification(verdict="moved", mean=-5.31,
                           telemetry=0.16))
        self.assertEqual(result.outcome, "refuted")
        result = confirm_battery_sag(
            classification(),
            classification(verdict="battery-sag", mean=0.3,
                           telemetry=1.96))
        self.assertEqual(result.outcome, "confirmed")


class MeanGateMeasuredTest(unittest.TestCase):

    def test_moved_away_fake_no_longer_confirms(self):
        # The v0.110.0 pin, seed 1 drifting-bias step with
        # D moved away: verdict moved, mean -5.31 dB, 2.04
        # dB predicted — confirmed through the mean leg
        # before this version, inconclusive now. Over seeds
        # 1-60 that cell falls from 60 of 60 confirmed to
        # 40; the 40 that remain do not read moved, which
        # is why the gate is a reduction, not a fix.
        result, rewalk = outcome(1, "drift45", "moved-away")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "moved")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -5.31, places=2)
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 2.04, places=2)

    def test_genuine_moved_rewalk_is_the_price(self):
        # The cost, seed 5 genuine drain at charge 0.36 on
        # the canonical loop: verdict moved, mean -4.96 dB,
        # 2.67 dB predicted, revisit delta +1.82 dB — a
        # real drain the gate turns inconclusive (and a
        # revisit-delta gate would too). Canonical genuine
        # confirmations fall 76 to 74 of 120 over seeds
        # 1-60, against the canonical fake's 21 to 17.
        result, rewalk = outcome(5, "genuine36", "canonical")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "moved")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -4.96, places=2)
        self.assertAlmostEqual(
            rewalk.revisit_delta_db, 1.82, places=2)

    def test_spread_and_revisit_gates_punish_the_genuine(self):
        # Why the other gates were rejected, seed 2 genuine
        # at charge 0.36: verdict noisy, mean -3.05 dB,
        # residual std 6.92 dB, no revisit delta (2 matched
        # pairs, under the five a delta needs) — confirmed
        # through the mean leg, and any spread cap at 4 dB
        # or revisit requirement loses it. That is the
        # typical genuine mean-leg walk, not an outlier:
        # seeds 1-30, its residual std medians 5.5-6.5 dB
        # against the fake's 4.8, and 48 of 86 carry no
        # revisit delta at all.
        result, rewalk = outcome(2, "genuine36", "canonical")
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "noisy")
        self.assertAlmostEqual(
            rewalk.residual_std_db, 6.92, places=2)
        self.assertIsNone(rewalk.revisit_delta_db)
        self.assertEqual(rewalk.revisit_pairs, 2)

    def test_fake_that_passes_every_other_gate(self):
        # Seed 18 drifting-bias step, canonical loop:
        # verdict healthy, mean -1.73 dB, residual std
        # 3.50 dB, detrended 2.53 dB, no revisit delta —
        # it passes the moved gate and every spread cap
        # measured, and still confirmed then. Only a strict
        # revisit requirement stopped it, at the genuine
        # price pinned above; letting a missing delta pass
        # leaves the canonical fake cell at 19 of 60
        # against 21 ungated (seeds 1-60). Since v0.114.0
        # the peer-excess gate stops it from the other
        # direction — not spread enough past its peers
        # (excess 2.39 dB) to be a dying radio.
        result, rewalk = outcome(18, "drift45", "canonical")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "healthy")
        self.assertAlmostEqual(
            rewalk.residual_std_db, 3.50, places=2)
        self.assertIsNone(rewalk.revisit_delta_db)


if __name__ == "__main__":
    unittest.main()
