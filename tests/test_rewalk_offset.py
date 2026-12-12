"""Moved/noisy re-walk confirmation, measured (v0.110.0).

v0.109.0 measured re-walk coverage (report stride, loop
count) on the canonical loop. This version measured what
happens when the second device does not walk that loop, or
the beacon is not where it was: two-loop dense re-walks,
seeds 1-30, over the v0.105.0/v0.109.0 cells (genuine drain
at charge 0.60, 3 dB step with the reporting bias stopped
at 0.20, 3 dB step with the bias still drifting -0.45 from
0.85), varying the re-walk only. No classifier code moved;
these tests pin the measured behaviour.

Headlines (confirmed / refuted of 30): refutation survives
every variant (29-30 of 30), because it rests on the
reports. Confirmation does not: it rests on RSSI
corroboration, and the mean-residual leg is
geometry-sensitive. Shifting the loop 1.5 m east and 1 m
south (away from beacon D's corner) takes the genuine
drain from 14 to 23 confirmed and the drifting-bias fake
from 12 to 19; shifting it toward D takes them to 3 and 4.
Per-step jitter (sigma 0.75 m) is harmless (16 and 10).
A noisier second device (4 dB RSSI noise) confirms almost
nothing either way (1 and 1). And a beacon moved between
walks decides the answer by direction: moved toward the
ward centre, nothing confirms (0 and 0); moved away, almost
everything does (28 genuine, 30 fake) — while the stopped
bias is still refuted 29 of 30 under a mean residual of
about -5 dB. The telemetry prediction is identical across
the path variants (seed 1: 2.16 dB genuine, 2.04 dB fake);
every swing above is the corroboration leg.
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


def classification():
    return DriftClassification(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-2.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=2.0)


def variant_path(name, seed):
    base = walk_path(2)
    if name == "offset-away":
        return [(x + 1.5, y - 1.0) for x, y in base]
    if name == "offset-toward":
        return [(x - 1.5, y + 1.0) for x, y in base]
    if name == "jitter":
        rng = random.Random(seed + 7000)
        return [(x + rng.gauss(0, 0.75), y + rng.gauss(0, 0.75))
                for x, y in base]
    return base


def sim_beacons(name):
    beacons = default_beacons()
    if name == "moved-toward":
        return [Beacon(b.id, 5.0, 7.0) if b.id == "D" else b
                for b in beacons]
    if name == "moved-away":
        return [Beacon(b.id, -3.0, 15.0) if b.id == "D" else b
                for b in beacons]
    return beacons


_CACHE = {}


def run_rewalk(seed, scenario, variant):
    key = (seed, scenario, variant)
    if key in _CACHE:
        return _CACHE[key]
    path = variant_path(variant, seed)
    noise = 4.0 if variant == "noise4" else 2.0
    if scenario == "genuine":
        steps = simulate_walk(
            path, sim_beacons(variant), noise_db=noise,
            seed=seed + 500,
            batteries={"D": BatteryModel(
                initial=0.60, drain_rate_per_hour=0.12)},
            step_seconds=120)
        levels = [s.get("battery", {}).get("D") for s in steps]
    else:
        steps = simulate_walk(
            path, sim_beacons(variant), noise_db=noise,
            seed=seed + 500)
        for s in steps:
            s["rssi"]["D"] -= 3.0
        if scenario == "stopped":
            levels = [0.20] * len(steps)
        else:  # drift45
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
        tracker.feed(step["rssi"], float(i), battery=reports[i])
    result = monitor.classify("D")
    _CACHE[key] = result
    return result


def outcome(seed, scenario, variant):
    rewalk = run_rewalk(seed, scenario, variant)
    return confirm_battery_sag(classification(), rewalk), rewalk


class RewalkOffsetTest(unittest.TestCase):

    def test_offset_direction_swings_the_genuine_confirmation(self):
        # Same drain, same reports (2.16 dB predicted either
        # way), seed 1: the loop shifted away from D confirms
        # (mean residual -2.66 dB; 23 of 30 over seeds 1-30,
        # against 14 on the canonical loop), the loop shifted
        # toward D does not (mean -0.13 dB, verdict noisy;
        # 3 of 30). The swing is the corroboration leg's
        # geometry, not the telemetry.
        result, rewalk = outcome(1, "genuine", "offset-away")
        # Confirmed when measured; since v0.114.0 this seed
        # is inconclusive — its peer-excess spread is
        # 2.67 dB, under the 3.0 dB gate, one of the
        # genuine confirmations that gate costs.
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.67, places=2)
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 2.16, places=2)
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -2.66, places=2)
        result, rewalk = outcome(1, "genuine", "offset-toward")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 2.16, places=2)
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -0.13, places=2)

    def test_offset_away_amplifies_the_fake_too(self):
        # The drifting-bias step on the away-shifted loop,
        # seed 1: verdict moved, mean -2.27 dB, 2.04 dB
        # predicted — confirmed through the mean leg when
        # this was measured (19 of 30 fakes there against
        # 12 on the canonical loop and 4 toward D, the same
        # amplification the genuine cell gains, arrived at
        # through geometry). Since v0.111.0 a moved re-walk
        # does not corroborate through the mean leg, so
        # this seed is inconclusive and the cell reads 16
        # of 30; see test_rewalk_mean_gate.
        result, rewalk = outcome(1, "drift45", "offset-away")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "moved")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -2.27, places=2)
        result, rewalk = outcome(1, "drift45", "offset-toward")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, 0.29, places=2)

    def test_jittered_path_is_harmless(self):
        # Per-step path jitter (sigma 0.75 m, second loop
        # jittered independently of the first) leaves the
        # tallies near baseline — genuine 16 of 30, fake 10,
        # stopped bias refuted 30 — seed 2 genuine confirms
        # on the re-walk's own battery-sag verdict. It is a
        # systematic offset that moves the answer, not an
        # imperfectly repeated loop.
        result, rewalk = outcome(2, "genuine", "jitter")
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 1.95, places=2)

    def test_noisier_second_device_confirms_almost_nothing(self):
        # 4 dB RSSI noise on the re-walk, seed 1 genuine:
        # inconclusive despite 2.16 dB predicted (mean
        # +0.29 dB) — 1 of 30 genuine and 1 of 30 fake
        # confirm, so a noisier device wastes the walk
        # rather than faking it, and refutation still lands
        # 30 of 30.
        result, rewalk = outcome(1, "genuine", "noise4")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 2.16, places=2)
        self.assertAlmostEqual(
            rewalk.mean_residual_db, 0.29, places=2)

    def test_beacon_moved_toward_the_ward_blocks_confirmation(self):
        # D displaced from its corner (0, 12) to (5, 7)
        # between walks, seed 1 genuine: inconclusive, mean
        # +2.06 dB against 2.16 dB predicted — 0 of 30
        # genuine and 0 of 30 fake confirm. A beacon that
        # moved toward the ward masks a continuing drain
        # completely at this charge.
        result, rewalk = outcome(1, "genuine", "moved-toward")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, 2.06, places=2)

    def test_beacon_moved_away_confirms_the_fake(self):
        # D displaced to (-3, 15), seed 1 drifting-bias
        # step: verdict moved, mean -5.31 dB — confirmed
        # through the mean leg when this was measured (all
        # 30 fakes, and 28 of 30 genuine: a beacon that
        # moved away corroborates any telemetry story told
        # about it). Since v0.111.0 the moved verdict
        # blocks the mean leg, so this seed is inconclusive
        # and the cell reads 23 of 30; see
        # test_rewalk_mean_gate.
        result, rewalk = outcome(1, "drift45", "moved-away")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "moved")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -5.31, places=2)

    def test_refutation_survives_every_variant(self):
        # The stopped bias under the worst geometry — D
        # moved away, mean -5.31 dB, seed 1 — is still
        # refuted, because refutation rests on the reports
        # predicting 0.16 dB, not on the RSSI level: 29 of
        # 30 there, 29-30 in every variant measured. The
        # asymmetry is the finding: geometry can manufacture
        # or destroy a confirmation, it cannot touch a
        # refutation.
        result, rewalk = outcome(1, "stopped", "moved-away")
        self.assertEqual(result.outcome, "refuted")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 0.16, places=2)
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -5.31, places=2)


if __name__ == "__main__":
    unittest.main()
