"""Residual-vs-distance gate on the re-walk mean leg (v0.112.0).

v0.111.0 gated the confirmation's mean-residual leg on the
re-walk not reading ``moved``, and left 40 of 60
moved-away drifting-bias fakes standing — the ones whose
verdict is ``uncertain``, ``noisy`` or ``healthy``. This
version measured the evidence underneath that verdict:
the correlation, over the re-walk's long history, between
the residual and the device's distance from the beacon's
calibrated position. A beacon displaced away from the
ward reads weakest near its calibrated corner and recovers
with distance, so its residual climbs with distance; a
draining battery loses the same dB at every distance.
The correlation is not zero on a genuine drain — the
reference geometry writes a position pattern into every
residual, so genuine mean-leg re-walks median 0.36 — but
the fakes median 0.60, and gating the mean leg at 0.6
(distance explaining at least a third of the residual
variance) removes 35 of 103 drifting-bias confirmations
across the canonical, offset-away, jitter, noise-4,
moved-away and moved-toward variants, seeds 1-60
(moved-away 40 to 14, canonical 17 to 16), at a cost of
5 of 389 genuine (canonical 74 to 73 of 120), holding
out of sample (seeds 31-60: 13 fakes removed, 3 genuine
lost). Like the moved gate it only turns confirmations
inconclusive, so zero new fakes by construction; the
sag-verdict leg and refutation are untouched. The short
window's correlation, the slope in dB per metre, the
near-minus-far quartile difference and the plane R^2
were measured alongside and rejected — each punishes the
genuine cell harder at any threshold removing as many
fakes. These tests pin the shipped gate and the
seed-level evidence for its price and its limit.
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
                   telemetry=2.0, correlation=None):
    return DriftClassification(
        id="D", floor=0, verdict=verdict,
        mean_residual_db=mean, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=telemetry,
        residual_distance_correlation=correlation)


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


class DistanceGateRuleTest(unittest.TestCase):

    def test_distance_pattern_does_not_corroborate_by_mean(self):
        # Strong telemetry and a deep mean, but the residual
        # climbs with distance from the calibrated position
        # (correlation 0.72): inconclusive, with the
        # distance pattern named — a displaced beacon reads
        # that way without draining. The same numbers at a
        # genuine drain's correlation (0.46), or with no
        # correlation carried at all (an older
        # classification), still confirm.
        result = confirm_battery_sag(
            classification(),
            classification(verdict="uncertain", mean=-4.64,
                           telemetry=1.95, correlation=0.72))
        self.assertEqual(result.outcome, "inconclusive")
        self.assertIn("distance", result.reason)
        result = confirm_battery_sag(
            classification(),
            classification(verdict="uncertain", mean=-4.64,
                           telemetry=1.95, correlation=0.46))
        self.assertEqual(result.outcome, "confirmed")
        result = confirm_battery_sag(
            classification(),
            classification(verdict="uncertain", mean=-4.64,
                           telemetry=1.95, correlation=None))
        self.assertEqual(result.outcome, "confirmed")

    def test_gate_never_touches_refutation_or_sag_verdict(self):
        # Flat reports on a distance-patterned re-walk still
        # refute (refutation rests on the reports), and the
        # sag-verdict leg is not the mean leg: it is
        # unchanged by construction.
        result = confirm_battery_sag(
            classification(),
            classification(verdict="uncertain", mean=-4.64,
                           telemetry=0.16, correlation=0.72))
        self.assertEqual(result.outcome, "refuted")
        result = confirm_battery_sag(
            classification(),
            classification(verdict="battery-sag", mean=0.3,
                           telemetry=1.96, correlation=0.72))
        self.assertEqual(result.outcome, "confirmed")

    def test_correlation_is_carried_in_dict_form(self):
        carried = classification(correlation=0.72).to_dict()
        self.assertEqual(
            carried["residual_distance_correlation"], 0.72)
        carried = classification().to_dict()
        self.assertIsNone(
            carried["residual_distance_correlation"])


class DistanceGateMeasuredTest(unittest.TestCase):

    def test_moved_away_fake_no_longer_confirms(self):
        # Seed 22 drifting-bias step with D moved away:
        # verdict uncertain (the moved gate of v0.111.0
        # never sees it), mean -4.64 dB, 1.95 dB predicted,
        # residual-distance correlation 0.72 — confirmed
        # through the mean leg before this version,
        # inconclusive now. Over seeds 1-60 that cell falls
        # from 40 of 60 confirmed to 14.
        result, rewalk = outcome(22, "drift45", "moved-away")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "uncertain")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -4.64, places=2)
        self.assertAlmostEqual(
            rewalk.residual_distance_correlation, 0.72,
            places=2)

    def test_genuine_distance_pattern_is_the_price(self):
        # The cost, seed 49 genuine drain at charge 0.36 on
        # the canonical loop: verdict noisy, mean -2.87 dB,
        # correlation 0.61 — a real drain whose reference
        # pattern runs past the gate, now inconclusive.
        # Canonical genuine confirmations fall 74 to 73 of
        # 120 over seeds 1-60, against the moved-away
        # fake's 40 to 14.
        result, rewalk = outcome(49, "genuine36", "canonical")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "noisy")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -2.87, places=2)
        self.assertAlmostEqual(
            rewalk.residual_distance_correlation, 0.61,
            places=2)

    def test_canonical_fake_survives_the_gate(self):
        # The limit on the canonical loop, seed 18
        # drifting-bias step (the fake v0.111.0 pinned
        # passing every spread cap): verdict healthy, mean
        # -1.73 dB, correlation 0.46 — a step on the
        # calibrated spot has no distance pattern to gate
        # on, and still confirmed under this gate. The
        # canonical fake cell only falls 17 to 16 of 60;
        # this gate is for the displaced beacon, not the
        # step. Since v0.114.0 the peer-excess gate stops
        # this seed instead (excess 2.39 dB, under 3.0): a
        # step is not spread past its peers either.
        result, rewalk = outcome(18, "drift45", "canonical")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.39, places=2)
        self.assertEqual(rewalk.verdict, "healthy")
        self.assertAlmostEqual(
            rewalk.residual_distance_correlation, 0.46,
            places=2)

    def test_moved_away_fake_just_under_the_gate(self):
        # The other limit, seed 3 drifting-bias step with D
        # moved away: verdict noisy, mean -4.62 dB,
        # correlation 0.59, just under the gate — still
        # confirmed. Fourteen of the sixty moved-away
        # fakes remain, so the procedural guidance stands:
        # a confirmation from a ward whose beacon may have
        # moved is still no confirmation at all.
        result, rewalk = outcome(3, "drift45", "moved-away")
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "noisy")
        self.assertAlmostEqual(
            rewalk.residual_distance_correlation, 0.59,
            places=2)


if __name__ == "__main__":
    unittest.main()
