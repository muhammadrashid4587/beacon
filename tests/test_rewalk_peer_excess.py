"""Peer-excess spread gate on re-walk corroboration (v0.114.0).

The moved gate (v0.111.0) and the distance gate (v0.112.0)
both read the mean-residual leg; a fake whose re-walk reads
``battery-sag`` itself corroborated through the sag leg
untouched — 33 of the 69 drifting-bias confirmations across
the measured variants. This version measured a statistic
neither leg had: the beacon's detrended residual spread
against its peers on the same walk, carried on every
classification as ``peer_excess_spread_db`` — the quadrature
excess over the peer beacons' median detrended spread. A
dying radio is a noisy radio, so a drain carries spread its
peers do not; a step adds no noise, so its spread is only
the geometry pattern the reference writes into every
residual, and the peers measure that walk's own floor —
this device, this path — so the excess cancels what an
absolute spread floor cannot. It is the spread evidence
read in the opposite direction from the cap v0.111.0
rejected: not too spread to trust, but not spread enough
to be dying.

Measured behaviour (two-loop dense re-walks, seeds 1-60;
genuine is both charges combined, of 120; confirmed before
to after the gate, both legs gated at 3.0 dB):

| re-walk | genuine | drifting-bias fake |
|---|---|---|
| canonical | 73 to 69 | 16 to 6 |
| loop offset away | 96 to 90 | 23 to 5 |
| path jitter | 80 to 76 | 14 to 5 |
| 4 dB device noise | 21 to 21 | 2 to 2 |
| D moved away | 106 to 98 | 14 to 5 |

Across the variants the gate removes 46 of 69 fake
confirmations at a cost of 22 of 376 genuine, and it holds
out of sample: on seeds 31-60 it removes 26 fakes against
14 genuine (in sample, 20 against 8). The sag-verdict leg
alone falls 33 to 8. On the noisy-device variant it
removes nothing and costs nothing — the peer floor rises
with the device, which is the point of measuring the floor
instead of assuming it. At 2.5 dB the gate removes 23
fakes for 6 genuine and at 3.5 dB 54 for 48; 3.0 is where
the trade bends. The neighbouring forms separate worse:
the beacon's own detrended spread floored at 3.5 dB
removes 50 fakes but costs 30 genuine, the spread ratio
at 2.5 removes 37 for 54, and the plain difference at
2.0 dB removes 45 for 27 — the quadrature excess is the
only form whose genuine cost stays near twenty. Like the
other gates it only turns confirmations inconclusive,
never the reverse, so zero new fakes by construction;
refutation is untouched, and a classification carrying no
peer excess passes exactly as before. These tests pin the
shipped gate and the seed-level evidence for its price
and its limit.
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
                   telemetry=2.0, peer_excess=None):
    return DriftClassification(
        id="D", floor=0, verdict=verdict,
        mean_residual_db=mean, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=telemetry,
        peer_excess_spread_db=peer_excess)


_CACHE = {}


def run_rewalk(seed, scenario, variant="canonical"):
    key = (seed, scenario, variant)
    if key in _CACHE:
        return _CACHE[key]
    path = walk_path(2)
    beacons_sim = default_beacons()
    if variant == "moved-away":
        beacons_sim = [Beacon(b.id, -3.0, 15.0)
                       if b.id == "D" else b
                       for b in beacons_sim]
    if scenario.startswith("genuine"):
        charge = 0.60 if scenario == "genuine60" else 0.36
        steps = simulate_walk(
            path, beacons_sim, noise_db=2.0, seed=seed + 500,
            batteries={"D": BatteryModel(
                initial=charge, drain_rate_per_hour=0.12)},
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


def outcome(seed, scenario, variant="canonical"):
    rewalk = run_rewalk(seed, scenario, variant)
    return confirm_battery_sag(classification(), rewalk), rewalk


class PeerExcessRuleTest(unittest.TestCase):

    def test_quiet_beacon_does_not_corroborate_by_either_leg(self):
        # Strong telemetry and a sag verdict — the leg no
        # earlier gate could reach — but the beacon is
        # spread only 0.92 dB past its peers: inconclusive,
        # with the peers named. The mean leg is gated the
        # same way. The same numbers at a dying radio's
        # excess (4.93 dB), or with no peer excess carried
        # at all (an older classification), still confirm.
        result = confirm_battery_sag(
            classification(),
            classification(peer_excess=0.92))
        self.assertEqual(result.outcome, "inconclusive")
        self.assertIn("peers", result.reason)
        result = confirm_battery_sag(
            classification(),
            classification(verdict="healthy", mean=-1.73,
                           peer_excess=2.39))
        self.assertEqual(result.outcome, "inconclusive")
        result = confirm_battery_sag(
            classification(),
            classification(peer_excess=4.93))
        self.assertEqual(result.outcome, "confirmed")
        result = confirm_battery_sag(
            classification(), classification())
        self.assertEqual(result.outcome, "confirmed")

    def test_gate_never_touches_refutation(self):
        # Flat reports on a quiet re-walk still refute:
        # refutation rests on the reports, not the spread.
        result = confirm_battery_sag(
            classification(),
            classification(verdict="healthy", mean=-1.73,
                           telemetry=0.16, peer_excess=0.92))
        self.assertEqual(result.outcome, "refuted")

    def test_peer_excess_is_carried_in_dict_form(self):
        carried = classification(peer_excess=0.92).to_dict()
        self.assertEqual(carried["peer_excess_spread_db"], 0.92)
        carried = classification().to_dict()
        self.assertIsNone(carried["peer_excess_spread_db"])


class PeerExcessMeasuredTest(unittest.TestCase):

    def test_sag_leg_fake_no_longer_confirms(self):
        # Seed 5 drifting-bias step, canonical loop: the
        # re-walk reads battery-sag at a mean of -1.48 dB
        # predicting 1.87 dB — confirmed through the sag
        # leg under every earlier gate, the fake the
        # third-loop ratchet kept. Its peer-excess spread
        # is 0.92 dB: the step carries no noise of its
        # own, so it is inconclusive now. Over seeds 1-60
        # the canonical fake cell falls 16 to 6.
        result, rewalk = outcome(5, "drift45")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 0.92, places=2)

    def test_quiet_genuine_drain_is_the_price(self):
        # The cost, seed 33 genuine drain at charge 0.60:
        # battery-sag at a mean of -0.86 dB predicting
        # 1.95 dB, but its detrended spread does not
        # exceed its peers' at all (excess 0.0 dB), so it
        # lands inconclusive. Canonical genuine
        # confirmations fall 73 to 69 of 120 over seeds
        # 1-60, against the fake's 16 to 6.
        result, rewalk = outcome(33, "genuine60")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 0.0, places=2)

    def test_noisy_fake_survives_the_gate(self):
        # The limit, seed 7 drifting-bias step: battery-sag
        # at a mean of +0.08 dB, peer excess 3.99 dB — this
        # step's corner pattern spreads well past its
        # peers, and it still confirms. Six of the sixteen
        # canonical fakes remain, so the procedural
        # guidance stands alongside the gate.
        result, rewalk = outcome(7, "drift45")
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.99, places=2)

    def test_moved_away_sag_fake_just_over_the_gate(self):
        # The other limit, seed 13 drifting-bias step with
        # D moved away: battery-sag at -7.57 dB, distance
        # correlation 0.80, peer excess 3.06 dB, just over
        # the gate — still confirmed, the fake neither the
        # distance gate (mean leg only) nor this one
        # reaches. The moved-away fake cell falls 14 to 5
        # of 60; a confirmation from a ward whose beacon
        # may have moved is still no confirmation at all.
        result, rewalk = outcome(13, "drift45", "moved-away")
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.06, places=2)


if __name__ == "__main__":
    unittest.main()
