"""Peer-excess growth across the third loop, measured (v0.115.0).

v0.114.0 gated corroboration on the peer-excess spread at
two loops and cost 22 of 376 genuine confirmations. The
obvious follow-up: a dying radio gets noisier as its charge
falls, so its excess should grow into the third loop while
a step's stays flat — growth might rescue the gate's
genuine cost, or a growth requirement might remove the
fakes that remain. This version measured both, two loops
against three on the same walks (the three-loop walk is
the two-loop walk continued), seeds 1-60, canonical /
offset-away / jitter / noise-4 / moved-away variants,
genuine drains at charge 0.60 and 0.36 and the
drifting-bias fake, all under the v0.114.0 peer gate. No
classifier code moved; what ships is the measurement,
pinned by tests, and both growth ideas are rejected.

The excess does not grow. Across the variants the genuine
median excess goes 4.81 dB at two loops to 4.63 at three
(median change -0.15 dB, only 206 of 600 walks grow) and
the fake's 2.63 to 2.23 (median change -0.26, 114 of 300
grow). Split by charge the story is clearer: the early
drain (0.60) barely grows (median change +0.05, 154 of
300) and the late drain (0.36) shrinks (-0.19, 52 of 300)
because the beacon is dark inside the second loop and
only its peers keep walking, so the floor moves under a
frozen spread. A growth gate is therefore backwards:
requiring any growth at all on a three-loop confirmation
removes 281 of 445 genuine confirmations against 11 of
27 fakes, and even tolerating a 1 dB fall removes 61
genuine for 4 fakes. The level separates; the change
does not.

What the third loop does under the peer gate is the
v0.113.0 protocol result, sharpened. Reading everyone at
three loops takes genuine confirmations from 354 of 600
to 445 and fakes from 23 of 300 to 27; extending only
the inconclusive re-walks takes genuine to 469 and fakes
to 47 — the ratchet still keeps the two-loop fakes the
longer history would have dropped (20 of the 23 fall back
when re-read), so read-at-three-or-not-at-all stands.
On the canonical loop alone: genuine (both charges, of
120) 69 at two loops, 99 read at three, 103 extend-only;
the fake 6, 6 and 11.

The peer gate's own cost is partly recoverable by time,
not by growth as a statistic. Of the walks the peer gate
alone blocked at two loops (would have confirmed ungated),
22 genuine and 46 fake, reading at three confirms 9
genuine and 6 fakes. All 9 genuine rescues are early
drains — 9 of the 10 peer-blocked charge-0.60 walks,
whose excess grows a median 1.79 dB as the charge falls
into the noisy band — while none of the 12 peer-blocked
late drains is rescued, because a dark beacon's excess
cannot grow. Lowering the three-loop peer threshold to
2.5 dB for peer-blocked walks would rescue 14 genuine
against the same 6 fakes on these seeds, but that is a
threshold fitted on the measurement itself and a new
confirmation path, which breaks the zero-new-fakes
construction every gate since v0.111.0 has kept; it is
recorded here and not shipped. The guidance the
measurement supports: a peer-blocked early drain is worth
the third loop, read for everyone; a peer-blocked late
drain will not be rescued by walking, so check the
beacon.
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


_CACHE = {}


def run_rewalk(seed, scenario, loops, variant="canonical"):
    """A fresh monitor on a dense ``loops``-loop re-walk.

    The three-loop walk is the two-loop walk continued:
    same seed, same noise draws and reports for the first
    eighty steps, so any change in the peer excess is the
    third loop's doing and nothing else's.
    """
    key = (seed, scenario, loops, variant)
    if key in _CACHE:
        return _CACHE[key]
    path = walk_path(loops)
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


def outcome(seed, scenario, loops, variant="canonical"):
    rewalk = run_rewalk(seed, scenario, loops, variant)
    return confirm_battery_sag(classification(), rewalk), rewalk


class PeerGrowthMeasuredTest(unittest.TestCase):

    def test_quiet_early_drain_grows_past_the_gate(self):
        # The rescue, seed 33 genuine drain at charge 0.60:
        # the peer gate's pinned price at two loops (excess
        # 0.0 dB, inconclusive) reads battery-sag at three
        # with an excess of 4.48 dB and confirms — the
        # charge has fallen into the noisy band. Nine of
        # the ten peer-blocked early drains across the
        # variants are rescued this way; the growth is
        # real exactly where the gate cost something.
        result, rewalk = outcome(33, "genuine60", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 0.0, places=2)
        result, rewalk = outcome(33, "genuine60", 3)
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 4.48, places=2)

    def test_dark_late_drain_cannot_grow(self):
        # The limit, seed 33 genuine drain at charge 0.36:
        # peer-blocked at two loops (excess 2.63 dB) and
        # still inconclusive at three with the excess
        # unchanged at 2.63 — the beacon is dark inside
        # the second loop, so only its peers walk the
        # third and there is no new spread to measure.
        # None of the 12 peer-blocked late drains across
        # the variants is rescued; walking longer is not
        # the remedy for this cell, checking the beacon is.
        result, rewalk = outcome(33, "genuine36", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.63, places=2)
        result, rewalk = outcome(33, "genuine36", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.63, places=2)

    def test_fake_excess_grows_past_the_gate_too(self):
        # Growth is not corroboration, seed 5 drifting-bias
        # step: peer-blocked at two loops (excess 0.92 dB),
        # its excess grows to 3.89 dB at three, past the
        # gate — but the re-walk reads healthy at a mean
        # of -1.22 dB and stays inconclusive. The step's
        # corner pattern spreads on the longer history
        # just as a drain's noise does; what saves the
        # read-at-three protocol is that the RSSI stops
        # corroborating, not that the excess stays flat.
        result, rewalk = outcome(5, "drift45", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 0.92, places=2)
        result, rewalk = outcome(5, "drift45", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "healthy")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.89, places=2)

    def test_peer_blocked_fake_is_rescued_too(self):
        # The price of the rescue, seed 18 drifting-bias
        # step: peer-blocked at two loops (excess 2.39 dB,
        # healthy at -1.73 dB), confirmed at three through
        # the sag verdict with the excess grown to 3.63.
        # Six of the 46 peer-blocked fakes across the
        # variants are rescued against 9 of 22 genuine —
        # which is why the third loop is read for everyone
        # (fake cell 23 of 300 to 27) and never extended
        # onto the inconclusive walks alone (to 47).
        result, rewalk = outcome(18, "drift45", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.39, places=2)
        result, rewalk = outcome(18, "drift45", 3)
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.63, places=2)

    def test_growth_does_not_save_a_falling_confirmation(self):
        # Seed 1 genuine drain at charge 0.60: confirmed at
        # two loops, inconclusive at three (noisy, mean
        # +0.30 dB) even though its excess grows 3.56 to
        # 3.85 dB. And the seed 7 fake confirms at both
        # lengths while its excess falls 3.99 to 3.85. The
        # change in excess tracks neither outcome — a
        # growth requirement on three-loop confirmations
        # would remove 281 of 445 genuine against 11 of
        # 27 fakes across the variants, so none ships.
        result, rewalk = outcome(1, "genuine60", 2)
        self.assertEqual(result.outcome, "confirmed")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.56, places=2)
        result, rewalk = outcome(1, "genuine60", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.85, places=2)
        result, rewalk = outcome(7, "drift45", 3)
        self.assertEqual(result.outcome, "confirmed")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 3.85, places=2)


if __name__ == "__main__":
    unittest.main()
