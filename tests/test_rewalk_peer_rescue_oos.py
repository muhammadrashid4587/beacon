"""2.5 dB peer-blocked rescue, out of sample (v0.116.0).

v0.115.0 left one tempting number unshipped: on seeds
1-60, lowering the three-loop peer-excess threshold to
2.5 dB for walks the 3.0 dB gate alone blocked at two
loops would have rescued 14 genuine confirmations
against the same 6 fakes the standard read-at-three
rescued — five extra genuine, no extra fakes. It was
recorded and not shipped because the threshold was
fitted on the measurement itself. This version ran the
identical measurement on fresh seeds 61-120 (canonical /
offset-away / jitter / noise-4 / moved-away variants,
genuine drains at charge 0.60 and 0.36 and the
drifting-bias fake, two loops against three on the same
walks). The in-sample counts replicate exactly under
this harness (blocked 22 genuine / 46 fake, standard
rescue 9 / 6, 2.5 dB rescue 14 / 6), so the fresh
numbers are the same measurement, not a new one. No
classifier code moved; the rescue is rejected.

Out of sample the trade inverts. The peer gate alone
blocks 22 genuine and 49 fake walks at two loops.
Reading everyone at three loops under the shipped
3.0 dB gate rescues 13 of the genuine and 3 of the
fakes. Lowering the threshold to 2.5 dB for the blocked
walks rescues 14 genuine and 9 fakes: one extra genuine
confirmation bought with six extra fake ones. As a
policy on the whole read-at-three cell it moves genuine
453 to 454 of 600 and fakes 28 to 34 of 300. The five
extra genuine rescues in sample were the threshold
fitting the seeds: four of the five were late drains
whose excess sat frozen in the 2.5-3.0 dB band because
the beacon was already dark, and out of sample that
band holds one such genuine walk (seed 110 below)
against six fakes whose excess grew into it. Split by
charge, the standard rescue is again all early drains
(13 of 14 peer-blocked charge-0.60 walks, 0 of 8
charge-0.36), and the 2.5 dB band adds nothing there at
all — its one genuine rescue is the dark late drain.

Across both seed ranges the picture is the same:
blocked 44 genuine / 95 fake, standard rescue 22 / 9,
2.5 dB rescue 28 / 15 — six extra genuine for six
extra fakes, a trade no confirmation gate in this
series has ever taken, and one that breaks the
zero-new-fakes construction besides. The 3.0 dB gate
stands at both lengths, and v0.115.0's guidance stands
with it: a peer-blocked early drain is worth the third
loop, read for everyone; a peer-blocked late drain is
dark already, and no threshold rescues it — check the
beacon.
"""

import dataclasses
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
    key = (seed, scenario, loops, variant)
    if key in _CACHE:
        return _CACHE[key]
    base = walk_path(loops)
    if variant == "offset-away":
        path = [(x + 1.5, y - 1.0) for x, y in base]
    elif variant == "jitter":
        rng = random.Random(seed + 7000)
        path = [(x + rng.gauss(0, 0.75), y + rng.gauss(0, 0.75))
                for x, y in base]
    else:
        path = base
    beacons_sim = default_beacons()
    if variant == "moved-away":
        beacons_sim = [Beacon(b.id, -3.0, 15.0)
                       if b.id == "D" else b
                       for b in beacons_sim]
    noise = 4.0 if variant == "noise-4" else 2.0
    if scenario.startswith("genuine"):
        charge = 0.60 if scenario == "genuine60" else 0.36
        steps = simulate_walk(
            path, beacons_sim, noise_db=noise, seed=seed + 500,
            batteries={"D": BatteryModel(
                initial=charge, drain_rate_per_hour=0.12)},
            step_seconds=120)
        levels = [s.get("battery", {}).get("D")
                  for s in steps]
    else:  # drift45: 3 dB step, bias still drifting
        steps = simulate_walk(
            path, beacons_sim, noise_db=noise, seed=seed + 500)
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


def ungated_outcome(rewalk):
    """The outcome with the peer gate removed entirely."""
    return confirm_battery_sag(
        classification(),
        dataclasses.replace(rewalk,
                            peer_excess_spread_db=None)).outcome


def rescue_outcome(rewalk):
    """The outcome under a 2.5 dB peer threshold.

    Masking the excess on a walk at or past 2.5 dB is
    exactly that threshold: every other leg is read
    unchanged, and a walk under 2.5 dB keeps its excess
    and stays under the shipped gate.
    """
    if (rewalk.peer_excess_spread_db is not None
            and rewalk.peer_excess_spread_db >= 2.5):
        rewalk = dataclasses.replace(
            rewalk, peer_excess_spread_db=None)
    return confirm_battery_sag(
        classification(), rewalk).outcome


class PeerRescueOutOfSampleTest(unittest.TestCase):

    def test_standard_rescue_is_the_early_drain(self):
        # Seed 61 genuine drain at charge 0.60, canonical:
        # peer-blocked at two loops (excess 2.00 dB, would
        # have confirmed ungated), confirmed at three with
        # the excess grown to 4.05 dB. Thirteen of the 14
        # peer-blocked early drains on fresh seeds rescue
        # this way under the shipped gate; the 2.5 dB band
        # adds none of them.
        result, rewalk = outcome(61, "genuine60", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(ungated_outcome(rewalk), "confirmed")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.00, places=2)
        result, rewalk = outcome(61, "genuine60", 3)
        self.assertEqual(result.outcome, "confirmed")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 4.05, places=2)

    def test_only_extra_genuine_rescue_is_dark(self):
        # The whole genuine gain out of sample, seed 110
        # drain at charge 0.36, canonical: peer-blocked at
        # two loops (excess 2.72 dB), still inconclusive
        # at three with the excess frozen at 2.63 dB and
        # the telemetry prediction unchanged at 2.80 dB —
        # the beacon is dark, so nothing grows. A 2.5 dB
        # threshold would confirm it. It is the only such
        # genuine walk in 600; in sample there were five.
        result, rewalk = outcome(110, "genuine36", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(ungated_outcome(rewalk), "confirmed")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.72, places=2)
        result, rewalk = outcome(110, "genuine36", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rescue_outcome(rewalk), "confirmed")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.63, places=2)

    def test_extra_fake_rescues_outnumber_it(self):
        # The price, two of the six: seed 65 drifting-bias
        # step with D moved away (excess 2.51 dB at two
        # loops, 2.92 at three) and seed 68 on the
        # offset-away loop (2.12 to 2.57 dB). Both are
        # peer-blocked at two, inconclusive at three under
        # the shipped gate, and confirmed under 2.5 dB —
        # indistinguishable from the seed 110 genuine
        # rescue by every number the gate reads. Six such
        # fakes against one genuine is why no 2.5 dB
        # threshold ships.
        for seed, variant, ex2, ex3 in [
                (65, "moved-away", 2.51, 2.92),
                (68, "offset-away", 2.12, 2.57)]:
            result, rewalk = outcome(seed, "drift45", 2, variant)
            self.assertEqual(result.outcome, "inconclusive")
            self.assertEqual(
                ungated_outcome(rewalk), "confirmed")
            self.assertAlmostEqual(
                rewalk.peer_excess_spread_db, ex2, places=2)
            result, rewalk = outcome(seed, "drift45", 3, variant)
            self.assertEqual(result.outcome, "inconclusive")
            self.assertEqual(
                rescue_outcome(rewalk), "confirmed")
            self.assertAlmostEqual(
                rewalk.peer_excess_spread_db, ex3, places=2)


if __name__ == "__main__":
    unittest.main()
