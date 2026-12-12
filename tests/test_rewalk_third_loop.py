"""Third loop on an inconclusive re-walk, measured (v0.113.0).

v0.109.0 ended with the guidance to spend a third loop only
on an inconclusive verdict. This version measured that
protocol against its alternative — walk three loops and read
the outcome there for everyone — over dense re-walks, seeds
1-60, on the canonical loop and the offset-away, jitter and
moved-away variants. No classifier code moved; what ships is
the measured protocol, pinned by tests, and it reverses the
v0.109.0 guidance.

Extending only the inconclusive re-walks is a one-way
ratchet. It keeps every two-loop confirmation and adds the
inconclusive walks the third loop turns, so across the four
variants it takes genuine confirmations from 355 of 480 to
445 — and drifting-bias fakes from 67 of 240 to 114. Reading
everyone at three loops instead takes genuine to 431 and
leaves fakes at 67, exactly the two-loop tally: the third
loop newly confirms 47 inconclusive fakes and just as many
two-loop fake confirmations fall back to inconclusive on
the longer history, and only the read-everyone protocol
collects both halves of that. On the canonical loop alone
the fake cell reads 16 of 60 at two loops, 24 under
extend-only-inconclusive and 12 read at three, against
genuine (both charges, of 120) 73, 105 and 101. The
telemetry leg does not separate them — its median prediction
grows for both (genuine charge 0.60: 2.02 to 3.51 dB;
drifting bias: 1.92 to 3.84) — the RSSI corroboration does:
the genuine re-walk's own ``battery-sag`` verdicts go from
20 of 60 to 47, the fake's stay at 10 while its ``healthy``
verdicts go from 33 to 42. A step stops corroborating on a
longer history; a drain starts. Refutation and the
saturating bias are untouched by either protocol (stopped
bias refuted 59 of 60 at two loops, 60 at three; the -0.65
saturating bias confirms 0 of 60 either way), and the
charge-0.36 drain, dark inside the second loop, gains
almost nothing from the third under either (48 to 50
extend-only, 49 read at three).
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

    The three-loop walk is the two-loop walk continued: same
    seed, same noise draws and reports for the first eighty
    steps, so the transition between the outcomes is the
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
    else:
        steps = simulate_walk(
            path, beacons_sim, noise_db=2.0, seed=seed + 500)
        for s in steps:
            s["rssi"]["D"] -= 3.0
        if scenario == "stopped":
            levels = [0.20] * len(steps)
        elif scenario == "drift45":
            levels = [max(0.0, 0.85 - 0.45 * i / 79)
                      for i in range(len(steps))]
        else:  # drift65: saturates against zero
            levels = [max(0.0, 0.20 - 0.65 * i / 79)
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


class ThirdLoopProtocolTest(unittest.TestCase):

    def test_third_loop_recovers_the_inconclusive_drain(self):
        # The recovery both protocols collect, seed 2
        # genuine drain at charge 0.60: two loops predict
        # 1.95 dB but the re-walk reads noisy at a mean of
        # -0.93 dB, inconclusive; the third loop reads
        # battery-sag at -4.96 dB predicting 3.62, confirmed.
        # Over seeds 1-60 that transition happens on 30 of
        # the 35 inconclusive genuine re-walks at this
        # charge, taking the cell from 25 of 60 confirmed to
        # 55 extend-only and 52 read at three.
        result, rewalk = outcome(2, "genuine60", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "noisy")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 1.95, places=2)
        result, rewalk = outcome(2, "genuine60", 3)
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -4.96, places=2)
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 3.62, places=2)

    def test_extend_only_keeps_a_fake_the_third_loop_drops(self):
        # The ratchet, seed 5 drifting-bias step: confirmed
        # at two loops through the sag verdict (mean -1.48
        # dB, 1.87 dB predicted), so extend-only-inconclusive
        # stops there and acts on it; read at three loops
        # the same walk reads healthy at -1.22 dB and lands
        # inconclusive despite predicting 3.73 dB, because
        # the step's RSSI stops corroborating on the longer
        # history. Twelve of the sixteen canonical fake
        # confirmations fall back that way, exactly
        # offsetting the eight inconclusive fakes the third
        # loop newly confirms — which is why reading
        # everyone at three leaves the fake cell at 12 of 60
        # while extend-only raises it to 24. Since v0.114.0
        # the two-loop read is inconclusive already: the
        # step's peer-excess spread is 0.92 dB, nowhere near
        # a dying radio's, so the ratchet never gets this
        # confirmation to keep.
        result, rewalk = outcome(5, "drift45", 2)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 0.92, places=2)
        self.assertEqual(rewalk.verdict, "battery-sag")
        result, rewalk = outcome(5, "drift45", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "healthy")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, -1.22, places=2)
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 3.73, places=2)

    def test_third_loop_grows_the_lie_too(self):
        # The other half, seed 6 drifting-bias step:
        # inconclusive at two loops (noisy, mean -1.24 dB),
        # confirmed at three through the sag verdict
        # predicting 3.88 dB. The third loop grows the
        # lie's evidence exactly as it grows the drain's
        # (v0.109.0); what saves the read-everyone protocol
        # is not that this stops happening but that the
        # fallbacks above happen just as often, and only a
        # protocol that re-reads its confirmations collects
        # them. Since v0.114.0 this seed stays inconclusive
        # at three loops too, its peer-excess spread 2.98 dB
        # just under the 3.0 dB gate.
        result, rewalk = outcome(6, "drift45", 2)
        self.assertEqual(result.outcome, "inconclusive")
        result, rewalk = outcome(6, "drift45", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertAlmostEqual(
            rewalk.peer_excess_spread_db, 2.98, places=2)
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.battery_telemetry_loss_db, 3.88, places=2)

    def test_reading_at_three_costs_a_genuine_confirmation(self):
        # The price, seed 1 genuine drain at charge 0.60:
        # confirmed at two loops (battery-sag, mean -1.76
        # dB, 2.16 dB predicted), inconclusive at three
        # (noisy, mean +0.30 dB against 3.39 dB predicted).
        # Three of the twenty-five canonical genuine
        # confirmations at this charge fall back that way
        # (one more at charge 0.36), against twelve of
        # sixteen fakes — a two-loop confirmation is
        # provisional either way, and the protocol choice is
        # whether the fakes' fallbacks are collected too.
        result, rewalk = outcome(1, "genuine60", 2)
        self.assertEqual(result.outcome, "confirmed")
        result, rewalk = outcome(1, "genuine60", 3)
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "noisy")
        self.assertAlmostEqual(
            rewalk.mean_residual_db, 0.30, places=2)

    def test_moved_away_fake_falls_back_at_three_loops(self):
        # The ratchet under the worst geometry, seed 13
        # drifting-bias step with D moved away: confirmed
        # at two loops through the sag verdict at a mean of
        # -7.57 dB — the v0.112.0 distance gate reads 0.80
        # here but gates only the mean leg, so the sag leg
        # carries it — and inconclusive at three, healthy
        # at -3.21 dB with the distance correlation 0.63
        # blocking the mean leg. Across the offset-away,
        # jitter and moved-away variants the fake cell
        # reads 51 of 180 at two loops, 90 extend-only and
        # 55 read at three.
        result, rewalk = outcome(13, "drift45", 2, "moved-away")
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(rewalk.verdict, "battery-sag")
        self.assertAlmostEqual(
            rewalk.residual_distance_correlation, 0.80,
            places=2)
        result, rewalk = outcome(13, "drift45", 3, "moved-away")
        self.assertEqual(result.outcome, "inconclusive")
        self.assertEqual(rewalk.verdict, "healthy")
        self.assertAlmostEqual(
            rewalk.residual_distance_correlation, 0.63,
            places=2)

    def test_refutation_and_saturating_bias_untouched(self):
        # Neither protocol moves the cells that rest on the
        # reports. Seed 5 stopped bias — the same RSSI walk
        # as the fake above, flat reports — is inconclusive
        # at two loops only because the re-walk reads sag
        # against them, and refuted at three when it reads
        # healthy (59 of 60 refuted at two loops, 60 at
        # three, none confirmed either way). Seed 1
        # saturating -0.65 bias predicts 1.35 dB at both
        # lengths — its reports stop inside the first loop,
        # span 1-19 — and confirms on none of sixty seeds
        # under either protocol.
        result, rewalk = outcome(5, "stopped", 2)
        self.assertEqual(result.outcome, "inconclusive")
        result, rewalk = outcome(5, "stopped", 3)
        self.assertEqual(result.outcome, "refuted")
        for loops in (2, 3):
            result, rewalk = outcome(1, "drift65", loops)
            self.assertEqual(result.outcome, "inconclusive")
            self.assertAlmostEqual(
                rewalk.battery_telemetry_loss_db, 1.35,
                places=2)
            self.assertEqual(rewalk.battery_report_last_seq, 19)


if __name__ == "__main__":
    unittest.main()
