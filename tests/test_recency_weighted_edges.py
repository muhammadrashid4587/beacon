"""Recency-weighted telemetry edges, measured and rejected (v0.108.0).

v0.106.0 measured what sparse reporting costs: at stride 8 the
first/last five reports sit well inside the walk, so a genuine
drain's predicted loss shrinks from 2.77 dB mean to 1.51 and
only 16 of 30 re-walks clear the 1.5 dB confirmation gate. The
candidate fix was to weight each edge toward its outer end —
linearly by report order (5,4,3,2,1 / 1,2,3,4,5), or by
sequence distance from the edge (exp(-distance/tau), tau 8 or
16 steps, reading the v0.106.0 stamps). It recovers the sparse
genuine cell (stride-8 charge-0.36: 16/30 past the gate
uniform, 30/30 under every weighting; charge-0.60 at stride 8:
0/30 uniform, 23/30 at tau 8). It also amplifies every
monotonic reported decline by the same mechanism, and the
canonical fakes sit close enough to the gate to cross it: the
still-drifting-bias re-walk (bias -0.65 saturating from 0.20,
dense, seeds 1-30) predicts 0.82-1.35 dB uniform and crosses
1.5 on 2 of 30 under linear weights, and out of sample
(seeds 31-60) seed 59 crosses even at tau 16 (1.498 uniform,
1.533 weighted). A sparse lying reporter crosses too: bias
drifting -0.45 from 0.85 at stride 8 predicts 0.97 dB mean
uniform (0/30 past the gate) and 1.53 at tau 8 (19/30). At the
classifier level the dense confounder verdicts do not move
(their predicted loss already clears the gate), but the
sparse ones do, through the consistent-fall cap as much as
the gate: tau 16 at stride 4 takes a 2 dB step under a -0.45
drifting bias from 1 to 4 fake sags of 30 and a 3 dB step
from 9 to 13, and at stride 8 a 3 dB step under a -0.65 bias
from 15 to 18 — the larger predicted loss loosens the cap
the step's fall must fit under. Gating the weighting to
sparse reports only would spare the dense cells by
construction but is a discontinuity fitted to the canonical
drift size — a -0.50 drift at stride 8 crosses on 47 of 60
seeds at tau 16 against 0 uniform, and the stride-8
classifier fakes above are sparse already. So no weighting
ships: the uniform edge means stay, the canonical tallies are
unchanged by construction, and sparse reporting's cost stays
visible on the classification (report count and span) rather
than corrected by a statistic that cannot tell a drain's
decline from a bias's. These tests pin the measurement: the
recovery that was on offer, and the fakes that priced it out.
"""

import math
import random
import unittest

from beacon import (BatteryModel, BatteryTelemetry, DriftMonitor,
                    confirm_battery_sag)
from beacon.drift import DriftClassification
from beacon import PositioningEngine
from beacon.simulate import simulate_walk
from beacon.sweep import build_steps, default_beacons, walk_path
from beacon.tracking import LiveTracker


def weighted_loss(reports, kind):
    """Predicted loss under a candidate edge weighting.

    ``reports`` is ``(seq, level)`` pairs; the shipped monitor
    reads the uniform mean of the first/last five, which is
    ``kind="uniform"`` here. The other kinds are the rejected
    candidates, computed in the test so the rejection stays
    pinned without shipping the weighting.
    """
    if len(reports) < 10:
        return None
    first, last = reports[:5], reports[-5:]
    if kind == "uniform":
        start_w = end_w = [1.0] * 5
    elif kind == "linear":
        start_w = [5, 4, 3, 2, 1]
        end_w = [1, 2, 3, 4, 5]
    elif kind.startswith("tau"):
        tau = float(kind[3:])
        start_w = [math.exp(-(seq - first[0][0]) / tau)
                   for seq, _ in first]
        end_w = [math.exp(-(last[-1][0] - seq) / tau)
                 for seq, _ in last]
    else:
        raise ValueError(kind)
    start = (sum(w * level for w, (_, level)
                 in zip(start_w, first)) / sum(start_w))
    end = (sum(w * level for w, (_, level)
               in zip(end_w, last)) / sum(end_w))
    return 6.0 * ((1.0 - end) ** 2 - (1.0 - start) ** 2)


def reports_for_levels(levels, seed, stride=1):
    rng = random.Random(seed + 3000)
    telemetry = BatteryTelemetry()
    reports = []
    for i, level in enumerate(levels):
        if level is None or level <= 0.05:
            continue
        reported = telemetry.report(
            max(0.0, min(1.0, level)), rng)
        if reported is not None and i % stride == 0:
            reports.append((i + 1, reported))
    return reports


def prior():
    return DriftClassification(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-2.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=2.0)


def classification(telemetry, count=10, first_seq=1, last_seq=73):
    return DriftClassification(
        id="D", floor=0, verdict="uncertain",
        mean_residual_db=-3.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=telemetry,
        battery_report_count=count,
        battery_report_first_seq=first_seq,
        battery_report_last_seq=last_seq)


class RecencyWeightedEdgesTest(unittest.TestCase):
    def test_weighting_recovers_sparse_genuine_drain(self):
        # Seed 1, charge 0.36 two-loop re-walk at stride 8:
        # uniform edges predict 1.56 dB (the v0.106.0 pin);
        # every weighting pushes the prediction well past the
        # 1.5 dB gate, toward the dense 2.98 dB. The recovery
        # is real — it is the price below that rejects it.
        steps = simulate_walk(
            walk_path(2), default_beacons(), noise_db=2.0,
            seed=501,
            batteries={"D": BatteryModel(
                initial=0.36, drain_rate_per_hour=0.12)},
            step_seconds=120)
        levels = [step.get("battery", {}).get("D")
                  for step in steps]
        reports = reports_for_levels(levels, 1, stride=8)
        self.assertEqual(len(reports), 10)
        self.assertAlmostEqual(
            weighted_loss(reports, "uniform"), 1.56, places=2)
        self.assertAlmostEqual(
            weighted_loss(reports, "linear"), 1.96, places=2)
        self.assertAlmostEqual(
            weighted_loss(reports, "tau16"), 2.10, places=2)
        # The shipped monitor still reads the uniform value.
        monitor = DriftMonitor(default_beacons())
        for seq, level in reports:
            monitor.observe_battery({"D": level}, seq=seq)
        self.assertAlmostEqual(
            monitor.battery_telemetry_loss_db("D"),
            weighted_loss(reports, "uniform"), places=9)

    def test_linear_weights_cross_gate_on_drifting_bias(self):
        # Seed 1 of the still-drifting-bias re-walk: uniform
        # edges predict 1.35 dB, inside the middle band, so
        # the telemetry leg stays in the middle band; linear
        # weights predict 1.53 dB, past the gate the
        # classifier's relaxed mean and consistent-fall band
        # also read. Two of the 30 canonical seeds cross this
        # way. (On the re-walk itself the v0.107.0 span guard
        # also stands in front of this cell — its reports
        # saturate and stop at step 19 — so the crossing
        # bites first on the classifier route, and on any
        # re-walk whose lying reports persist past the span,
        # as the sparse cell below does.)
        levels = [max(0.0, 0.20 - 0.65 * i / 79)
                  for i in range(80)]
        reports = reports_for_levels(levels, 1)
        uniform = weighted_loss(reports, "uniform")
        linear = weighted_loss(reports, "linear")
        self.assertAlmostEqual(uniform, 1.35, places=2)
        self.assertAlmostEqual(linear, 1.53, places=2)
        self.assertLess(uniform, 1.5)
        self.assertGreaterEqual(linear, 1.5)

    def test_gentlest_weighting_crosses_out_of_sample(self):
        # Tau 16 keeps the canonical drifting-bias cell under
        # the gate in sample (max 1.39 dB, seeds 1-30), but
        # seed 59 out of sample sits at 1.498 dB uniform and
        # the weighting alone carries it over: the margin is
        # the noise draw, not a separation.
        levels = [max(0.0, 0.20 - 0.65 * i / 79)
                  for i in range(80)]
        reports = reports_for_levels(levels, 59)
        self.assertLess(weighted_loss(reports, "uniform"), 1.5)
        self.assertAlmostEqual(
            weighted_loss(reports, "uniform"), 1.50, places=2)
        self.assertGreaterEqual(
            weighted_loss(reports, "tau16"), 1.5)

    def test_sparse_lying_reporter_crosses_at_tau8(self):
        # Bias drifting -0.45 from 0.85, reporting every
        # eighth step, seed 1: uniform edges predict 1.00 dB
        # (0 of 30 canonical seeds past the gate); tau-8
        # weights predict 1.58 dB (19 of 30 past it). Sparse
        # weighting does not distinguish the sparse drain
        # above from this sparse lie.
        levels = [0.85 - 0.45 * i / 79 for i in range(80)]
        reports = reports_for_levels(levels, 1, stride=8)
        self.assertAlmostEqual(
            weighted_loss(reports, "uniform"), 1.00, places=2)
        self.assertAlmostEqual(
            weighted_loss(reports, "tau8"), 1.58, places=2)
        self.assertLess(
            weighted_loss(reports, "tau16"), 1.5)
        # Its span (steps 1-73) clears the v0.107.0 guard, so
        # with a step's mean residual corroborating, tau-8
        # weights would confirm the fake where uniform edges
        # leave it inconclusive.
        self.assertEqual(
            confirm_battery_sag(
                prior(),
                classification(
                    weighted_loss(reports, "uniform"))).outcome,
            "inconclusive")
        self.assertEqual(
            confirm_battery_sag(
                prior(),
                classification(
                    weighted_loss(reports, "tau8"))).outcome,
            "confirmed")

    def test_tau16_loosens_cap_into_a_sparse_fake_sag(self):
        # Seed 19, 3 dB step halfway, bias drifting -0.65,
        # reports every eighth step: uniform edges predict
        # 1.81 dB — past the gate already, but the observed
        # fall exceeds the prediction, so the consistent-fall
        # cap keeps the verdict healthy. Tau-16 weights
        # predict 2.48 dB, the fall now fits under the story,
        # and the same walk reads battery-sag: a new fake
        # verdict, one of three this cell gains (15 to 18).
        class WeightedMonitor(DriftMonitor):
            def battery_telemetry_loss_db(self, beacon_id):
                return weighted_loss(
                    self.battery_reports(beacon_id), "tau16")

        def verdict(monitor_cls):
            steps = build_steps(19, 2, "healthy")
            rng = random.Random(19 + 2000)
            telemetry = BatteryTelemetry()
            reports = []
            for i in range(len(steps)):
                biased = 0.85 - 0.65 * i / (len(steps) - 1)
                reported = telemetry.report(
                    max(0.0, biased), rng)
                reports.append(
                    {"D": reported}
                    if reported is not None and i % 8 == 0
                    else None)
            for step in steps[len(steps) // 2:]:
                step["rssi"]["D"] -= 3.0
            beacons = default_beacons()
            monitor = monitor_cls(beacons)
            tracker = LiveTracker(
                PositioningEngine(beacons),
                drift_monitor=monitor)
            for i, step in enumerate(steps):
                tracker.feed(step["rssi"], float(i),
                             battery=reports[i])
            return monitor.classify("D")

        uniform = verdict(DriftMonitor)
        self.assertEqual(uniform.verdict, "healthy")
        self.assertAlmostEqual(
            uniform.battery_telemetry_loss_db, 1.81, places=2)
        weighted = verdict(WeightedMonitor)
        self.assertEqual(weighted.verdict, "battery-sag")
        self.assertAlmostEqual(
            weighted.battery_telemetry_loss_db, 2.48, places=2)


if __name__ == "__main__":
    unittest.main()
