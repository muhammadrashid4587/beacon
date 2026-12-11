"""Battery telemetry as drift evidence (v0.100.0-v0.104.0).

The raw route's mean gate stays at -1.5 dB on pair evidence
alone (v0.98.0/v0.99.0: in the [-1.5, -1.0) band steps
outnumber drains three to one and no pair statistic separates
them). Reported battery levels are the evidence the pairs do
not carry: when the reported decline predicts at least 1.5 dB
of RSSI loss increase under the battery model, the raw route
reads its mean gate at -1.0 dB. These tests pin the reporting
model, the predicted-loss conversion, and the band seeds on
both sides — genuine sags telemetry recovers, steps it does
not fake, and the 0.12-per-hour sag it honestly does not reach.
"""

import random
import unittest

from beacon import BatteryTelemetry, DriftMonitor
from beacon.sweep import build_steps, build_telemetry, run_walk
from beacon.tracking import LiveTracker
from beacon.engine import PositioningEngine
from beacon.sweep import default_beacons


class BatteryTelemetryReportTest(unittest.TestCase):
    def test_report_is_quantised_and_clamped(self):
        telemetry = BatteryTelemetry(noise=0.0, quantum=0.01)
        rng = random.Random(1)
        self.assertEqual(telemetry.report(0.876, rng), 0.88)
        self.assertEqual(telemetry.report(1.0, rng), 1.0)
        self.assertEqual(telemetry.report(0.0, rng), 0.0)

    def test_dropout_reports_nothing(self):
        telemetry = BatteryTelemetry(dropout=0.999)
        rng = random.Random(1)
        reports = [telemetry.report(0.5, rng) for _ in range(50)]
        self.assertIn(None, reports)

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            BatteryTelemetry(noise=-0.01)
        with self.assertRaises(ValueError):
            BatteryTelemetry(quantum=0.0)
        with self.assertRaises(ValueError):
            BatteryTelemetry(dropout=1.0)
        with self.assertRaises(ValueError):
            BatteryTelemetry().report(1.5, random.Random(1))


class PredictedLossTest(unittest.TestCase):
    def _monitor(self, reports):
        monitor = DriftMonitor(default_beacons())
        for level in reports:
            monitor.observe_battery({"D": level})
        return monitor

    def test_no_comparison_below_ten_reports(self):
        monitor = self._monitor([0.9] * 9)
        self.assertIsNone(monitor.battery_telemetry_loss_db("D"))

    def test_predicted_loss_uses_square_of_charge_used(self):
        # 1.00 -> 0.21 predicts 6 * 0.79^2 = 3.74 dB; the same
        # 0.13 fall from 0.40 predicts only about 1.0 dB, because
        # the loss accelerates as the cell empties.
        monitor = self._monitor([1.0] * 5 + [0.21] * 5)
        self.assertAlmostEqual(
            monitor.battery_telemetry_loss_db("D"), 3.7446, places=3)
        monitor = self._monitor([0.40] * 5 + [0.27] * 5)
        self.assertAlmostEqual(
            monitor.battery_telemetry_loss_db("D"), 1.035, places=2)

    def test_constant_bias_cancels(self):
        # A beacon that always reports 0.2 low shows the same
        # predicted increase as an unbiased one with the same
        # true start and end levels shifted by the bias only
        # through the square — a flat report predicts nothing.
        monitor = self._monitor([0.65] * 20)
        self.assertAlmostEqual(
            monitor.battery_telemetry_loss_db("D"), 0.0)

    def test_unknown_beacon_ignored_and_bad_level_rejected(self):
        monitor = DriftMonitor(default_beacons())
        monitor.observe_battery({"Z": 0.5})  # ignored, no raise
        with self.assertRaises(ValueError):
            monitor.observe_battery({"D": 1.2})
        with self.assertRaises(ValueError):
            monitor.battery_telemetry_loss_db("Z")

    def test_reset_forgets_reports(self):
        monitor = self._monitor([1.0] * 5 + [0.2] * 5)
        self.assertIsNotNone(monitor.battery_telemetry_loss_db("D"))
        monitor.reset()
        self.assertIsNone(monitor.battery_telemetry_loss_db("D"))

    def test_true_battery_in_step_is_not_telemetry(self):
        # The simulator's "battery" entry is ground truth; feed()
        # must not credit the classifier with it. Only explicit
        # "battery_reports" count.
        monitor = DriftMonitor(default_beacons())
        step = {"true": (2.0, 2.0),
                "rssi": {"A": -60.0, "B": -70.0, "C": -80.0,
                         "D": -70.0},
                "battery": {"D": 0.2}}
        for _ in range(12):
            monitor.feed(step)
        self.assertIsNone(monitor.battery_telemetry_loss_db("D"))
        step = dict(step, battery_reports={"D": 0.2})
        for _ in range(12):
            monitor.feed(step)
        self.assertIsNotNone(monitor.battery_telemetry_loss_db("D"))


class TelemetryBandTest(unittest.TestCase):
    """The v0.99.0 band seeds, with and without telemetry."""

    def test_band_sags_recovered_with_telemetry(self):
        # Seed 37 (two loops) and seed 12 (three loops) sit in
        # the mean-gate band: noisy/healthy on pair evidence,
        # battery-sag once the reported decline — predicting
        # well over 1.5 dB of loss — is fed.
        for seed, loops in [(37, 2), (12, 3)]:
            plain = run_walk(seed, loops, "slow-sag")
            self.assertNotEqual(plain.verdict_d, "battery-sag",
                                (seed, loops))
            walk = run_walk(seed, loops, "slow-sag",
                            telemetry=BatteryTelemetry())
            self.assertEqual(walk.verdict_d, "battery-sag",
                             (seed, loops))

    def test_surviving_sag_below_telemetry_gate_stays_missed(self):
        # Seed 189's 0.12-per-hour sag predicts only ~1.3 dB of
        # loss increase over three loops — under the 1.5 dB
        # telemetry gate — so it still reads noisy. Pinned as
        # the honest limit, not tuned away.
        walk = run_walk(189, 3, "slow-sag-0.12",
                        telemetry=BatteryTelemetry())
        self.assertEqual(walk.verdict_d, "noisy")

    def test_surviving_sag_recovered_on_longer_walk(self):
        # The same seed on five loops: the reported decline now
        # predicts ~3.7 dB of loss increase, past the gate, and
        # telemetry opens the raw route past its restart guard
        # (the post-restart history has long outgrown the
        # window, which used to close the route however strong
        # the reports were). Without telemetry the same walk
        # still reads noisy — the guard alone decides it.
        plain = run_walk(189, 5, "slow-sag-0.12")
        self.assertEqual(plain.verdict_d, "noisy")
        walk = run_walk(189, 5, "slow-sag-0.12",
                        telemetry=BatteryTelemetry())
        self.assertEqual(walk.verdict_d, "battery-sag")

    def test_long_walk_step_not_faked_with_normal_telemetry(self):
        # A step change on a five-loop walk, battery reporting a
        # normal drain throughout: predicted loss ~0, so the raw
        # route stays shut past the guard exactly as it did
        # before telemetry could open it.
        walk = run_walk(7, 5, "quiet",
                        telemetry=BatteryTelemetry())
        self.assertNotEqual(walk.verdict_d, "battery-sag")

    def test_step_in_band_not_faked_with_normal_telemetry(self):
        # The v0.99.0 step examples (3 dB mid-walk seed 3, 4 dB
        # a third in seed 51, 4 dB two thirds in seed 59, all
        # two loops) with a normally-draining battery reporting
        # throughout: predicted loss near zero, gate stays shut.
        for seed, size_db, fraction in [(3, 3.0, 0.5),
                                        (51, 4.0, 1 / 3),
                                        (59, 4.0, 2 / 3)]:
            steps = build_steps(seed, 2, "healthy")
            start = int(len(steps) * fraction)
            for step in steps[start:]:
                step["rssi"]["D"] -= size_db
            reports = build_telemetry(seed, 2, "quiet",
                                      BatteryTelemetry())
            beacons = default_beacons()
            monitor = DriftMonitor(beacons)
            tracker = LiveTracker(PositioningEngine(beacons),
                                  drift_monitor=monitor)
            for i, step in enumerate(steps):
                tracker.feed(step["rssi"], float(i),
                             battery=reports[i])
            verdict = {c.id: c.verdict
                       for c in tracker.drift_classifications()}
            self.assertNotEqual(verdict["D"], "battery-sag",
                                (seed, size_db, fraction))
            loss = monitor.battery_telemetry_loss_db("D")
            self.assertIsNotNone(loss)
            self.assertLess(loss, 0.1)

    def test_consistent_fall_band_recovers_sags(self):
        # Seed 22 (0.12/hr, five loops) and seed 12 (0.12/hr,
        # four loops) sit in the consistent-fall band: strong
        # telemetry, a long mean weaker than the reference but
        # not past the relaxed -1.0 dB gate (the restart
        # absorbed part of the decline), and a raw fall no
        # larger than the loss the reports predict. Both read
        # noisy before v0.102.0; the band recovers them. Seed
        # 19's mean reads positive against the reference, so
        # the sign gate still keeps it out — pinned as the
        # band's edge, not tuned away.
        for seed, loops in [(22, 5), (12, 4)]:
            walk = run_walk(seed, loops, "slow-sag-0.12",
                            telemetry=BatteryTelemetry())
            self.assertEqual(walk.verdict_d, "battery-sag",
                             (seed, loops))
        walk = run_walk(19, 5, "slow-sag-0.12",
                        telemetry=BatteryTelemetry())
        self.assertEqual(walk.verdict_d, "noisy")

    def _bias_walk_verdict(self, seed, step_db, drift,
                           noisy=False):
        # A step change halfway through a two-loop walk, with
        # a reporting bias drifting down over the walk so the
        # reported decline predicts ~1.9 dB of loss the RSSI
        # never wrote — the lying-telemetry confounder.
        steps = build_steps(seed, 2,
                            "noisy" if noisy else "healthy")
        rng = random.Random(seed + 2000)
        telemetry = BatteryTelemetry()
        reports = []
        for i in range(len(steps)):
            biased = 0.85 - drift * i / (len(steps) - 1)
            reported = telemetry.report(max(0.0, biased), rng)
            reports.append({"D": reported}
                           if reported is not None else None)
        for step in steps[len(steps) // 2:]:
            step["rssi"]["D"] -= step_db
        beacons = default_beacons()
        monitor = DriftMonitor(beacons)
        tracker = LiveTracker(PositioningEngine(beacons),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i),
                         battery=reports[i])
        return monitor.classify("D")

    def test_consistency_cap_blocks_unexplained_step(self):
        # A 3 dB step with a drifting reporting bias (seed 9):
        # the mean sits in the consistent-fall band and raw
        # reads pass their bars, but every passing fall
        # exceeds the ~1.9 dB the reports predict — the step
        # is larger than the telemetry story, so the cap
        # keeps it out. A 2 dB step on seed 11 is blocked the
        # same way, and with no step at all (seed 4) or only
        # extra noise (seed 6) the sign gate and cap together
        # add no fake sag.
        for seed, step_db in [(9, 3.0), (11, 2.0), (4, 0.0)]:
            result = self._bias_walk_verdict(seed, step_db, 0.45)
            self.assertNotEqual(result.verdict, "battery-sag",
                                (seed, step_db))
            self.assertGreaterEqual(
                result.battery_telemetry_loss_db, 1.5)
        result = self._bias_walk_verdict(6, 0.0, 0.45,
                                         noisy=True)
        self.assertEqual(result.verdict, "noisy")

    def test_no_spread_or_late_second_check_in_band(self):
        # v0.103.0 measured a second consistency check inside
        # the consistent-fall band — spread growth at least
        # 0 dB, or a late decline past -1.0 dB, the existing
        # long/short-route conventions — and rejected it.
        # Seed 25's five-loop 0.12-per-hour sag fires through
        # the band while its long-history spread shrinks
        # (-0.77 dB) and its late decline reads +3.12 dB:
        # either check would veto a genuine drain. Seed 10's
        # 2 dB step with a drifting reporting bias fires
        # through the band too, with spread growth +3.33 dB:
        # the spread check would wave the fake through. The
        # band therefore carries no second check, and both
        # verdicts stand exactly as v0.102.0 left them.
        steps = build_steps(25, 5, "slow-sag-0.12")
        reports = build_telemetry(25, 5, "slow-sag-0.12",
                                  BatteryTelemetry())
        beacons = default_beacons()
        monitor = DriftMonitor(beacons)
        tracker = LiveTracker(PositioningEngine(beacons),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i),
                         battery=reports[i])
        genuine = monitor.classify("D")
        self.assertEqual(genuine.verdict, "battery-sag")
        self.assertIn("telemetry accounts", genuine.reason)
        self.assertLess(genuine.spread_growth_db, 0.0)
        self.assertGreater(genuine.late_decline_db, -1.0)
        fake = self._bias_walk_verdict(10, 2.0, 0.45)
        self.assertEqual(fake.verdict, "battery-sag")
        self.assertIn("telemetry accounts", fake.reason)
        self.assertGreaterEqual(fake.spread_growth_db, 0.0)

    def test_no_timing_alignment_check_in_band(self):
        # v0.104.0 measured timing alignment inside the
        # consistent-fall band — whether the observed fall
        # is spread across the walk like the predicted loss
        # or concentrated in one quarter transition like a
        # step — and rejected it. Seed 33's four-loop
        # 0.12-per-hour sag fires through the band with one
        # quarter transition carrying 1.41x its total
        # measured fall: a majority-share veto kills a
        # genuine drain (it keeps only 6 of 42 genuine band
        # walks). Seed 17's 3 dB step with a -0.65 drifting
        # bias fires through the band with a maximum quarter
        # share of 0.55, smoother in time than most drains.
        # The band therefore carries no timing check, and
        # both verdicts stand exactly as v0.102.0 left them.
        steps = build_steps(33, 4, "slow-sag-0.12")
        reports = build_telemetry(33, 4, "slow-sag-0.12",
                                  BatteryTelemetry())
        beacons = default_beacons()
        monitor = DriftMonitor(beacons)
        tracker = LiveTracker(PositioningEngine(beacons),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i),
                         battery=reports[i])
        genuine = monitor.classify("D")
        self.assertEqual(genuine.verdict, "battery-sag")
        self.assertIn("telemetry accounts", genuine.reason)
        fake = self._bias_walk_verdict(17, 3.0, 0.65)
        self.assertEqual(fake.verdict, "battery-sag")
        self.assertIn("telemetry accounts", fake.reason)

    def test_classification_carries_predicted_loss(self):
        steps = build_steps(37, 2, "slow-sag")
        reports = build_telemetry(37, 2, "slow-sag",
                                  BatteryTelemetry())
        beacons = default_beacons()
        monitor = DriftMonitor(beacons)
        tracker = LiveTracker(PositioningEngine(beacons),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i), battery=reports[i])
        result = monitor.classify("D")
        self.assertEqual(result.verdict, "battery-sag")
        self.assertGreaterEqual(result.battery_telemetry_loss_db,
                                1.5)
        self.assertIn("reported battery decline", result.reason)
        self.assertEqual(
            result.to_dict()["battery_telemetry_loss_db"],
            result.battery_telemetry_loss_db)


if __name__ == "__main__":
    unittest.main()
