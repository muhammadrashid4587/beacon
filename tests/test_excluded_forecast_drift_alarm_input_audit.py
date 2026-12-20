"""ExcludedBeacon/ForecastFlag/DriftAlarm audit (beacon 0.155.0).

LivePosition was audited in v0.154.0, but the nested result
types it carries validated nothing themselves: an excluded
beacon with an empty id or reason, a forecast flag claiming
``never`` in 3 hours (or a milestone in nan hours under a
made-up status), and a drift alarm with a nan residual over
zero samples all constructed. The three constructors now
validate the whole input first and raise ValueError, and
normalise numbers to float. A flag's consistency is the loose
kind ``forecast_flags`` emits as a track runs: the status is
the plan-time status, so elapsed time flooring the horizons
at zero does not rewrite it, and a milestone floored at zero
need not win the tie it now sits in.
"""

import math
import unittest

from beacon import (BatteryModel, Beacon, DriftAlarm, DriftMonitor,
                    ExcludedBeacon, ForecastFlag, forecast_flags,
                    plan_deployment)
from beacon.simulate import rectangular_walk, simulate_walk

BAD_TEXT = (7, None, ["A"], ("A",), b"A", True)
BAD_HOURS = (True, False, "3", None, [3.0], {"h": 3.0}, 10 ** 400)
BAD_RESIDUALS = (True, False, "8.5", None, [8.5], math.nan,
                 math.inf, -math.inf, 10 ** 400)
BAD_SAMPLES = (True, False, 20.0, "20", None, [20], math.nan)


def _flag(**overrides):
    fields = dict(beacon_id="A", milestone="2 dB noise",
                  hours=13.0, status="ok", hours_to_dark=19.0,
                  hours_to_rssi_loss_db=14.0,
                  hours_to_extra_noise_db=13.0)
    fields.update(overrides)
    return ForecastFlag(**fields)


class ExcludedBeaconAuditTest(unittest.TestCase):
    def test_bad_id_and_reason_rejected(self):
        for bad in BAD_TEXT + ("",):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "excluded"):
                    ExcludedBeacon(bad, "dark")
                with self.assertRaisesRegex(ValueError, "excluded"):
                    ExcludedBeacon("D", bad)

    def test_whole_constructor_checked_before_emptiness(self):
        # A non-string reason beside an empty id names the
        # reason's type, not the empty id.
        with self.assertRaisesRegex(ValueError, "reason"):
            ExcludedBeacon("", 7)

    def test_normal_exclusion_unchanged(self):
        excluded = ExcludedBeacon(
            "D", "no reading for 12.0s (dark after 10.0s)")
        self.assertEqual(excluded.to_dict(), {
            "id": "D",
            "reason": "no reading for 12.0s (dark after 10.0s)"})


class ForecastFlagAuditTest(unittest.TestCase):
    def test_bad_text_fields_rejected(self):
        for bad in BAD_TEXT:
            with self.subTest(value=bad):
                for field in ("beacon_id", "milestone", "status"):
                    with self.assertRaisesRegex(ValueError, field):
                        _flag(**{field: bad})
        with self.assertRaisesRegex(ValueError, "beacon_id"):
            _flag(beacon_id="")

    def test_bad_hour_types_rejected_everywhere(self):
        for bad in BAD_HOURS:
            with self.subTest(value=bad):
                for field in ("hours", "hours_to_dark",
                              "hours_to_rssi_loss_db",
                              "hours_to_extra_noise_db"):
                    with self.assertRaisesRegex(ValueError, field):
                        _flag(**{field: bad})

    def test_bad_hour_ranges_rejected_everywhere(self):
        for bad in (math.nan, -1.0, -math.inf):
            with self.subTest(value=bad):
                for field in ("hours", "hours_to_dark",
                              "hours_to_rssi_loss_db",
                              "hours_to_extra_noise_db"):
                    with self.assertRaisesRegex(ValueError, field):
                        _flag(**{field: bad})

    def test_unknown_milestone_and_status_rejected(self):
        with self.assertRaisesRegex(ValueError, "milestone"):
            _flag(milestone="soon")
        with self.assertRaisesRegex(ValueError, "status"):
            _flag(status="fine")

    def test_whole_constructor_checked_before_ranges(self):
        # A non-string status beside a bad horizon type names
        # the status (field order in the type pass; nan hours
        # joined that pass in v0.171.0, so nan beside a
        # non-string status now names the hours — see
        # test_battery_telemetry_forecast_flag_input_audit.py);
        # a bad horizon type beside an unknown milestone names
        # the horizon.
        with self.assertRaisesRegex(ValueError, "status"):
            _flag(hours_to_dark="19", status=7)
        with self.assertRaisesRegex(
                ValueError, "hours_to_dark"):
            _flag(milestone="soon", hours_to_dark="19")

    def test_inconsistent_flags_rejected(self):
        cases = [
            # never, but a horizon is finite.
            dict(milestone="never", hours=13.0),
            # A real milestone, but every horizon is inf.
            dict(hours=math.inf, hours_to_dark=math.inf,
                 hours_to_rssi_loss_db=math.inf,
                 hours_to_extra_noise_db=math.inf),
            # hours is not the soonest horizon.
            dict(hours=14.0),
            dict(hours=12.0),
            # The named milestone is not the soonest.
            dict(milestone="dark"),
            dict(milestone="3 dB loss"),
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(
                        ValueError, "hours|milestone"):
                    _flag(**overrides)

    def test_normal_flags_unchanged(self):
        # Ints normalise to float; equality and hash follow.
        self.assertEqual(_flag(hours=13, hours_to_dark=19),
                         _flag())
        self.assertEqual(hash(_flag(hours=13)), hash(_flag()))
        never = _flag(milestone="never", hours=math.inf,
                      hours_to_dark=math.inf,
                      hours_to_rssi_loss_db=math.inf,
                      hours_to_extra_noise_db=math.inf)
        self.assertIsNone(never.to_dict()["hours"])
        # Elapsed time floored every horizon at zero: the
        # milestone no longer wins its tie and the plan-time
        # status no longer matches the horizons, exactly as
        # forecast_flags emits mid-track.
        elapsed = _flag(hours=0.0, hours_to_dark=0.0,
                        hours_to_rssi_loss_db=0.0,
                        hours_to_extra_noise_db=0.0)
        self.assertEqual(elapsed.milestone, "2 dB noise")
        self.assertEqual(elapsed.status, "ok")

    def test_forecast_flags_output_still_constructs(self):
        beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
                   Beacon("C", 20, 12), Beacon("D", 0, 12)]
        plan = plan_deployment(
            {b.id: BatteryModel(drain_rate_per_hour=0.05)
             for b in beacons})
        # A month of elapsed time floors every horizon at 0.
        flags = forecast_flags(plan, elapsed_s=30 * 24 * 3600.0)
        self.assertTrue(all(flag.hours == 0.0 for flag in flags))
        self.assertTrue(all(flag.status == "ok" for flag in flags))


class DriftAlarmAuditTest(unittest.TestCase):
    def test_bad_id_rejected(self):
        for bad in BAD_TEXT + ("",):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "id"):
                    DriftAlarm(bad, 8.5, 20)

    def test_bad_residual_rejected(self):
        for bad in BAD_RESIDUALS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "mean_residual_db"):
                    DriftAlarm("A", bad, 20)

    def test_bad_samples_rejected(self):
        for bad in BAD_SAMPLES:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "samples"):
                    DriftAlarm("A", 8.5, bad)
        for bad in (0, -1):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "samples must be at least 1"):
                    DriftAlarm("A", 8.5, bad)

    def test_whole_constructor_checked_before_ranges(self):
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            DriftAlarm("A", math.nan, 0)
        with self.assertRaisesRegex(ValueError, "samples"):
            DriftAlarm("", 8.5, "20")

    def test_normal_alarm_unchanged(self):
        # An int residual normalises; a small residual is a
        # status reading, not gated here.
        self.assertEqual(DriftAlarm("A", 8, 20),
                         DriftAlarm("A", 8.0, 20))
        self.assertEqual(DriftAlarm("A", 0.5, 1).samples, 1)
        self.assertEqual(
            DriftAlarm("C", -6.93, 20).to_dict(),
            {"id": "C", "mean_residual_db": -6.93,
             "samples": 20})

    def test_monitor_output_still_constructs(self):
        beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
                   Beacon("C", 20, 12), Beacon("D", 0, 12)]
        monitor = DriftMonitor(beacons)
        for step in simulate_walk(rectangular_walk(20, 12, 10),
                                  beacons, noise_db=2.0, seed=7):
            monitor.feed(step)
        status = monitor.status("A")
        self.assertIsInstance(status, DriftAlarm)
        self.assertGreaterEqual(status.samples, 1)


if __name__ == "__main__":
    unittest.main()
