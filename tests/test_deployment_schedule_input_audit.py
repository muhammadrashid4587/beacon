"""Deployment/schedule input audit (beacon 0.133.0).

The whole input is validated before any forecast, plan or swap
is produced, following the health/simulator audit (v0.132.0):
a nan loss threshold forecast nan hours, a bool level read as a
full cell, an empty ward planned as never dark, a nan-dark
hand-built forecast scheduled a swap due now for going dark,
and a bool lead time pulled every swap an hour earlier.
"""

import io
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime

from beacon import (BatteryModel, forecast_beacon, plan_deployment,
                    replacement_schedule)
from beacon.cli import main
from beacon.deployment import BeaconForecast, DeploymentPlan
from beacon.schedule import ReplacementSchedule, SwapEntry

NAN = math.nan
INF = math.inf


def _models(**overrides):
    models = {beacon_id: BatteryModel(drain_rate_per_hour=0.05)
              for beacon_id in ("A", "B", "C", "D")}
    models.update(overrides)
    return models


def _forecast(**overrides):
    fields = dict(
        beacon_id="A", level=1.0, drain_rate_per_hour=0.05,
        hours_to_dark=19.0, hours_to_rssi_loss_db=14.0,
        hours_to_extra_noise_db=13.0)
    fields.update(overrides)
    return BeaconForecast(**fields)


def _entry(**overrides):
    fields = dict(
        beacon_id="A", swap_by_hours=13.0, reason="2 dB noise",
        hours_to_dark=19.0, hours_to_rssi_loss_db=14.0,
        hours_to_extra_noise_db=13.0, status="ok")
    fields.update(overrides)
    return SwapEntry(**fields)


class ForecastBeaconAuditTest(unittest.TestCase):
    def test_bad_ids_rejected(self):
        for bad in ("", None, 7, True, b"A"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                forecast_beacon(bad, BatteryModel())

    def test_non_model_rejected_as_value_error(self):
        for bad in (None, {}, "model", 0.05):
            with self.assertRaises(ValueError, msg=repr(bad)):
                forecast_beacon("A", bad)

    def test_bad_levels_rejected(self):
        # A bool level read as a full cell; a string crashed with
        # TypeError; nan/inf were caught only by the range check.
        for bad in (True, False, "0.5", NAN, INF, -INF, -0.1, 1.1):
            with self.assertRaises(ValueError, msg=repr(bad)):
                forecast_beacon("A", BatteryModel(), level=bad)

    def test_bad_thresholds_rejected(self):
        # A nan loss threshold forecast nan hours to it, an inf
        # noise threshold forecast never, a bool read as 1 dB.
        for bad in (NAN, INF, -INF, True, "3", -1.0, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                forecast_beacon("A", BatteryModel(),
                                loss_threshold_db=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                forecast_beacon("A", BatteryModel(),
                                noise_threshold_db=bad)

    def test_zero_thresholds_still_forecast_now(self):
        forecast = forecast_beacon(
            "A", BatteryModel(), loss_threshold_db=0.0,
            noise_threshold_db=0.0)
        self.assertEqual(forecast.hours_to_rssi_loss_db, 0.0)
        self.assertEqual(forecast.hours_to_extra_noise_db, 0.0)
        self.assertEqual(forecast.status, "degrading")

    def test_already_past_threshold_is_exactly_zero(self):
        # Loss at level 0.2 is 6 * 0.8**2 = 3.84 dB exactly at
        # the threshold: 0 hours, not a float residue, and the
        # degrading status agrees with the horizon.
        forecast = forecast_beacon(
            "A", BatteryModel(initial=0.2), level=0.2,
            loss_threshold_db=3.84)
        self.assertEqual(forecast.hours_to_rssi_loss_db, 0.0)
        self.assertEqual(forecast.status, "degrading")


class BeaconForecastAuditTest(unittest.TestCase):
    def test_hand_built_inconsistent_forecasts_rejected(self):
        bad = [
            dict(beacon_id=""), dict(beacon_id=7),
            dict(level=2.0), dict(level=True), dict(level=NAN),
            dict(drain_rate_per_hour=-0.05),
            dict(drain_rate_per_hour=NAN),
            dict(hours_to_dark=NAN), dict(hours_to_dark=-1.0),
            dict(hours_to_dark=True), dict(hours_to_dark="19"),
            dict(hours_to_rssi_loss_db=NAN),
            dict(hours_to_extra_noise_db=-INF),
            dict(loss_threshold_db=NAN),
            dict(noise_threshold_db=INF),
            dict(status="bogus"), dict(status=None),
            # Status must agree with the horizons.
            dict(hours_to_dark=0.0, hours_to_rssi_loss_db=0.0,
                 hours_to_extra_noise_db=0.0, status="ok"),
            dict(hours_to_rssi_loss_db=0.0, status="ok"),
            dict(status="dark"), dict(status="degrading"),
            # A finite milestone cannot fall after the dark.
            dict(hours_to_dark=10.0),
            # No drain: each milestone is now or never.
            dict(drain_rate_per_hour=0.0),
        ]
        for overrides in bad:
            with self.assertRaises(ValueError, msg=repr(overrides)):
                _forecast(**overrides)

    def test_never_and_dark_forecasts_still_build(self):
        never = _forecast(drain_rate_per_hour=0.0,
                          hours_to_dark=INF,
                          hours_to_rssi_loss_db=INF,
                          hours_to_extra_noise_db=INF)
        self.assertEqual(never.status, "ok")
        # Dark with a loss threshold it never crossed: the loss
        # horizon stays inf past the dark.
        dark = _forecast(level=0.04, hours_to_dark=0.0,
                         hours_to_rssi_loss_db=INF,
                         hours_to_extra_noise_db=0.0,
                         status="dark")
        self.assertEqual(dark.status, "dark")


class PlanDeploymentAuditTest(unittest.TestCase):
    def test_bad_models_rejected(self):
        for bad in (None, {}, [], [("A", BatteryModel())], "A"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                plan_deployment(bad)
        for bad in ({7: BatteryModel()}, {"": BatteryModel()},
                    {"A": None}, {"A": {}}, {"A": 0.05}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                plan_deployment(bad)

    def test_bad_levels_rejected_whole(self):
        # One bad level rejects the whole ward, wherever it sits.
        for levels in ([("A", 0.5)], "A=0.5", {"Z": 0.5},
                       {7: 0.5}, {"A": None}, {"B": NAN},
                       {"D": True}, {"C": "0.5"}, {"A": INF},
                       {"A": 1.1}):
            with self.assertRaises(ValueError, msg=repr(levels)):
                plan_deployment(_models(), levels=levels)

    def test_level_above_own_initial_rejected(self):
        models = _models(B=BatteryModel(initial=0.5))
        with self.assertRaises(ValueError):
            plan_deployment(models, levels={"B": 0.8})

    def test_bad_thresholds_rejected_before_forecasting(self):
        for bad in (NAN, INF, True, "3", -1.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                plan_deployment(_models(), loss_threshold_db=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                plan_deployment(_models(), noise_threshold_db=bad)

    def test_empty_levels_and_partial_levels_still_plan(self):
        self.assertEqual(
            len(plan_deployment(_models(), levels={}).forecasts), 4)
        plan = plan_deployment(_models(), levels={"D": 0.2})
        self.assertEqual(plan.forecasts[0].beacon_id, "D")

    def test_hours_until_fewer_than_needs_an_int(self):
        plan = plan_deployment(_models())
        for bad in (True, 2.5, NAN, "3", None, 0, -1):
            with self.assertRaises(ValueError, msg=repr(bad)):
                plan.hours_until_fewer_than(bad)
        # More beacons than the ward has: already below, 0.
        self.assertEqual(plan.hours_until_fewer_than(5), 0.0)


class DeploymentPlanAuditTest(unittest.TestCase):
    def test_hand_built_inconsistent_plans_rejected(self):
        soon = _forecast(beacon_id="B", hours_to_dark=9.0,
                         hours_to_rssi_loss_db=8.0,
                         hours_to_extra_noise_db=7.0)
        late = _forecast()
        bad = [
            ((), INF), ((late, late), 19.0),   # duplicate id
            ((late, soon), 19.0),              # not soonest first
            ((soon, late), 999.0),             # made-up earliest
            ((soon, late), NAN), ((soon, late), True),
            ("AB", 19.0), ((soon, "B"), 9.0), (None, INF),
        ]
        for forecasts, earliest in bad:
            with self.assertRaises(
                    ValueError, msg=repr((forecasts, earliest))):
                DeploymentPlan(forecasts=forecasts,
                               earliest_dark_hours=earliest)

    def test_list_forecasts_normalised_to_tuple(self):
        plan = DeploymentPlan(forecasts=[_forecast()],
                              earliest_dark_hours=19.0)
        self.assertIsInstance(plan.forecasts, tuple)


class ReplacementScheduleAuditTest(unittest.TestCase):
    def test_non_plan_rejected_as_value_error(self):
        for bad in (None, {}, [], "plan"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                replacement_schedule(bad)

    def test_bad_lead_time_rejected(self):
        # A bool lead pulled every swap an hour earlier; a string
        # crashed with TypeError.
        plan = plan_deployment(_models())
        for bad in (True, "2", NAN, INF, -INF, -1.0, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                replacement_schedule(plan, lead_time_hours=bad)

    def test_schedule_unchanged_for_valid_input(self):
        schedule = replacement_schedule(
            plan_deployment(_models(), levels={"D": 0.2}),
            lead_time_hours=2.0)
        # D now; A, B, C fresh and equal, in ward order.
        self.assertEqual(
            [e.beacon_id for e in schedule.entries],
            ["D", "A", "B", "C"])
        # Below three lit only when a second beacon goes dark.
        self.assertAlmostEqual(schedule.ward_deadline_hours, 19.0)


class SwapEntryAuditTest(unittest.TestCase):
    def test_hand_built_inconsistent_entries_rejected(self):
        bad = [
            dict(beacon_id=""), dict(swap_by_hours=NAN),
            dict(swap_by_hours=-1.0), dict(swap_by_hours=True),
            dict(reason="bogus"), dict(reason=None),
            dict(status="bogus"),
            # Reason must be the soonest milestone.
            dict(reason="dark"), dict(reason="3 dB loss"),
            dict(reason="never"),
            # Swap cannot fall after its milestone.
            dict(swap_by_hours=14.0), dict(swap_by_hours=INF),
            # Status must agree with the horizons.
            dict(hours_to_dark=0.0, hours_to_rssi_loss_db=0.0,
                 hours_to_extra_noise_db=0.0, swap_by_hours=0.0,
                 reason="dark", status="ok"),
            dict(hours_to_rssi_loss_db=0.0, swap_by_hours=0.0,
                 reason="3 dB loss", status="ok"),
        ]
        for overrides in bad:
            with self.assertRaises(ValueError, msg=repr(overrides)):
                _entry(**overrides)

    def test_tie_reasons_and_never_still_build(self):
        # Dark wins a tie, then loss over noise.
        dark = _entry(swap_by_hours=0.0, reason="dark",
                      hours_to_dark=0.0, hours_to_rssi_loss_db=0.0,
                      hours_to_extra_noise_db=0.0, status="dark")
        self.assertEqual(dark.reason, "dark")
        loss = _entry(swap_by_hours=1.0, reason="3 dB loss",
                      hours_to_rssi_loss_db=5.0,
                      hours_to_extra_noise_db=5.0)
        self.assertEqual(loss.reason, "3 dB loss")
        never = _entry(swap_by_hours=INF, reason="never",
                       hours_to_dark=INF,
                       hours_to_rssi_loss_db=INF,
                       hours_to_extra_noise_db=INF)
        self.assertIsNone(never.due_at("not read"))

    def test_due_at_needs_a_datetime(self):
        entry = _entry()
        for bad in ("tomorrow", date(2026, 12, 18), 0, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                entry.due_at(bad)
        now = datetime(2026, 12, 18, 12, 0, 0)
        self.assertEqual(entry.due_at(now).day, 19)

    def test_due_at_overflow_is_value_error(self):
        entry = _entry(swap_by_hours=1e12,
                       hours_to_dark=1e12,
                       hours_to_rssi_loss_db=1e12,
                       hours_to_extra_noise_db=1e12,
                       reason="dark")
        with self.assertRaises(ValueError):
            entry.due_at(datetime(2026, 12, 18))


class ReplacementScheduleObjectAuditTest(unittest.TestCase):
    def test_hand_built_inconsistent_schedules_rejected(self):
        soon = _entry(beacon_id="B", swap_by_hours=1.0,
                      hours_to_dark=3.0, hours_to_rssi_loss_db=2.0,
                      hours_to_extra_noise_db=1.0)
        late = _entry()
        # Two beacons are already below three lit: deadline 0.
        bad = [
            ((), 0.0), ((late, late), 0.0),
            ((late, soon), 0.0),       # not soonest first
            ((soon, late), 999.0),     # made-up deadline
            ((soon, late), NAN), ((soon, late), True),
            ((soon, "B"), 0.0), (None, 0.0),
        ]
        for entries, deadline in bad:
            with self.assertRaises(
                    ValueError, msg=repr((entries, deadline))):
                ReplacementSchedule(
                    entries=entries, ward_deadline_hours=deadline)

    def test_list_entries_normalised_to_tuple(self):
        schedule = ReplacementSchedule(
            entries=[_entry()], ward_deadline_hours=0.0)
        self.assertIsInstance(schedule.entries, tuple)


class DeploymentScheduleCliAuditTest(unittest.TestCase):
    def _main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_nan_and_inf_levels_exit_two(self):
        for spec in ("A=nan", "A=inf", "A=-inf"):
            for mode in ("--deployment-plan",
                         "--replacement-schedule"):
                code, out, _ = self._main(
                    [mode, "--battery-levels", spec])
                self.assertEqual(code, 2, (mode, spec))
                self.assertEqual(out, "", (mode, spec))

    def test_nan_lead_and_drain_exit_two(self):
        code, out, _ = self._main(
            ["--replacement-schedule", "--swap-lead-hours", "nan"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        code, out, _ = self._main(
            ["--deployment-plan", "--drain-rate", "inf"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
