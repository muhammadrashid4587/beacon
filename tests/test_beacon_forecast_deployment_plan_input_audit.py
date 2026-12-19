"""BeaconForecast/DeploymentPlan re-audit (0.167.0).

Both constructors were validated in the deployment/schedule
audit (v0.133.0), but following the
FloorLayoutVerdict/LayoutValidation audit (v0.166.0) three
gaps remained. The whole input was not checked first: a level
above 1 beside a string drain named the level's range,
negative hours beside a nan threshold named the hours, no
forecasts beside a nan earliest named the empty forecasts,
and a duplicated beacon beside a string earliest named the
duplicate, rather than the field that is actually bad. A
horizon too large to convert (``10**400``) crashed with
``OverflowError`` from ``math.isnan`` instead of raising
``ValueError``. And the numbers did not normalise: a
hand-built forecast or plan carried ints where
``forecast_beacon``/``plan_deployment`` emit floats. The
constructors now check every field's type and finiteness
before the id's emptiness, ranges, signs, relations, status
membership, forecast count, duplicate ids or soonest-dark
order, and normalise the numbers to float. Loose shapes
still construct: a whitespace id, zero thresholds, inf
horizons on a beacon that does not drain, and list
forecasts.
"""

import math
import unittest

from beacon import BatteryModel, forecast_beacon, plan_deployment
from beacon.deployment import BeaconForecast, DeploymentPlan

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


def _forecast(**overrides):
    fields = dict(
        beacon_id="A", level=1.0, drain_rate_per_hour=0.05,
        hours_to_dark=19.0, hours_to_rssi_loss_db=14.0,
        hours_to_extra_noise_db=13.0)
    fields.update(overrides)
    return BeaconForecast(**fields)


def _soon():
    return _forecast(beacon_id="B", hours_to_dark=9.0,
                     hours_to_rssi_loss_db=8.0,
                     hours_to_extra_noise_db=7.0)


class BeaconForecastReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        forecast = _forecast(
            level=1, drain_rate_per_hour=0, hours_to_dark=INF,
            hours_to_rssi_loss_db=INF,
            hours_to_extra_noise_db=INF, loss_threshold_db=3,
            noise_threshold_db=2)
        for value in (forecast.level,
                      forecast.drain_rate_per_hour,
                      forecast.hours_to_dark,
                      forecast.loss_threshold_db,
                      forecast.noise_threshold_db):
            self.assertIsInstance(value, float)
        ints = _forecast(hours_to_dark=19,
                         hours_to_rssi_loss_db=14,
                         hours_to_extra_noise_db=13)
        self.assertEqual(ints, _forecast())
        self.assertEqual(hash(ints), hash(_forecast()))
        self.assertIsInstance(ints.hours_to_dark, float)
        # Ints through the forecaster normalise too.
        made = forecast_beacon(
            "A", BatteryModel(), level=1, loss_threshold_db=3,
            noise_threshold_db=2)
        self.assertIsInstance(made.level, float)
        self.assertIsInstance(made.loss_threshold_db, float)

    def test_whole_input_before_range_sign_and_membership(self):
        # A level above 1 (a range error) beside a string
        # drain names the drain's type.
        with self.assertRaisesRegex(
                ValueError, "drain_rate_per_hour"):
            _forecast(level=2.0, drain_rate_per_hour="fast")
        # An empty id beside a nan level names the level.
        with self.assertRaisesRegex(ValueError, "level"):
            _forecast(beacon_id="", level=NAN)
        # A negative drain beside nan hours names the hours.
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _forecast(drain_rate_per_hour=-0.05,
                      hours_to_dark=NAN)
        # Negative hours beside a nan threshold name the
        # threshold.
        with self.assertRaisesRegex(
                ValueError, "loss_threshold_db"):
            _forecast(hours_to_dark=-1.0, loss_threshold_db=NAN)
        # A negative threshold beside a non-string status
        # names the status.
        with self.assertRaisesRegex(ValueError, "forecast status"):
            _forecast(loss_threshold_db=-1.0, status=7)
        # A milestone after the dark beside a non-string
        # status likewise names the status, not the relation.
        with self.assertRaisesRegex(ValueError, "forecast status"):
            _forecast(hours_to_dark=10.0, status=None)
        # No drain with finite hours beside a nan threshold
        # names the threshold, not the no-drain relation.
        with self.assertRaisesRegex(
                ValueError, "noise_threshold_db"):
            _forecast(drain_rate_per_hour=0.0,
                      noise_threshold_db=NAN)
        # Within the second pass the level range is named
        # before the drain's sign (field order again).
        with self.assertRaisesRegex(ValueError, "level"):
            _forecast(level=2.0, drain_rate_per_hour=-0.05)

    def test_huge_horizon_is_value_error_not_overflow(self):
        for field in ("hours_to_dark", "hours_to_rssi_loss_db",
                      "hours_to_extra_noise_db", "level",
                      "drain_rate_per_hour", "loss_threshold_db",
                      "noise_threshold_db"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    _forecast(**{field: HUGE})

    def test_earlier_relations_unchanged(self):
        for overrides in (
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
                dict(loss_threshold_db=-1.0),
                dict(status="bogus"), dict(status=None),
                dict(hours_to_dark=0.0, hours_to_rssi_loss_db=0.0,
                     hours_to_extra_noise_db=0.0, status="ok"),
                dict(hours_to_rssi_loss_db=0.0, status="ok"),
                dict(status="dark"), dict(status="degrading"),
                dict(hours_to_dark=10.0),
                dict(drain_rate_per_hour=0.0)):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _forecast(**overrides)
        # A whitespace id, zero thresholds and inf horizons
        # on a beacon that does not drain still construct.
        loose = _forecast(
            beacon_id=" ", drain_rate_per_hour=0.0,
            hours_to_dark=INF, hours_to_rssi_loss_db=INF,
            hours_to_extra_noise_db=INF, loss_threshold_db=0,
            noise_threshold_db=0)
        self.assertEqual(loose.status, "ok")
        self.assertIsNone(loose.to_dict()["hours_to_dark"])


class DeploymentPlanReauditTest(unittest.TestCase):
    def test_earliest_normalises_to_float(self):
        plan = DeploymentPlan(forecasts=[_forecast()],
                              earliest_dark_hours=19)
        self.assertEqual(plan.earliest_dark_hours, 19.0)
        self.assertIsInstance(plan.earliest_dark_hours, float)
        self.assertIsInstance(plan.forecasts, tuple)
        self.assertEqual(plan, DeploymentPlan(
            forecasts=(_forecast(),), earliest_dark_hours=19.0))
        self.assertEqual(hash(plan), hash(DeploymentPlan(
            forecasts=(_forecast(),), earliest_dark_hours=19.0)))
        # A plan through the planner carries a float earliest.
        made = plan_deployment({"A": BatteryModel()})
        self.assertIsInstance(made.earliest_dark_hours, float)

    def test_whole_input_before_count_duplicates_and_order(self):
        soon, late = _soon(), _forecast()
        # No forecasts beside a nan earliest names the
        # earliest.
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(forecasts=(), earliest_dark_hours=NAN)
        # A duplicated beacon beside a string earliest names
        # the earliest, not the duplicate.
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(forecasts=(late, late),
                           earliest_dark_hours="19")
        # An unsorted plan beside a bool earliest likewise.
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(forecasts=(late, soon),
                           earliest_dark_hours=True)
        # A non-forecast element is a type error, named even
        # beside a nan earliest (field order, first pass).
        with self.assertRaisesRegex(
                ValueError, "BeaconForecast"):
            DeploymentPlan(forecasts=("A",),
                           earliest_dark_hours=NAN)
        # Within the second pass the empty forecasts are
        # named before the earliest's sign.
        with self.assertRaisesRegex(ValueError, "at least one"):
            DeploymentPlan(forecasts=(),
                           earliest_dark_hours=-1.0)

    def test_huge_earliest_is_value_error_not_overflow(self):
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(forecasts=(_forecast(),),
                           earliest_dark_hours=HUGE)
        # Even beside no forecasts at all.
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(forecasts=(),
                           earliest_dark_hours=HUGE)

    def test_earlier_relations_unchanged(self):
        soon, late = _soon(), _forecast()
        for forecasts, earliest in (
                ((), INF), ((late, late), 19.0),
                ((late, soon), 19.0), ((soon, late), 999.0),
                ((soon, late), NAN), ((soon, late), True),
                ((soon, late), -1.0),
                ("AB", 19.0), ((soon, "B"), 9.0), (None, INF)):
            with self.subTest(forecasts=forecasts,
                              earliest=earliest):
                with self.assertRaises(ValueError):
                    DeploymentPlan(forecasts=forecasts,
                                   earliest_dark_hours=earliest)
        # List forecasts and an inf earliest on a ward that
        # never goes dark still construct.
        never = _forecast(drain_rate_per_hour=0.0,
                          hours_to_dark=INF,
                          hours_to_rssi_loss_db=INF,
                          hours_to_extra_noise_db=INF)
        plan = DeploymentPlan(forecasts=[never],
                              earliest_dark_hours=INF)
        self.assertTrue(math.isinf(plan.earliest_dark_hours))
        self.assertIsNone(plan.to_dict()["earliest_dark_hours"])


if __name__ == "__main__":
    unittest.main()
