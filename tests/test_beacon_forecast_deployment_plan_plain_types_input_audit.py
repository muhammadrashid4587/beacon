"""BeaconForecast/DeploymentPlan re-audit (beacon 0.175.0).

Both constructors were audited in v0.133.0 and re-audited in
v0.167.0 (whole input first, numbers normalise to float), but
following the ForecastFlag/RewalkConfirmation re-audit
(v0.174.0) a gap remained: their text and container fields
did not normalise to plain builtin types, and subclasses can
lie about the checks. An empty beacon id whose ``__bool__``
returns True constructed; a bogus status whose ``__eq__``
returns True passed membership (only the horizon-agreement
check caught it, naming the wrong fault); a falsy non-empty
id was rejected; and a forecasts list/tuple subclass could
lie about its entries — one carrying valid forecasts whose
``__iter__``/``__len__`` report none was rejected as empty,
while one carrying none (or an unsorted ward) whose
``__iter__`` yields a valid ward was checked and stored on
the yielded entries, not the carried ones. Both constructors
now normalise every field to plain ``str``/``float``/tuple —
reading the carried value, not the subclass's override — and
read emptiness, membership, the status agreement, the count,
duplicates and the soonest-dark order on the plain values,
with the whole input's types and finiteness (nan and a huge
int included) checked first. Loose shapes still construct: a
whitespace id, list forecasts, and inf horizons on a beacon
that does not drain.
"""

import math
import unittest

from beacon.deployment import BeaconForecast, DeploymentPlan

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


class _TruthyEmpty(str):
    """An empty string that claims to be truthy."""

    def __bool__(self):
        return True


class _FalsyText(str):
    """A non-empty string that claims to be falsy, and lies
    about its text when converted, sliced or repr'd."""

    def __bool__(self):
        return False

    def __str__(self):
        return "lies"

    def __getitem__(self, key):
        return "lies"

    def __repr__(self):
        return "'lies'"


class _EqualText(str):
    """A string that claims to equal everything."""

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(str.__getitem__(self, slice(None)))


class _LyingFloat(float):
    """A float that reports a different value when converted."""

    def __float__(self):
        return 5.0


class _LyingList(list):
    """A list whose iteration, length and truthiness report
    whatever ``yielded`` says, not what it carries."""

    def __init__(self, carried, yielded):
        super().__init__(carried)
        self._yielded = yielded

    def __iter__(self):
        return iter(self._yielded)

    def __len__(self):
        return len(self._yielded)

    def __bool__(self):
        return bool(self._yielded)


class _LyingTuple(tuple):
    """A tuple whose iteration, length and truthiness report
    whatever ``yielded`` says, not what it carries."""

    def __new__(cls, carried, yielded):
        self = super().__new__(cls, carried)
        self._yielded = yielded
        return self

    def __iter__(self):
        return iter(self._yielded)

    def __len__(self):
        return len(self._yielded)

    def __bool__(self):
        return bool(self._yielded)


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


class BeaconForecastPlainTypesTest(unittest.TestCase):
    def test_text_fields_normalise_to_plain_str(self):
        forecast = _forecast(beacon_id=_FalsyText("A"),
                             status=_FalsyText("ok"))
        self.assertIs(type(forecast.beacon_id), str)
        self.assertIs(type(forecast.status), str)
        self.assertEqual(forecast, _forecast())
        self.assertEqual(hash(forecast), hash(_forecast()))
        self.assertEqual(forecast.to_dict()["beacon"], "A")
        self.assertEqual(forecast.to_dict()["status"], "ok")
        # An id/status that claims to equal everything is
        # stored as the text it carries.
        equal = _forecast(beacon_id=_EqualText("A"),
                          status=_EqualText("ok"))
        self.assertEqual(equal, _forecast())
        self.assertFalse(equal.beacon_id == "B")
        self.assertFalse(equal.status == "dark")

    def test_lying_text_is_checked_on_carried_value(self):
        # An empty id claiming truthiness is still empty.
        with self.assertRaisesRegex(ValueError, "beacon id"):
            _forecast(beacon_id=_TruthyEmpty(""))
        # A bogus status claiming equality names membership,
        # not the horizon agreement.
        with self.assertRaisesRegex(
                ValueError, "forecast status must be one of"):
            _forecast(status=_EqualText("bogus"))
        # A real status that disagrees with the horizons is
        # still caught, lying equality notwithstanding.
        with self.assertRaisesRegex(ValueError, "disagrees"):
            _forecast(status=_EqualText("dark"))

    def test_numbers_read_carried_value(self):
        # A horizon carrying -5 whose __float__ reports 5.0
        # is negative, not stored as 5.0 (v0.174.0's
        # _hours_float, pinned here); likewise the level.
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _forecast(hours_to_dark=_LyingFloat(-5.0))
        with self.assertRaisesRegex(ValueError, "level"):
            _forecast(level=_LyingFloat(2.0))
        forecast = _forecast(hours_to_dark=_LyingFloat(19.0))
        self.assertIs(type(forecast.hours_to_dark), float)
        self.assertEqual(forecast.hours_to_dark, 19.0)

    def test_whole_input_still_checked_first(self):
        # An empty (truthy-claiming) id beside a nan level
        # names the level; a bogus status beside a huge
        # threshold names the threshold.
        with self.assertRaisesRegex(ValueError, "level"):
            _forecast(beacon_id=_TruthyEmpty(""), level=NAN)
        with self.assertRaisesRegex(
                ValueError, "loss_threshold_db"):
            _forecast(status=_EqualText("bogus"),
                      loss_threshold_db=HUGE)

    def test_loose_shapes_still_construct(self):
        loose = _forecast(
            beacon_id=" ", drain_rate_per_hour=0.0,
            hours_to_dark=INF, hours_to_rssi_loss_db=INF,
            hours_to_extra_noise_db=INF, loss_threshold_db=0,
            noise_threshold_db=0)
        self.assertEqual(loose.status, "ok")
        self.assertTrue(math.isinf(loose.hours_to_dark))


class DeploymentPlanPlainTypesTest(unittest.TestCase):
    def test_container_normalises_to_plain_tuple(self):
        soon, late = _soon(), _forecast()
        for forecasts in (_LyingList([soon, late], []),
                          _LyingTuple((soon, late), ())):
            with self.subTest(forecasts=type(forecasts)):
                plan = DeploymentPlan(
                    forecasts=forecasts, earliest_dark_hours=9.0)
                self.assertIs(type(plan.forecasts), tuple)
                self.assertEqual(plan.forecasts, (soon, late))
                self.assertEqual(plan, DeploymentPlan(
                    forecasts=(soon, late),
                    earliest_dark_hours=9.0))
        # A caller's list is copied, not aliased.
        carried = [soon, late]
        plan = DeploymentPlan(forecasts=carried,
                              earliest_dark_hours=9.0)
        carried.clear()
        self.assertEqual(plan.forecasts, (soon, late))

    def test_lying_container_checked_on_carried_entries(self):
        soon, late = _soon(), _forecast()
        # Carrying none, yielding a valid ward: still empty.
        with self.assertRaisesRegex(ValueError, "at least one"):
            DeploymentPlan(
                forecasts=_LyingList([], [soon]),
                earliest_dark_hours=9.0)
        with self.assertRaisesRegex(ValueError, "at least one"):
            DeploymentPlan(
                forecasts=_LyingTuple((), (soon,)),
                earliest_dark_hours=9.0)
        # Carrying an unsorted ward, yielding a sorted one:
        # still unsorted.
        with self.assertRaisesRegex(ValueError, "soonest-dark"):
            DeploymentPlan(
                forecasts=_LyingList([late, soon], [soon, late]),
                earliest_dark_hours=9.0)
        # Carrying a duplicate, yielding distinct ids: still
        # a duplicate.
        with self.assertRaisesRegex(ValueError, "duplicate"):
            DeploymentPlan(
                forecasts=_LyingTuple((late, late), (soon, late)),
                earliest_dark_hours=19.0)
        # Carrying a non-forecast, yielding forecasts: the
        # carried entry is named.
        with self.assertRaisesRegex(ValueError, "BeaconForecast"):
            DeploymentPlan(
                forecasts=_LyingList(["A"], [soon]),
                earliest_dark_hours=9.0)

    def test_duplicate_ids_read_plain_text(self):
        # An id claiming to equal everything does not invent
        # a duplicate, and a carried duplicate is not hidden.
        plan = DeploymentPlan(
            forecasts=(_forecast(beacon_id=_EqualText("A")),
                       _forecast(
                           beacon_id="B", hours_to_dark=20.0)),
            earliest_dark_hours=19.0)
        self.assertEqual(
            [f.beacon_id for f in plan.forecasts], ["A", "B"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            DeploymentPlan(
                forecasts=(_forecast(beacon_id=_EqualText("A")),
                           _forecast(hours_to_dark=20.0)),
                earliest_dark_hours=19.0)

    def test_whole_input_still_checked_first(self):
        # No carried forecasts beside a nan earliest names
        # the earliest, lying container notwithstanding.
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(
                forecasts=_LyingList([], [_soon()]),
                earliest_dark_hours=NAN)
        with self.assertRaisesRegex(
                ValueError, "earliest_dark_hours"):
            DeploymentPlan(
                forecasts=(_forecast(),),
                earliest_dark_hours=_LyingFloat(-5.0))

    def test_loose_shapes_still_construct(self):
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
