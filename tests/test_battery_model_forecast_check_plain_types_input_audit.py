"""BatteryModel/ForecastCheck re-audit (beacon 0.178.0).

Both constructors were re-audited in v0.170.0 (whole input
first, numbers normalise to float), but following the
FingerprintMap/MultiFloorFingerprintMap re-audit (v0.177.0) a
gap remained in ``ForecastCheck``: its text and frame fields
did not normalise to plain builtin types, and subclasses can
lie about the checks. An empty beacon whose ``__bool__``
returns True constructed, a falsy non-empty beacon was
rejected, a bogus milestone, status or outcome whose
``__eq__`` returns True passed membership (the bogus
milestone then read as ``never`` beside inf hours), and
negative or out-of-order frames whose ``__lt__``/``__le__``
return False constructed. ``BatteryModel``'s fields are all
numeric and already normalise to plain ``float`` through
``_finite_float`` (itself re-audited in v0.172.0), so a
numeric subclass is read by its carried value; that is pinned
here. Both constructors now normalise every field to plain
``str``/``float``/``int`` — reading the carried value, not
the subclass's override — and read emptiness, membership,
signs, frame minimums and relations on the plain values,
with the whole input's types and finiteness (nan and a huge
int included) checked first. Loose shapes still construct: a
whitespace beacon id, a zero-drain model, a never forecast
contradicted by an early alarm, and a pending check.
"""

import math
import unittest

from beacon import BatteryModel
from beacon.replay import ForecastCheck

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


class _TruthyEmpty(str):
    """An empty string that claims to be truthy."""

    def __bool__(self):
        return True


class _FalsyText(str):
    """A non-empty string that claims to be falsy."""

    def __bool__(self):
        return False


class _EqualText(str):
    """A string that claims to equal everything."""

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(str.__getitem__(self, slice(None)))


class _LyingFloat(float):
    """A float that reports a different value when converted."""

    def __float__(self):
        return 0.5


class _LyingInt(int):
    """An int that claims never to be below anything."""

    def __lt__(self, other):
        return False

    def __le__(self, other):
        return False


def _check(**overrides):
    fields = dict(beacon="A", milestone="dark", hours=1.0,
                  status="ok", outcome="confirmed",
                  first_alarm_frame=2, first_active_frame=0)
    fields.update(overrides)
    return ForecastCheck(**fields)


class BatteryModelPlainTypesTest(unittest.TestCase):
    def test_numeric_subclasses_read_by_carried_value(self):
        # Carrying 2.0, reporting 0.5: the range reads 2.0.
        with self.assertRaisesRegex(ValueError, "initial"):
            BatteryModel(initial=_LyingFloat(2.0))
        # Carrying a valid value: stored as a plain float.
        model = BatteryModel(initial=_LyingFloat(0.5),
                             drain_rate_per_hour=_LyingInt(0),
                             cutoff=_LyingFloat(0.25))
        for value in (model.initial, model.drain_rate_per_hour,
                      model.cutoff, model.max_rssi_loss_db,
                      model.max_extra_noise_db):
            self.assertIs(type(value), float)
        self.assertEqual(model.initial, 0.5)
        self.assertEqual(model.cutoff, 0.25)

    def test_whole_input_and_loose_shapes(self):
        with self.assertRaisesRegex(
                ValueError, "drain_rate_per_hour"):
            BatteryModel(initial=_LyingFloat(2.0),
                         drain_rate_per_hour="x")
        with self.assertRaisesRegex(ValueError, "cutoff"):
            BatteryModel(drain_rate_per_hour=-1, cutoff=NAN)
        with self.assertRaisesRegex(
                ValueError, "max_extra_noise_db"):
            BatteryModel(max_rssi_loss_db=-1,
                         max_extra_noise_db=HUGE)
        model = BatteryModel(drain_rate_per_hour=0, cutoff=0,
                             max_rssi_loss_db=0,
                             max_extra_noise_db=0)
        self.assertEqual(model.level_at(3600), 1.0)


class ForecastCheckPlainTypesTest(unittest.TestCase):
    def test_lying_text_rejected_on_carried_value(self):
        with self.assertRaisesRegex(ValueError, "beacon"):
            _check(beacon=_TruthyEmpty(""))
        # A bogus milestone beside inf hours no longer reads
        # as never through its __eq__.
        with self.assertRaisesRegex(ValueError, "milestone"):
            _check(milestone=_EqualText("bogus"), hours=INF)
        with self.assertRaisesRegex(ValueError, "status"):
            _check(status=_EqualText("bogus"))
        with self.assertRaisesRegex(ValueError, "outcome"):
            _check(outcome=_EqualText("bogus"))

    def test_lying_frames_rejected_on_carried_value(self):
        with self.assertRaisesRegex(
                ValueError, "first_active_frame"):
            _check(first_active_frame=_LyingInt(-3),
                   first_alarm_frame=2)
        with self.assertRaisesRegex(
                ValueError, "first_alarm_frame"):
            _check(first_active_frame=5,
                   first_alarm_frame=_LyingInt(0))
        with self.assertRaisesRegex(
                ValueError, "first_alarm_frame"):
            _check(first_alarm_frame=_LyingInt(-1))

    def test_valid_subclasses_normalise_to_plain_types(self):
        check = _check(
            beacon=_FalsyText("A"),
            milestone=_FalsyText("dark"),
            hours=_LyingFloat(1.0),
            status=_FalsyText("ok"),
            outcome=_FalsyText("confirmed"),
            first_alarm_frame=_LyingInt(2),
            first_active_frame=_LyingInt(0))
        self.assertIs(type(check.beacon), str)
        self.assertIs(type(check.milestone), str)
        self.assertIs(type(check.hours), float)
        self.assertIs(type(check.status), str)
        self.assertIs(type(check.outcome), str)
        self.assertIs(type(check.first_alarm_frame), int)
        self.assertIs(type(check.first_active_frame), int)
        self.assertEqual(check, _check())
        self.assertEqual(hash(check), hash(_check()))

    def test_whole_input_before_emptiness_and_membership(self):
        # An empty lying beacon beside nan hours names hours.
        with self.assertRaisesRegex(ValueError, "hours"):
            _check(beacon=_TruthyEmpty(""), hours=NAN)
        # A bogus eq-True milestone beside a non-string status
        # names the status type.
        with self.assertRaisesRegex(ValueError, "status"):
            _check(milestone=_EqualText("bogus"), status=7)
        # A negative lying frame beside a string alarm frame
        # names the alarm frame's type.
        with self.assertRaisesRegex(
                ValueError, "first_alarm_frame"):
            _check(first_active_frame=_LyingInt(-1),
                   first_alarm_frame="2")
        with self.assertRaisesRegex(ValueError, "hours"):
            _check(outcome="pending", hours=HUGE)

    def test_relations_and_loose_shapes(self):
        for overrides in (
                dict(beacon=""), dict(milestone="soon"),
                dict(hours=-1), dict(milestone="never"),
                dict(hours=INF), dict(status="fine"),
                dict(outcome="maybe"),
                dict(first_active_frame=-1),
                dict(first_alarm_frame=0),
                dict(first_alarm_frame=None),
                dict(milestone="never", hours=INF)):
            with self.assertRaises(
                    ValueError, msg=repr(overrides)):
                _check(**overrides)
        _check(beacon=" ")
        _check(outcome="pending", first_alarm_frame=None)
        never = _check(milestone="never", hours=INF,
                       outcome="contradicted")
        self.assertTrue(math.isinf(never.hours))


if __name__ == "__main__":
    unittest.main()
