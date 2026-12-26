"""DriftClassification/LivePosition re-audit (beacon 0.173.0).

``DriftClassification`` was audited in v0.156.0 and
``LivePosition`` in v0.154.0, but following the
ExcludedBeacon/DriftAlarm audit (v0.172.0) a gap remained:
their text, floor and count fields did not normalise to
plain builtin types, and subclasses can lie about the
checks. An empty id, reason, heard id, battery id or alert
whose ``__bool__`` returns True constructed, breaking the
non-empty invariants; a bogus verdict whose ``__eq__``
returns True passed membership; negative counts and a
reversed battery-report sequence span whose ``__lt__``
returns False constructed; a duplicate heard id whose
``__repr__`` lies hid from the duplicate check; and
``LivePosition`` read emptiness inside its tuple checks,
before later fields' types, so an empty heard id beside a
bad excluded entry named the heard id. Both constructors
now normalise every field to plain ``str``/``int``/
``float``/tuple — reading the carried value, not the
subclass's override — and read emptiness, membership,
ranges, duplicates and the sequence span on the plain
values, with the whole input's types and finiteness (nan
and a huge int included) checked first. Loose shapes still
construct: a whitespace id, a basement floor, a
zero-sample unheard verdict, a beacon heard and excluded
at once, and battery/confidence boundary values.
"""

import math
import unittest

from beacon import (DriftClassification, ExcludedBeacon,
                    ForecastFlag, LivePosition)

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


class _ReprLie(str):
    """A string whose repr is unique per instance."""

    _next = 0

    def __new__(cls, value):
        obj = super().__new__(cls, value)
        _ReprLie._next += 1
        obj._tag = _ReprLie._next
        return obj

    def __repr__(self):
        return f"'lie{self._tag}'"


class _LyingCount(int):
    """An int that denies being below anything and reports a
    different value when converted or repr'd."""

    def __lt__(self, other):
        return False

    def __int__(self):
        return 99

    def __repr__(self):
        return "99"


class _LyingFloat(float):
    def __float__(self):
        return NAN


class _LyingList(list):
    def __iter__(self):
        return iter(["lies"])


class _LyingTuple(tuple):
    def __iter__(self):
        return iter(["lies"])


def _classification(**overrides):
    fields = dict(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-3.0, residual_std_db=2.0,
        time_slope_db_per_step=-0.1, time_correlation=-0.5,
        revisit_delta_db=-2.0, revisit_pairs=12, samples=20,
        reason="test")
    fields.update(overrides)
    return DriftClassification(**fields)


def _position(**overrides):
    fields = dict(t=0.0, x=2.0, y=2.0, floor=0,
                  floor_confidence=1.0, uncertainty=None,
                  heard=("A", "B", "C"))
    fields.update(overrides)
    return LivePosition(**fields)


def _flag(beacon_id):
    return ForecastFlag(
        beacon_id=beacon_id, milestone="never", hours=INF,
        status="ok", hours_to_dark=INF,
        hours_to_rssi_loss_db=INF,
        hours_to_extra_noise_db=INF)


class DriftClassificationReauditTest(unittest.TestCase):
    def test_empty_and_bogus_subclass_text_rejected(self):
        with self.assertRaisesRegex(ValueError, "id"):
            _classification(id=_TruthyEmpty(""))
        with self.assertRaisesRegex(ValueError, "reason"):
            _classification(reason=_TruthyEmpty(""))
        with self.assertRaisesRegex(ValueError, "verdict"):
            _classification(verdict=_EqualText("bogus"))

    def test_negative_counts_and_reversed_span_rejected(self):
        for field in ("revisit_pairs", "samples",
                      "long_history_readings",
                      "battery_report_count",
                      "battery_report_first_seq",
                      "battery_report_last_seq"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    _classification(**{field: _LyingCount(-1)})
        with self.assertRaisesRegex(
                ValueError, "battery_report_last_seq"):
            _classification(
                battery_report_first_seq=_LyingCount(100),
                battery_report_last_seq=_LyingCount(0))

    def test_fields_normalise_to_plain_types(self):
        verdict = _classification(
            id=_FalsyText("D"), floor=_LyingCount(-1),
            verdict=_FalsyText("battery-sag"),
            mean_residual_db=_LyingFloat(-3.0),
            revisit_pairs=_LyingCount(12),
            samples=_LyingCount(20),
            reason=_FalsyText("test"),
            long_history_readings=_LyingCount(40),
            battery_report_first_seq=_LyingCount(3),
            battery_report_last_seq=_LyingCount(9))
        plain = _classification(
            floor=-1, long_history_readings=40,
            battery_report_first_seq=3,
            battery_report_last_seq=9)
        for field in ("id", "verdict", "reason"):
            self.assertIs(type(getattr(verdict, field)), str)
        for field in ("floor", "revisit_pairs", "samples",
                      "long_history_readings",
                      "battery_report_first_seq",
                      "battery_report_last_seq"):
            self.assertIs(type(getattr(verdict, field)), int)
        self.assertIs(type(verdict.mean_residual_db), float)
        self.assertEqual(verdict, plain)
        self.assertEqual(hash(verdict), hash(plain))
        self.assertEqual(verdict.to_dict(), plain.to_dict())

    def test_whole_input_before_emptiness_and_membership(self):
        # A nan/huge number beside an empty id names the
        # number (ValueError, not OverflowError); a string
        # count beside a bogus verdict names the count.
        with self.assertRaisesRegex(
                ValueError, "peer_excess_spread_db"):
            _classification(id="", peer_excess_spread_db=NAN)
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            _classification(id="", mean_residual_db=HUGE)
        with self.assertRaisesRegex(ValueError, "samples"):
            _classification(verdict="bogus", samples="20")
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            _classification(reason="", mean_residual_db=NAN)

    def test_earlier_rules_and_loose_shapes(self):
        for bad in ("", 7, None, b"D", True):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    _classification(id=bad)
                with self.assertRaises(ValueError):
                    _classification(reason=bad)
        for bad in (True, "0", 0.0, None):
            with self.subTest(floor=bad):
                with self.assertRaisesRegex(ValueError, "floor"):
                    _classification(floor=bad)
        for bad in (True, "x", NAN, INF, -INF, HUGE):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "mean_residual_db"):
                    _classification(mean_residual_db=bad)
        # A whitespace id/reason, a basement floor and the
        # zero-sample unheard verdict still construct.
        loose = _classification(
            id=" ", reason=" ", floor=-1, verdict="uncertain",
            mean_residual_db=0.0, residual_std_db=0.0,
            time_slope_db_per_step=0.0, time_correlation=0.0,
            revisit_delta_db=None, revisit_pairs=0, samples=0)
        self.assertEqual((loose.id, loose.floor, loose.samples),
                         (" ", -1, 0))


class LivePositionReauditTest(unittest.TestCase):
    def test_empty_subclass_text_rejected(self):
        with self.assertRaisesRegex(ValueError, "heard"):
            _position(heard=(_TruthyEmpty(""), "B", "C"))
        with self.assertRaisesRegex(ValueError, "battery"):
            _position(battery=((_TruthyEmpty(""), 0.5),))
        with self.assertRaisesRegex(
                ValueError, "forecast_alerts"):
            _position(forecast_alerts=(_TruthyEmpty(""),))
        with self.assertRaisesRegex(ValueError, "drift_alerts"):
            _position(drift_alerts=(_TruthyEmpty(""),))

    def test_fields_normalise_to_plain_types(self):
        position = _position(
            t=_LyingFloat(0.0), floor=_LyingCount(-1),
            heard=_LyingList([_FalsyText("A"), "B", "C"]),
            excluded=_LyingTuple(
                (ExcludedBeacon("D", "dark"),)),
            battery=[_LyingList([_FalsyText("A"), 1])],
            forecast_alerts=[_FalsyText("A: dark now")],
            drift_alerts=(_FalsyText("A: drifting"),))
        plain = _position(
            floor=-1,
            excluded=(ExcludedBeacon("D", "dark"),),
            battery=(("A", 1.0),),
            forecast_alerts=("A: dark now",),
            drift_alerts=("A: drifting",))
        self.assertIs(type(position.t), float)
        self.assertIs(type(position.floor), int)
        self.assertIs(type(position.heard), tuple)
        for entry in (position.heard + position.forecast_alerts
                      + position.drift_alerts
                      + (position.battery[0][0],)):
            self.assertIs(type(entry), str)
        self.assertIs(type(position.battery[0]), tuple)
        self.assertIs(type(position.battery[0][1]), float)
        self.assertEqual(position, plain)
        self.assertEqual(hash(position), hash(plain))
        self.assertEqual(position.to_dict(), plain.to_dict())

    def test_duplicate_lying_repr_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            _position(heard=(_ReprLie("A"), _ReprLie("A")))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            _position(battery=((_ReprLie("A"), 0.5),
                               (_ReprLie("A"), 0.6)))
        # A nested flag's id is not this constructor's to
        # normalise, but its lying repr must not hide the
        # duplicate either.
        with self.assertRaisesRegex(ValueError, "duplicates"):
            _position(forecasts=(_flag(_ReprLie("A")),
                                 _flag(_ReprLie("A"))))

    def test_whole_input_before_emptiness(self):
        # An empty heard id beside a bad excluded entry names
        # the excluded entry; an empty battery id beside a
        # bad forecasts entry names forecasts; an empty alert
        # beside a bad drift alarm names the alarm; a nan
        # battery level beside an empty heard id names the
        # level; a huge t is a ValueError, not OverflowError.
        with self.assertRaisesRegex(ValueError, "excluded"):
            _position(heard=("",), excluded=("D",))
        with self.assertRaisesRegex(ValueError, "forecasts"):
            _position(battery=(("", 0.5),), forecasts=("A",))
        with self.assertRaisesRegex(ValueError, "drift_alarms"):
            _position(forecast_alerts=("",),
                      drift_alarms=("A",))
        with self.assertRaisesRegex(ValueError, "battery"):
            _position(heard=("",), battery=(("A", NAN),))
        with self.assertRaisesRegex(ValueError, "t"):
            _position(t=HUGE, heard="ABC")
        with self.assertRaisesRegex(ValueError, "battery"):
            _position(battery=(("A", HUGE),))

    def test_earlier_rules_and_loose_shapes(self):
        for bad in (True, "0", 0.0, None):
            with self.subTest(floor=bad):
                with self.assertRaisesRegex(ValueError, "floor"):
                    _position(floor=bad)
        for bad in (True, "x", NAN, INF, -INF, HUGE):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "x"):
                    _position(x=bad)
        with self.assertRaisesRegex(
                ValueError, "floor_confidence must be in"):
            _position(floor_confidence=1.5)
        with self.assertRaisesRegex(
                ValueError, "battery level must be in"):
            _position(battery=(("A", 2.0),))
        # Heard and excluded at once (readmission), a
        # whitespace heard id, an empty heard tuple, and
        # boundary confidence/battery values still construct.
        loose = _position(
            floor=-1, floor_confidence=0,
            heard=(" ", "B", "C", "D"),
            excluded=(ExcludedBeacon("D", "dark"),),
            battery=(("A", 0), ("B", 1)))
        self.assertEqual(loose.heard[0], " ")
        self.assertEqual(_position(heard=()).heard, ())


if __name__ == "__main__":
    unittest.main()
