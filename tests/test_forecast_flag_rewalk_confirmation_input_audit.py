"""ForecastFlag/RewalkConfirmation re-audit (beacon 0.174.0).

``ForecastFlag`` was audited in v0.155.0 and re-audited in
v0.171.0, and ``RewalkConfirmation`` in v0.157.0, but
following the DriftClassification/LivePosition re-audit
(v0.173.0) a gap remained: their text and count fields did
not normalise to plain builtin types, and subclasses can
lie about the checks. An empty beacon id, id or reason
whose ``__bool__`` returns True constructed; a bogus
milestone, status, outcome or verdict whose ``__eq__``
returns True passed membership (the bogus milestone then
read as ``never`` beside infinite horizons); negative
report counts and a reversed battery-report sequence span
whose ``__lt__`` returns False constructed; a horizon
carrying -5 whose ``__float__`` returns 5.0 passed the sign
check and stored 5.0; and falsy non-empty text was
rejected. Both constructors now normalise every field to
plain ``str``/``int``/``float`` — reading the carried
value, not the subclass's override — and read emptiness,
membership, ranges, relations and the sequence span on
the plain values, with the whole input's types and
finiteness (nan and a huge int included) checked first.
Loose shapes still construct: a whitespace id, a never
flag, horizons floored at zero under the plan-time status,
a non-sag first verdict read inconclusive, no telemetry,
and a one-sided sequence span.
"""

import math
import unittest

from beacon import ForecastFlag, RewalkConfirmation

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
    """A float that reports a different value when converted."""

    def __float__(self):
        return 5.0


class _LyingInt(int):
    """An int that reports a different value when converted."""

    def __int__(self):
        return 5


def _flag(**overrides):
    fields = dict(
        beacon_id="D", milestone="dark", hours=3.0,
        status="ok", hours_to_dark=3.0,
        hours_to_rssi_loss_db=5.0,
        hours_to_extra_noise_db=7.0)
    fields.update(overrides)
    return ForecastFlag(**fields)


def _confirmation(**overrides):
    fields = dict(
        id="D", outcome="confirmed", reason="test",
        first_verdict="battery-sag",
        rewalk_verdict="battery-sag",
        rewalk_mean_residual_db=-3.0,
        rewalk_battery_telemetry_loss_db=2.0,
        rewalk_battery_report_count=12,
        rewalk_battery_report_first_seq=0,
        rewalk_battery_report_last_seq=100)
    fields.update(overrides)
    return RewalkConfirmation(**fields)


class ForecastFlagPlainTypeTest(unittest.TestCase):
    def test_lying_text_rejected(self):
        with self.assertRaisesRegex(ValueError, "beacon_id"):
            _flag(beacon_id=_TruthyEmpty(""))
        with self.assertRaisesRegex(ValueError, "milestone"):
            _flag(milestone=_EqualText("bogus"))
        # The bogus milestone must not read as ``never``
        # beside infinite horizons either.
        with self.assertRaisesRegex(ValueError, "milestone"):
            _flag(milestone=_EqualText("bogus"), hours=INF,
                  hours_to_dark=INF, hours_to_rssi_loss_db=INF,
                  hours_to_extra_noise_db=INF)
        with self.assertRaisesRegex(ValueError, "status"):
            _flag(status=_EqualText("bogus"))

    def test_lying_hours_read_at_carried_value(self):
        # A horizon carrying -5 that reports 5.0 is negative,
        # not a flag due in five hours.
        with self.assertRaisesRegex(ValueError, "hours"):
            _flag(hours=_LyingFloat(-5.0),
                  hours_to_dark=_LyingFloat(-5.0))
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _flag(hours_to_dark=_LyingFloat(-1.0))
        # An int horizon reporting a different value stores
        # the value it carries.
        flag = _flag(hours=_LyingInt(3), hours_to_dark=_LyingInt(3))
        self.assertEqual(flag.hours, 3.0)
        self.assertIs(type(flag.hours), float)

    def test_text_normalises_to_plain_str(self):
        flag = _flag(beacon_id=_FalsyText("D"),
                     milestone=_FalsyText("dark"),
                     status=_FalsyText("ok"))
        for value in (flag.beacon_id, flag.milestone,
                      flag.status):
            self.assertIs(type(value), str)
        self.assertEqual(flag, _flag())
        self.assertEqual(hash(flag), hash(_flag()))
        self.assertEqual(flag.to_dict()["beacon"], "D")

    def test_whole_input_first_and_loose_shapes(self):
        # An empty beacon beside nan hours still names the
        # hours; a bogus milestone beside huge hours names
        # the hours, as ValueError not OverflowError.
        with self.assertRaisesRegex(ValueError, "hours"):
            _flag(beacon_id=_TruthyEmpty(""), hours=NAN)
        with self.assertRaisesRegex(ValueError, "hours"):
            _flag(milestone=_EqualText("bogus"), hours=HUGE)
        # A whitespace id, a never flag, and horizons floored
        # at zero under the plan-time status construct.
        _flag(beacon_id=" ")
        never = _flag(milestone="never", hours=INF,
                      hours_to_dark=INF,
                      hours_to_rssi_loss_db=INF,
                      hours_to_extra_noise_db=INF)
        self.assertIsNone(never.to_dict()["hours"])
        _flag(hours=0, hours_to_dark=0,
              hours_to_rssi_loss_db=0,
              hours_to_extra_noise_db=0, status="ok")


class RewalkConfirmationPlainTypeTest(unittest.TestCase):
    def test_lying_text_rejected(self):
        for field in ("id", "reason"):
            with self.assertRaisesRegex(ValueError, field):
                _confirmation(**{field: _TruthyEmpty("")})
        with self.assertRaisesRegex(ValueError, "outcome"):
            _confirmation(outcome=_EqualText("bogus"))
        for field in ("first_verdict", "rewalk_verdict"):
            with self.assertRaisesRegex(ValueError, field):
                _confirmation(**{field: _EqualText("bogus")})

    def test_lying_counts_rejected(self):
        for field in ("rewalk_battery_report_count",
                      "rewalk_battery_report_first_seq",
                      "rewalk_battery_report_last_seq"):
            with self.assertRaisesRegex(ValueError, field):
                _confirmation(**{field: _LyingCount(-1)})
        with self.assertRaisesRegex(
                ValueError, "rewalk_battery_report_last_seq"):
            _confirmation(
                rewalk_battery_report_first_seq=_LyingCount(100),
                rewalk_battery_report_last_seq=_LyingCount(0))

    def test_fields_normalise_to_plain_types(self):
        confirmation = _confirmation(
            id=_FalsyText("D"), outcome=_FalsyText("confirmed"),
            reason=_FalsyText("test"),
            first_verdict=_FalsyText("battery-sag"),
            rewalk_verdict=_FalsyText("battery-sag"),
            rewalk_battery_report_count=_LyingCount(12),
            rewalk_battery_report_first_seq=_LyingCount(0),
            rewalk_battery_report_last_seq=_LyingCount(100))
        for value in (confirmation.id, confirmation.outcome,
                      confirmation.reason,
                      confirmation.first_verdict,
                      confirmation.rewalk_verdict):
            self.assertIs(type(value), str)
        for value in (confirmation.rewalk_battery_report_count,
                      confirmation.rewalk_battery_report_first_seq,
                      confirmation.rewalk_battery_report_last_seq):
            self.assertIs(type(value), int)
        self.assertEqual(confirmation, _confirmation())
        self.assertEqual(hash(confirmation),
                         hash(_confirmation()))
        self.assertEqual(confirmation.to_dict()["id"], "D")

    def test_whole_input_first_and_loose_shapes(self):
        # A nan telemetry loss beside an empty lying id names
        # the loss; a bad count type beside a bogus lying
        # outcome names the count.
        with self.assertRaisesRegex(
                ValueError, "rewalk_battery_telemetry_loss_db"):
            _confirmation(
                id=_TruthyEmpty(""),
                rewalk_battery_telemetry_loss_db=NAN)
        with self.assertRaisesRegex(
                ValueError, "rewalk_battery_report_count"):
            _confirmation(outcome=_EqualText("bogus"),
                          rewalk_battery_report_count="12")
        with self.assertRaisesRegex(
                ValueError, "rewalk_mean_residual_db"):
            _confirmation(rewalk_mean_residual_db=HUGE)
        # A whitespace id, a non-sag first verdict read
        # inconclusive, no telemetry, telemetry without a
        # report count and a one-sided span construct.
        _confirmation(id=" ")
        _confirmation(first_verdict="healthy",
                      outcome="inconclusive")
        _confirmation(rewalk_battery_telemetry_loss_db=None,
                      rewalk_battery_report_count=None,
                      rewalk_battery_report_first_seq=None,
                      rewalk_battery_report_last_seq=None)
        _confirmation(rewalk_battery_report_count=None,
                      rewalk_battery_report_last_seq=None)
        self.assertTrue(math.isfinite(
            _confirmation().rewalk_mean_residual_db))


if __name__ == "__main__":
    unittest.main()
