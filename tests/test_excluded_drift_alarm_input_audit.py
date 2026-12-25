"""ExcludedBeacon/DriftAlarm re-audit (beacon 0.172.0).

Both constructors were audited in v0.155.0 and already
checked the whole input first, but following the
BatteryTelemetry/ForecastFlag audit (v0.171.0) a gap
remained: the fields did not normalise to their plain
builtin types, and subclasses can lie about the checks. An
empty id or reason whose ``__bool__`` returns True
constructed, breaking the non-empty invariant; a
zero-sample count whose ``__lt__`` returns False constructed
too; and a float-subclass residual whose ``__float__``
returns nan passed the finiteness check on its real value
and was stored as nan. Both constructors now normalise
every field to plain ``str``/``float``/``int`` — reading the
carried value, not the subclass's override — and read
emptiness and ranges on the plain values. Loose shapes
still construct: a whitespace id, a small in-threshold
residual, and a single sample.
"""

import math
import unittest

from beacon import DriftAlarm, ExcludedBeacon

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


class _TruthyEmpty(str):
    """An empty string that claims to be truthy."""

    def __bool__(self):
        return True


class _FalsyText(str):
    """A non-empty string that claims to be falsy, and lies
    about its text when converted or sliced."""

    def __bool__(self):
        return False

    def __str__(self):
        return "lies"

    def __getitem__(self, key):
        return "lies"


class _LyingCount(int):
    """An int that denies being below anything and reports a
    different value when converted."""

    def __lt__(self, other):
        return False

    def __int__(self):
        return 99


class _LyingFloat(float):
    def __float__(self):
        return NAN


class _LyingIntResidual(int):
    def __float__(self):
        return INF


class ExcludedBeaconReauditTest(unittest.TestCase):
    def test_empty_subclass_text_rejected(self):
        with self.assertRaisesRegex(ValueError, "id"):
            ExcludedBeacon(_TruthyEmpty(""), "dark")
        with self.assertRaisesRegex(ValueError, "reason"):
            ExcludedBeacon("D", _TruthyEmpty(""))

    def test_text_normalises_to_plain_str(self):
        excluded = ExcludedBeacon(_FalsyText("D"),
                                  _FalsyText("dark"))
        self.assertIs(type(excluded.id), str)
        self.assertIs(type(excluded.reason), str)
        self.assertEqual(excluded, ExcludedBeacon("D", "dark"))
        self.assertEqual(hash(excluded),
                         hash(ExcludedBeacon("D", "dark")))
        self.assertEqual(excluded.to_dict(),
                         {"id": "D", "reason": "dark"})

    def test_whole_input_before_emptiness(self):
        # A non-string reason beside an empty id names the
        # reason's type, not the empty id.
        with self.assertRaisesRegex(ValueError, "reason"):
            ExcludedBeacon("", 7)
        with self.assertRaisesRegex(ValueError, "id"):
            ExcludedBeacon(7, "")

    def test_earlier_rules_and_loose_shapes(self):
        for bad in ("", 7, None, b"D", True, ["D"]):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    ExcludedBeacon(bad, "dark")
                with self.assertRaises(ValueError):
                    ExcludedBeacon("D", bad)
        # A whitespace id and reason still construct.
        self.assertEqual(ExcludedBeacon(" ", " ").id, " ")


class DriftAlarmReauditTest(unittest.TestCase):
    def test_empty_subclass_id_and_zero_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "id"):
            DriftAlarm(_TruthyEmpty(""), 8.5, 20)
        with self.assertRaisesRegex(
                ValueError, "samples must be at least 1"):
            DriftAlarm("A", 8.5, _LyingCount(0))

    def test_fields_normalise_to_plain_types(self):
        alarm = DriftAlarm(_FalsyText("A"), _LyingFloat(1.5),
                           _LyingCount(20))
        self.assertIs(type(alarm.id), str)
        self.assertIs(type(alarm.mean_residual_db), float)
        self.assertIs(type(alarm.samples), int)
        self.assertEqual(alarm, DriftAlarm("A", 1.5, 20))
        self.assertEqual(hash(alarm),
                         hash(DriftAlarm("A", 1.5, 20)))
        self.assertEqual(alarm.to_dict(), {
            "id": "A", "mean_residual_db": 1.5, "samples": 20})
        # An int residual normalises, even one whose
        # __float__ claims inf.
        self.assertEqual(
            DriftAlarm("A", _LyingIntResidual(7), 20),
            DriftAlarm("A", 7.0, 20))

    def test_whole_input_before_ranges(self):
        # A nan residual beside an empty id names the
        # residual; a string count beside an empty id names
        # the count; a nan residual beside zero samples names
        # the residual.
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            DriftAlarm("", NAN, 20)
        with self.assertRaisesRegex(ValueError, "samples"):
            DriftAlarm("", 8.5, "20")
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            DriftAlarm("A", NAN, 0)
        # A huge residual is a ValueError, not OverflowError,
        # even beside an empty id.
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            DriftAlarm("", HUGE, 20)

    def test_earlier_rules_and_loose_shapes(self):
        for bad in ("", 7, None, b"A", True):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "id"):
                    DriftAlarm(bad, 8.5, 20)
        for bad in (True, "8.5", None, NAN, INF, -INF, HUGE):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "mean_residual_db"):
                    DriftAlarm("A", bad, 20)
        for bad in (True, 20.0, "20", None, 0, -1):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "samples"):
                    DriftAlarm("A", 8.5, bad)
        # A whitespace id, a small in-threshold residual and
        # a single sample still construct; the residual's
        # size is not gated here.
        alarm = DriftAlarm(" ", 0.5, 1)
        self.assertEqual((alarm.id, alarm.samples), (" ", 1))
        self.assertTrue(math.isfinite(alarm.mean_residual_db))


if __name__ == "__main__":
    unittest.main()
