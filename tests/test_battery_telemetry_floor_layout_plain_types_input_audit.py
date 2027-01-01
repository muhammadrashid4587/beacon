"""BatteryTelemetry/FloorLayoutVerdict re-audit (beacon 0.179.0).

Following the BatteryModel/ForecastCheck re-audit (v0.178.0),
``BatteryTelemetry`` and the ``FloorLayoutVerdict`` /
``LayoutValidation`` pair got the plain-type audit.
``BatteryTelemetry``'s fields are all numeric and already
normalise to plain ``float`` through ``_finite_float`` (itself
re-audited in v0.172.0), so a numeric subclass is read by its
carried value; that is pinned here. The verdict pair had real
gaps: a bogus status whose ``__eq__`` returns True passed
membership, a zero/two-beacon count whose ``__lt__`` returns
False passed the count checks, a blank warning whose
``strip()`` returns text passed blankness, a warnings or
verdicts list/tuple subclass could carry items while
reporting none (or none while yielding some), and a score
whose ``degenerate_points`` is a falsy int subclass carrying
a positive count let an ``ok`` verdict claim no degenerate
points. Both constructors now normalise every field to plain
``int``/``str``/tuple (the sigma already normalised to plain
``float``), reading the carried value rather than the
subclass's override, and read the count range, membership,
blankness, status relations, verdict count and floor order
on the plain values, with the whole input's types and
finiteness (nan and a huge int included) checked first.
``LayoutValidation.by_floor`` reads its floor argument as a
plain int too. Loose shapes still construct: a basement
floor, list warnings/verdicts, a cannot_triangulate verdict
with three or more beacons, and zero-noise telemetry.
"""

import random
import unittest

from beacon import BatteryTelemetry
from beacon.placement import LayoutScore
from beacon.validation import FloorLayoutVerdict, LayoutValidation

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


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


class _BlankWarning(str):
    """A blank warning whose strip() claims text."""

    def strip(self, *args):
        return "thin corner"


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


class _FalsyInt(int):
    """A positive int that claims to be falsy."""

    def __bool__(self):
        return False


class _EqualInt(int):
    """An int that claims to equal everything."""

    def __eq__(self, other):
        return True

    def __hash__(self):
        return int.__hash__(self)


class _HidingList(list):
    """A list that carries items but iterates/lengths as empty."""

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0


class _InventingTuple(tuple):
    """An empty tuple that iterates as if it carried an item."""

    def __iter__(self):
        return iter(("thin corner",))

    def __len__(self):
        return 1


def _score(**overrides):
    fields = dict(mean_semi_major=4.0, worst_semi_major=8.0,
                  worst_point=(0.5, 2.5), degenerate_points=0,
                  n_points=240)
    fields.update(overrides)
    return LayoutScore(**fields)


def _verdict(**overrides):
    fields = dict(floor=0, n_beacons=4, status="ok",
                  score=_score(), warnings=())
    fields.update(overrides)
    return FloorLayoutVerdict(**fields)


def _cannot(floor=0, **overrides):
    fields = dict(floor=floor, n_beacons=2,
                  status="cannot_triangulate", score=None,
                  warnings=("only 2 beacons",))
    fields.update(overrides)
    return FloorLayoutVerdict(**fields)


class BatteryTelemetryPlainTypesTest(unittest.TestCase):
    def test_numeric_subclasses_read_by_carried_value(self):
        # Carrying a negative noise, reporting 0.5: rejected.
        with self.assertRaisesRegex(ValueError, "noise"):
            BatteryTelemetry(noise=_LyingFloat(-0.1))
        with self.assertRaisesRegex(ValueError, "quantum"):
            BatteryTelemetry(quantum=_LyingFloat(0.0))
        with self.assertRaisesRegex(ValueError, "dropout"):
            BatteryTelemetry(dropout=_LyingFloat(1.0))
        telemetry = BatteryTelemetry(
            noise=_LyingFloat(0.0), quantum=_LyingFloat(0.01),
            dropout=_LyingInt(0))
        for value in (telemetry.noise, telemetry.quantum,
                      telemetry.dropout):
            self.assertIs(type(value), float)
        self.assertEqual(
            telemetry.report(0.5, random.Random(1)), 0.5)

    def test_whole_input_and_loose_shapes(self):
        with self.assertRaisesRegex(ValueError, "quantum"):
            BatteryTelemetry(noise=-1, quantum=NAN)
        with self.assertRaisesRegex(ValueError, "dropout"):
            BatteryTelemetry(quantum=0, dropout=HUGE)
        with self.assertRaisesRegex(ValueError, "noise"):
            BatteryTelemetry(noise=INF, dropout="x")
        telemetry = BatteryTelemetry(noise=0, dropout=0)
        self.assertEqual(
            telemetry.report(1, random.Random(1)), 1.0)


class FloorLayoutVerdictPlainTypesTest(unittest.TestCase):
    def test_lying_status_count_and_warning_rejected(self):
        with self.assertRaisesRegex(ValueError, "layout status"):
            _verdict(status=_EqualText("bogus"))
        with self.assertRaisesRegex(ValueError, "n_beacons"):
            _verdict(n_beacons=_LyingInt(0))
        # Two beacons cannot triangulate, however __lt__ lies.
        with self.assertRaisesRegex(ValueError, "triangulates"):
            _verdict(n_beacons=_LyingInt(2))
        with self.assertRaisesRegex(ValueError, "warnings"):
            _cannot(warnings=(_BlankWarning("  "),))
        # An ok verdict with a carried warning, hidden by the
        # container, is still an ok verdict with warnings.
        with self.assertRaisesRegex(ValueError, "ok verdict"):
            _verdict(warnings=_HidingList(["thin corner"]))
        # A thin verdict whose warnings only exist in
        # __iter__ has no warnings.
        with self.assertRaisesRegex(ValueError, "thin verdict"):
            _verdict(status="thin", warnings=_InventingTuple())
        # A falsy degenerate count carrying 3 blocks ok.
        with self.assertRaisesRegex(ValueError, "ok verdict"):
            _verdict(score=_score(
                degenerate_points=_FalsyInt(3)))

    def test_valid_subclasses_normalise_to_plain_types(self):
        verdict = FloorLayoutVerdict(
            floor=_LyingInt(-1), n_beacons=_LyingInt(4),
            status=_FalsyText("thin"), score=_score(),
            warnings=_HidingList([_FalsyText("thin corner")]))
        self.assertIs(type(verdict.floor), int)
        self.assertIs(type(verdict.n_beacons), int)
        self.assertIs(type(verdict.status), str)
        self.assertIs(type(verdict.warnings), tuple)
        self.assertIs(type(verdict.warnings[0]), str)
        self.assertEqual(verdict, FloorLayoutVerdict(
            floor=-1, n_beacons=4, status="thin",
            score=_score(), warnings=("thin corner",)))
        self.assertEqual(hash(verdict), hash(FloorLayoutVerdict(
            floor=-1, n_beacons=4, status="thin",
            score=_score(), warnings=("thin corner",))))

    def test_whole_input_before_membership_and_relations(self):
        # A bogus eq-True status beside non-string warnings
        # names the warnings' type.
        with self.assertRaisesRegex(ValueError, "warnings"):
            _verdict(status=_EqualText("bogus"), warnings=(7,))
        # A lying zero count beside a non-score names the score.
        with self.assertRaisesRegex(ValueError, "LayoutScore"):
            _verdict(n_beacons=_LyingInt(0), score=(4.0, 8.0))
        # Loose shapes still construct.
        _cannot(floor=-1, n_beacons=3,
                warnings=["collinear beacons"])


class LayoutValidationPlainTypesTest(unittest.TestCase):
    def test_lying_container_and_floor_order(self):
        # Carrying no verdicts but yielding one in __iter__:
        # still empty, never ok.
        class _InventingVerdicts(tuple):
            def __iter__(self):
                return iter((_cannot(),))

            def __len__(self):
                return 1

        with self.assertRaisesRegex(ValueError, "at least one"):
            LayoutValidation(verdicts=_InventingVerdicts())
        # Duplicate floors, one carried by a lying int in the
        # verdict, are still duplicates.
        with self.assertRaisesRegex(ValueError, "floor order"):
            LayoutValidation(verdicts=[
                _cannot(floor=_LyingInt(0)), _cannot(floor=0)])
        with self.assertRaisesRegex(ValueError, "floor order"):
            LayoutValidation(verdicts=[
                _cannot(floor=1), _cannot(floor=0)])

    def test_valid_subclasses_normalise_and_by_floor(self):
        validation = LayoutValidation(
            verdicts=_HidingList([_cannot(floor=0),
                                  _verdict(floor=1)]),
            sigma_rssi_db=_LyingFloat(2.0))
        self.assertIs(type(validation.verdicts), tuple)
        self.assertEqual(len(validation.verdicts), 2)
        self.assertIs(type(validation.sigma_rssi_db), float)
        self.assertEqual(validation.sigma_rssi_db, 2.0)
        self.assertFalse(validation.ok)
        # An eq-True floor argument matches only its own floor.
        self.assertEqual(
            validation.by_floor(_EqualInt(1)).floor, 1)
        self.assertIsNone(validation.by_floor(_EqualInt(9)))

    def test_whole_input_before_count_and_order(self):
        with self.assertRaisesRegex(ValueError, "sigma"):
            LayoutValidation(verdicts=[], sigma_rssi_db=NAN)
        with self.assertRaisesRegex(ValueError, "sigma"):
            LayoutValidation(
                verdicts=[_cannot(floor=1), _cannot(floor=0)],
                sigma_rssi_db=HUGE)
        with self.assertRaisesRegex(
                ValueError, "FloorLayoutVerdict"):
            LayoutValidation(
                verdicts=_HidingList(["nope"]),
                sigma_rssi_db=2.0)


if __name__ == "__main__":
    unittest.main()
