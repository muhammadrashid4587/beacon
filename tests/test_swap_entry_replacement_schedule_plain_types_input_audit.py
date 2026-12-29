"""SwapEntry/ReplacementSchedule re-audit (beacon 0.176.0).

Both constructors were audited in v0.133.0 and re-audited in
v0.168.0 (whole input first, hours normalise to float), but
following the BeaconForecast/DeploymentPlan re-audit
(v0.175.0) a gap remained: their text and container fields
did not normalise to plain builtin types, and subclasses can
lie about the checks. A bogus reason or status whose
``__eq__`` returns True passed membership (only the
horizon-agreement checks caught it, naming the wrong fault);
a falsy non-empty id, reason or status was stored as the
subclass it arrived as; and an entries list/tuple subclass
could lie about its entries — one carrying valid entries
whose ``__iter__``/``__len__`` report none was rejected as
empty, while one carrying none (or an unsorted work order)
whose ``__iter__`` yields a valid schedule was checked and
stored on the yielded entries, not the carried ones. Both
constructors now normalise every field to plain
``str``/``float``/tuple — reading the carried value, not the
subclass's override — and read emptiness, membership, the
reason and status agreements, the count, duplicates and the
soonest-swap order on the plain values, with the whole
input's types and finiteness (nan and a huge int included)
checked first. Loose shapes still construct: a whitespace
id, list entries, and a never swap.
"""

import math
import unittest

from beacon.schedule import ReplacementSchedule, SwapEntry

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


def _entry(**overrides):
    fields = dict(
        beacon_id="A", swap_by_hours=13.0, reason="2 dB noise",
        hours_to_dark=19.0, hours_to_rssi_loss_db=14.0,
        hours_to_extra_noise_db=13.0, status="ok")
    fields.update(overrides)
    return SwapEntry(**fields)


def _soon():
    return _entry(beacon_id="B", swap_by_hours=1.0,
                  hours_to_dark=3.0, hours_to_rssi_loss_db=2.0,
                  hours_to_extra_noise_db=1.0)


class SwapEntryPlainTypesTest(unittest.TestCase):
    def test_text_fields_normalise_to_plain_str(self):
        entry = _entry(beacon_id=_FalsyText("A"),
                       reason=_FalsyText("2 dB noise"),
                       status=_FalsyText("ok"))
        self.assertIs(type(entry.beacon_id), str)
        self.assertIs(type(entry.reason), str)
        self.assertIs(type(entry.status), str)
        self.assertEqual(entry, _entry())
        self.assertEqual(hash(entry), hash(_entry()))
        self.assertEqual(entry.to_dict()["beacon"], "A")
        self.assertEqual(entry.to_dict()["reason"], "2 dB noise")
        self.assertEqual(entry.to_dict()["status"], "ok")
        # An id/reason/status that claims to equal everything
        # is stored as the text it carries.
        equal = _entry(beacon_id=_EqualText("A"),
                       reason=_EqualText("2 dB noise"),
                       status=_EqualText("ok"))
        self.assertEqual(equal, _entry())
        self.assertFalse(equal.beacon_id == "B")
        self.assertFalse(equal.reason == "dark")
        self.assertFalse(equal.status == "dark")

    def test_lying_text_is_checked_on_carried_value(self):
        # An empty id claiming truthiness is still empty.
        with self.assertRaisesRegex(ValueError, "beacon id"):
            _entry(beacon_id=_TruthyEmpty(""))
        # A bogus reason/status claiming equality names
        # membership, not the horizon agreement.
        with self.assertRaisesRegex(
                ValueError, "swap reason must be one of"):
            _entry(reason=_EqualText("bogus"))
        with self.assertRaisesRegex(
                ValueError, "swap status must be one of"):
            _entry(status=_EqualText("bogus"))
        # A real reason/status that disagrees with the
        # horizons is still caught, lying equality
        # notwithstanding.
        with self.assertRaisesRegex(ValueError, "disagrees"):
            _entry(reason=_EqualText("dark"))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            _entry(status=_EqualText("dark"))

    def test_numbers_read_carried_value(self):
        # A swap-by carrying -5 whose __float__ reports 5.0
        # is negative, not stored as 5.0 (v0.174.0's
        # _hours_float, pinned here); likewise a horizon.
        with self.assertRaisesRegex(ValueError, "swap_by_hours"):
            _entry(swap_by_hours=_LyingFloat(-5.0))
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _entry(hours_to_dark=_LyingFloat(-5.0))
        entry = _entry(swap_by_hours=_LyingFloat(13.0))
        self.assertIs(type(entry.swap_by_hours), float)
        self.assertEqual(entry.swap_by_hours, 13.0)

    def test_whole_input_still_checked_first(self):
        # An empty (truthy-claiming) id beside a nan swap-by
        # names the swap-by; a bogus reason beside a huge
        # horizon names the horizon.
        with self.assertRaisesRegex(ValueError, "swap_by_hours"):
            _entry(beacon_id=_TruthyEmpty(""), swap_by_hours=NAN)
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _entry(reason=_EqualText("bogus"),
                   hours_to_dark=HUGE)

    def test_loose_shapes_still_construct(self):
        self.assertEqual(_entry(beacon_id=" ").beacon_id, " ")
        never = _entry(swap_by_hours=INF, reason="never",
                       hours_to_dark=INF, hours_to_rssi_loss_db=INF,
                       hours_to_extra_noise_db=INF)
        self.assertTrue(math.isinf(never.swap_by_hours))
        self.assertIsNone(never.to_dict()["swap_by_hours"])


class ReplacementSchedulePlainTypesTest(unittest.TestCase):
    def test_container_normalises_to_plain_tuple(self):
        soon, late = _soon(), _entry()
        for entries in (_LyingList([soon, late], []),
                        _LyingTuple((soon, late), ())):
            with self.subTest(entries=type(entries)):
                schedule = ReplacementSchedule(
                    entries=entries, ward_deadline_hours=0.0)
                self.assertIs(type(schedule.entries), tuple)
                self.assertEqual(schedule.entries, (soon, late))
                self.assertEqual(schedule, ReplacementSchedule(
                    entries=(soon, late),
                    ward_deadline_hours=0.0))
        # A caller's list is copied, not aliased.
        carried = [soon, late]
        schedule = ReplacementSchedule(
            entries=carried, ward_deadline_hours=0.0)
        carried.clear()
        self.assertEqual(schedule.entries, (soon, late))

    def test_lying_container_checked_on_carried_entries(self):
        soon, late = _soon(), _entry()
        # Carrying none, yielding a valid schedule: still empty.
        with self.assertRaisesRegex(ValueError, "at least one"):
            ReplacementSchedule(
                entries=_LyingList([], [soon]),
                ward_deadline_hours=0.0)
        with self.assertRaisesRegex(ValueError, "at least one"):
            ReplacementSchedule(
                entries=_LyingTuple((), (soon,)),
                ward_deadline_hours=0.0)
        # Carrying an unsorted work order, yielding a sorted
        # one: still unsorted.
        with self.assertRaisesRegex(ValueError, "soonest"):
            ReplacementSchedule(
                entries=_LyingList([late, soon], [soon, late]),
                ward_deadline_hours=0.0)
        # Carrying a duplicate, yielding distinct ids: still
        # a duplicate.
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ReplacementSchedule(
                entries=_LyingTuple((late, late), (soon, late)),
                ward_deadline_hours=0.0)
        # Carrying a non-entry, yielding entries: the carried
        # entry is named.
        with self.assertRaisesRegex(ValueError, "SwapEntry"):
            ReplacementSchedule(
                entries=_LyingList(["A"], [soon]),
                ward_deadline_hours=0.0)

    def test_duplicate_ids_read_plain_text(self):
        # An id claiming to equal everything does not invent
        # a duplicate, and a carried duplicate is not hidden.
        later = dict(swap_by_hours=20.0, hours_to_dark=30.0,
                     hours_to_rssi_loss_db=25.0,
                     hours_to_extra_noise_db=20.0)
        schedule = ReplacementSchedule(
            entries=(_entry(beacon_id=_EqualText("A")),
                     _entry(beacon_id="B", **later)),
            ward_deadline_hours=0.0)
        self.assertEqual(
            [e.beacon_id for e in schedule.entries], ["A", "B"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ReplacementSchedule(
                entries=(_entry(beacon_id=_EqualText("A")),
                         _entry(**later)),
                ward_deadline_hours=0.0)

    def test_whole_input_still_checked_first(self):
        # No carried entries beside a nan deadline names the
        # deadline, lying container notwithstanding.
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(
                entries=_LyingList([], [_soon()]),
                ward_deadline_hours=NAN)
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(
                entries=(_entry(),),
                ward_deadline_hours=_LyingFloat(-5.0))
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(
                entries=(_entry(),), ward_deadline_hours=HUGE)

    def test_loose_shapes_still_construct(self):
        never = dict(swap_by_hours=INF, reason="never",
                     hours_to_dark=INF, hours_to_rssi_loss_db=INF,
                     hours_to_extra_noise_db=INF)
        schedule = ReplacementSchedule(
            entries=[_entry(**never),
                     _entry(beacon_id="B", **never),
                     _entry(beacon_id="C", **never)],
            ward_deadline_hours=INF)
        self.assertTrue(math.isinf(schedule.ward_deadline_hours))
        self.assertIsNone(
            schedule.to_dict()["ward_deadline_hours"])


if __name__ == "__main__":
    unittest.main()
