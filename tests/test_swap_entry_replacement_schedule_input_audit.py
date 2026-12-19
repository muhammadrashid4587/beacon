"""SwapEntry/ReplacementSchedule re-audit (0.168.0).

Both constructors were validated in the deployment/schedule
audit (v0.133.0), but following the
BeaconForecast/DeploymentPlan audit (v0.167.0) three gaps
remained. The whole input was not checked first: an empty id
beside a nan swap-by named the id, a negative swap-by beside
a string horizon named the swap-by's sign, a reason that
disagrees with the horizons beside a non-string status named
the reason, no entries beside a nan deadline named the empty
entries, and a duplicated beacon beside a string deadline
named the duplicate, rather than the field that is actually
bad. A horizon or deadline too large to convert (``10**400``)
must raise ``ValueError``, not ``OverflowError``. And the
numbers did not normalise: a hand-built entry or schedule
carried ints where ``replacement_schedule`` emits floats.
The constructors now check every field's type and finiteness
before the id's emptiness, signs, reason/status membership,
the reason/swap/status relations, entry count, duplicate ids
or soonest-swap order, and normalise the hours to float.
Loose shapes still construct: a whitespace id, tie reasons,
a never swap, and list entries.
"""

import math
import unittest

from beacon import BatteryModel, plan_deployment, replacement_schedule
from beacon.schedule import ReplacementSchedule, SwapEntry

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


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


class SwapEntryReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        entry = _entry(swap_by_hours=13, hours_to_dark=19,
                       hours_to_rssi_loss_db=14,
                       hours_to_extra_noise_db=13)
        for value in (entry.swap_by_hours, entry.hours_to_dark,
                      entry.hours_to_rssi_loss_db,
                      entry.hours_to_extra_noise_db):
            self.assertIsInstance(value, float)
        self.assertEqual(entry, _entry())
        self.assertEqual(hash(entry), hash(_entry()))
        # Entries through the scheduler carry floats too.
        made = replacement_schedule(
            plan_deployment({"A": BatteryModel()}),
            lead_time_hours=2)
        self.assertIsInstance(made.entries[0].swap_by_hours, float)
        self.assertIsInstance(made.ward_deadline_hours, float)

    def test_whole_input_before_emptiness_sign_and_membership(self):
        # An empty id beside a nan swap-by names the swap-by.
        with self.assertRaisesRegex(ValueError, "swap_by_hours"):
            _entry(beacon_id="", swap_by_hours=NAN)
        # A negative swap-by beside a string horizon names
        # the horizon's type.
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _entry(swap_by_hours=-1.0, hours_to_dark="19")
        # A bogus reason beside a nan horizon names the
        # horizon, not the reason membership.
        with self.assertRaisesRegex(ValueError, "hours_to_dark"):
            _entry(reason="bogus", hours_to_dark=NAN)
        # A reason that disagrees with the horizons beside a
        # non-string status names the status.
        with self.assertRaisesRegex(ValueError, "swap status"):
            _entry(reason="dark", status=7)
        # A swap after its milestone beside a non-string
        # reason names the reason.
        with self.assertRaisesRegex(ValueError, "swap reason"):
            _entry(swap_by_hours=14.0, reason=None)
        # Negative hours beside a non-string status name the
        # status.
        with self.assertRaisesRegex(ValueError, "swap status"):
            _entry(hours_to_dark=-1.0, status=None)
        # Within the second pass the empty id is named before
        # the swap-by's sign (field order again).
        with self.assertRaisesRegex(ValueError, "beacon id"):
            _entry(beacon_id="", swap_by_hours=-1.0)

    def test_huge_hours_are_value_error_not_overflow(self):
        for field in ("swap_by_hours", "hours_to_dark",
                      "hours_to_rssi_loss_db",
                      "hours_to_extra_noise_db"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    _entry(**{field: HUGE})

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(beacon_id=""), dict(beacon_id=7),
                dict(swap_by_hours=NAN), dict(swap_by_hours=-1.0),
                dict(swap_by_hours=True), dict(swap_by_hours="13"),
                dict(reason="bogus"), dict(reason=None),
                dict(status="bogus"), dict(status=None),
                dict(hours_to_dark=NAN),
                dict(hours_to_rssi_loss_db=-INF),
                dict(hours_to_extra_noise_db=-1.0),
                dict(reason="dark"), dict(reason="3 dB loss"),
                dict(reason="never"),
                dict(swap_by_hours=14.0), dict(swap_by_hours=INF),
                dict(hours_to_dark=0.0, hours_to_rssi_loss_db=0.0,
                     hours_to_extra_noise_db=0.0, swap_by_hours=0.0,
                     reason="dark", status="ok"),
                dict(hours_to_rssi_loss_db=0.0, swap_by_hours=0.0,
                     reason="3 dB loss", status="ok")):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _entry(**overrides)
        # A whitespace id, tie reasons and a never swap still
        # construct.
        self.assertEqual(_entry(beacon_id=" ").beacon_id, " ")
        loss = _entry(swap_by_hours=1, reason="3 dB loss",
                      hours_to_rssi_loss_db=5,
                      hours_to_extra_noise_db=5)
        self.assertEqual(loss.reason, "3 dB loss")
        never = _entry(swap_by_hours=INF, reason="never",
                       hours_to_dark=INF, hours_to_rssi_loss_db=INF,
                       hours_to_extra_noise_db=INF)
        self.assertIsNone(never.to_dict()["swap_by_hours"])


class ReplacementScheduleReauditTest(unittest.TestCase):
    def test_deadline_normalises_to_float(self):
        schedule = ReplacementSchedule(entries=[_entry()],
                                       ward_deadline_hours=0)
        self.assertEqual(schedule.ward_deadline_hours, 0.0)
        self.assertIsInstance(schedule.ward_deadline_hours, float)
        self.assertIsInstance(schedule.entries, tuple)
        self.assertEqual(schedule, ReplacementSchedule(
            entries=(_entry(),), ward_deadline_hours=0.0))
        self.assertEqual(hash(schedule), hash(ReplacementSchedule(
            entries=(_entry(),), ward_deadline_hours=0.0)))

    def test_whole_input_before_count_duplicates_and_order(self):
        soon, late = _soon(), _entry()
        # No entries beside a nan deadline names the deadline.
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(entries=(),
                                ward_deadline_hours=NAN)
        # A duplicated beacon beside a string deadline names
        # the deadline, not the duplicate.
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(entries=(late, late),
                                ward_deadline_hours="0")
        # An unsorted schedule beside a bool deadline likewise.
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(entries=(late, soon),
                                ward_deadline_hours=True)
        # A non-entry element is a type error, named even
        # beside a nan deadline (field order, first pass).
        with self.assertRaisesRegex(ValueError, "SwapEntry"):
            ReplacementSchedule(entries=("A",),
                                ward_deadline_hours=NAN)
        # Within the second pass the empty entries are named
        # before the deadline's sign.
        with self.assertRaisesRegex(ValueError, "at least one"):
            ReplacementSchedule(entries=(),
                                ward_deadline_hours=-1.0)

    def test_huge_deadline_is_value_error_not_overflow(self):
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(entries=(_entry(),),
                                ward_deadline_hours=HUGE)
        # Even beside no entries at all.
        with self.assertRaisesRegex(
                ValueError, "ward_deadline_hours"):
            ReplacementSchedule(entries=(),
                                ward_deadline_hours=HUGE)

    def test_earlier_relations_unchanged(self):
        soon, late = _soon(), _entry()
        for entries, deadline in (
                ((), 0.0), ((late, late), 0.0),
                ((late, soon), 0.0), ((soon, late), 999.0),
                ((soon, late), NAN), ((soon, late), True),
                ((soon, late), -1.0),
                ("AB", 0.0), ((soon, "B"), 0.0), (None, 0.0)):
            with self.subTest(entries=entries, deadline=deadline):
                with self.assertRaises(ValueError):
                    ReplacementSchedule(
                        entries=entries,
                        ward_deadline_hours=deadline)
        # List entries and an inf deadline on a ward that never
        # drops below three lit still construct.
        never = _entry(swap_by_hours=INF, reason="never",
                       hours_to_dark=INF, hours_to_rssi_loss_db=INF,
                       hours_to_extra_noise_db=INF)
        schedule = ReplacementSchedule(
            entries=[never, _entry(beacon_id="B",
                                   swap_by_hours=INF,
                                   reason="never",
                                   hours_to_dark=INF,
                                   hours_to_rssi_loss_db=INF,
                                   hours_to_extra_noise_db=INF),
                     _entry(beacon_id="C", swap_by_hours=INF,
                            reason="never", hours_to_dark=INF,
                            hours_to_rssi_loss_db=INF,
                            hours_to_extra_noise_db=INF)],
            ward_deadline_hours=INF)
        self.assertTrue(math.isinf(schedule.ward_deadline_hours))
        self.assertIsNone(schedule.to_dict()["ward_deadline_hours"])


if __name__ == "__main__":
    unittest.main()
