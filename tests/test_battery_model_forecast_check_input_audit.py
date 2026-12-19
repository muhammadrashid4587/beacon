"""BatteryModel/ForecastCheck re-audit (0.170.0).

BatteryModel was validated in v0.132.0 and ForecastCheck in
v0.136.0, but following the FingerprintMap audit (v0.169.0)
gaps remained. A BatteryModel field too large to convert
(``10**400``) crashed with ``OverflowError`` from
``math.isfinite`` instead of raising ``ValueError``, and its
numbers did not normalise, so a hand-built model carried ints
where the defaults carry floats. ForecastCheck did not check
the whole input first: an empty beacon beside nan hours named
the beacon, a bogus milestone beside a non-string status named
the milestone, a never/finite disagreement beside a non-string
outcome named the disagreement, and a negative active frame
beside a string alarm frame named the active frame's sign,
rather than the field that is actually bad — and its hours
did not normalise either. Both constructors now check every
field's type and finiteness before emptiness, membership,
signs, ranges or relations, and normalise the numbers to
float. Loose shapes still construct: a zero-drain model with a
zero cutoff and zero loss/noise, a whitespace beacon id, a
never forecast contradicted by an early alarm, and a pending
check.
"""

import math
import unittest

from beacon import BatteryModel
from beacon.replay import ForecastCheck

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


def _check(**overrides):
    fields = dict(beacon="A", milestone="dark", hours=1.0,
                  status="ok", outcome="confirmed",
                  first_alarm_frame=2, first_active_frame=0)
    fields.update(overrides)
    return ForecastCheck(**fields)


class BatteryModelReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        model = BatteryModel(initial=1, drain_rate_per_hour=0,
                             cutoff=0, max_rssi_loss_db=6,
                             max_extra_noise_db=3)
        for value in (model.initial, model.drain_rate_per_hour,
                      model.cutoff, model.max_rssi_loss_db,
                      model.max_extra_noise_db):
            self.assertIsInstance(value, float)
        self.assertEqual(model, BatteryModel(
            drain_rate_per_hour=0.0, cutoff=0.0))
        self.assertEqual(hash(model), hash(BatteryModel(
            drain_rate_per_hour=0.0, cutoff=0.0)))
        self.assertIsInstance(BatteryModel().initial, float)

    def test_huge_int_is_value_error_not_overflow(self):
        for label in ("initial", "drain_rate_per_hour", "cutoff",
                      "max_rssi_loss_db", "max_extra_noise_db"):
            with self.assertRaisesRegex(ValueError, label):
                BatteryModel(**{label: HUGE})
            with self.assertRaisesRegex(ValueError, label):
                BatteryModel(**{label: -HUGE})

    def test_whole_input_before_ranges(self):
        # An out-of-range initial beside a string drain names
        # the drain's type.
        with self.assertRaisesRegex(
                ValueError, "drain_rate_per_hour"):
            BatteryModel(initial=2, drain_rate_per_hour="x")
        # A negative drain beside a nan cutoff names the cutoff.
        with self.assertRaisesRegex(ValueError, "cutoff"):
            BatteryModel(drain_rate_per_hour=-1, cutoff=NAN)
        # A cutoff at the initial beside a bool loss names
        # the loss.
        with self.assertRaisesRegex(
                ValueError, "max_rssi_loss_db"):
            BatteryModel(cutoff=1, max_rssi_loss_db=True)
        # A negative loss beside a huge noise names the noise
        # (as ValueError, not OverflowError).
        with self.assertRaisesRegex(
                ValueError, "max_extra_noise_db"):
            BatteryModel(max_rssi_loss_db=-1,
                         max_extra_noise_db=HUGE)

    def test_ranges_still_rejected_and_loose_shapes_construct(self):
        for kwargs in (dict(initial=0), dict(initial=1.5),
                       dict(drain_rate_per_hour=-0.1),
                       dict(cutoff=-0.1), dict(cutoff=1.0),
                       dict(initial=0.5, cutoff=0.5),
                       dict(max_rssi_loss_db=-1),
                       dict(max_extra_noise_db=-1),
                       dict(initial=True), dict(cutoff="0"),
                       dict(drain_rate_per_hour=INF)):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                BatteryModel(**kwargs)
        # Zero drain, zero cutoff, zero loss/noise: a beacon
        # that never declines still constructs.
        model = BatteryModel(drain_rate_per_hour=0, cutoff=0,
                             max_rssi_loss_db=0,
                             max_extra_noise_db=0)
        self.assertEqual(model.level_at(3600), 1.0)
        self.assertFalse(model.is_dark(0.5))


class ForecastCheckReauditTest(unittest.TestCase):
    def test_hours_normalise_to_float(self):
        check = _check(hours=1)
        self.assertIsInstance(check.hours, float)
        self.assertEqual(check, _check())
        self.assertEqual(hash(check), hash(_check()))
        never = _check(milestone="never", hours=INF,
                       outcome="contradicted")
        self.assertTrue(math.isinf(never.hours))

    def test_whole_input_before_emptiness_membership_and_signs(self):
        # An empty beacon beside nan hours names the hours.
        with self.assertRaisesRegex(ValueError, "hours"):
            _check(beacon="", hours=NAN)
        # A bogus milestone beside a non-string status names
        # the status.
        with self.assertRaisesRegex(ValueError, "status"):
            _check(milestone="bogus", status=7)
        # A never/finite disagreement beside a non-string
        # outcome names the outcome.
        with self.assertRaisesRegex(ValueError, "outcome"):
            _check(milestone="never", outcome=None)
        # A bogus status beside a bool active frame names
        # the frame's type.
        with self.assertRaisesRegex(
                ValueError, "first_active_frame"):
            _check(status="bogus", first_active_frame=True)
        # A negative active frame beside a string alarm frame
        # names the alarm frame's type, not the sign.
        with self.assertRaisesRegex(
                ValueError, "first_alarm_frame"):
            _check(first_active_frame=-1, first_alarm_frame="2")
        # A pending outcome carrying an alarm beside huge
        # hours names the hours, as ValueError.
        with self.assertRaisesRegex(ValueError, "hours"):
            _check(outcome="pending", hours=HUGE)
        # A non-string beacon beside a non-string milestone
        # names the beacon (field order within the type pass).
        with self.assertRaisesRegex(ValueError, "beacon"):
            _check(beacon=5, milestone=7)

    def test_relations_still_rejected_and_loose_shapes_construct(self):
        for overrides in (
                dict(beacon=""), dict(milestone="soon"),
                dict(hours=-1), dict(hours=True),
                dict(milestone="never"), dict(hours=INF),
                dict(status="fine"), dict(outcome="maybe"),
                dict(first_active_frame=-1),
                dict(first_alarm_frame=-1),
                dict(first_alarm_frame=0),
                dict(first_alarm_frame=None),
                dict(outcome="pending"),
                dict(outcome="not observed"),
                dict(milestone="never", hours=INF)):
            with self.assertRaises(
                    ValueError, msg=repr(overrides)):
                _check(**overrides)
        # A whitespace id, a pending check, and a never
        # forecast contradicted by an early alarm construct.
        _check(beacon=" ")
        _check(outcome="pending", first_alarm_frame=None)
        _check(milestone="never", hours=INF,
               outcome="contradicted")
        _check(hours=0, status="dark")


if __name__ == "__main__":
    unittest.main()
