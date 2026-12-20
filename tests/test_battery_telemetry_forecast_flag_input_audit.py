"""BatteryTelemetry/ForecastFlag re-audit (0.171.0).

BatteryTelemetry was audited in v0.152.0 and ForecastFlag in
v0.155.0, but following the BatteryModel/ForecastCheck audit
(v0.170.0) gaps remained. BatteryTelemetry's numbers did not
normalise, so a hand-built telemetry carried ints where the
defaults carry floats. ForecastFlag checked every field's
type whole first, but deferred nan hours to the range pass,
so an empty beacon beside nan hours named the beacon and a
bogus milestone beside a nan horizon named the milestone,
rather than the field that is actually bad. Both constructors
now check every field's type and finiteness (nan hours
included, +inf never still legitimate) before emptiness,
membership, signs, ranges or relations, and normalise the
numbers to float. Loose shapes still construct: a silent,
whole-range-quantum telemetry, a whitespace beacon id, a
never flag, and a flag whose horizons elapsed time floored
at zero under its plan-time status.
"""

import math
import random
import unittest

from beacon import BatteryTelemetry, ForecastFlag

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


def _flag(**overrides):
    fields = dict(beacon_id="A", milestone="dark", hours=3.0,
                  status="ok", hours_to_dark=3.0,
                  hours_to_rssi_loss_db=5.0,
                  hours_to_extra_noise_db=7.0)
    fields.update(overrides)
    return ForecastFlag(**fields)


class BatteryTelemetryReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        telemetry = BatteryTelemetry(noise=0, quantum=1,
                                     dropout=0)
        for value in (telemetry.noise, telemetry.quantum,
                      telemetry.dropout):
            self.assertIsInstance(value, float)
        self.assertEqual(telemetry, BatteryTelemetry(
            noise=0.0, quantum=1.0, dropout=0.0))
        self.assertEqual(hash(telemetry), hash(BatteryTelemetry(
            noise=0.0, quantum=1.0, dropout=0.0)))
        self.assertIsInstance(BatteryTelemetry().noise, float)
        # The normalised ints still report as before.
        self.assertEqual(
            telemetry.report(0.4, random.Random(1)), 0.0)
        self.assertEqual(
            telemetry.report(0.6, random.Random(1)), 1.0)

    def test_whole_input_before_ranges(self):
        # A negative noise beside a string quantum names the
        # quantum's type.
        with self.assertRaisesRegex(ValueError, "quantum"):
            BatteryTelemetry(noise=-1, quantum="x")
        # A zero quantum beside a nan dropout names the
        # dropout.
        with self.assertRaisesRegex(ValueError, "dropout"):
            BatteryTelemetry(quantum=0, dropout=NAN)
        # A dropout of 1 beside a huge noise names the noise
        # (as ValueError, not OverflowError).
        with self.assertRaisesRegex(ValueError, "noise"):
            BatteryTelemetry(dropout=1, noise=HUGE)

    def test_ranges_still_rejected_and_loose_shapes_construct(self):
        for kwargs in (dict(noise=-0.1), dict(quantum=0),
                       dict(quantum=-0.01), dict(dropout=-0.1),
                       dict(dropout=1), dict(noise=True),
                       dict(quantum="0.01"), dict(dropout=INF),
                       dict(noise=NAN), dict(quantum=HUGE)):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                BatteryTelemetry(**kwargs)
        # No noise, no dropout, a quantum above the whole
        # range: still constructs and reports the clamp.
        telemetry = BatteryTelemetry(noise=0, quantum=2,
                                     dropout=0)
        self.assertEqual(
            telemetry.report(0.9, random.Random(1)), 0.0)


class ForecastFlagReauditTest(unittest.TestCase):
    def test_hours_normalise_to_float(self):
        flag = _flag(hours=3, hours_to_dark=3,
                     hours_to_rssi_loss_db=5,
                     hours_to_extra_noise_db=7)
        for value in (flag.hours, flag.hours_to_dark,
                      flag.hours_to_rssi_loss_db,
                      flag.hours_to_extra_noise_db):
            self.assertIsInstance(value, float)
        self.assertEqual(flag, _flag())
        self.assertEqual(hash(flag), hash(_flag()))

    def test_whole_input_before_emptiness_and_membership(self):
        # An empty beacon beside nan hours names the hours.
        with self.assertRaisesRegex(ValueError, "hours"):
            _flag(beacon_id="", hours=NAN)
        # A bogus milestone beside a nan horizon names the
        # horizon.
        with self.assertRaisesRegex(
                ValueError, "hours_to_dark"):
            _flag(milestone="bogus", hours_to_dark=NAN)
        # A bogus status beside a nan horizon names the
        # horizon.
        with self.assertRaisesRegex(
                ValueError, "hours_to_extra_noise_db"):
            _flag(status="bogus", hours_to_extra_noise_db=NAN)
        # Nan hours beside a non-string status names the
        # hours (field order in the type/finiteness pass, as
        # in the SwapEntry/ForecastCheck audits).
        with self.assertRaisesRegex(ValueError, "hours"):
            _flag(hours=NAN, status=7)
        # A never/finite disagreement beside a string horizon
        # names the horizon's type.
        with self.assertRaisesRegex(
                ValueError, "hours_to_rssi_loss_db"):
            _flag(milestone="never",
                  hours_to_rssi_loss_db="5")
        # A negative horizon beside huge hours names the
        # hours, as ValueError not OverflowError.
        with self.assertRaisesRegex(ValueError, "hours"):
            _flag(hours=HUGE, hours_to_dark=-1)

    def test_relations_still_rejected_and_loose_shapes_construct(self):
        for overrides in (
                dict(beacon_id=""), dict(milestone="soon"),
                dict(status="fine"), dict(hours=-1),
                dict(hours=-INF), dict(hours=True),
                dict(hours_to_dark=NAN), dict(hours=4.0),
                dict(milestone="3 dB loss"),
                dict(milestone="never"),
                dict(hours=INF, hours_to_dark=INF,
                     hours_to_rssi_loss_db=INF,
                     hours_to_extra_noise_db=INF)):
            with self.assertRaises(
                    ValueError, msg=repr(overrides)):
                _flag(**overrides)
        # A whitespace id, a never flag, and horizons floored
        # at zero under the plan-time status construct.
        _flag(beacon_id=" ")
        never = _flag(milestone="never", hours=INF,
                      hours_to_dark=INF,
                      hours_to_rssi_loss_db=INF,
                      hours_to_extra_noise_db=INF)
        self.assertIsNone(never.to_dict()["hours"])
        _flag(hours=0, hours_to_dark=0, hours_to_rssi_loss_db=0,
              hours_to_extra_noise_db=0, status="ok")


if __name__ == "__main__":
    unittest.main()
