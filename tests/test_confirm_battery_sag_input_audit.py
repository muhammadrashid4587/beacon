"""confirm_battery_sag input audit (beacon 0.144.0).

Both classifications were taken on trust: a
non-classification crashed with AttributeError, an int or
empty id, a bogus verdict and a re-walk from another floor
confirmed anyway, a nan telemetry fell through both bars
into a middle-band inconclusive while an inf one confirmed,
a bool read as 1.0 dB, a string crashed with TypeError and
an int too large to convert crashed formatting the reason
with OverflowError. A nan/inf/bool mean, a nan or
out-of-range distance correlation and a nan/inf/negative
peer excess all confirmed, report sequences took bools,
floats and negatives, a reversed span read as a short-span
inconclusive, and a negative/bool/string report count rode
through onto the confirmation. Fields the outcome never
reads were unchecked, and a bad re-walk behind a non-sag
first verdict was never looked at. Both classifications
are now validated whole first and raise ValueError before
any outcome exists.
"""

import math
import unittest
from dataclasses import replace

from beacon import DriftClassification, confirm_battery_sag


def classification(**overrides):
    fields = dict(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-3.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=2.0)
    fields.update(overrides)
    return DriftClassification(**fields)


class ConfirmInputsTest(unittest.TestCase):
    def test_non_classification_rejected(self):
        for bad in (None, "D", {}, 4, [classification()]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "first"):
                    confirm_battery_sag(bad, classification())
                with self.assertRaisesRegex(ValueError, "rewalk"):
                    confirm_battery_sag(classification(), bad)

    def test_bad_identity_and_verdict_rejected(self):
        for overrides in ({"id": 1}, {"id": ""}, {"id": None},
                          {"floor": True}, {"floor": 0.0},
                          {"floor": "0"}, {"verdict": "bogus"},
                          {"verdict": None}, {"reason": ""},
                          {"reason": None}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    confirm_battery_sag(
                        classification(),
                        classification(**overrides))
                with self.assertRaises(ValueError):
                    confirm_battery_sag(
                        classification(**overrides),
                        classification())

    def test_mismatched_beacon_or_floor_rejected(self):
        with self.assertRaisesRegex(ValueError, "same beacon"):
            confirm_battery_sag(classification(),
                                classification(id="E"))
        with self.assertRaisesRegex(ValueError, "same floor"):
            confirm_battery_sag(classification(),
                                classification(floor=1))

    def test_bad_evidence_numbers_rejected(self):
        bad = (True, False, "2.0", math.nan, math.inf, -math.inf,
               10 ** 400)
        for field in ("mean_residual_db", "residual_std_db",
                      "time_slope_db_per_step", "time_correlation",
                      "battery_telemetry_loss_db",
                      "residual_distance_correlation",
                      "peer_excess_spread_db", "level_drop_db",
                      "window_span_m"):
            for value in bad:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        confirm_battery_sag(
                            classification(),
                            classification(**{field: value}))

    def test_out_of_range_numbers_rejected(self):
        for overrides in (
                {"residual_std_db": -1.0},
                {"time_correlation": 1.5},
                {"time_correlation": -1.5},
                {"residual_distance_correlation": 2.0},
                {"peer_excess_spread_db": -1.0},
                {"level_drop_se_db": -0.5},
                {"detrended_residual_std_db": -1.0},
                {"samples": -1}, {"samples": 20.0},
                {"samples": True}, {"revisit_pairs": -1},
                {"long_history_readings": -1}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    confirm_battery_sag(
                        classification(),
                        classification(**overrides))

    def test_bad_report_count_and_sequences_rejected(self):
        for overrides in (
                {"battery_report_count": -3},
                {"battery_report_count": True},
                {"battery_report_count": "3"},
                {"battery_report_first_seq": True,
                 "battery_report_last_seq": 100},
                {"battery_report_first_seq": "0",
                 "battery_report_last_seq": 100},
                {"battery_report_first_seq": 0.5,
                 "battery_report_last_seq": 100},
                {"battery_report_first_seq": -100,
                 "battery_report_last_seq": 0},
                {"battery_report_first_seq": 100,
                 "battery_report_last_seq": 0}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    confirm_battery_sag(
                        classification(),
                        classification(**overrides))

    def test_whole_input_rejected_atomically(self):
        # A bad re-walk cannot hide behind a non-sag first
        # verdict or missing telemetry, and a field the
        # outcome never reads is still checked; the error
        # names the field that is actually bad (the constructor
        # itself rejects it since v0.156.0, before confirm runs).
        with self.assertRaisesRegex(
                ValueError, "battery_telemetry_loss_db"):
            confirm_battery_sag(
                classification(verdict="healthy"),
                classification(
                    battery_telemetry_loss_db=math.nan))
        with self.assertRaisesRegex(
                ValueError, "peer_excess_spread_db"):
            confirm_battery_sag(
                classification(),
                classification(battery_telemetry_loss_db=None,
                               peer_excess_spread_db=math.nan))
        with self.assertRaisesRegex(ValueError, "samples"):
            confirm_battery_sag(
                classification(samples=math.nan),
                classification())

    def test_legitimate_shapes_still_decide(self):
        # The default pair confirms, int numbers and None
        # optional evidence included.
        confirmed = confirm_battery_sag(
            classification(mean_residual_db=-2,
                           battery_telemetry_loss_db=2),
            classification(mean_residual_db=-3,
                           battery_telemetry_loss_db=2,
                           battery_report_count=10,
                           battery_report_first_seq=0,
                           battery_report_last_seq=100,
                           residual_distance_correlation=0,
                           peer_excess_spread_db=4))
        self.assertEqual(confirmed.outcome, "confirmed")
        self.assertEqual(confirmed.rewalk_battery_report_count, 10)
        # Flat reports on a non-sag re-walk still refute.
        refuted = confirm_battery_sag(
            classification(),
            classification(verdict="uncertain",
                           battery_telemetry_loss_db=0.1))
        self.assertEqual(refuted.outcome, "refuted")
        # No telemetry, and a non-sag first verdict, still
        # read inconclusive rather than raising.
        self.assertEqual(
            confirm_battery_sag(
                classification(),
                classification(
                    battery_telemetry_loss_db=None)).outcome,
            "inconclusive")
        self.assertEqual(
            confirm_battery_sag(
                classification(verdict="healthy"),
                classification()).outcome,
            "inconclusive")
        # A zero-sample unheard verdict is a real
        # classification shape and still decides.
        unheard = replace(
            classification(verdict="uncertain", samples=0,
                           mean_residual_db=0.0,
                           residual_std_db=0.0,
                           battery_telemetry_loss_db=None),
            reason="beacon unheard on floor 0")
        self.assertEqual(
            confirm_battery_sag(classification(),
                                unheard).outcome,
            "inconclusive")


if __name__ == "__main__":
    unittest.main()
