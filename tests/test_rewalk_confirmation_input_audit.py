"""RewalkConfirmation constructor audit (beacon 0.157.0).

``DriftClassification`` was audited in v0.156.0 and the
export/load audit (v0.137.0) already enforced a field
standard on a confirmation in a track row after the fact,
but the constructor itself validated nothing: an empty id,
a bogus outcome or verdict, a nan re-walk mean or telemetry
loss, a bool report count and a reversed battery-report
sequence span all constructed, and only some of it was
caught later, far from the mistake. The constructor now
validates the whole input first — every field's type and
finiteness before any emptiness, membership or range —
raises ValueError, and normalises numbers to float, to
that same standard. Consistency between fields is
deliberately loose beyond the sequence span, matching the
shapes ``confirm_battery_sag`` and hand-built confirmations
pass: a non-sag first verdict read inconclusive with
telemetry carried, no telemetry at all, telemetry without
a report count and a one-sided sequence span all still
construct.
"""

import math
import unittest

from beacon import (DriftClassification, RewalkConfirmation,
                    confirm_battery_sag)

BAD_TEXT = (7, None, ["A"], ("A",), b"A", True)
BAD_NUMBERS = (True, False, "2.0", None, [2.0], {"v": 2.0},
               math.nan, math.inf, -math.inf, 10 ** 400)
BAD_COUNTS = (True, False, 20.0, "20", [20], math.nan)
TEXT_FIELDS = ("id", "outcome", "reason", "first_verdict",
               "rewalk_verdict")
COUNT_FIELDS = ("rewalk_battery_report_count",
                "rewalk_battery_report_first_seq",
                "rewalk_battery_report_last_seq")


def _confirmation(**overrides):
    fields = dict(
        id="D", outcome="confirmed", reason="test",
        first_verdict="battery-sag", rewalk_verdict="battery-sag",
        rewalk_mean_residual_db=-3.0,
        rewalk_battery_telemetry_loss_db=2.0,
        rewalk_battery_report_count=12,
        rewalk_battery_report_first_seq=0,
        rewalk_battery_report_last_seq=100)
    fields.update(overrides)
    return RewalkConfirmation(**fields)


def _classification(verdict="battery-sag", telemetry=2.0):
    return DriftClassification(
        id="D", floor=0, verdict=verdict,
        mean_residual_db=-3.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=telemetry)


class RewalkConfirmationAuditTest(unittest.TestCase):
    def test_bad_text_rejected(self):
        for bad in BAD_TEXT:
            with self.subTest(value=bad):
                for field in TEXT_FIELDS:
                    with self.assertRaisesRegex(ValueError, field):
                        _confirmation(**{field: bad})
        for field in ("id", "reason"):
            with self.assertRaisesRegex(ValueError, field):
                _confirmation(**{field: ""})

    def test_bogus_outcome_and_verdicts_rejected(self):
        with self.assertRaisesRegex(ValueError, "outcome"):
            _confirmation(outcome="bogus")
        for field in ("first_verdict", "rewalk_verdict"):
            with self.assertRaisesRegex(ValueError, field):
                _confirmation(**{field: "bogus"})

    def test_bad_numbers_rejected(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(
                        ValueError, "rewalk_mean_residual_db"):
                    _confirmation(rewalk_mean_residual_db=bad)
                if bad is not None:
                    # None is the legitimate "too few reports
                    # to compare"; anything else is held to
                    # the mean's standard.
                    with self.assertRaisesRegex(
                            ValueError,
                            "rewalk_battery_telemetry_loss_db"):
                        _confirmation(
                            rewalk_battery_telemetry_loss_db=bad)

    def test_bad_counts_rejected(self):
        for bad in BAD_COUNTS:
            with self.subTest(value=bad):
                for field in COUNT_FIELDS:
                    with self.assertRaisesRegex(ValueError, field):
                        _confirmation(**{field: bad})
        for field in COUNT_FIELDS:
            with self.assertRaisesRegex(ValueError, field):
                _confirmation(**{field: -1})

    def test_reversed_report_sequence_rejected(self):
        with self.assertRaisesRegex(
                ValueError, "rewalk_battery_report_last_seq"):
            _confirmation(rewalk_battery_report_first_seq=100,
                          rewalk_battery_report_last_seq=0)

    def test_whole_constructor_checked_before_ranges(self):
        # A nan telemetry loss beside an empty id names the
        # loss; a bad count type beside a bogus outcome names
        # the count; a string mean beside a negative count
        # names the mean's type, not the count's range.
        with self.assertRaisesRegex(
                ValueError, "rewalk_battery_telemetry_loss_db"):
            _confirmation(
                id="", rewalk_battery_telemetry_loss_db=math.nan)
        with self.assertRaisesRegex(
                ValueError, "rewalk_battery_report_count"):
            _confirmation(outcome="bogus",
                          rewalk_battery_report_count="12")
        with self.assertRaisesRegex(
                ValueError, "rewalk_mean_residual_db"):
            _confirmation(rewalk_mean_residual_db="-3",
                          rewalk_battery_report_count=-1)

    def test_normal_confirmation_unchanged(self):
        # Ints normalise to float; equality and hash follow.
        self.assertEqual(
            _confirmation(rewalk_mean_residual_db=-3,
                          rewalk_battery_telemetry_loss_db=2),
            _confirmation())
        self.assertEqual(
            hash(_confirmation(rewalk_mean_residual_db=-3)),
            hash(_confirmation()))
        self.assertIsInstance(
            _confirmation(
                rewalk_mean_residual_db=-3
            ).rewalk_mean_residual_db, float)
        # Every outcome and verdict, a semicolon in the
        # reason (the export rides it JSON-encoded), zero
        # counts and an equal sequence span construct.
        for outcome in ("confirmed", "refuted", "inconclusive"):
            self.assertEqual(
                _confirmation(outcome=outcome).outcome, outcome)
        for verdict in ("healthy", "battery-sag", "moved",
                        "noisy", "uncertain"):
            self.assertEqual(
                _confirmation(
                    first_verdict=verdict,
                    rewalk_verdict=verdict).rewalk_verdict,
                verdict)
        edge = _confirmation(
            reason="still draining; checked",
            rewalk_battery_report_count=0,
            rewalk_battery_report_first_seq=100,
            rewalk_battery_report_last_seq=100)
        self.assertEqual(edge.rewalk_battery_report_count, 0)

    def test_loose_shapes_still_construct(self):
        # The shapes confirm_battery_sag itself emits: a
        # non-sag first verdict is inconclusive with the
        # telemetry still carried, and no telemetry at all
        # is inconclusive too.
        self.assertEqual(
            _confirmation(
                outcome="inconclusive",
                first_verdict="healthy").first_verdict,
            "healthy")
        self.assertIsNone(
            _confirmation(
                outcome="inconclusive",
                rewalk_battery_telemetry_loss_db=None
            ).rewalk_battery_telemetry_loss_db)
        # Telemetry without a report count and a one-sided
        # sequence span are not gated here.
        loose = _confirmation(
            rewalk_battery_report_count=None,
            rewalk_battery_report_last_seq=None)
        self.assertEqual(
            loose.rewalk_battery_report_first_seq, 0)
        # And confirm_battery_sag's own outcomes construct.
        for first, rewalk, outcome in (
                (_classification(), _classification(),
                 "confirmed"),
                (_classification(),
                 _classification(verdict="healthy",
                                 telemetry=0.1),
                 "refuted"),
                (_classification(verdict="healthy"),
                 _classification(), "inconclusive")):
            self.assertEqual(
                confirm_battery_sag(first, rewalk).outcome,
                outcome)


if __name__ == "__main__":
    unittest.main()
