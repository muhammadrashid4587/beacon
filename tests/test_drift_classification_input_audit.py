"""DriftClassification constructor audit (beacon 0.156.0).

``confirm_battery_sag`` (v0.144.0) and the export/load audit
(v0.137.0) already enforced a field standard on a
classification after the fact, but the constructor itself
validated nothing: an empty id, a bogus verdict, a nan mean
over negative samples, a correlation of 2, a negative spread
and a reversed battery-report sequence span all constructed,
and only some of it was caught later, far from the mistake.
The constructor now validates the whole input first — every
field's type and finiteness before any emptiness, membership
or range — raises ValueError, and normalises numbers to
float, to that same standard. Consistency between fields is
deliberately loose beyond the sequence span, matching the
shapes the monitor and hand-built classifications pass: a
zero-sample unheard verdict, a basement floor, None optional
evidence, a revisit delta with few pairs and telemetry
without a report count all still construct. ``_correlation``
is clamped to [-1, 1] alongside, since a perfectly correlated
series could round to 1.0000000000000002 and the monitor's
own verdict would then fail its constructor.
"""

import math
import unittest

from beacon import Beacon, DriftClassification, DriftMonitor
from beacon.drift import _correlation
from beacon.simulate import rectangular_walk, simulate_walk

BAD_TEXT = (7, None, ["A"], ("A",), b"A", True)
BAD_NUMBERS = (True, False, "2.0", None, [2.0], {"v": 2.0},
               math.nan, math.inf, -math.inf, 10 ** 400)
BAD_COUNTS = (True, False, 20.0, "20", None, [20], math.nan)
REQUIRED_NUMBERS = ("mean_residual_db", "residual_std_db",
                    "time_slope_db_per_step", "time_correlation")
OPTIONAL_NUMBERS = ("revisit_delta_db", "level_drop_db",
                    "level_drop_se_db", "late_decline_db",
                    "spread_growth_db", "early_revisit_delta_db",
                    "mid_first_spread_growth_db",
                    "first_third_spread_db",
                    "acceleration_db_per_step", "window_span_m",
                    "detrended_residual_std_db",
                    "battery_telemetry_loss_db",
                    "residual_distance_correlation",
                    "peer_excess_spread_db")
NONNEGATIVE = ("residual_std_db", "level_drop_se_db",
               "first_third_spread_db", "window_span_m",
               "detrended_residual_std_db",
               "peer_excess_spread_db")
OPTIONAL_COUNTS = ("long_history_readings",
                   "battery_report_count",
                   "battery_report_first_seq",
                   "battery_report_last_seq")


def _classification(**overrides):
    fields = dict(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-3.0, residual_std_db=2.0,
        time_slope_db_per_step=-0.1, time_correlation=-0.5,
        revisit_delta_db=-2.0, revisit_pairs=12, samples=20,
        reason="test")
    fields.update(overrides)
    return DriftClassification(**fields)


class DriftClassificationAuditTest(unittest.TestCase):
    def test_bad_text_and_floor_rejected(self):
        for bad in BAD_TEXT:
            with self.subTest(value=bad):
                for field in ("id", "verdict", "reason"):
                    with self.assertRaisesRegex(ValueError, field):
                        _classification(**{field: bad})
        for field in ("id", "reason"):
            with self.assertRaisesRegex(ValueError, field):
                _classification(**{field: ""})
        with self.assertRaisesRegex(ValueError, "verdict"):
            _classification(verdict="bogus")
        for bad in (True, False, 0.0, "0", None, [0]):
            with self.subTest(floor=bad):
                with self.assertRaisesRegex(ValueError, "floor"):
                    _classification(floor=bad)

    def test_bad_required_numbers_rejected(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                for field in REQUIRED_NUMBERS:
                    with self.assertRaisesRegex(ValueError, field):
                        _classification(**{field: bad})

    def test_bad_optional_numbers_rejected(self):
        # None is the legitimate "not measured"; anything else
        # is held to the required numbers' standard.
        for bad in BAD_NUMBERS:
            if bad is None:
                continue
            with self.subTest(value=bad):
                for field in OPTIONAL_NUMBERS:
                    with self.assertRaisesRegex(ValueError, field):
                        _classification(**{field: bad})

    def test_bad_counts_rejected(self):
        for bad in BAD_COUNTS:
            with self.subTest(value=bad):
                for field in ("revisit_pairs", "samples"):
                    with self.assertRaisesRegex(ValueError, field):
                        _classification(**{field: bad})
                if bad is not None:
                    for field in OPTIONAL_COUNTS:
                        with self.assertRaisesRegex(
                                ValueError, field):
                            _classification(**{field: bad})
        for field in (("revisit_pairs", "samples")
                      + OPTIONAL_COUNTS):
            with self.assertRaisesRegex(ValueError, field):
                _classification(**{field: -1})

    def test_out_of_range_numbers_rejected(self):
        for field in NONNEGATIVE:
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                        ValueError, "must not be negative"):
                    _classification(**{field: -0.5})
        for field in ("time_correlation",
                      "residual_distance_correlation"):
            for bad in (1.5, -1.5):
                with self.subTest(field=field, value=bad):
                    with self.assertRaisesRegex(
                            ValueError, field):
                        _classification(**{field: bad})

    def test_reversed_report_sequence_rejected(self):
        with self.assertRaisesRegex(
                ValueError, "battery_report_last_seq"):
            _classification(battery_report_first_seq=100,
                            battery_report_last_seq=0)

    def test_whole_constructor_checked_before_ranges(self):
        # A nan optional beside an empty id names the optional;
        # a bad count type beside a bogus verdict names the
        # count; a negative spread beside a string mean names
        # the mean's type, not the spread's range.
        with self.assertRaisesRegex(
                ValueError, "peer_excess_spread_db"):
            _classification(id="", peer_excess_spread_db=math.nan)
        with self.assertRaisesRegex(ValueError, "samples"):
            _classification(verdict="bogus", samples="20")
        with self.assertRaisesRegex(
                ValueError, "mean_residual_db"):
            _classification(mean_residual_db="-3",
                            residual_std_db=-1.0)

    def test_normal_classification_unchanged(self):
        # Ints normalise to float; equality and hash follow.
        self.assertEqual(
            _classification(mean_residual_db=-3,
                            level_drop_db=2),
            _classification(level_drop_db=2.0))
        self.assertEqual(
            hash(_classification(mean_residual_db=-3)),
            hash(_classification()))
        self.assertIsInstance(
            _classification(mean_residual_db=-3).mean_residual_db,
            float)
        # Every verdict, a basement floor, boundary
        # correlations and zero spreads construct.
        for verdict in ("healthy", "battery-sag", "moved",
                        "noisy", "uncertain"):
            self.assertEqual(
                _classification(verdict=verdict).verdict, verdict)
        edge = _classification(
            floor=-1, time_correlation=1,
            residual_distance_correlation=-1,
            residual_std_db=0, peer_excess_spread_db=0)
        self.assertEqual(edge.floor, -1)
        self.assertEqual(edge.time_correlation, 1.0)

    def test_loose_shapes_still_construct(self):
        # The zero-sample unheard verdict the monitor emits.
        unheard = _classification(
            verdict="uncertain", mean_residual_db=0.0,
            residual_std_db=0.0, time_slope_db_per_step=0.0,
            time_correlation=0.0, revisit_delta_db=None,
            revisit_pairs=0, samples=0, long_history_readings=0)
        self.assertEqual(unheard.samples, 0)
        # A revisit delta with few pairs, telemetry without a
        # report count, and a long history shorter than the
        # window are not gated here.
        loose = _classification(
            revisit_pairs=2, battery_telemetry_loss_db=2.0,
            long_history_readings=5)
        self.assertEqual(loose.revisit_pairs, 2)
        # A one-sided sequence span is not a reversed span.
        self.assertEqual(
            _classification(
                battery_report_first_seq=100
            ).battery_report_first_seq, 100)

    def test_correlation_clamped_to_unit_range(self):
        xs = list(range(50))
        for slope in (0.1, 0.3, 1.7, -2.3, 0.07):
            ys = [slope * x + 1.3 for x in xs]
            self.assertLessEqual(abs(_correlation(xs, ys)), 1.0)

    def test_monitor_output_still_constructs(self):
        beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
                   Beacon("C", 20, 12), Beacon("D", 0, 12)]
        monitor = DriftMonitor(beacons)
        # Unheard first: the zero-sample verdict.
        self.assertEqual(monitor.classify("A").samples, 0)
        loop = rectangular_walk(20, 12, 10)
        for step in simulate_walk(loop + loop, beacons,
                                  noise_db=2.0, seed=7):
            monitor.feed(step)
        for beacon in beacons:
            verdict = monitor.classify(beacon.id)
            self.assertIsInstance(verdict, DriftClassification)
            self.assertGreater(verdict.samples, 0)
            # Round-trips through its own dict form's numbers.
            self.assertEqual(
                DriftClassification(**{
                    k: v for k, v in verdict.to_dict().items()}),
                verdict)


if __name__ == "__main__":
    unittest.main()
