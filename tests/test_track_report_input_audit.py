"""TrackReport constructor audit (beacon 0.158.0).

``RewalkConfirmation`` was audited in v0.157.0, but the
accuracy report the scorer builds validated nothing itself:
zero steps, more located steps than scored, a coverage
above 1 or disagreeing with ``located / steps``, a nan or
negative error, a median worse than the 90th percentile
and a floor accuracy of 2 all constructed, and only some
of it was caught later, far from the mistake. The
constructor now validates the whole input first — every
field's type and finiteness before any range or
consistency — raises ValueError, and normalises numbers
to float, to the standard the scorer itself emits.
Beyond the definitional relations the figures are not
cross-gated: a mean above p90 on a skewed walk or below
the median, and a floor accuracy that is not a whole
share of the located steps, still construct.
"""

import math
import unittest

from beacon import TrackReport, format_report_line

BAD_COUNTS = (True, False, 40.0, "40", [40], None, math.nan)
BAD_NUMBERS = (True, False, "1.0", None, [1.0], {"v": 1.0},
               math.nan, math.inf, -math.inf, 10 ** 400)
COUNT_FIELDS = ("steps", "located")
NUMBER_FIELDS = ("coverage", "mean_error_m", "median_error_m",
                 "p90_error_m", "max_error_m")


def _report(**overrides):
    fields = dict(
        steps=40, located=25, coverage=0.625,
        mean_error_m=1.5, median_error_m=1.0, p90_error_m=2.5,
        max_error_m=4.0, floor_accuracy=0.8)
    fields.update(overrides)
    return TrackReport(**fields)


class TrackReportAuditTest(unittest.TestCase):
    def test_bad_counts_rejected(self):
        for bad in BAD_COUNTS:
            with self.subTest(value=bad):
                for field in COUNT_FIELDS:
                    with self.assertRaisesRegex(ValueError, field):
                        _report(**{field: bad})
        for field in COUNT_FIELDS:
            for bad in (0, -1):
                with self.assertRaisesRegex(ValueError, field):
                    _report(**{field: bad})

    def test_bad_numbers_rejected(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                for field in NUMBER_FIELDS:
                    with self.assertRaisesRegex(ValueError, field):
                        _report(**{field: bad})
                if bad is not None:
                    # None is the legitimate "truth carried no
                    # floors"; anything else is held to the
                    # other numbers' standard.
                    with self.assertRaisesRegex(
                            ValueError, "floor_accuracy"):
                        _report(floor_accuracy=bad)

    def test_ranges_and_consistency_rejected(self):
        with self.assertRaisesRegex(ValueError, "located"):
            _report(steps=40, located=41, coverage=1.0)
        for bad in (0.0, -0.5, 1.5):
            with self.assertRaisesRegex(ValueError, "coverage"):
                _report(coverage=bad)
        # In range, but not located / steps.
        with self.assertRaisesRegex(ValueError, "coverage"):
            _report(coverage=0.63)
        for field in NUMBER_FIELDS[1:]:
            with self.assertRaisesRegex(ValueError, field):
                _report(**{field: -0.1})
        with self.assertRaisesRegex(ValueError, "median_error_m"):
            _report(median_error_m=3.0)
        with self.assertRaisesRegex(ValueError, "p90_error_m"):
            _report(p90_error_m=4.5)
        with self.assertRaisesRegex(ValueError, "mean_error_m"):
            _report(mean_error_m=4.5)
        for bad in (-0.1, 1.1):
            with self.assertRaisesRegex(
                    ValueError, "floor_accuracy"):
                _report(floor_accuracy=bad)

    def test_whole_constructor_checked_before_ranges(self):
        # A nan mean beside zero steps names the mean; a bad
        # coverage type beside located over steps names the
        # coverage; a string floor accuracy beside a negative
        # error names the floor accuracy's type.
        with self.assertRaisesRegex(ValueError, "mean_error_m"):
            _report(steps=0, mean_error_m=math.nan)
        with self.assertRaisesRegex(ValueError, "coverage"):
            _report(located=41, coverage="full")
        with self.assertRaisesRegex(ValueError, "floor_accuracy"):
            _report(max_error_m=-1.0, floor_accuracy="most")

    def test_normal_report_unchanged(self):
        # Ints normalise to float; equality and hash follow.
        whole = _report(steps=4, located=4, coverage=1,
                        mean_error_m=1, median_error_m=1,
                        p90_error_m=1, max_error_m=1,
                        floor_accuracy=1)
        self.assertEqual(whole.coverage, 1.0)
        self.assertIsInstance(whole.mean_error_m, float)
        self.assertIsInstance(whole.floor_accuracy, float)
        self.assertEqual(
            hash(_report(mean_error_m=2, median_error_m=2,
                         p90_error_m=2, max_error_m=2)),
            hash(_report(mean_error_m=2.0, median_error_m=2.0,
                         p90_error_m=2.0, max_error_m=2.0)))
        # Zero errors, no floors and the summary line are
        # exactly as before.
        perfect = _report(mean_error_m=0.0, median_error_m=0.0,
                          p90_error_m=0.0, max_error_m=0.0,
                          floor_accuracy=None)
        self.assertIsNone(perfect.to_dict()["floor_accuracy"])
        self.assertIn("coverage: 0.62",
                      format_report_line("tag", _report()))
        self.assertEqual(_report(floor_accuracy=0.0)
                         .floor_accuracy, 0.0)

    def test_loose_shapes_still_construct(self):
        # A skewed walk's mean sits above p90, a steady
        # walk's below the median, and a floor accuracy
        # need not be a whole share of the located steps.
        self.assertEqual(_report(mean_error_m=3.0).mean_error_m,
                         3.0)
        self.assertEqual(
            _report(mean_error_m=0.5, median_error_m=1.0)
            .median_error_m, 1.0)
        self.assertEqual(_report(floor_accuracy=0.37)
                         .floor_accuracy, 0.37)
        # A single located step of a long walk: coverage is
        # small but positive and exact.
        thin = _report(steps=1000, located=1, coverage=0.001)
        self.assertEqual(thin.located, 1)


if __name__ == "__main__":
    unittest.main()
