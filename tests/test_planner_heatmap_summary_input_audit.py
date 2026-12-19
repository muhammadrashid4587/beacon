"""PlannerHeatmapSummary constructor re-audit (0.163.0).

The type was validated in the heatmap/overlay audit
(v0.135.0), but following the HeatmapSummary/PlannerCell
audit (v0.162.0) two gaps remained. The whole input was not
checked first: the counts were range-checked before every
other field, so a nan horizon beside a zero grid named
``n_cells``, and negative hours beside a non-string earliest
beacon named the hours, not the field that is actually bad.
And numbers did not normalise: a hand-built
``PlannerHeatmapSummary(1, (1, 2), "A", "dark", 0, 60)``
carried ints where ``planner_heatmap_summary`` emits floats.
The constructor now checks every field's type and finiteness
before the hours' sign, milestone membership, count ranges
or the all-or-nothing/stable relations, and normalises
numbers to float, the earliest point included; an hours or
point value too large to convert (``10**400``) is a
ValueError, not an OverflowError. Loose shapes still
construct: an all-stable summary, a degradation at 0 hours,
every milestone, and a whitespace earliest-beacon id
(``Beacon`` itself allows one, so the summary does not
second-guess it).
"""

import unittest

from beacon import PlannerHeatmapSummary

NAN = float("nan")
INF = float("inf")


def _summary(**overrides):
    fields = dict(earliest_hours=1.0, earliest_point=(1.0, 1.0),
                  earliest_beacon="A",
                  earliest_milestone="dark",
                  never_degrade_cells=0, n_cells=60)
    fields.update(overrides)
    return PlannerHeatmapSummary(**fields)


def _stable(**overrides):
    fields = dict(earliest_hours=None, earliest_point=None,
                  earliest_beacon=None, earliest_milestone=None,
                  never_degrade_cells=60, n_cells=60)
    fields.update(overrides)
    return PlannerHeatmapSummary(**fields)


class PlannerHeatmapSummaryReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        summary = PlannerHeatmapSummary(
            1, [1, 2], "A", "dark", 0, 60)
        self.assertEqual(
            (summary.earliest_hours, summary.earliest_point),
            (1.0, (1.0, 2.0)))
        for value in (summary.earliest_hours,
                      summary.earliest_point[0],
                      summary.earliest_point[1]):
            self.assertIsInstance(value, float)
        # Counts stay ints, equality/hash unchanged.
        self.assertIsInstance(summary.n_cells, int)
        self.assertIsInstance(summary.never_degrade_cells, int)
        self.assertEqual(summary, _summary(
            earliest_point=(1.0, 2.0)))
        self.assertEqual(hash(summary), hash(_summary(
            earliest_point=(1.0, 2.0))))
        stable = _stable()
        self.assertIsNone(stable.earliest_hours)
        self.assertIsNone(stable.earliest_point)

    def test_whole_input_before_sign_ranges_and_relations(self):
        # Negative hours beside a non-string beacon names
        # the beacon.
        with self.assertRaisesRegex(ValueError,
                                    "earliest_beacon"):
            _summary(earliest_hours=-1.0, earliest_beacon=7)
        # Negative hours beside a non-string milestone
        # names the milestone.
        with self.assertRaisesRegex(ValueError,
                                    "earliest_milestone"):
            _summary(earliest_hours=-1.0, earliest_milestone=7)
        # A nan horizon beside a zero grid names the
        # horizon, not the count range.
        with self.assertRaisesRegex(ValueError,
                                    "earliest_hours"):
            _summary(earliest_hours=NAN, n_cells=0)
        # A stable summary naming a non-string beacon names
        # the beacon's type, not the all-or-nothing relation.
        with self.assertRaisesRegex(ValueError,
                                    "earliest_beacon"):
            _stable(earliest_beacon=7)
        # A never-count over the grid beside a nan point
        # names the point.
        with self.assertRaisesRegex(ValueError,
                                    "earliest_point"):
            _summary(earliest_point=(NAN, 1.0),
                     never_degrade_cells=61)
        # A bogus milestone beside a string count names the
        # count's type (membership comes after whole input).
        with self.assertRaisesRegex(ValueError, "n_cells"):
            _summary(earliest_milestone="bogus", n_cells="60")

    def test_huge_values_are_value_error_not_overflow(self):
        with self.assertRaisesRegex(ValueError,
                                    "earliest_hours"):
            _summary(earliest_hours=10 ** 400)
        with self.assertRaisesRegex(ValueError,
                                    "earliest_point"):
            _summary(earliest_point=(10 ** 400, 1.0))
        with self.assertRaisesRegex(ValueError,
                                    "earliest_point"):
            _summary(earliest_point=(1.0, -(10 ** 400)))

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(earliest_hours=NAN),
                dict(earliest_hours=INF),
                dict(earliest_hours=True),
                dict(earliest_hours="1"),
                dict(earliest_hours=-1.0),
                dict(earliest_point=None),
                dict(earliest_point=(1.0,)),
                dict(earliest_point="1,1"),
                dict(earliest_point=(INF, 1.0)),
                dict(earliest_beacon=None),
                dict(earliest_beacon=""),
                dict(earliest_milestone=None),
                dict(earliest_milestone="bogus"),
                dict(never_degrade_cells=-1),
                dict(never_degrade_cells=61),
                dict(never_degrade_cells=60),
                dict(never_degrade_cells=True),
                dict(never_degrade_cells=0.0),
                dict(n_cells=0), dict(n_cells=60.0),
                dict(n_cells=True),
                # All-or-nothing, both ways.
                dict(earliest_hours=None),
                dict(earliest_hours=None, earliest_point=None,
                     earliest_beacon=None,
                     earliest_milestone=None),
                dict(earliest_hours=None, earliest_point=None,
                     earliest_beacon=None,
                     earliest_milestone=None,
                     never_degrade_cells=59)):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _summary(**overrides)
        # Degrading now (0 hours), every milestone, an
        # all-but-one-stable grid and a whitespace beacon
        # id (Beacon allows one) still construct.
        self.assertEqual(
            _summary(earliest_hours=0).earliest_hours, 0.0)
        for milestone in ("rssi_loss", "extra_noise", "dark"):
            self.assertEqual(
                _summary(earliest_milestone=milestone)
                .earliest_milestone, milestone)
        self.assertEqual(
            _summary(never_degrade_cells=59)
            .never_degrade_cells, 59)
        self.assertEqual(
            _summary(earliest_beacon=" ").earliest_beacon, " ")
        # The smallest grid, one degrading cell, constructs.
        one = _summary(never_degrade_cells=0, n_cells=1)
        self.assertEqual(one.n_cells, 1)


if __name__ == "__main__":
    unittest.main()
