"""HeatmapSummary/PlannerCell constructor re-audit (0.162.0).

Both types were validated in the heatmap/overlay audit
(v0.135.0), but following the BeaconHealth/CoverageCell audit
(v0.161.0) three gaps remained. The whole input was not
checked first: a worst below the mean beside a nan sigma
named the relation, and negative planner hours beside a
non-string limiting beacon named the hours, not the field
that is actually bad. Numbers did not normalise: a
hand-built ``HeatmapSummary(4, 8, (9, 1), 0, 60, 2)`` and
``PlannerCell(1, 1, 2, "A", "dark")`` carried ints where
``heatmap_summary`` and ``planner_heatmap`` emit floats. And
a sigma too large to convert (``10**400``) crashed
HeatmapSummary with OverflowError from ``_check_sigma``'s
``math.isfinite`` instead of raising ValueError. The
constructors now check every field's type and finiteness
before positivity, ranges, membership or relations, and
normalise numbers to float. Loose shapes still construct: a
stable planner cell, a degrading cell at 0 hours, a summary
with one defined cell whose mean equals its worst, and a
whitespace limiting-beacon id (``Beacon`` itself allows one,
so the cell does not second-guess it).
"""

import math
import unittest

from beacon import HeatmapSummary, PlannerCell

NAN = float("nan")
INF = float("inf")


def _summary(**overrides):
    fields = dict(mean_semi_major=4.0, worst_semi_major=8.0,
                  worst_point=(9.0, 1.0), degenerate_cells=0,
                  n_cells=60, sigma_rssi_db=2.0)
    fields.update(overrides)
    return HeatmapSummary(**fields)


class HeatmapSummaryReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        summary = HeatmapSummary(4, 8, [9, 1], 0, 60, 2)
        self.assertEqual(
            (summary.mean_semi_major, summary.worst_semi_major,
             summary.worst_point, summary.sigma_rssi_db),
            (4.0, 8.0, (9.0, 1.0), 2.0))
        for value in (summary.mean_semi_major,
                      summary.worst_semi_major,
                      summary.worst_point[0],
                      summary.worst_point[1],
                      summary.sigma_rssi_db):
            self.assertIsInstance(value, float)
        # Counts stay ints, equality/hash unchanged.
        self.assertIsInstance(summary.n_cells, int)
        self.assertEqual(summary, _summary())
        self.assertEqual(hash(summary), hash(_summary()))

    def test_whole_input_before_relations(self):
        # A worst below the mean beside a nan sigma names
        # the sigma.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _summary(mean_semi_major=9.0, sigma_rssi_db=NAN)
        # A negative mean beside a string count names the
        # count's type.
        with self.assertRaisesRegex(ValueError, "n_cells"):
            _summary(mean_semi_major=-1.0, n_cells="60")
        # Degenerate covering the grid beside a bool sigma
        # names the sigma.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _summary(degenerate_cells=60, sigma_rssi_db=True)
        # A nan worst point beside a negative mean names the
        # point (field order), not the positivity.
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _summary(mean_semi_major=-1.0,
                     worst_point=(NAN, 1.0))

    def test_huge_sigma_is_value_error_not_overflow(self):
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _summary(sigma_rssi_db=10 ** 400)
        for sigma in (True, "2", NAN, INF, 0.0, -1.0):
            with self.subTest(sigma=sigma):
                with self.assertRaisesRegex(
                        ValueError, "sigma_rssi_db"):
                    _summary(sigma_rssi_db=sigma)

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(mean_semi_major=NAN),
                dict(mean_semi_major=True),
                dict(mean_semi_major=0.0),
                dict(worst_semi_major=INF),
                dict(worst_semi_major=10 ** 400),
                dict(mean_semi_major=9.0),
                dict(worst_point=None),
                dict(worst_point=(1.0,)),
                dict(worst_point="9,1"),
                dict(n_cells=0), dict(n_cells=60.0),
                dict(n_cells=True),
                dict(degenerate_cells=-1),
                dict(degenerate_cells=60),
                dict(n_cells=2, degenerate_cells=1)):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _summary(**overrides)
        # One defined cell with mean == worst still constructs.
        one = _summary(mean_semi_major=8.0, n_cells=2,
                       degenerate_cells=1)
        self.assertEqual(one.mean_semi_major, 8.0)
        # The smallest positive axis/sigma still construct.
        tiny = _summary(mean_semi_major=math.ulp(0.0),
                        worst_semi_major=math.ulp(0.0),
                        sigma_rssi_db=math.ulp(0.0))
        self.assertGreater(tiny.sigma_rssi_db, 0.0)


class PlannerCellReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        cell = PlannerCell(1, 2, 3, "A", "dark")
        self.assertEqual(
            (cell.x, cell.y, cell.hours_to_degrade),
            (1.0, 2.0, 3.0))
        for value in (cell.x, cell.y, cell.hours_to_degrade):
            self.assertIsInstance(value, float)
        self.assertEqual(cell, PlannerCell(1.0, 2.0, 3.0,
                                           "A", "dark"))
        self.assertEqual(hash(cell),
                         hash(PlannerCell(1.0, 2.0, 3.0,
                                          "A", "dark")))
        stable = PlannerCell(1, 2, None, None, None)
        self.assertEqual((stable.x, stable.y), (1.0, 2.0))
        self.assertIsNone(stable.hours_to_degrade)

    def test_whole_input_before_sign_and_membership(self):
        # Negative hours beside a non-string beacon names
        # the beacon.
        with self.assertRaisesRegex(ValueError,
                                    "limiting_beacon"):
            PlannerCell(1, 1, -1.0, 7, "dark")
        # Negative hours beside a non-string milestone
        # names the milestone.
        with self.assertRaisesRegex(ValueError,
                                    "limiting_milestone"):
            PlannerCell(1, 1, -1.0, "A", 7)
        # A stable cell naming a non-string beacon names
        # the beacon's type, not the stable relation.
        with self.assertRaisesRegex(ValueError,
                                    "limiting_beacon"):
            PlannerCell(1, 1, None, 7, None)
        # A nan x beside a bogus milestone names the x.
        with self.assertRaisesRegex(ValueError, "cell x"):
            PlannerCell(NAN, 1, 1.0, "A", "bogus")

    def test_earlier_relations_unchanged(self):
        for args in [(NAN, 1, None, None, None),
                     (1, INF, None, None, None),
                     (True, 1, None, None, None),
                     (1, 1, NAN, "A", "dark"),
                     (1, 1, INF, "A", "dark"),
                     (1, 1, 10 ** 400, "A", "dark"),
                     (1, 1, -1.0, "A", "dark"),
                     (1, 1, True, "A", "dark"),
                     (1, 1, None, "A", "dark"),
                     (1, 1, None, None, "dark"),
                     (1, 1, 1.0, None, "dark"),
                     (1, 1, 1.0, "", "dark"),
                     (1, 1, 1.0, "A", "bogus"),
                     (1, 1, 1.0, "A", None)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    PlannerCell(*args)
        # Degrading now (0 hours) and a whitespace beacon id
        # (Beacon allows one) still construct.
        self.assertEqual(
            PlannerCell(1, 1, 0, "A", "dark").hours_to_degrade,
            0.0)
        self.assertEqual(
            PlannerCell(1, 1, 1.0, " ", "dark").limiting_beacon,
            " ")


if __name__ == "__main__":
    unittest.main()
