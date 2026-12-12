"""Worst-case placement objective and relocation refinement.

The placement advisor's greedy pass optimised the mean 95%
ellipse semi-major axis, so its four-beacon layout for the
default 20 x 12 m ward averages 4.30 m but leaves a worst point
of 11.16 m — above the layout validator's 10 m limit, so the
advised layout validates ``thin``. These tests pin what the two
new knobs do about that: ``objective="worst"`` re-ranks the
greedy additions by the worst point, and ``refine=True`` then
relocates placed beacons one at a time while a move improves
the objective. Measured on the default ward (v0.117.0): the
objective alone only reaches 10.68 m worst (still thin), while
worst + refine reaches 8.82 m and validates ok, at a mean of
4.88 m — still well under the four corners' 6.30 m. Refining
the mean instead is the cautionary tale: mean 3.70 m, worst
15.41 m.
"""

import unittest

from beacon import (Beacon, advise_placement, score_layout,
                    validate_floor_layouts)

CORNERS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]


class TestPlacementObjective(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mean = advise_placement(20.0, 12.0, 4)
        cls.worst = advise_placement(20.0, 12.0, 4,
                                     objective="worst")
        cls.worst_refined = advise_placement(
            20.0, 12.0, 4, objective="worst", refine=True)
        cls.mean_refined = advise_placement(
            20.0, 12.0, 4, refine=True)
        cls.corners = score_layout(CORNERS, 20.0, 12.0, margin=0.5)

    def test_default_is_the_mean_greedy_layout_unchanged(self):
        self.assertEqual(self.mean.objective, "mean")
        self.assertFalse(self.mean.refined)
        self.assertEqual([(b.x, b.y) for b in self.mean.beacons],
                         [(9.0, 5.0), (19.0, 11.0), (5.0, 11.0),
                          (9.0, 1.0)])
        self.assertAlmostEqual(self.mean.score.mean_semi_major,
                               4.30, delta=0.02)
        self.assertAlmostEqual(self.mean.score.worst_semi_major,
                               11.16, delta=0.02)

    def test_worst_objective_alone_still_validates_thin(self):
        # Re-ranking the greedy additions by the worst point
        # improves it (11.16 -> 10.68 m) at a small mean cost,
        # but the first two beacons are placed by spread and no
        # placed beacon moves, so the layout stays over the
        # validator's 10 m limit.
        self.assertEqual(self.worst.objective, "worst")
        self.assertFalse(self.worst.refined)
        self.assertLess(self.worst.score.worst_semi_major,
                        self.mean.score.worst_semi_major)
        self.assertGreater(self.worst.score.worst_semi_major, 10.0)
        self.assertGreater(self.worst.score.mean_semi_major,
                           self.mean.score.mean_semi_major)
        self.assertAlmostEqual(self.worst.score.worst_semi_major,
                               10.68, delta=0.02)
        validation = validate_floor_layouts(
            self.worst.beacons, 20.0, 12.0)
        self.assertEqual(validation.verdicts[0].status, "thin")

    def test_worst_objective_with_refinement_validates_ok(self):
        # Relocating placed beacons is what rearranges four
        # beacons under the limit: worst 8.82 m, and the mean
        # (4.88 m) still beats the four corners (6.30 m), though
        # the corners keep the better worst point (8.33 m).
        advice = self.worst_refined
        self.assertTrue(advice.refined)
        self.assertLess(advice.score.worst_semi_major, 10.0)
        self.assertLess(advice.score.worst_semi_major,
                        self.worst.score.worst_semi_major)
        self.assertAlmostEqual(advice.score.worst_semi_major,
                               8.82, delta=0.02)
        self.assertAlmostEqual(advice.score.mean_semi_major,
                               4.88, delta=0.02)
        self.assertLess(advice.score.mean_semi_major,
                        self.corners.mean_semi_major)
        self.assertGreater(advice.score.worst_semi_major,
                           self.corners.worst_semi_major)
        validation = validate_floor_layouts(
            advice.beacons, 20.0, 12.0)
        self.assertTrue(validation.ok)
        positions = {(b.x, b.y) for b in advice.beacons}
        self.assertEqual(len(positions), 4)
        self.assertEqual(advice.score.degenerate_points, 0)

    def test_refining_the_mean_sacrifices_the_worst_point(self):
        # The same relocation pass under the mean objective
        # improves the average (4.30 -> 3.70 m) by abandoning
        # the worst point entirely (11.16 -> 15.41 m): refine
        # the objective you actually care about.
        advice = self.mean_refined
        self.assertLess(advice.score.mean_semi_major,
                        self.mean.score.mean_semi_major)
        self.assertGreater(advice.score.worst_semi_major,
                           self.mean.score.worst_semi_major)
        self.assertAlmostEqual(advice.score.mean_semi_major,
                               3.70, delta=0.02)
        self.assertAlmostEqual(advice.score.worst_semi_major,
                               15.41, delta=0.02)

    def test_unknown_objective_raises(self):
        with self.assertRaises(ValueError):
            advise_placement(20.0, 12.0, 4, objective="median")


if __name__ == "__main__":
    unittest.main()
