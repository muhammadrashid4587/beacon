"""Placement/layout-validation input audit (beacon 0.134.0).

The whole input is validated before any layout is scored,
advised or verdicted, following the deployment/schedule audit
(v0.133.0): a bool sigma scored at 1 dB, a float beacon count
advised as that many beacons, ``refine="yes"`` rode on the
advice, a duplicated beacon id double-counted one beacon, a
nan worst-error limit validated every floor ``ok``, and a bad
room/spacing/margin was reported per floor as
``cannot_triangulate``, blaming collinear beacons.
"""

import math
import unittest

from beacon import (Beacon, advise_placement, placement_uncertainty,
                    score_layout, validate_floor_layouts)
from beacon.placement import LayoutScore, PlacementAdvice
from beacon.validation import FloorLayoutVerdict, LayoutValidation

NAN = math.nan
INF = math.inf
CORNERS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
BAD_NUMBERS = (True, "2", NAN, INF, -INF, None)


def _score(**overrides):
    fields = dict(mean_semi_major=4.0, worst_semi_major=8.0,
                  worst_point=(0.5, 2.5), degenerate_points=0,
                  n_points=240)
    fields.update(overrides)
    return LayoutScore(**fields)


class PlacementUncertaintyAuditTest(unittest.TestCase):
    def test_bad_beacons_rejected(self):
        for bad in (None, "ABCD", CORNERS[:2],
                    [CORNERS[0], CORNERS[1], "x"],
                    CORNERS + CORNERS[:1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                placement_uncertainty(bad, 10.0, 6.0)

    def test_bad_point_and_sigma_rejected(self):
        # A bool point/sigma read as 1; a nan point was
        # misreported as a degenerate geometry.
        for bad in BAD_NUMBERS:
            with self.assertRaises(ValueError, msg=repr(bad)):
                placement_uncertainty(CORNERS, bad, 6.0)
            with self.assertRaises(ValueError, msg=repr(bad)):
                placement_uncertainty(CORNERS, 10.0, bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                placement_uncertainty(CORNERS, 10.0, 6.0,
                                      sigma_rssi_db=bad)
        with self.assertRaises(ValueError):
            placement_uncertainty(CORNERS, 10.0, 6.0,
                                  sigma_rssi_db=0.0)

    def test_tuple_beacons_still_score(self):
        unc = placement_uncertainty(tuple(CORNERS), 10.0, 6.0)
        self.assertGreater(unc.semi_major, 0.0)


class ScoreLayoutAuditTest(unittest.TestCase):
    def test_bad_input_rejected_whole(self):
        calls = [
            lambda: score_layout(None, 20.0, 12.0),
            lambda: score_layout(CORNERS + CORNERS[:1], 20.0, 12.0),
            lambda: score_layout(CORNERS, "20", 12.0),
            lambda: score_layout(CORNERS, NAN, 12.0),
            lambda: score_layout(CORNERS, 20.0, True),
            lambda: score_layout(CORNERS, 20.0, 12.0,
                                 test_spacing=NAN),
            lambda: score_layout(CORNERS, 20.0, 12.0,
                                 test_spacing="1"),
            lambda: score_layout(CORNERS, 20.0, 12.0, margin=NAN),
            lambda: score_layout(CORNERS, 20.0, 12.0, margin=-1.0),
            lambda: score_layout(CORNERS, 20.0, 12.0, margin=6.0),
            lambda: score_layout(CORNERS, 20.0, 12.0,
                                 sigma_rssi_db=True),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_coincident_beacons_still_a_geometry_error(self):
        # Distinct ids at one spot: no defined point, not a
        # caller error about the input's shape.
        same_spot = [Beacon(c, 5, 5) for c in "ABC"]
        with self.assertRaisesRegex(ValueError, "no test point"):
            score_layout(same_spot, 20.0, 12.0)

    def test_corners_score_unchanged(self):
        score = score_layout(CORNERS, 20.0, 12.0, margin=0.5)
        self.assertAlmostEqual(score.mean_semi_major, 6.30, places=2)
        self.assertAlmostEqual(score.worst_semi_major, 8.32, places=2)


class LayoutScoreAuditTest(unittest.TestCase):
    def test_inconsistent_scores_rejected(self):
        bad = [dict(mean_semi_major=NAN), dict(mean_semi_major=True),
               dict(mean_semi_major=0.0), dict(worst_semi_major=INF),
               dict(mean_semi_major=9.0),  # worst below the mean
               dict(worst_point=None), dict(worst_point=(1.0,)),
               dict(worst_point=(NAN, 1.0)),
               dict(worst_point=("1", 1.0)),
               dict(n_points=0), dict(n_points=240.0),
               dict(degenerate_points=-1),
               dict(degenerate_points=True),
               dict(degenerate_points=240),
               # One defined point: the mean is its axis.
               dict(n_points=10, degenerate_points=9)]
        for overrides in bad:
            with self.assertRaises(ValueError, msg=repr(overrides)):
                _score(**overrides)

    def test_list_worst_point_normalised(self):
        score = _score(worst_point=[0.5, 2.5])
        self.assertEqual(score.worst_point, (0.5, 2.5))


class AdvisePlacementAuditTest(unittest.TestCase):
    def test_bad_input_rejected_before_greedy(self):
        calls = [
            lambda: advise_placement("20", 12.0, 4),
            lambda: advise_placement(20.0, NAN, 4),
            lambda: advise_placement(20.0, 12.0, 4.0),
            lambda: advise_placement(20.0, 12.0, True),
            lambda: advise_placement(20.0, 12.0, NAN),
            lambda: advise_placement(20.0, 12.0, 2),
            lambda: advise_placement(20.0, 12.0, 4,
                                     candidate_spacing=NAN),
            lambda: advise_placement(20.0, 12.0, 4,
                                     test_spacing="1"),
            lambda: advise_placement(20.0, 12.0, 4,
                                     sigma_rssi_db=True),
            lambda: advise_placement(20.0, 12.0, 4, objective=None),
            lambda: advise_placement(20.0, 12.0, 4, refine="yes"),
            lambda: advise_placement(20.0, 12.0, 4, refine=1),
            # Room too small for the candidate margin, and for
            # the test margin alone.
            lambda: advise_placement(1.5, 12.0, 3),
            lambda: advise_placement(20.0, 0.9, 3),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_advice_unchanged(self):
        advice = advise_placement(20.0, 12.0, 4)
        self.assertEqual([b.id for b in advice.beacons],
                         ["P1", "P2", "P3", "P4"])
        self.assertAlmostEqual(advice.score.mean_semi_major, 4.30,
                               places=2)
        self.assertIs(advice.refined, False)


class PlacementAdviceAuditTest(unittest.TestCase):
    def _advice(self, **overrides):
        fields = dict(
            beacons=[Beacon("P1", 9, 5), Beacon("P2", 19, 11),
                     Beacon("P3", 5, 11), Beacon("P4", 9, 1)],
            score=_score(), width=20.0, height=12.0)
        fields.update(overrides)
        return PlacementAdvice(**fields)

    def test_inconsistent_advice_rejected(self):
        bad = [
            dict(beacons=CORNERS),               # not P1..Pn
            dict(beacons=self._advice().beacons[:2]),
            dict(beacons=[Beacon("P1", 9, 5), Beacon("P2", 9, 5),
                          Beacon("P3", 5, 11)]),  # shared spot
            dict(beacons=[Beacon("P1", 21, 5), Beacon("P2", 19, 11),
                          Beacon("P3", 5, 11)]),  # outside room
            dict(score=None), dict(score=(4.0, 8.0)),
            dict(width=NAN), dict(height="12"),
            dict(objective="bogus"), dict(refined="yes"),
            dict(sigma_rssi_db=NAN), dict(sigma_rssi_db=True),
        ]
        for overrides in bad:
            with self.assertRaises(ValueError, msg=repr(overrides)):
                self._advice(**overrides)

    def test_tuple_beacons_normalised_to_list(self):
        advice = self._advice(
            beacons=tuple(self._advice().beacons))
        self.assertIsInstance(advice.beacons, list)


class ValidateFloorLayoutsAuditTest(unittest.TestCase):
    def test_bad_input_is_a_caller_error_not_a_verdict(self):
        # A nan limit validated every floor ok, an inf limit
        # never called one thin, and a bad room/spacing/margin
        # came back cannot_triangulate blaming the geometry —
        # even on a floor too thin to score.
        calls = [
            lambda: validate_floor_layouts(
                CORNERS, 20.0, 12.0, max_worst_semi_major=NAN),
            lambda: validate_floor_layouts(
                CORNERS, 20.0, 12.0, max_worst_semi_major=INF),
            lambda: validate_floor_layouts(
                CORNERS, 20.0, 12.0, max_worst_semi_major=True),
            lambda: validate_floor_layouts(CORNERS, NAN, 12.0),
            lambda: validate_floor_layouts(CORNERS, True, 12.0),
            lambda: validate_floor_layouts(
                CORNERS[:2], 20.0, 12.0, test_spacing=NAN),
            lambda: validate_floor_layouts(
                CORNERS[:2], 20.0, 12.0, margin=NAN),
            lambda: validate_floor_layouts(
                CORNERS, 20.0, 12.0, margin=6.0),
            lambda: validate_floor_layouts(
                CORNERS, 20.0, 12.0, sigma_rssi_db=True),
            lambda: validate_floor_layouts(None, 20.0, 12.0),
            lambda: validate_floor_layouts([], 20.0, 12.0),
            lambda: validate_floor_layouts(
                CORNERS + CORNERS[:1], 20.0, 12.0),
            # Same id on another floor is still one beacon twice.
            lambda: validate_floor_layouts(
                CORNERS + [Beacon("A", 0, 0, floor=1)], 20.0, 12.0),
            lambda: validate_floor_layouts(
                [CORNERS[0], CORNERS[1], "x"], 20.0, 12.0),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_geometry_verdicts_unchanged(self):
        self.assertTrue(
            validate_floor_layouts(CORNERS, 20.0, 12.0).ok)
        thin = validate_floor_layouts(
            CORNERS, 20.0, 12.0, max_worst_semi_major=5.0)
        self.assertEqual(thin.by_floor(0).status, "thin")
        two = validate_floor_layouts(CORNERS[:2], 20.0, 12.0)
        self.assertEqual(two.by_floor(0).status,
                         "cannot_triangulate")
        coincident = validate_floor_layouts(
            [Beacon(c, 5, 5) for c in "ABC"], 20.0, 12.0)
        self.assertEqual(coincident.by_floor(0).status,
                         "cannot_triangulate")


class VerdictAuditTest(unittest.TestCase):
    def test_inconsistent_verdicts_rejected(self):
        bad = [
            dict(floor=True), dict(floor=0.0), dict(n_beacons=0),
            dict(n_beacons=True), dict(status="bogus"),
            dict(status="ok", score=None),
            dict(status="ok", warnings=("thin corner",)),
            dict(status="ok",
                 score=_score(degenerate_points=3)),
            dict(status="thin", warnings=()),
            dict(status="thin", n_beacons=2),
            dict(status="cannot_triangulate"),  # carries a score
            dict(status="cannot_triangulate", score=None,
                 warnings=()),
            dict(warnings="thin corner"), dict(warnings=("",)),
            dict(warnings=(7,)), dict(score=(4.0, 8.0)),
        ]
        for overrides in bad:
            fields = dict(floor=0, n_beacons=4, status="ok",
                          score=_score(), warnings=())
            if overrides.get("status") == "thin":
                fields["warnings"] = ("thin corner",)
            fields.update(overrides)
            with self.assertRaises(ValueError, msg=repr(overrides)):
                FloorLayoutVerdict(**fields)

    def test_list_warnings_normalised(self):
        verdict = FloorLayoutVerdict(
            floor=1, n_beacons=2, status="cannot_triangulate",
            score=None, warnings=["only 2 beacons"])
        self.assertEqual(verdict.warnings, ("only 2 beacons",))


class LayoutValidationAuditTest(unittest.TestCase):
    def _verdict(self, floor):
        return FloorLayoutVerdict(
            floor=floor, n_beacons=2,
            status="cannot_triangulate", score=None,
            warnings=("only 2 beacons",))

    def test_inconsistent_validations_rejected(self):
        bad = [((), 2.0), ((self._verdict(0), self._verdict(0)), 2.0),
               ((self._verdict(1), self._verdict(0)), 2.0),
               (("floor 0",), 2.0), (None, 2.0),
               ((self._verdict(0),), NAN),
               ((self._verdict(0),), True)]
        for verdicts, sigma in bad:
            with self.assertRaises(
                    ValueError, msg=repr((verdicts, sigma))):
                LayoutValidation(verdicts=verdicts,
                                 sigma_rssi_db=sigma)

    def test_by_floor_needs_an_int(self):
        validation = LayoutValidation(
            verdicts=[self._verdict(1)])
        self.assertIsInstance(validation.verdicts, tuple)
        # True used to match floor 1.
        for bad in (True, 1.0, "1", NAN, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validation.by_floor(bad)
        self.assertIsNone(validation.by_floor(0))
        self.assertEqual(validation.by_floor(1).floor, 1)


if __name__ == "__main__":
    unittest.main()
