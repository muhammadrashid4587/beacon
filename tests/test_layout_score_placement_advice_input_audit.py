"""LayoutScore/PlacementAdvice constructor re-audit (0.164.0).

Both types were validated in the placement/layout audit
(v0.134.0), but following the PlannerHeatmapSummary audit
(v0.163.0) three gaps remained. The whole input was not
checked first: a negative mean beside a nan worst point
named the mean, a worst below the mean beside a string
count named the relation, an outside-room beacon beside a
non-score named the beacon, and a bogus objective beside a
nan sigma named the objective, not the field that is
actually bad. Numbers did not normalise: a hand-built
``LayoutScore(4, 8, [0, 1], 0, 10)`` or advice at
``width=20, sigma_rssi_db=2`` carried ints where
``score_layout`` and ``advise_placement`` emit floats. And
a sigma too large to convert (``10**400``) crashed
``PlacementAdvice`` with OverflowError instead of raising
ValueError; the shared sigma check is fixed too. The
constructors now check every field's type and finiteness
before positivity, count ranges, objective membership or
the score/spot/room relations, and normalise numbers to
float, the worst point included. Loose shapes still
construct: a one-defined-point score whose mean equals its
worst, a worst point at negative coordinates (a score
carries no room), advice at the room's edges, and advised
beacons carrying their own calibration or floor.
"""

import unittest

from beacon import Beacon, LayoutScore, PlacementAdvice
from beacon.placement import advise_placement

NAN = float("nan")
INF = float("inf")


def _score(**overrides):
    fields = dict(mean_semi_major=4.0, worst_semi_major=8.0,
                  worst_point=(0.5, 2.5), degenerate_points=0,
                  n_points=240)
    fields.update(overrides)
    return LayoutScore(**fields)


def _beacons():
    return [Beacon("P1", 9, 5), Beacon("P2", 19, 11),
            Beacon("P3", 5, 11), Beacon("P4", 9, 1)]


def _advice(**overrides):
    fields = dict(beacons=_beacons(), score=_score(),
                  width=20.0, height=12.0)
    fields.update(overrides)
    return PlacementAdvice(**fields)


class LayoutScoreReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        score = LayoutScore(4, 8, [0, 1], 0, 10)
        self.assertEqual(
            (score.mean_semi_major, score.worst_semi_major,
             score.worst_point), (4.0, 8.0, (0.0, 1.0)))
        for value in (score.mean_semi_major,
                      score.worst_semi_major,
                      score.worst_point[0], score.worst_point[1]):
            self.assertIsInstance(value, float)
        # Counts stay ints, equality/hash unchanged.
        self.assertIsInstance(score.n_points, int)
        self.assertIsInstance(score.degenerate_points, int)
        self.assertEqual(score, _score(
            worst_point=(0.0, 1.0), n_points=10))
        self.assertEqual(hash(score), hash(_score(
            worst_point=(0.0, 1.0), n_points=10)))

    def test_whole_input_before_positivity_and_relations(self):
        # A negative mean beside a nan worst point names
        # the point.
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _score(mean_semi_major=-1.0, worst_point=(NAN, 1.0))
        # A worst below the mean beside a string count names
        # the count's type.
        with self.assertRaisesRegex(ValueError, "n_points"):
            _score(mean_semi_major=9.0, n_points="240")
        # A zero grid beside a nan mean names the mean, not
        # the count range.
        with self.assertRaisesRegex(ValueError,
                                    "mean_semi_major"):
            _score(mean_semi_major=NAN, n_points=0)
        # Degenerate points over the grid beside a bool
        # worst names the worst's type.
        with self.assertRaisesRegex(ValueError,
                                    "worst_semi_major"):
            _score(worst_semi_major=True, degenerate_points=241)
        # A negative mean beside a float degenerate count
        # names the count's type.
        with self.assertRaisesRegex(ValueError,
                                    "degenerate_points"):
            _score(mean_semi_major=-1.0, degenerate_points=0.0)

    def test_huge_values_are_value_error_not_overflow(self):
        with self.assertRaisesRegex(ValueError,
                                    "mean_semi_major"):
            _score(mean_semi_major=10 ** 400)
        with self.assertRaisesRegex(ValueError,
                                    "worst_semi_major"):
            _score(worst_semi_major=10 ** 400)
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _score(worst_point=(10 ** 400, 1.0))
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _score(worst_point=(1.0, -(10 ** 400)))

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(mean_semi_major=NAN),
                dict(mean_semi_major=INF),
                dict(mean_semi_major=True),
                dict(mean_semi_major="4"),
                dict(mean_semi_major=0.0),
                dict(mean_semi_major=-1.0),
                dict(worst_semi_major=0.0),
                dict(mean_semi_major=9.0),  # worst below mean
                dict(worst_point=None),
                dict(worst_point=(1.0,)),
                dict(worst_point="1,1"),
                dict(worst_point=(INF, 1.0)),
                dict(worst_point=(True, 1.0)),
                dict(n_points=0), dict(n_points=240.0),
                dict(n_points=True),
                dict(degenerate_points=-1),
                dict(degenerate_points=240),
                dict(degenerate_points=True),
                # One defined point: the mean is its axis.
                dict(n_points=10, degenerate_points=9)):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _score(**overrides)
        # One defined point with mean == worst, all but one
        # point degenerate, and a worst point at negative
        # coordinates (a score carries no room) construct.
        one = _score(mean_semi_major=8, n_points=10,
                     degenerate_points=9)
        self.assertEqual(one.mean_semi_major, 8.0)
        self.assertEqual(
            _score(worst_point=(-100, -100)).worst_point,
            (-100.0, -100.0))


class PlacementAdviceReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        advice = _advice(width=20, height=12, sigma_rssi_db=2)
        self.assertEqual(
            (advice.width, advice.height, advice.sigma_rssi_db),
            (20.0, 12.0, 2.0))
        for value in (advice.width, advice.height,
                      advice.sigma_rssi_db):
            self.assertIsInstance(value, float)
        self.assertEqual(advice, _advice())
        # Tuple beacons still normalise to a copied list.
        beacons = tuple(_beacons())
        copied = _advice(beacons=beacons)
        self.assertIsInstance(copied.beacons, list)
        self.assertEqual(copied.beacons, list(beacons))

    def test_whole_input_before_relations(self):
        # An outside-room beacon beside a non-score names
        # the score.
        outside = [Beacon("P1", 99, 5)] + _beacons()[1:]
        with self.assertRaisesRegex(ValueError, "LayoutScore"):
            _advice(beacons=outside, score=None)
        # A negative width beside a non-score names the
        # score, not the width's sign.
        with self.assertRaisesRegex(ValueError, "LayoutScore"):
            _advice(width=-20.0, score=None)
        # A bogus objective beside a nan sigma names the
        # sigma (membership comes after whole input).
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _advice(objective="bogus", sigma_rssi_db=NAN)
        # A bogus objective beside a non-bool refined names
        # the refined flag's type.
        with self.assertRaisesRegex(ValueError, "refined"):
            _advice(objective="bogus", refined="yes")
        # Two beacons beside a nan width names the width,
        # not the beacon count.
        with self.assertRaisesRegex(ValueError, "width"):
            _advice(beacons=_beacons()[:2], width=NAN)
        # A duplicated id beside a nan height names the
        # height, not the duplicate.
        duplicated = _beacons()
        duplicated[1] = Beacon("P1", 19, 11)
        with self.assertRaisesRegex(ValueError, "height"):
            _advice(beacons=duplicated, height=NAN)
        # Wrong ids beside a string sigma names the sigma.
        wrong = [Beacon(c, x, y) for c, x, y in
                 (("A", 1, 1), ("B", 2, 2), ("C", 3, 3))]
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _advice(beacons=wrong, sigma_rssi_db="2")

    def test_huge_values_are_value_error_not_overflow(self):
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _advice(sigma_rssi_db=10 ** 400)
        with self.assertRaisesRegex(ValueError, "width"):
            _advice(width=10 ** 400)
        with self.assertRaisesRegex(ValueError, "height"):
            _advice(height=-(10 ** 400))
        # The shared sigma check: the advisor itself no
        # longer crashes with OverflowError either.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            advise_placement(20.0, 12.0, 4,
                             sigma_rssi_db=10 ** 400)

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(beacons=None),
                dict(beacons="P1P2P3"),
                dict(beacons=_beacons()[:2]),
                dict(beacons=[Beacon("P1", 9, 5),
                              Beacon("P2", 9, 5),
                              Beacon("P3", 5, 11)]),  # shared spot
                dict(beacons=[Beacon("P1", 21, 5),
                              Beacon("P2", 19, 11),
                              Beacon("P3", 5, 11)]),  # outside room
                dict(beacons=[Beacon("A", 9, 5),
                              Beacon("B", 19, 11),
                              Beacon("C", 5, 11)]),  # not P1..Pn
                dict(beacons=_beacons()[:3] + ["x"]),
                dict(score=None), dict(score=(4.0, 8.0)),
                dict(width=NAN), dict(width=0.0),
                dict(width=-20.0), dict(height="12"),
                dict(height=True),
                dict(objective="bogus"), dict(objective=None),
                dict(objective=7),
                dict(refined="yes"), dict(refined=1),
                dict(sigma_rssi_db=NAN),
                dict(sigma_rssi_db=True),
                dict(sigma_rssi_db=0.0),
                dict(sigma_rssi_db=-2.0)):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _advice(**overrides)
        # Both objectives, refined, beacons on the room's
        # edges, and beacons carrying their own calibration
        # or floor still construct.
        self.assertEqual(
            _advice(objective="worst", refined=True).objective,
            "worst")
        edges = [Beacon("P1", 0, 0), Beacon("P2", 20, 12),
                 Beacon("P3", 20, 0)]
        self.assertEqual(len(_advice(beacons=edges).beacons), 3)
        calibrated = [
            Beacon("P1", 9, 5, rssi_at_1m=-70,
                   path_loss_exponent=3, floor=2),
            Beacon("P2", 19, 11), Beacon("P3", 5, 11)]
        self.assertEqual(
            _advice(beacons=calibrated).beacons[0].floor, 2)


if __name__ == "__main__":
    unittest.main()
