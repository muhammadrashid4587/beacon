"""LayoutScore/PlacementAdvice re-audit (beacon 0.180.0).

Following the BatteryTelemetry/FloorLayoutVerdict re-audit
(v0.179.0), ``LayoutScore`` and ``PlacementAdvice`` got the
plain-type audit. Their axes/dimensions/sigma already
normalise to plain ``float`` through ``_finite_float``, so a
numeric subclass is read by its carried value; that is
pinned here. The rest had real gaps: a zero, negative or
grid-filling count whose comparisons return False passed
the count ranges, a worst-point or beacons list/tuple
subclass could carry items while reporting none (or carry
none, or three coordinates, while yielding a pair), a bogus
objective whose ``__eq__`` returns True passed membership,
and a beacon carrying a str-subclass id was read through
its lying equality. Both constructors now normalise every
field to plain ``int``/``str``/``float``/tuple/list, reading
the carried value rather than the subclass's override, and
read the count ranges, membership, duplicate/P1..Pn/spot/
room relations on the plain values, with the whole input's
types and finiteness (nan and a huge int included) checked
first. Loose shapes still construct: a one-defined-point
score, a worst point at negative coordinates, advice at
the room's edges, and tuple beacons.
"""

import unittest

from beacon import Beacon, LayoutScore, PlacementAdvice

NAN = float("nan")
INF = float("inf")
HUGE = 10 ** 400


class _FalsyText(str):
    """A non-empty string that claims to be falsy."""

    def __bool__(self):
        return False


class _EqualText(str):
    """A string that claims to equal (and differ from) all."""

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(str.__getitem__(self, slice(None)))


class _LyingFloat(float):
    """A float that reports a different value when converted."""

    def __float__(self):
        return 0.5


class _LyingCoordFloat(float):
    """A float whose comparisons claim it is inside any room."""

    def __float__(self):
        return 5.0

    def __ge__(self, other):
        return True

    def __le__(self, other):
        return True


class _LyingInt(int):
    """An int that claims never to compare below/above."""

    def __lt__(self, other):
        return False

    def __le__(self, other):
        return False

    def __ge__(self, other):
        return False

    def __gt__(self, other):
        return False


class _FalsyInt(int):
    """A positive int that claims to be falsy."""

    def __bool__(self):
        return False


class _HidingList(list):
    """A list that carries items but iterates/lengths as empty."""

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0


class _InventingTuple(tuple):
    """An empty tuple that iterates as if it carried items."""

    def __iter__(self):
        return iter((0.5, 2.5))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (0.5, 2.5)[index]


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


class LayoutScorePlainTypesTest(unittest.TestCase):
    def test_lying_counts_and_point_container_rejected(self):
        with self.assertRaisesRegex(ValueError, "n_points"):
            _score(n_points=_LyingInt(0))
        with self.assertRaisesRegex(ValueError,
                                    "degenerate_points"):
            _score(degenerate_points=_LyingInt(-1))
        # Every point degenerate is no score, however the
        # comparisons lie.
        with self.assertRaisesRegex(ValueError,
                                    "degenerate_points"):
            _score(degenerate_points=_LyingInt(240))
        # One defined point: the mean is that point's axis.
        with self.assertRaisesRegex(ValueError, "one defined"):
            _score(n_points=_LyingInt(10),
                   degenerate_points=_LyingInt(9))
        # A point that only exists in __iter__/__getitem__
        # is not a point; three carried coordinates neither.
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _score(worst_point=_InventingTuple())
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _score(worst_point=_HidingList([0.5, 2.5, 9.0]))

    def test_valid_subclasses_normalise_to_plain_types(self):
        score = LayoutScore(
            _LyingFloat(4.0), _LyingFloat(8.0),
            _HidingList([_LyingFloat(0.5), 2]),
            _FalsyInt(3), _FalsyInt(10))
        for value in (score.mean_semi_major,
                      score.worst_semi_major,
                      score.worst_point[0], score.worst_point[1]):
            self.assertIs(type(value), float)
        self.assertIs(type(score.worst_point), tuple)
        self.assertIs(type(score.degenerate_points), int)
        self.assertIs(type(score.n_points), int)
        self.assertTrue(score.degenerate_points)
        self.assertEqual(score, _score(
            worst_point=(0.5, 2.0), degenerate_points=3,
            n_points=10))
        self.assertEqual(hash(score), hash(_score(
            worst_point=(0.5, 2.0), degenerate_points=3,
            n_points=10)))
        # Carrying a negative mean, reporting 0.5: rejected.
        with self.assertRaisesRegex(ValueError,
                                    "mean_semi_major"):
            _score(mean_semi_major=_LyingFloat(-1.0))

    def test_whole_input_before_ranges_and_loose_shapes(self):
        with self.assertRaisesRegex(ValueError,
                                    "mean_semi_major"):
            _score(mean_semi_major=NAN, n_points=_LyingInt(0))
        with self.assertRaisesRegex(ValueError, "n_points"):
            _score(mean_semi_major=-1.0, n_points="240")
        with self.assertRaisesRegex(ValueError, "worst_point"):
            _score(worst_point=(HUGE, 1.0),
                   degenerate_points=_LyingInt(240))
        with self.assertRaisesRegex(ValueError,
                                    "worst_semi_major"):
            _score(worst_semi_major=INF, n_points=True)
        # Loose shapes still construct.
        one = _score(mean_semi_major=8, n_points=10,
                     degenerate_points=9)
        self.assertEqual(one.mean_semi_major, 8.0)
        self.assertEqual(
            _score(worst_point=(-100, -100)).worst_point,
            (-100.0, -100.0))


class PlacementAdvicePlainTypesTest(unittest.TestCase):
    def test_lying_objective_container_and_beacon_rejected(self):
        with self.assertRaisesRegex(ValueError, "objective"):
            _advice(objective=_EqualText("bogus"))
        # Beacons that only exist in __iter__ are no beacons.
        with self.assertRaisesRegex(ValueError, "at least 3"):
            _advice(beacons=_InventingTuple())
        # A bogus id is bogus however its equality lies.
        bogus = [Beacon(_EqualText("bogus"), 9, 5)] \
            + _beacons()[1:]
        with self.assertRaisesRegex(ValueError, "P1..Pn"):
            _advice(beacons=bogus)
        # A coordinate carrying 99, claiming to be inside
        # the room, is outside it.
        outside = _beacons()
        object.__setattr__(outside[0], "x",
                           _LyingCoordFloat(99.0))
        with self.assertRaisesRegex(ValueError, "outside"):
            _advice(beacons=outside)

    def test_valid_subclasses_normalise_to_plain_types(self):
        beacons = _HidingList(_beacons())
        beacons[0] = Beacon(_EqualText("P1"), 9, 5)
        advice = _advice(
            beacons=beacons, width=_LyingFloat(20.0),
            height=12, objective=_FalsyText("worst"),
            refined=True, sigma_rssi_db=_LyingFloat(2.0))
        self.assertIs(type(advice.beacons), list)
        self.assertEqual(len(advice.beacons), 4)
        self.assertIs(type(advice.objective), str)
        self.assertTrue(advice.objective)
        for value in (advice.width, advice.height,
                      advice.sigma_rssi_db):
            self.assertIs(type(value), float)
        self.assertEqual(
            (advice.width, advice.height, advice.sigma_rssi_db),
            (20.0, 12.0, 2.0))
        # The beacons list is copied, not aliased.
        beacons.append(Beacon("P5", 1, 1))
        self.assertEqual(len(advice.beacons), 4)
        # Carrying a negative width, reporting 0.5: rejected.
        with self.assertRaisesRegex(ValueError, "width"):
            _advice(width=_LyingFloat(-20.0))

    def test_whole_input_before_membership_and_relations(self):
        # A bogus eq-True objective beside a nan sigma names
        # the sigma.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _advice(objective=_EqualText("bogus"),
                    sigma_rssi_db=NAN)
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            _advice(objective="bogus", sigma_rssi_db=HUGE)
        # Two carried beacons beside a nan width names the
        # width, not the beacon count.
        with self.assertRaisesRegex(ValueError, "width"):
            _advice(beacons=_HidingList(_beacons()[:2]),
                    width=NAN)
        # An outside-room beacon beside a non-score names
        # the score.
        outside = [Beacon("P1", 99, 5)] + _beacons()[1:]
        with self.assertRaisesRegex(ValueError, "LayoutScore"):
            _advice(beacons=outside, score=None)
        # Loose shapes still construct: tuple beacons,
        # beacons on the room's edges, refined worst-case.
        self.assertEqual(
            len(_advice(beacons=tuple(_beacons())).beacons), 4)
        edges = [Beacon("P1", 0, 0), Beacon("P2", 20, 12),
                 Beacon("P3", 20, 0)]
        self.assertEqual(len(_advice(beacons=edges).beacons), 3)
        self.assertEqual(
            _advice(objective="worst", refined=True).objective,
            "worst")


if __name__ == "__main__":
    unittest.main()
