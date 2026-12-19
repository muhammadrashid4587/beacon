"""FloorLayoutVerdict/LayoutValidation re-audit (0.166.0).

Both constructors were validated in the placement/layout
audit (v0.134.0), but following the Beacon audit (v0.165.0)
two gaps remained. The whole input was not checked first:
zero beacons beside a string warnings named the count's
range, a bogus status beside a non-score named the status
membership, no verdicts beside a nan sigma named the empty
verdicts, and a duplicated floor beside a string sigma
named the floor order, rather than the field that is
actually bad. And the sigma did not normalise: a hand-built
``LayoutValidation(verdicts, sigma_rssi_db=2)`` carried an
int where ``validate_floor_layouts``' default is a float.
The constructors now check every field's type and
finiteness before the count ranges, status membership,
warning blankness, floor order or sigma positivity, and
normalise the sigma to float (a sigma too large to convert
stays a ValueError, via the shared finite-float check).
Loose shapes still construct: a basement (negative) floor,
a cannot_triangulate verdict with three or more beacons
(collinear), list warnings/verdicts, and a tiny positive
sigma.
"""

import unittest

from beacon import Beacon, validate_floor_layouts
from beacon.placement import LayoutScore
from beacon.validation import FloorLayoutVerdict, LayoutValidation

NAN = float("nan")
INF = float("inf")


def _score(**overrides):
    fields = dict(mean_semi_major=4.0, worst_semi_major=8.0,
                  worst_point=(0.5, 2.5), degenerate_points=0,
                  n_points=240)
    fields.update(overrides)
    return LayoutScore(**fields)


def _verdict(**overrides):
    fields = dict(floor=0, n_beacons=4, status="ok",
                  score=_score(), warnings=())
    fields.update(overrides)
    return FloorLayoutVerdict(**fields)


def _thin_verdict(floor=0):
    return FloorLayoutVerdict(
        floor=floor, n_beacons=2, status="cannot_triangulate",
        score=None, warnings=("only 2 beacons",))


class FloorLayoutVerdictReauditTest(unittest.TestCase):
    def test_whole_input_before_range_and_membership(self):
        # Zero beacons (a range error) beside a string
        # warnings names the warnings' type.
        with self.assertRaisesRegex(ValueError, "warnings"):
            _verdict(n_beacons=0, warnings="thin corner")
        # A bogus status beside a non-score names the score.
        with self.assertRaisesRegex(ValueError, "LayoutScore"):
            _verdict(status="bogus", score=(4.0, 8.0))
        # A bogus status beside non-string warnings names
        # the warnings.
        with self.assertRaisesRegex(ValueError, "warnings"):
            _verdict(status="bogus", warnings=(7,))
        # A blank warning beside an ok relation is still
        # named as the warnings (blankness before relations).
        with self.assertRaisesRegex(ValueError, "warnings"):
            _verdict(warnings=("",))
        # A non-string status is a type error, named even
        # beside a blank warning (field order, first pass).
        with self.assertRaisesRegex(ValueError, "layout status"):
            _verdict(status=7, warnings=("",))
        # Within the second pass the count range is named
        # before the status membership (field order again).
        with self.assertRaisesRegex(ValueError, "n_beacons"):
            _verdict(n_beacons=0, status="bogus")

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(floor=True), dict(floor=0.0),
                dict(n_beacons=0), dict(n_beacons=True),
                dict(n_beacons=4.0), dict(status="bogus"),
                dict(status=None), dict(score=None),
                dict(warnings=("thin corner",)),
                dict(score=_score(degenerate_points=3)),
                dict(status="thin", warnings=()),
                dict(status="thin", n_beacons=2,
                     warnings=("thin corner",)),
                dict(status="cannot_triangulate"),
                dict(status="cannot_triangulate", score=None,
                     warnings=()),
                dict(warnings="thin corner"),
                dict(warnings=("",)), dict(warnings=("  ",)),
                dict(warnings=(7,)), dict(score=(4.0, 8.0))):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _verdict(**overrides)
        # A basement floor, a collinear cannot_triangulate
        # with 3+ beacons, and list warnings still construct.
        basement = _verdict(floor=-1)
        self.assertEqual(basement.floor, -1)
        collinear = FloorLayoutVerdict(
            floor=1, n_beacons=3, status="cannot_triangulate",
            score=None, warnings=["collinear beacons"])
        self.assertEqual(collinear.warnings,
                         ("collinear beacons",))


class LayoutValidationReauditTest(unittest.TestCase):
    def test_sigma_normalises_to_float(self):
        validation = LayoutValidation(
            verdicts=[_thin_verdict()], sigma_rssi_db=2)
        self.assertEqual(validation.sigma_rssi_db, 2.0)
        self.assertIsInstance(validation.sigma_rssi_db, float)
        self.assertIsInstance(validation.verdicts, tuple)
        self.assertEqual(validation, LayoutValidation(
            verdicts=(_thin_verdict(),), sigma_rssi_db=2.0))
        self.assertEqual(hash(validation), hash(LayoutValidation(
            verdicts=(_thin_verdict(),), sigma_rssi_db=2.0)))
        # An int sigma through the validator normalises too.
        corners = [Beacon("A", 0, 0), Beacon("B", 20, 0),
                   Beacon("C", 20, 12), Beacon("D", 0, 12)]
        scored = validate_floor_layouts(
            corners, 20.0, 12.0, sigma_rssi_db=2)
        self.assertIsInstance(scored.sigma_rssi_db, float)

    def test_whole_input_before_count_and_order(self):
        verdict = _thin_verdict()
        # No verdicts beside a nan sigma names the sigma.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            LayoutValidation(verdicts=(), sigma_rssi_db=NAN)
        # A duplicated floor beside a string sigma names
        # the sigma, not the floor order.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            LayoutValidation(verdicts=(verdict, verdict),
                             sigma_rssi_db="2")
        # Out-of-order floors beside a bool sigma likewise.
        with self.assertRaisesRegex(ValueError, "sigma_rssi_db"):
            LayoutValidation(
                verdicts=(_thin_verdict(1), _thin_verdict(0)),
                sigma_rssi_db=True)
        # A non-verdict element is a type error, named even
        # beside a nan sigma (field order, first pass).
        with self.assertRaisesRegex(
                ValueError, "FloorLayoutVerdict"):
            LayoutValidation(verdicts=("floor 0",),
                             sigma_rssi_db=NAN)
        # Within the second pass the empty verdicts are
        # named before the sigma's positivity.
        with self.assertRaisesRegex(ValueError, "at least one"):
            LayoutValidation(verdicts=(), sigma_rssi_db=-1.0)

    def test_huge_sigma_is_value_error_not_overflow(self):
        with self.assertRaisesRegex(
                ValueError, "sigma_rssi_db must be a finite number"):
            LayoutValidation(verdicts=(_thin_verdict(),),
                             sigma_rssi_db=10 ** 400)

    def test_earlier_relations_unchanged(self):
        verdict = _thin_verdict()
        for verdicts, sigma in (
                ((), 2.0), ((verdict, verdict), 2.0),
                ((_thin_verdict(1), _thin_verdict(0)), 2.0),
                (("floor 0",), 2.0), (None, 2.0), ("floor 0", 2.0),
                ((verdict,), NAN), ((verdict,), INF),
                ((verdict,), True), ((verdict,), "2"),
                ((verdict,), 0.0), ((verdict,), -1.0)):
            with self.subTest(verdicts=verdicts, sigma=sigma):
                with self.assertRaises(ValueError):
                    LayoutValidation(verdicts=verdicts,
                                     sigma_rssi_db=sigma)
        # A tiny positive sigma and basement floors in order
        # still construct; ok/warnings/by_floor unchanged.
        validation = LayoutValidation(
            verdicts=[_thin_verdict(-1), _verdict(floor=0)],
            sigma_rssi_db=0.001)
        self.assertFalse(validation.ok)
        self.assertEqual(validation.warnings(),
                         ["only 2 beacons"])
        self.assertEqual(validation.by_floor(-1).floor, -1)
        self.assertIsNone(validation.by_floor(1))


if __name__ == "__main__":
    unittest.main()
