"""Uncertainty/ellipse helpers input audit (beacon 0.148.0).

The filter positions were audited in v0.146.0/v0.147.0, but the
ellipse helpers still took their inputs on trust.
``PositionUncertainty`` validated nothing: a bool axis read as
1.0, a nan axis produced a nan covariance and rms sigma, an inf
axis an inf/nan covariance, a zero axis crashed ``contains``
with ZeroDivisionError, a negative one contained points anyway,
a semi-minor above the semi-major rode through, and a
string/None/huge-int field crashed the helpers with
TypeError/OverflowError — while ``ellipse_rms_sigma`` never
looked at the angle, so a nan/inf/string angle passed. The
helpers took a non-ellipse on trust (AttributeError), and
``contains`` read a bool/nan/inf point as inside/outside and a
three-tuple centre by its first two entries.
``ellipse_from_covariance`` crashed on a scalar/None/string
entry, read a bool diagonal as a variance, overflowed on a
huge near-singular covariance and returned inf axes for a huge
diagonal one whose axes are representable.
``estimate_uncertainty`` crashed on None/string/scalar inputs,
read bools as 1, silently dropped a negative/inf distance (the
inf one still counting toward the three-beacon minimum),
misreported nan inputs and an inf exponent as degenerate
geometry, and its absolute determinant threshold read a large
finite sigma (1e6) or tiny distances as degenerate too. Every
helper now validates its whole input first and raises
ValueError, and the eigen-decomposition and weights are
computed scaled so huge/tiny inputs give their representable
ellipse.
"""

import math
import unittest

from beacon.uncertainty import (PositionUncertainty,
                                ellipse_covariance,
                                ellipse_from_covariance,
                                ellipse_rms_sigma,
                                estimate_uncertainty)

BEACONS = [(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (0.0, 12.0)]
POSITION = (10.0, 6.0)
DISTANCES = [11.66, 11.66, 11.66, 11.66]

BAD_NUMBERS = (True, False, "2", None, [2.0], {"v": 2.0},
               math.nan, math.inf, -math.inf, 10 ** 400)


class PositionUncertaintyAuditTest(unittest.TestCase):
    def test_bad_triple_rejected_at_construction(self):
        for bad in BAD_NUMBERS + (0.0, -1.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    PositionUncertainty(bad, 1.0, 0.0)
                with self.assertRaises(ValueError):
                    PositionUncertainty(2.0, bad, 0.0)
        for bad in BAD_NUMBERS:
            with self.subTest(angle=bad):
                with self.assertRaises(ValueError):
                    PositionUncertainty(2.0, 1.0, bad)

    def test_semi_minor_above_semi_major_rejected(self):
        with self.assertRaisesRegex(ValueError, "semi_minor"):
            PositionUncertainty(1.0, 2.0, 0.0)

    def test_int_equal_and_tiny_axes_and_any_finite_angle(self):
        ellipse = PositionUncertainty(2, 2, 999)
        self.assertEqual(ellipse.semi_major, 2.0)
        self.assertEqual(ellipse.angle_deg, 999.0)
        tiny = PositionUncertainty(1e-12, 1e-12, -90)
        self.assertGreater(ellipse_rms_sigma(tiny), 0.0)
        self.assertTrue(tiny.contains(0.0, 0.0, (0.0, 0.0)))

    def test_helpers_reject_non_ellipse_and_forced_fields(self):
        for bad in (None, 5, "ellipse", (2.0, 1.0, 0.0),
                    {"semi_major": 2.0}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "ellipse"):
                    ellipse_covariance(bad)
                with self.assertRaisesRegex(ValueError, "ellipse"):
                    ellipse_rms_sigma(bad)
        # Fields forced past the frozen constructor check are
        # still caught by the helpers — the angle included,
        # even though the rms sigma never reads it.
        for field, value in (("semi_major", math.nan),
                             ("semi_minor", -1.0),
                             ("angle_deg", math.inf),
                             ("angle_deg", "0")):
            with self.subTest(field=field, value=value):
                ellipse = PositionUncertainty(2.0, 1.0, 0.0)
                object.__setattr__(ellipse, field, value)
                with self.assertRaises(ValueError):
                    ellipse_covariance(ellipse)
                with self.assertRaises(ValueError):
                    ellipse_rms_sigma(ellipse)
                with self.assertRaises(ValueError):
                    ellipse.contains(0.0, 0.0, (0.0, 0.0))

    def test_huge_axis_rms_representable_covariance_not(self):
        ellipse = PositionUncertainty(1e308, 1e308, 0.0)
        sigma = ellipse_rms_sigma(ellipse)
        self.assertTrue(math.isfinite(sigma))
        self.assertAlmostEqual(
            sigma / (1e308 / math.sqrt(5.991)), 1.0, places=12)
        with self.assertRaisesRegex(ValueError, "too large"):
            ellipse_covariance(ellipse)

    def test_contains_validates_point_and_centre_whole(self):
        ellipse = PositionUncertainty(2.0, 1.0, 0.0)
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ellipse.contains(bad, 0.0, (0.0, 0.0))
                with self.assertRaises(ValueError):
                    ellipse.contains(0.0, bad, (0.0, 0.0))
                with self.assertRaises(ValueError):
                    ellipse.contains(0.0, 0.0, (bad, 0.0))
        for centre in (None, "ab", 5, (), (0.0,), (0.0, 0.0, 0.0),
                       {"x": 0.0, "y": 0.0}):
            with self.subTest(centre=centre):
                with self.assertRaisesRegex(ValueError, "centre"):
                    ellipse.contains(0.0, 0.0, centre)
        # Boundary and int/list inputs still read as before.
        self.assertTrue(ellipse.contains(2, 0, [0, 0]))
        self.assertFalse(ellipse.contains(2.1, 0.0, (0.0, 0.0)))
        self.assertFalse(ellipse.contains(0.0, 1.1, (0.0, 0.0)))


class EllipseFromCovarianceAuditTest(unittest.TestCase):
    def test_bad_covariance_rejected_whole(self):
        bad_covs = [None, 5, "ab", {"a": 1}, [[1.0, 0.0]],
                    [[1.0, 0.0], [0.0]], [[1.0, 0.0, 0.0],
                                           [0.0, 1.0, 0.0]],
                    [[1.0, 0.5], [0.25, 1.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                    [[1.0, 2.0], [2.0, 1.0]]]
        for bad in BAD_NUMBERS:
            bad_covs += [[[bad, 0.0], [0.0, 1.0]],
                         [[1.0, bad], [bad, 1.0]],
                         [[1.0, 0.0], [0.0, bad]]]
        for cov in bad_covs:
            with self.subTest(cov=cov):
                with self.assertRaises(ValueError):
                    ellipse_from_covariance(cov)

    def test_huge_and_tiny_covariance_give_finite_axes(self):
        huge = ellipse_from_covariance(
            [[1e308, 0.0], [0.0, 1e308]])
        self.assertTrue(math.isfinite(huge.semi_major))
        self.assertAlmostEqual(
            huge.semi_major / (math.sqrt(5.991) * 1e154),
            1.0, places=12)
        near_singular = ellipse_from_covariance(
            [[1e308, 0.5e308], [0.5e308, 1e308]])
        self.assertGreater(near_singular.semi_major,
                           near_singular.semi_minor)
        self.assertGreater(near_singular.semi_minor, 0.0)
        tiny = ellipse_from_covariance(
            [[1e-200, 0.0], [0.0, 1e-200]])
        self.assertAlmostEqual(
            tiny.semi_major / (math.sqrt(5.991) * 1e-100),
            1.0, places=12)
        # Tuple rows with int entries still work.
        ellipse = ellipse_from_covariance(((4, 0), (0, 1)))
        self.assertAlmostEqual(ellipse.semi_major,
                               2.0 * math.sqrt(5.991), places=12)


class EstimateUncertaintyAuditTest(unittest.TestCase):
    def estimate(self, **overrides):
        kwargs = {"beacons": BEACONS, "position": POSITION,
                  "distances": DISTANCES}
        kwargs.update(overrides)
        return estimate_uncertainty(**kwargs)

    def test_bad_containers_and_shapes_rejected(self):
        for overrides in (
                {"beacons": None}, {"beacons": "abcd"},
                {"beacons": 5}, {"distances": None},
                {"distances": "abcd"}, {"distances": 5},
                {"path_loss_exponents": 2.0},
                {"path_loss_exponents": "abcd"},
                {"position": None}, {"position": "ab"},
                {"position": (10.0, 6.0, 0.0)},
                {"position": (10.0,)},
                {"beacons": [5.0] + BEACONS[1:]},
                {"beacons": [(0.0, 0.0, 0.0)] + BEACONS[1:]},
                {"beacons": BEACONS[:3]},
                {"distances": DISTANCES + [1.0]},
                {"path_loss_exponents": [2.0] * 3}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.estimate(**overrides)

    def test_bad_elements_rejected_wherever_they_sit(self):
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.estimate(
                        beacons=[(bad, 0.0)] + BEACONS[1:])
                with self.assertRaises(ValueError):
                    self.estimate(
                        beacons=BEACONS[:3] + [(0.0, bad)])
                with self.assertRaises(ValueError):
                    self.estimate(position=(bad, 6.0))
                with self.assertRaises(ValueError):
                    self.estimate(
                        distances=[bad] + DISTANCES[1:])
                with self.assertRaises(ValueError):
                    self.estimate(
                        path_loss_exponents=[2.0, 2.0, 2.0, bad])
                with self.assertRaises(ValueError):
                    self.estimate(sigma_rssi_db=bad)
        for bad in (-1.0, -0.5):
            with self.subTest(distance=bad):
                with self.assertRaisesRegex(ValueError,
                                            "distance"):
                    self.estimate(
                        distances=[bad] + DISTANCES[1:])
        for bad in (0.0, -2.0):
            with self.subTest(exponent=bad):
                with self.assertRaises(ValueError):
                    self.estimate(
                        path_loss_exponents=[bad] * 4)
            with self.subTest(sigma=bad):
                with self.assertRaises(ValueError):
                    self.estimate(sigma_rssi_db=bad)

    def test_bad_element_named_behind_length_mismatch(self):
        with self.assertRaisesRegex(ValueError, "distance"):
            self.estimate(distances=[math.nan])

    def test_int_tuple_and_zero_distance_inputs_still_work(self):
        ellipse = estimate_uncertainty(
            tuple((int(x), int(y)) for x, y in BEACONS),
            (10, 6), tuple(DISTANCES),
            path_loss_exponents=(2, 2, 2, 2), sigma_rssi_db=2)
        self.assertGreater(ellipse.semi_major,
                           ellipse.semi_minor)
        # A zero distance contributes no row, as before: the
        # ellipse is the other three beacons'.
        dropped = self.estimate(
            distances=[0.0] + DISTANCES[1:])
        three = estimate_uncertainty(BEACONS[1:], POSITION,
                                     DISTANCES[1:])
        self.assertAlmostEqual(dropped.semi_major,
                               three.semi_major, places=12)
        self.assertAlmostEqual(dropped.semi_minor,
                               three.semi_minor, places=12)

    def test_huge_and_tiny_scales_scale_the_ellipse(self):
        base = self.estimate()
        for sigma in (1e6, 1e100, 1e-100):
            with self.subTest(sigma=sigma):
                scaled = self.estimate(sigma_rssi_db=sigma)
                self.assertAlmostEqual(
                    scaled.semi_major / base.semi_major,
                    sigma / 2.0, delta=sigma * 1e-9)
        # Tiny/huge distances and exponents likewise scale
        # instead of under/overflowing the determinant.
        tiny_d = self.estimate(distances=[1e-200] * 4)
        self.assertTrue(math.isfinite(tiny_d.semi_major))
        self.assertLess(tiny_d.semi_major, base.semi_major)
        huge_d = self.estimate(distances=[1e200] * 4)
        self.assertTrue(math.isfinite(huge_d.semi_major))
        self.assertGreater(huge_d.semi_major, base.semi_major)
        steep = self.estimate(
            path_loss_exponents=[1e200] * 4)
        self.assertLess(steep.semi_major, base.semi_major)
        shallow = self.estimate(
            path_loss_exponents=[1e-200] * 4)
        self.assertGreater(shallow.semi_major, base.semi_major)

    def test_collinear_geometry_still_degenerate(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            estimate_uncertainty(
                [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
                (5.0, 0.0), [5.0, 5.0, 15.0])


if __name__ == "__main__":
    unittest.main()
