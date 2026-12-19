"""BeaconHealth/CoverageCell constructor re-audit (0.161.0).

Both types were validated in earlier audits (v0.132.0 and
v0.135.0), but following the recent constructor audits three
gaps remained. A ``"drifting"`` BeaconHealth at exactly 0.0 dB
constructed, although drifting means ``abs(mean)`` crossed a
positive threshold and no threshold does that at zero. The
whole input was not checked first: a bogus status beside a nan
mean residual named the status, not the field that is actually
bad. And numbers did not normalise: a hand-built
``BeaconHealth(..., mean_residual_db=1, ...)`` and
``CoverageCell(1, 2, 3)`` carried ints where
``assess_beacon_health`` and ``coverage_heatmap`` emit floats.
The constructors now check every field's type and finiteness
before membership, ranges, relations or positivity, reject
the zero-mean drifting verdict, and normalise numbers to
float. Loose shapes still construct: an ``"ok"`` verdict at a
large mean and a ``"drifting"`` verdict at a small non-zero
mean (surveys run with other thresholds), a dead verdict, and
a degenerate ``None``-axis cell.
"""

import math
import unittest

from beacon import BeaconHealth, CoverageCell

NAN = float("nan")
INF = float("inf")


def _health(**overrides):
    fields = dict(id="A", status="ok", mean_residual_db=0.5,
                  samples=3, expected_samples=4)
    fields.update(overrides)
    return BeaconHealth(**fields)


class BeaconHealthReauditTest(unittest.TestCase):
    def test_drifting_at_zero_mean_rejected(self):
        for mean in (0.0, -0.0, 0):
            with self.subTest(mean=mean):
                with self.assertRaisesRegex(ValueError, "drifting"):
                    _health(status="drifting",
                            mean_residual_db=mean)

    def test_whole_input_types_before_membership(self):
        # A bogus status beside a bad mean names the mean.
        with self.assertRaisesRegex(ValueError,
                                    "mean_residual_db"):
            _health(status="bogus", mean_residual_db=NAN)
        # A non-string status beside a string samples count
        # names the status type, not the count.
        with self.assertRaisesRegex(ValueError, "health status"):
            _health(status=["ok"], samples="3")
        # A dead verdict beside a nan residual names the
        # residual's finiteness, not the dead relation.
        with self.assertRaisesRegex(ValueError,
                                    "mean_residual_db"):
            _health(status="dead", mean_residual_db=NAN,
                    samples=0)
        # A bool/huge/string mean is rejected whole, as before.
        for mean in (True, "0.5", INF, 10 ** 400):
            with self.subTest(mean=mean):
                with self.assertRaisesRegex(ValueError,
                                            "mean_residual_db"):
                    _health(mean_residual_db=mean)

    def test_mean_normalises_to_float(self):
        health = _health(mean_residual_db=1)
        self.assertEqual(health.mean_residual_db, 1.0)
        self.assertIsInstance(health.mean_residual_db, float)
        dead = _health(status="dead", mean_residual_db=None,
                       samples=0)
        self.assertIsNone(dead.mean_residual_db)

    def test_loose_verdicts_still_construct(self):
        # Other thresholds: ok at a large mean, drifting at a
        # small non-zero mean, ok at exactly zero.
        self.assertEqual(
            _health(mean_residual_db=100.0).status, "ok")
        self.assertEqual(
            _health(status="drifting",
                    mean_residual_db=0.001).status, "drifting")
        self.assertEqual(
            _health(mean_residual_db=0.0).status, "ok")
        # Earlier relations unchanged.
        for overrides in (
                dict(status="ok", mean_residual_db=None),
                dict(status="dead", mean_residual_db=0.0,
                     samples=0),
                dict(samples=5),
                dict(samples=-1),
                dict(expected_samples=0),
                dict(status="bogus")):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _health(**overrides)


class CoverageCellReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        cell = CoverageCell(1, 2, 3)
        self.assertEqual((cell.x, cell.y, cell.semi_major),
                         (1.0, 2.0, 3.0))
        for value in (cell.x, cell.y, cell.semi_major):
            self.assertIsInstance(value, float)
        # Equality and hashing are unchanged by normalising.
        self.assertEqual(cell, CoverageCell(1.0, 2.0, 3.0))
        self.assertEqual(hash(cell),
                         hash(CoverageCell(1.0, 2.0, 3.0)))

    def test_whole_input_finiteness_before_positivity(self):
        # A nan y beside a negative axis names the y.
        with self.assertRaisesRegex(ValueError, "cell y"):
            CoverageCell(1, NAN, -1.0)
        # A string axis beside a nan x names the x first.
        with self.assertRaisesRegex(ValueError, "cell x"):
            CoverageCell(NAN, 1, "3")
        for args in [(True, 1, 1.0), (1, INF, 1.0),
                     (1, 1, True), (1, 1, NAN), (1, 1, INF),
                     (1, 1, 0.0), (1, 1, -1.0),
                     (10 ** 400, 1, 1.0), (1, 1, 10 ** 400)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    CoverageCell(*args)

    def test_degenerate_cell_still_constructs(self):
        cell = CoverageCell(1, 2, None)
        self.assertIsNone(cell.semi_major)
        self.assertEqual((cell.x, cell.y), (1.0, 2.0))
        # The smallest positive axis is still a defined cell.
        tiny = CoverageCell(0, 0, math.ulp(0.0))
        self.assertGreater(tiny.semi_major, 0.0)


if __name__ == "__main__":
    unittest.main()
