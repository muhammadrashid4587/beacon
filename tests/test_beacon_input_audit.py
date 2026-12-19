"""Beacon constructor re-audit (0.165.0).

Beacon was validated in the survey/map-building audit
(v0.131.0), but following the LayoutScore/PlacementAdvice
audit (v0.164.0) three gaps remained. The whole input was
not checked first: an empty id beside a nan x named the id,
and a negative exponent beside a string floor named the
exponent's sign, not the field that is actually bad.
Numbers did not normalise: a hand-built ``Beacon("A", 0, 0,
rssi_at_1m=-59, path_loss_exponent=2)`` carried ints where
the survey/map loaders emit floats. And a coordinate or
calibration constant too large to convert (``10**400``)
crashed the constructor with OverflowError instead of
raising ValueError. The constructor now checks every
field's type and finiteness before the id's emptiness or
the exponent's positivity, and normalises numbers to
float. Loose shapes still construct: a whitespace id,
negative coordinates, a basement (negative) floor, and a
tiny positive exponent.
"""

import unittest

from beacon import Beacon

NAN = float("nan")
INF = float("inf")


def _beacon(**overrides):
    fields = dict(id="A", x=0.0, y=0.0)
    fields.update(overrides)
    return Beacon(**fields)


class BeaconReauditTest(unittest.TestCase):
    def test_numbers_normalise_to_float(self):
        beacon = Beacon("A", 0, 12, rssi_at_1m=-59,
                        path_loss_exponent=2, floor=1)
        self.assertEqual(
            (beacon.x, beacon.y, beacon.rssi_at_1m,
             beacon.path_loss_exponent, beacon.position),
            (0.0, 12.0, -59.0, 2.0, (0.0, 12.0)))
        for value in (beacon.x, beacon.y, beacon.rssi_at_1m,
                      beacon.path_loss_exponent,
                      beacon.position[0], beacon.position[1]):
            self.assertIsInstance(value, float)
        # The floor stays an int, equality/hash unchanged.
        self.assertIsInstance(beacon.floor, int)
        self.assertEqual(beacon, Beacon(
            "A", 0.0, 12.0, rssi_at_1m=-59.0,
            path_loss_exponent=2.0, floor=1))
        self.assertEqual(hash(beacon), hash(Beacon(
            "A", 0.0, 12.0, rssi_at_1m=-59.0,
            path_loss_exponent=2.0, floor=1)))

    def test_whole_input_before_emptiness_and_positivity(self):
        # An empty id beside a nan x names the x.
        with self.assertRaisesRegex(ValueError, r"\bx\b"):
            _beacon(id="", x=NAN)
        # A negative exponent beside a string floor names
        # the floor's type, not the exponent's sign.
        with self.assertRaisesRegex(ValueError, "floor"):
            _beacon(path_loss_exponent=-1.0, floor="1")
        # A zero exponent beside a bool floor names the floor.
        with self.assertRaisesRegex(ValueError, "floor"):
            _beacon(path_loss_exponent=0.0, floor=True)
        # An empty id beside a string y names the y.
        with self.assertRaisesRegex(ValueError, r"\by\b"):
            _beacon(id="", y="0")
        # A non-string id is a type error and is named even
        # beside a nan x (field order within the first pass).
        with self.assertRaisesRegex(ValueError, "beacon id"):
            _beacon(id=7, x=NAN)
        # Within the second pass the id's emptiness is named
        # before the exponent's sign (field order again).
        with self.assertRaisesRegex(ValueError, "beacon id"):
            _beacon(id="", path_loss_exponent=-1.0)

    def test_huge_values_are_value_error_not_overflow(self):
        for overrides in (dict(x=10 ** 400),
                          dict(y=-(10 ** 400)),
                          dict(rssi_at_1m=10 ** 400),
                          dict(path_loss_exponent=10 ** 400)):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(
                        ValueError, "must be a finite number"):
                    _beacon(**overrides)

    def test_earlier_relations_unchanged(self):
        for overrides in (
                dict(id=""), dict(id=None), dict(id=7),
                dict(x=NAN), dict(x=INF), dict(x=True),
                dict(x="0"), dict(y=NAN), dict(y=None),
                dict(rssi_at_1m=NAN), dict(rssi_at_1m=-INF),
                dict(rssi_at_1m=False),
                dict(path_loss_exponent=NAN),
                dict(path_loss_exponent=0.0),
                dict(path_loss_exponent=-2.0),
                dict(path_loss_exponent="2"),
                dict(floor=1.0), dict(floor=True),
                dict(floor="1"), dict(floor=None)):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _beacon(**overrides)
        # A whitespace id, negative coordinates, a basement
        # floor and a tiny positive exponent still construct.
        loose = Beacon(" ", -5, -2.5, path_loss_exponent=0.001,
                       floor=-1)
        self.assertEqual((loose.id, loose.floor), (" ", -1))
        self.assertEqual(loose.position, (-5.0, -2.5))


if __name__ == "__main__":
    unittest.main()
