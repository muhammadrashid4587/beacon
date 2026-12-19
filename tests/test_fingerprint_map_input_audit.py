"""FingerprintMap/MultiFloorFingerprintMap re-audit (0.169.0).

Both constructors were validated in the survey/map-building
audit (v0.131.0), but following the SwapEntry/
ReplacementSchedule audit (v0.168.0) three gaps remained. The
whole input was not checked first: an empty beacon id beside
a non-string id named the empty id, a duplicated id beside a
non-string named the duplicate, an empty floor map beside a
string floor named the empty map, and a beacon duplicated
across floors beside a non-map value named the duplicate,
rather than the field that is actually bad. A floor map's own
beacon ids were taken on trust. And ``FingerprintMap.
beacon_ids`` was the map's own mutable list, so appending a
duplicate id after construction desynchronised the ids from
every cell's sums/counts — ``locate`` crashed with IndexError
and ``to_dict`` emitted a map ``from_dict`` rejects. The
constructors now check every type before emptiness,
uniqueness or cross-floor overlap, re-check each floor map's
ids, and ``beacon_ids`` is read-only and hands back a copy.
Loose shapes still construct: a whitespace id, tuple ids, a
single floor, and a negative floor.
"""

import unittest

from beacon.fingerprint import (FingerprintMap,
                                MultiFloorFingerprintMap)


def _map(*beacon_ids):
    radio_map = FingerprintMap(list(beacon_ids))
    radio_map.add((1.0, 1.0), {beacon_ids[0]: -60.0})
    return radio_map


class FingerprintMapReauditTest(unittest.TestCase):
    def test_whole_input_before_emptiness_and_uniqueness(self):
        # An empty id beside a non-string id names the non-string.
        with self.assertRaisesRegex(ValueError, "123"):
            FingerprintMap(["", 123])
        # A duplicated id beside a non-string names the
        # non-string, not the duplicate.
        with self.assertRaisesRegex(ValueError, "123"):
            FingerprintMap(["A", "A", 123])

    def test_semantic_checks_still_raise(self):
        for bad in ([], (), "AB", ["A", "A"], [""], [None],
                    [True], 123, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                FingerprintMap(bad)

    def test_beacon_ids_is_a_read_only_copy(self):
        ids = ["A", "B"]
        radio_map = FingerprintMap(ids)
        radio_map.add((1.0, 1.0), {"A": -60.0, "B": -70.0})
        # Mutating the caller's list does not rewrite the map.
        ids.append("C")
        self.assertEqual(radio_map.beacon_ids, ["A", "B"])
        # Mutating the returned list does not either: the map
        # still locates and round-trips instead of crashing
        # with IndexError or emitting an unloadable dict.
        radio_map.beacon_ids.append("A")
        radio_map.beacon_ids[0] = 123
        self.assertEqual(radio_map.beacon_ids, ["A", "B"])
        self.assertEqual(radio_map.locate({"A": -60.0, "B": -70.0}),
                         (1.0, 1.0))
        restored = FingerprintMap.from_dict(radio_map.to_dict())
        self.assertEqual(restored.beacon_ids, ["A", "B"])
        self.assertEqual(restored.fingerprint((1.0, 1.0)),
                         {"A": -60.0, "B": -70.0})
        with self.assertRaises(AttributeError):
            radio_map.beacon_ids = ["C"]

    def test_loose_shapes_still_construct(self):
        self.assertEqual(FingerprintMap(("A", "B")).beacon_ids,
                         ["A", "B"])
        self.assertEqual(FingerprintMap([" "]).beacon_ids, [" "])


class MultiFloorFingerprintMapReauditTest(unittest.TestCase):
    def test_whole_input_before_emptiness_and_overlap(self):
        empty = FingerprintMap(["A"])
        # An empty map beside a string floor names the floor.
        with self.assertRaisesRegex(ValueError, "floor must be"):
            MultiFloorFingerprintMap({0: empty, "x": _map("C")})
        # An empty map beside a non-map value names the value.
        with self.assertRaisesRegex(ValueError, "not a FingerprintMap"):
            MultiFloorFingerprintMap({0: empty, 1: "nope"})
        # A beacon duplicated across floors beside a non-map
        # value names the value, not the duplicate.
        with self.assertRaisesRegex(ValueError, "not a FingerprintMap"):
            MultiFloorFingerprintMap(
                {0: _map("A"), 1: _map("A"), 2: "nope"})
        # A duplicated beacon beside a bool floor names the floor.
        with self.assertRaisesRegex(ValueError, "floor must be"):
            MultiFloorFingerprintMap(
                {2: _map("A"), 3: _map("A"), True: _map("B")})

    def test_floor_map_ids_are_rechecked(self):
        # A map whose ids were forced past its own constructor
        # check is not taken on trust.
        radio_map = _map("A")
        radio_map._beacon_ids = ("A", "A")
        with self.assertRaisesRegex(ValueError, "unique"):
            MultiFloorFingerprintMap({0: radio_map})
        radio_map._beacon_ids = ("",)
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            MultiFloorFingerprintMap({0: radio_map})

    def test_semantic_checks_still_raise(self):
        for bad in ({}, [], None, "x",
                    {0: FingerprintMap(["A"])},
                    {0: _map("A"), 1: _map("A")},
                    {True: _map("A")},
                    {0.0: _map("A")},
                    {0: "nope"}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                MultiFloorFingerprintMap(bad)

    def test_loose_shapes_still_construct(self):
        floor_maps = {-1: _map(" "), 0: _map("B")}
        radio_map = MultiFloorFingerprintMap(floor_maps)
        self.assertEqual(radio_map.floors, [-1, 0])
        # Mutating the caller's dict, or the returned copy,
        # does not rewrite the map.
        floor_maps[1] = _map("C")
        radio_map.maps.clear()
        self.assertEqual(radio_map.floors, [-1, 0])
        self.assertEqual(len(radio_map), 2)
        restored = MultiFloorFingerprintMap.from_dict(
            radio_map.to_dict())
        self.assertEqual(restored.floors, [-1, 0])


if __name__ == "__main__":
    unittest.main()
