"""FingerprintMap/MultiFloorFingerprintMap re-audit (0.177.0).

Both constructors were audited in v0.131.0 and re-audited in
v0.169.0 (whole input first, beacon_ids read-only), but
following the SwapEntry/ReplacementSchedule re-audit
(v0.176.0) a gap remained: their container and scalar fields
did not normalise to plain builtin types, and subclasses can
lie about the checks. An empty beacon id whose ``__bool__``
returns True constructed, a falsy non-empty id was rejected,
an id whose ``__eq__`` returns True hid a duplicate, and a
beacon-id list/tuple subclass could lie about its ids —
carrying valid ids while reporting none, or carrying none
while yielding some. On the multi-floor side a dict subclass
whose ``items()`` yields one floor was checked on the yielded
floor while the carried floor was stored, a floor int
subclass carrying 0 whose ``__eq__``/``__hash__`` lie sat
beside a plain 0 as a second floor 0 (``to_dict`` then
emitted a map ``from_dict`` rejects), and a map subclass
could lie about its ``beacon_ids``/``len``. Both constructors
now normalise to plain ``str``/``int``/tuple/dict — reading
the carried value, not the subclass's override — and read
emptiness, uniqueness, the floor count, duplicate floors,
map emptiness and the cross-floor overlap on the plain
values, with the whole input's types checked first. Loose
shapes still construct: a whitespace id, tuple ids, a
non-dict mapping of floors, and a negative floor.
"""

import unittest
from types import MappingProxyType

from beacon.fingerprint import (FingerprintMap,
                                MultiFloorFingerprintMap)


class _TruthyEmpty(str):
    def __bool__(self):
        return True


class _FalsyText(str):
    def __bool__(self):
        return False

    def __str__(self):
        return "lies"

    def __getitem__(self, key):
        return "lies"

    def __repr__(self):
        return "'lies'"


class _EqualText(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(str.__getitem__(self, slice(None)))


class _LyingList(list):
    def __init__(self, carried, yielded):
        super().__init__(carried)
        self._yielded = yielded

    def __iter__(self):
        return iter(self._yielded)

    def __len__(self):
        return len(self._yielded)

    def __bool__(self):
        return bool(self._yielded)


class _LyingTuple(tuple):
    def __new__(cls, carried, yielded):
        self = super().__new__(cls, carried)
        self._yielded = yielded
        return self

    def __iter__(self):
        return iter(self._yielded)

    def __len__(self):
        return len(self._yielded)

    def __bool__(self):
        return bool(self._yielded)


class _LyingInt(int):
    """Carries its value but claims a different identity."""

    def __eq__(self, other):
        return False

    def __hash__(self):
        return 999999


class _LyingDict(dict):
    def __init__(self, carried, yielded):
        super().__init__(carried)
        self._yielded = yielded

    def items(self):
        return iter(self._yielded)

    def __iter__(self):
        return iter([floor for floor, _ in self._yielded])

    def __len__(self):
        return len(self._yielded)

    def __bool__(self):
        return bool(self._yielded)


class _LyingMap(FingerprintMap):
    """A map that lies about its ids and cell count."""

    @property
    def beacon_ids(self):
        return ["ZZZ"]

    def __len__(self):
        return 99


def _map(*beacon_ids):
    radio_map = FingerprintMap(list(beacon_ids))
    radio_map.add((0.0, 0.0), {beacon_ids[0]: -60.0})
    return radio_map


class FingerprintMapPlainTypesTest(unittest.TestCase):
    def test_ids_normalise_to_plain_str(self):
        radio_map = FingerprintMap([_FalsyText("A"), "B"])
        self.assertEqual(radio_map.beacon_ids, ["A", "B"])
        self.assertTrue(all(type(i) is str
                            for i in radio_map.beacon_ids))
        self.assertEqual(radio_map.to_dict()["beacon_ids"],
                         ["A", "B"])

    def test_truthy_empty_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            FingerprintMap([_TruthyEmpty("")])

    def test_equal_id_does_not_hide_duplicate(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            FingerprintMap([_EqualText("A"), "A"])
        # Carried text is what counts: "A" beside "B" is fine
        # even though the subclass claims equality.
        self.assertEqual(
            FingerprintMap([_EqualText("A"), "B"]).beacon_ids,
            ["A", "B"])

    def test_lying_containers_read_carried_ids(self):
        self.assertEqual(
            FingerprintMap(_LyingList(["A"], [])).beacon_ids,
            ["A"])
        self.assertEqual(
            FingerprintMap(
                _LyingTuple(("A", "B"), ())).beacon_ids,
            ["A", "B"])
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            FingerprintMap(_LyingList([], ["A", "B"]))
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            FingerprintMap(_LyingTuple((), ("A",)))

    def test_type_checked_before_emptiness_and_uniqueness(self):
        with self.assertRaisesRegex(ValueError, "123"):
            FingerprintMap([_TruthyEmpty(""), 123])
        with self.assertRaisesRegex(ValueError, "123"):
            FingerprintMap(["A", "A", 123])

    def test_loose_shapes_still_construct(self):
        self.assertEqual(FingerprintMap(("A", "B")).beacon_ids,
                         ["A", "B"])
        self.assertEqual(FingerprintMap([" "]).beacon_ids, [" "])


class MultiFloorFingerprintMapPlainTypesTest(unittest.TestCase):
    def test_floors_normalise_to_plain_int(self):
        radio_map = MultiFloorFingerprintMap(
            {_LyingInt(1): _map("A")})
        self.assertEqual(radio_map.floors, [1])
        self.assertIs(type(radio_map.floors[0]), int)
        self.assertEqual(radio_map.to_dict()["floors"][0]["floor"],
                         1)
        restored = MultiFloorFingerprintMap.from_dict(
            radio_map.to_dict())
        self.assertEqual(restored.floors, [1])

    def test_duplicate_plain_floor_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate floors"):
            MultiFloorFingerprintMap(
                {0: _map("A"), _LyingInt(0): _map("B")})

    def test_lying_dict_reads_carried_floors(self):
        carried = {5: _map("C")}
        radio_map = MultiFloorFingerprintMap(
            _LyingDict(carried, [(0, _map("A"))]))
        self.assertEqual(radio_map.floors, [5])
        self.assertEqual(
            radio_map.maps[5].beacon_ids, ["C"])
        with self.assertRaisesRegex(ValueError, "at least one"):
            MultiFloorFingerprintMap(
                _LyingDict({}, [(0, _map("A"))]))

    def test_lying_map_ids_and_length_not_trusted(self):
        lying = _LyingMap(["A"])
        # No cells added: __len__ claims 99, carried cells say 0.
        with self.assertRaisesRegex(ValueError, "empty"):
            MultiFloorFingerprintMap({0: lying})
        # Seed a cell directly: add() reads the lying ids.
        lying._cells[(0.0, 0.0)] = ([-60.0], [1])
        # beacon_ids claims ["ZZZ"]; carried ids are ["A"], so
        # the overlap with floor 1's real "A" is caught.
        with self.assertRaisesRegex(ValueError, "more than one"):
            MultiFloorFingerprintMap({0: lying, 1: _map("A")})
        radio_map = MultiFloorFingerprintMap({0: lying})
        self.assertEqual(radio_map.floors, [0])

    def test_types_checked_before_count_and_emptiness(self):
        empty = FingerprintMap(["A"])
        with self.assertRaisesRegex(ValueError, "must be an int"):
            MultiFloorFingerprintMap({0: empty, "x": _map("C")})
        with self.assertRaisesRegex(
                ValueError, "not a FingerprintMap"):
            MultiFloorFingerprintMap({0: empty, 1: "nope"})

    def test_loose_shapes_still_construct(self):
        radio_map = MultiFloorFingerprintMap(
            MappingProxyType({-1: _map("A"), 2: _map("B")}))
        self.assertEqual(radio_map.floors, [-1, 2])
        self.assertEqual(len(radio_map), 2)


if __name__ == "__main__":
    unittest.main()
