"""Radio-map fingerprinting: RSSI vectors per survey cell, k-NN locate.

Trilateration inverts RSSI into distances and then geometry; it falls
apart when the path-loss model is wrong (a mismatched exponent sends
the distance estimate, and the position with it, orders of magnitude
off). Fingerprinting sidesteps the model entirely: survey the space
once, recording the RSSI vector observed from each beacon at each
known grid cell, and locate a device by matching its live RSSI vector
against the map — the cell whose fingerprint is closest in RSSI
space is where the device most likely is.

The map stores one averaged RSSI vector per cell: repeated survey
passes over the same cell are averaged, which smooths noise the same
way a real survey would. Matching is k-nearest-neighbour in RSSI
space (root-mean-square distance over the beacon vector);
``locate`` returns the inverse-distance-weighted centroid of the
``k`` nearest cells, so ``k=1`` returns the best-matching cell
exactly and ``k=3`` (the default) interpolates between neighbouring
cells instead of snapping to the grid. A beacon missing from an
observation is simply left out of the comparison — the match uses
only the beacons actually heard, so a partially-heard vector still
locates instead of being dragged toward the cells farthest from the
unheard beacon.

Pure standard library, no dependencies. Typical use: build the map
from a surveyed grid, then locate live observations against it:

    from beacon import build_fingerprint_map, grid_points
    from beacon.simulate import simulate_walk

    cells = grid_points(20.0, 12.0, spacing=2.0)
    survey = simulate_walk(cells, beacons, noise_db=0.0, seed=7)
    radio_map = build_fingerprint_map(beacons, survey)
    x, y = radio_map.locate({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8})
"""

import math
from collections.abc import Mapping

from .beacon import Beacon
from .floors import Position
from .rssi import _check_finite_number, _check_rssi, _plain_str


def grid_points(width: float, height: float, spacing: float,
                margin: float = 1.0) -> list[tuple[float, float]]:
    """Grid cells covering a ``width`` x ``height`` rectangle.

    Points run from ``margin`` to ``width - margin`` (and likewise
    for height) in steps of ``spacing``, inclusive of both ends, so a
    20 x 12 m ward at 2 m spacing with the default 1 m margin is a
    10 x 6 grid of 60 cells. The margin keeps cells off the walls —
    and off corner beacons, where the distance (and so the RSSI
    model) is undefined.

    Every argument must be a finite number (v0.131.0): an inf
    width used to hang forever building the axis, a nan width,
    spacing or margin produced nan cells (a nan spacing silently
    meant the four corners), an inf spacing meant the corners
    too, and a bool spacing or margin silently meant 1.
    """
    for label, value in (("width", width), ("height", height),
                         ("spacing", spacing), ("margin", margin)):
        _check_finite_number(value, label)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    if margin < 0 or 2 * margin >= min(width, height):
        raise ValueError("margin must leave room for at least one cell")
    xs = _axis(margin, width - margin, spacing)
    ys = _axis(margin, height - margin, spacing)
    return [(x, y) for y in ys for x in xs]


def _axis(start: float, end: float, spacing: float) -> list[float]:
    points = []
    value = start
    while value < end:
        points.append(value)
        value += spacing
    points.append(end)
    return points


def _check_k(k) -> None:
    """Validate a neighbour count whole (v0.130.0).

    ``k`` is a count: a bool used to locate as k=1, an inf k
    silently meant "every cell", and a nan/fractional/string k
    crashed with TypeError in the slice or the comparison
    instead of raising ValueError."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an int of at least 1: got {k!r}")


# --- Survey / map-building input audit (v0.131.0) -------------------
# The feed() audit (v0.129.0) and the estimate/locate audit
# (v0.130.0) validated readings on their way in; the surfaces that
# build the map those readings are matched against still took
# theirs on trust. A nan RSSI or position in a survey step was
# averaged into a cell and poisoned every later locate, a string
# RSSI crashed add() after the beacons before it had already been
# summed (a partially applied sample), an empty sample created a
# phantom cell, a multi-floor step on a floor with no beacons (or
# hearing only other floors' beacons) was silently dropped, and
# the from_dict loaders coerced strings, truncated fractional
# counts and let duplicate cells/floors overwrite earlier ones.
# Everything below validates the whole input before any of it is
# used and raises ValueError; unknown beacon ids raise, this
# family's convention.

def _plain_items(value, message: str) -> tuple:
    """A list/tuple's carried items, as a plain tuple.

    Slicing through the builtin ``__getitem__`` (v0.177.0, as
    schedule's ``_plain_entries`` in v0.176.0) bypasses a
    subclass's ``__iter__``/``__len__``/``__bool__`` overrides,
    so what is checked is what is stored."""
    if isinstance(value, tuple):
        return tuple.__getitem__(value, slice(None))
    if isinstance(value, list):
        return tuple(list.__getitem__(value, slice(None)))
    raise ValueError(message)


def _check_beacon_ids(beacon_ids) -> list[str]:
    """A beacon-id list whole: a list/tuple of unique non-empty
    strings. A bare string used to split into one-letter ids.

    Re-audited in v0.169.0: every element's type is checked
    before any element's emptiness or the list's uniqueness, so
    the error names the field that is actually bad (an empty id
    beside a non-string id names the non-string; a duplicated
    id beside a non-string names the non-string, not the
    duplicate).

    Re-audited again in v0.177.0: the container and each id
    normalise to plain tuple/str first — a list subclass could
    lie about its ids (carrying valid ids while reporting none,
    or carrying none while yielding some), an empty id whose
    ``__bool__`` returns True constructed, a falsy non-empty id
    was rejected, and an id whose ``__eq__`` returns True hid a
    duplicate. Emptiness and uniqueness now read the plain
    carried values, and plain ids are what is returned."""
    ids = _plain_items(
        beacon_ids,
        "beacon_ids must be a non-empty list of beacon ids: "
        f"got {beacon_ids!r}")
    for beacon_id in ids:
        if not isinstance(beacon_id, str):
            raise ValueError(
                f"beacon id must be a non-empty string: {beacon_id!r}")
    plain_ids = [_plain_str(beacon_id) for beacon_id in ids]
    if not plain_ids:
        raise ValueError(
            "beacon_ids must be a non-empty list of beacon ids: "
            f"got {beacon_ids!r}")
    for beacon_id in plain_ids:
        if not beacon_id:
            raise ValueError(
                f"beacon id must be a non-empty string: {beacon_id!r}")
    if len(set(plain_ids)) != len(plain_ids):
        raise ValueError("beacon ids must be unique")
    return plain_ids


def _check_beacons(beacons) -> list[Beacon]:
    """A beacon list whole: a non-empty list/tuple of Beacon with
    unique ids (across floors too — one RSSI reading cannot be
    two beacons). Each Beacon validates its own fields."""
    if not isinstance(beacons, (list, tuple)) or not beacons:
        raise ValueError(
            f"beacons must be a non-empty list of Beacon: {beacons!r}")
    for beacon in beacons:
        if not isinstance(beacon, Beacon):
            raise ValueError(f"not a Beacon: {beacon!r}")
    _check_beacon_ids([b.id for b in beacons])
    return list(beacons)


def _check_floor(floor, label: str = "floor") -> int:
    if not isinstance(floor, int) or isinstance(floor, bool):
        raise ValueError(f"{label} must be an int: got {floor!r}")
    # Plain int (v0.177.0): an int subclass can lie about its
    # equality/hash, so a floor carrying 0 could sit beside a
    # plain 0 as a second, distinct floor. int.__int__ reads
    # the carried value.
    return int.__int__(floor)


def _check_point(point, label: str = "point") -> tuple[float, float]:
    """An (x, y) survey position whole: a list/tuple of exactly
    two finite numbers. Anything else used to become a cell key
    verbatim — nan, inf, string and 1-/3-tuples included."""
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise ValueError(
            f"{label} must be an (x, y) pair: got {point!r}")
    _check_finite_number(point[0], f"{label} x")
    _check_finite_number(point[1], f"{label} y")
    return (point[0], point[1])


def _check_steps(steps, known_ids, *, dimension=None):
    """Walked survey steps whole, before any of them is used.

    ``steps`` must be a list/tuple of mappings carrying exactly
    ``true`` and ``rssi`` (extra keys used to be silently dropped,
    missing ones crashed with KeyError). ``true`` is ``(x, y)``
    for a single-floor survey or ``(x, y, floor)`` multi-floor;
    with ``dimension=None`` either is accepted but every step
    must agree — a mixed survey used to build a map with 3-tuple
    cells, or crash unpacking. ``rssi`` must be a non-empty
    mapping of known beacon ids to finite readings: an unknown
    id or a nan used to be dropped or averaged in silently,
    depending on the surface.

    Returns ``(dimension, [(true, rssi), ...])`` normalised
    copies, dimension 2 or 3 (2 for an empty survey).
    """
    if not isinstance(steps, (list, tuple)):
        raise ValueError(
            f"steps must be a list of survey steps: got {steps!r}")
    known = set(known_ids)
    checked = []
    for index, step in enumerate(steps):
        label = f"step {index}"
        if not isinstance(step, Mapping):
            raise ValueError(
                f"{label} must be a mapping with 'true' and 'rssi': "
                f"got {step!r}")
        if set(step) != {"true", "rssi"}:
            raise ValueError(
                f"{label} must carry exactly 'true' and 'rssi': "
                f"got keys {sorted(map(repr, step))}")
        true = step["true"]
        if not isinstance(true, (list, tuple)) or len(true) not in (2, 3):
            raise ValueError(
                f"{label} 'true' must be (x, y) or (x, y, floor): "
                f"got {true!r}")
        if dimension is None:
            dimension = len(true)
        elif len(true) != dimension:
            raise ValueError(
                f"{label} 'true' has {len(true)} components, the "
                f"survey so far has {dimension}: mixed single- and "
                f"multi-floor steps do not build one map")
        point = _check_point(true[:2], f"{label} 'true'")
        if dimension == 3:
            point = point + (_check_floor(
                true[2], f"{label} 'true' floor"),)
        rssi = step["rssi"]
        _check_rssi(rssi, known, label=f"{label} 'rssi'",
                    reject_unknown=True)
        if not rssi:
            raise ValueError(
                f"{label} 'rssi' is empty: a survey stop that "
                f"heard no beacon records nothing")
        checked.append((point, dict(rssi)))
    return (dimension or 2), checked


def _check_exact_keys(data, required, optional=(), label="dict"):
    """A serialised dict's keys whole: required present, nothing
    unknown silently dropped on the way back out."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{label} must be a mapping: got {data!r}")
    keys = set(data)
    missing = [key for key in required if key not in keys]
    if missing:
        raise ValueError(f"{label} is missing keys: {missing}")
    unknown = keys - set(required) - set(optional)
    if unknown:
        raise ValueError(
            f"{label} has unknown keys: {sorted(map(repr, unknown))}")


class FingerprintMap:
    """A radio map: one averaged RSSI vector per surveyed cell.

    Re-audited again in v0.177.0: the ids normalise to plain
    ``str`` in a plain tuple (see ``_check_beacon_ids``).

    Re-audited in v0.169.0: ``beacon_ids`` is read-only and
    hands back a copy. It used to be the map's own mutable
    list, so appending a duplicate id (or replacing one with a
    non-string) after construction desynchronised the ids from
    every cell's sums/counts — ``locate`` then crashed with
    IndexError and ``to_dict`` emitted a map ``from_dict``
    rejects — instead of the map keeping the ids it was
    validated with.
    """

    def __init__(self, beacon_ids: list[str]):
        self._beacon_ids = tuple(_check_beacon_ids(beacon_ids))
        # cell -> (sums, counts): per-beacon RSSI sum and the number
        # of samples that actually heard that beacon, so a beacon
        # unheard at a cell is simply absent from its fingerprint
        # instead of being filled with a made-up value.
        self._cells: dict[tuple[float, float],
                          tuple[list[float], list[int]]] = {}

    @property
    def beacon_ids(self) -> list[str]:
        """The beacon ids this map's fingerprints cover, in order.

        A copy: mutating the returned list does not rewrite
        the map (v0.169.0)."""
        return list(self._beacon_ids)

    def add(self, point: tuple[float, float],
            observations: dict[str, float]) -> None:
        """Add one survey sample at ``point`` (averaged with repeats).

        ``observations`` maps beacon id to RSSI in dBm. A beacon
        missing from the sample is not recorded for that sample, so
        every cell's fingerprint covers only the beacons heard there.

        The sample is validated whole before any sum moves
        (v0.131.0): a nan/inf/bool RSSI used to be averaged into
        the cell, a string RSSI crashed after the beacons before
        it had already been summed, a nan/string/wrong-length
        point became a cell key verbatim, and an empty sample
        created a phantom cell with no fingerprint.
        """
        point = _check_point(point)
        _check_rssi(observations, self.beacon_ids,
                    label="observations", reject_unknown=True)
        if not observations:
            raise ValueError(
                "observations is empty: a sample that heard no "
                "beacon records nothing")
        sums, counts = self._cells.get(
            point, ([0.0] * len(self.beacon_ids), [0] * len(self.beacon_ids)))
        # Build the new sums before committing any of them, so an
        # overflowing total rejects the sample whole too.
        new_sums = list(sums)
        new_counts = list(counts)
        for i, beacon_id in enumerate(self.beacon_ids):
            if beacon_id in observations:
                new_sums[i] += observations[beacon_id]
                _check_finite_number(
                    new_sums[i],
                    f"accumulated rssi for beacon {beacon_id!r}")
                new_counts[i] += 1
        self._cells[point] = (new_sums, new_counts)

    @classmethod
    def from_survey(cls, beacon_ids: list[str],
                    steps: list[dict]) -> "FingerprintMap":
        """Build a map from walked survey steps.

        ``steps`` is a list of ``{"true": (x, y), "rssi": {id: rssi}}``
        dicts — exactly the shape ``simulate_walk`` returns, so a
        simulated survey doubles as a test of the matcher. The
        whole survey is validated before the first cell is built
        (v0.131.0), so a bad step anywhere rejects the build
        instead of leaving a half-built map behind.
        """
        radio_map = cls(beacon_ids)
        _, checked = _check_steps(steps, radio_map.beacon_ids,
                                  dimension=2)
        for point, rssi in checked:
            radio_map.add(point, rssi)
        return radio_map

    @property
    def cells(self) -> list[tuple[float, float]]:
        """The surveyed grid cells, in the order they were added."""
        return list(self._cells)

    def __len__(self) -> int:
        return len(self._cells)

    def fingerprint(self, point: tuple[float, float]) -> dict[str, float]:
        """The averaged RSSI vector recorded at ``point``.

        Only the beacons heard at that cell are included.
        """
        sums, counts = self._cells[point]
        return {beacon_id: sums[i] / counts[i]
                for i, beacon_id in enumerate(self.beacon_ids)
                if counts[i] > 0}

    def nearest(self, observations: dict[str, float], k: int = 3
                ) -> list[tuple[tuple[float, float], float]]:
        """The ``k`` nearest cells to ``observations`` in RSSI space.

        Returns ``[((x, y), distance_db), ...]`` sorted nearest first,
        where the distance is the root-mean-square difference between
        the observed RSSI vector and the cell's fingerprint, over the
        beacons heard in both — the RMS (rather than the raw
        Euclidean distance) keeps cells comparable when different
        cells were surveyed with different beacons heard.

        The set is validated whole before any cell is scored
        (v0.130.0): a nan RSSI used to return nan distances (and
        ``locate`` a nan position), an inf RSSI returned inf
        distances (and ``locate`` crashed dividing by the
        resulting zero weight), a bool matched as 1 dBm, and a
        string or non-mapping crashed with TypeError. Unknown
        ids still raise, as they always have on this surface.
        """
        if not self._cells:
            raise ValueError("fingerprint map is empty")
        _check_k(k)
        _check_rssi(observations, self.beacon_ids,
                    label="observations", reject_unknown=True)
        scored = []
        for point, (sums, counts) in self._cells.items():
            squared = []
            for i, beacon_id in enumerate(self.beacon_ids):
                if counts[i] > 0 and beacon_id in observations:
                    squared.append(
                        (observations[beacon_id] - sums[i] / counts[i]) ** 2)
            if not squared:
                continue
            scored.append((point, math.sqrt(sum(squared) / len(squared))))
        if not scored:
            raise ValueError(
                "observations share no beacons with the fingerprint map")
        scored.sort(key=lambda item: item[1])
        return scored[:min(k, len(scored))]

    def locate(self, observations: dict[str, float], k: int = 3
               ) -> tuple[float, float]:
        """Estimate a position from one set of RSSI observations.

        Inverse-distance-weighted centroid of the ``k`` nearest
        cells in RSSI space. An exact fingerprint match (distance
        zero) returns that cell directly; ``k=1`` always returns the
        single best-matching cell. Observations and ``k`` are
        validated whole first (see ``nearest``).
        """
        neighbours = self.nearest(observations, k)
        if neighbours[0][1] == 0.0:
            return neighbours[0][0]
        total_weight = 0.0
        weighted_x = weighted_y = 0.0
        for (x, y), distance in neighbours:
            weight = 1.0 / distance
            total_weight += weight
            weighted_x += weight * x
            weighted_y += weight * y
        return (weighted_x / total_weight, weighted_y / total_weight)

    def to_dict(self) -> dict:
        """Serialise the map to plain JSON-ready data.

        Each cell records its point plus the per-beacon RSSI sums
        and sample counts, not just the averaged fingerprint — so a
        round trip restores the exact internal state, and samples
        added after an import are averaged with the original
        weights instead of with the averaged value.
        """
        return {
            "beacon_ids": list(self.beacon_ids),
            "cells": [
                {"point": [point[0], point[1]],
                 "sums": list(sums), "counts": list(counts)}
                for point, (sums, counts) in self._cells.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FingerprintMap":
        """Rebuild a map from ``to_dict`` output. Lossless.

        Validated whole (v0.131.0): sums used to be coerced with
        ``float()`` (a string or bool sum loaded, a nan sum made
        a nan fingerprint), counts truncated with ``int()`` (1.9
        loaded as 1, a negative count silently dropped the
        beacon, a zero count hid a non-zero sum), a duplicated
        cell silently overwrote the first, and unknown keys were
        dropped. Now sums must be finite numbers, counts
        non-negative ints with a zero count only beside a zero
        sum, every cell must record at least one sample, and
        points must be unique.
        """
        _check_exact_keys(data, ("beacon_ids", "cells"),
                          label="fingerprint map dict")
        radio_map = cls(data["beacon_ids"])
        cells = data["cells"]
        if not isinstance(cells, (list, tuple)):
            raise ValueError(
                f"fingerprint map cells must be a list: {cells!r}")
        width = len(radio_map.beacon_ids)
        for index, cell in enumerate(cells):
            label = f"fingerprint cell {index}"
            _check_exact_keys(cell, ("point", "sums", "counts"),
                              label=label)
            point = _check_point(cell["point"], f"{label} point")
            if point in radio_map._cells:
                raise ValueError(
                    f"duplicate fingerprint cell at {point!r}")
            sums, counts = cell["sums"], cell["counts"]
            if (not isinstance(sums, (list, tuple))
                    or not isinstance(counts, (list, tuple))
                    or len(sums) != width or len(counts) != width):
                raise ValueError(
                    "fingerprint cell does not match the beacon list")
            for beacon_id, total, count in zip(
                    radio_map.beacon_ids, sums, counts):
                _check_finite_number(
                    total, f"{label} sum for beacon {beacon_id!r}")
                if (not isinstance(count, int)
                        or isinstance(count, bool) or count < 0):
                    raise ValueError(
                        f"{label} count for beacon {beacon_id!r} "
                        f"must be a non-negative int: {count!r}")
                if count == 0 and total != 0:
                    raise ValueError(
                        f"{label} sum for beacon {beacon_id!r} is "
                        f"{total!r} with a sample count of 0")
            if not any(counts):
                raise ValueError(
                    f"{label} records no samples at {point!r}")
            radio_map._cells[point] = (
                [float(total) for total in sums], list(counts))
        return radio_map


def build_fingerprint_map(beacons, steps: list[dict]) -> FingerprintMap:
    """Build a radio map from a walked survey.

    ``beacons`` is the list of surveyed beacons and ``steps`` a list
    of ``{"true": (x, y), "rssi": {id: rssi}}`` dicts — exactly the
    shape ``simulate_walk`` returns. A convenience wrapper around
    ``FingerprintMap.from_survey`` matching ``calibrate_survey``.
    The beacons are validated whole too (v0.131.0): a non-Beacon
    used to crash with AttributeError, and duplicate ids across
    the list were only caught by accident of the map's own check.
    """
    beacons = _check_beacons(beacons)
    return FingerprintMap.from_survey([b.id for b in beacons], steps)


class MultiFloorFingerprintMap:
    """A radio map per floor: one ``FingerprintMap`` for each floor.

    Multi-floor fingerprinting works in two steps, mirroring the
    trilateration engine's floor-first design but without any
    path-loss model. First the floor is classified: the live RSSI
    vector is matched against every floor's map, and the floor whose
    map holds the nearest fingerprint in RSSI space wins — a beacon
    heard through the slab reads ~15 dB weaker than the same beacon
    surveyed on its own floor, so the wrong floor's map matches
    badly and the right floor's matches well. Then the k-NN lookup
    runs within the winning floor's map only, so a cell on the
    wrong floor can never drag the estimate across floors.

    Each floor's map is built from that floor's beacons only, the
    same restriction the engine applies when it localises within a
    floor. Survey steps carry ``{"true": (x, y, floor), "rssi": ...}``
    — exactly the shape ``simulate_multifloor_walk`` returns.
    """

    def __init__(self, floor_maps: dict[int, FingerprintMap]):
        # Validated whole (v0.131.0): a bool/nan/string floor and
        # a non-map value used to be stored verbatim and crash or
        # misclassify later, and one beacon id on two floors made
        # a single reading ambiguous.
        # Re-audited in v0.169.0, following the
        # SwapEntry/ReplacementSchedule audit (v0.168.0): every
        # floor's and map's type — and each map's own beacon
        # ids, re-checked rather than taken on trust — is
        # validated before the floor count, any map's emptiness
        # or the cross-floor overlap, so the error names the
        # field that is actually bad (an empty map beside a
        # string floor names the floor; a duplicated beacon
        # beside a non-map value names the value, not the
        # duplicate).
        # Re-audited again in v0.177.0, following the
        # SwapEntry/ReplacementSchedule re-audit (v0.176.0):
        # the container and floors did not normalise, and
        # subclasses can lie about the checks — a dict subclass
        # whose items() yields one floor was checked on the
        # yielded floor while dict(floor_maps) stored the
        # carried one, a floor int subclass carrying 0 whose
        # __eq__/__hash__ lie sat beside a plain 0 as a second
        # floor 0 (to_dict then emitted a map from_dict
        # rejects), and a map subclass could lie about its
        # beacon_ids/len. The carried items are now snapshotted
        # once (through dict's own keys/getitem for a dict, so
        # overrides cannot split what is checked from what is
        # stored), floors normalise to plain int, each map's
        # ids are read through FingerprintMap's own property
        # and its cell count from its carried cells, and a
        # plain dict keyed by the plain floors is stored.
        if not isinstance(floor_maps, Mapping):
            raise ValueError(
                "multi-floor fingerprinting needs at least one floor")
        if isinstance(floor_maps, dict):
            items = [(floor, dict.__getitem__(floor_maps, floor))
                     for floor in dict.keys(floor_maps)]
        else:
            items = list(floor_maps.items())
        checked = []
        for floor, radio_map in items:
            plain_floor = _check_floor(floor)
            if not isinstance(radio_map, FingerprintMap):
                raise ValueError(
                    f"floor {plain_floor} map is not a "
                    f"FingerprintMap: {radio_map!r}")
            checked_ids = _check_beacon_ids(
                FingerprintMap.beacon_ids.fget(radio_map))
            checked.append((plain_floor, radio_map, checked_ids))
        # Then the count, duplicate floors, emptiness and overlap,
        # on the plain carried values.
        if not checked:
            raise ValueError(
                "multi-floor fingerprinting needs at least one floor")
        if len({floor for floor, _, _ in checked}) != len(checked):
            raise ValueError(
                "multi-floor fingerprint map has duplicate floors: "
                f"{sorted(floor for floor, _, _ in checked)}")
        seen_ids: set[str] = set()
        for floor, radio_map, checked_ids in checked:
            cells = radio_map._cells
            if (not isinstance(cells, dict)
                    or dict.__len__(cells) == 0):
                raise ValueError(
                    f"floor {floor} has an empty fingerprint map")
            overlap = seen_ids & set(checked_ids)
            if overlap:
                raise ValueError(
                    f"beacon ids on more than one floor: "
                    f"{sorted(overlap)}")
            seen_ids |= set(checked_ids)
        self._maps = {floor: radio_map
                      for floor, radio_map, _ in checked}

    @property
    def floors(self) -> list[int]:
        """The floors this map covers, in the order they were added."""
        return list(self._maps)

    @property
    def maps(self) -> dict[int, FingerprintMap]:
        """The per-floor radio maps (floor -> FingerprintMap)."""
        return dict(self._maps)

    def __len__(self) -> int:
        return sum(len(m) for m in self._maps.values())

    @classmethod
    def from_survey(cls, beacons, steps: list[dict]
                    ) -> "MultiFloorFingerprintMap":
        """Build one radio map per floor from a multi-floor survey.

        ``beacons`` is the list of all surveyed beacons (across
        floors) and ``steps`` a list of
        ``{"true": (x, y, floor), "rssi": {id: rssi}}`` dicts. Each
        floor's map is built from that floor's beacons only: a
        survey step's cross-floor readings (heard through the slab)
        are dropped for the map of the floor the step was walked on,
        so each floor's fingerprints describe only its own beacons.

        The whole survey is validated first (v0.131.0): an unknown
        beacon id, a nan reading or a bool floor used to be
        dropped or averaged in silently, a step walked on a floor
        with no beacons vanished, and a step hearing only other
        floors' beacons created a phantom cell that made its
        floor look surveyed. Cross-floor readings of known
        beacons are still dropped, as documented above; a step
        with no own-floor reading simply records no cell, and a
        floor left with no recorded cell is an error.
        """
        beacons = _check_beacons(beacons)
        _, checked = _check_steps(
            steps, [b.id for b in beacons], dimension=3)
        by_floor: dict[int, list] = {}
        for beacon in beacons:
            by_floor.setdefault(beacon.floor, []).append(beacon)
        for (x, y, step_floor), _rssi in checked:
            if step_floor not in by_floor:
                raise ValueError(
                    f"survey step on floor {step_floor}, which has "
                    f"no beacons")
        floor_maps: dict[int, FingerprintMap] = {}
        for floor, floor_beacons in by_floor.items():
            floor_ids = [b.id for b in floor_beacons]
            radio_map = FingerprintMap(floor_ids)
            for (x, y, step_floor), rssi in checked:
                if step_floor != floor:
                    continue
                own = {bid: value for bid, value in rssi.items()
                       if bid in floor_ids}
                if own:
                    radio_map.add((x, y), own)
            if len(radio_map) == 0:
                raise ValueError(
                    f"no survey steps for floor {floor}")
            floor_maps[floor] = radio_map
        return cls(floor_maps)

    def classify_floor(self, observations: dict[str, float]
                       ) -> tuple[int, float, dict[int, float]]:
        """Classify which floor an observation set was taken on.

        Returns ``(floor, confidence, distances)``: the winning
        floor, its confidence, and every floor's nearest-fingerprint
        distance in dB (floors sharing no beacons with the
        observation are left out). The confidence is the runner-up
        distance's share of the two best distances —
        ``second / (best + second)`` — so it is 1.0 for a single
        floor, near 1.0 when the winner matches far better than any
        other floor, and 0.5 when two floors match equally well and
        the classification is a coin toss.

        Raises ValueError on an unknown beacon id, an empty
        observation set, a reading that is not a finite number,
        or when no floor's map shares a beacon with the
        observations. The whole set is validated against every
        floor's beacons before any floor is scored (v0.130.0):
        a nan RSSI used to classify with a nan distance at
        confidence 1.0, because the per-floor ``nearest`` call's
        result was taken on trust and its ValueError swallowed
        as "shares no beacons".
        """
        known = {bid for m in self._maps.values()
                 for bid in m.beacon_ids}
        _check_rssi(observations, known, label="observations",
                    reject_unknown=True)
        if not observations:
            raise ValueError(
                "floor classification needs at least one observation")
        distances: dict[int, float] = {}
        for floor, radio_map in self._maps.items():
            # Each floor's map only knows its own beacons, so match
            # against the observation restricted to that floor —
            # the other floor's beacons are cross-floor readings
            # for this map, not part of its fingerprints.
            floor_obs = {bid: rssi for bid, rssi in observations.items()
                         if bid in radio_map.beacon_ids}
            if not floor_obs:
                continue
            try:
                nearest = radio_map.nearest(floor_obs, k=1)
            except ValueError:
                continue
            distances[floor] = nearest[0][1]
        if not distances:
            raise ValueError(
                "observations share no beacons with the fingerprint map")
        ranked = sorted(distances.items(), key=lambda item: item[1])
        floor, best = ranked[0]
        if len(ranked) == 1:
            confidence = 1.0
        else:
            second = ranked[1][1]
            confidence = second / (best + second) if best + second else 1.0
        return floor, confidence, distances

    def locate_with_floor(self, observations: dict[str, float], k: int = 3
                          ) -> Position:
        """Estimate a position with its floor, from one observation set.

        Classifies the floor first (see ``classify_floor``), then
        runs the k-NN lookup within that floor's map only and
        returns a ``Position(x, y, floor, floor_confidence)``.
        ``k`` and the observations are validated whole before
        either step (v0.130.0).
        """
        _check_k(k)
        floor, confidence, _ = self.classify_floor(observations)
        radio_map = self._maps[floor]
        floor_obs = {bid: rssi for bid, rssi in observations.items()
                     if bid in radio_map.beacon_ids}
        x, y = radio_map.locate(floor_obs, k)
        return Position(x=x, y=y, floor=floor,
                        floor_confidence=confidence)

    def locate(self, observations: dict[str, float], k: int = 3
               ) -> tuple[float, float]:
        """Estimate (x, y) from one observation set, floor first.

        Same as ``locate_with_floor`` but returns only the (x, y)
        — the floor is still classified first and the lookup still
        runs within that floor's map.
        """
        position = self.locate_with_floor(observations, k)
        return (position.x, position.y)

    def to_dict(self) -> dict:
        """Serialise every floor's map to plain JSON-ready data."""
        return {
            "floors": [
                {"floor": floor, "map": radio_map.to_dict()}
                for floor, radio_map in self._maps.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultiFloorFingerprintMap":
        """Rebuild the per-floor maps from ``to_dict`` output. Lossless.

        Validated whole (v0.131.0): the floor used to be coerced
        with ``int()`` (a bool, a fractional or a string floor
        loaded as a different floor) and a duplicated floor
        silently overwrote the first map.
        """
        _check_exact_keys(data, ("floors",),
                          label="multi-floor fingerprint map dict")
        entries = data["floors"]
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(
                "multi-floor fingerprinting needs at least one floor")
        floor_maps = {}
        for index, entry in enumerate(entries):
            _check_exact_keys(entry, ("floor", "map"),
                              label=f"floor entry {index}")
            floor = _check_floor(entry["floor"],
                                 f"floor entry {index} floor")
            if floor in floor_maps:
                raise ValueError(f"duplicate floor {floor} in map dict")
            floor_maps[floor] = FingerprintMap.from_dict(entry["map"])
        return cls(floor_maps)


def build_multifloor_fingerprint_map(beacons,
                                     steps: list[dict]
                                     ) -> MultiFloorFingerprintMap:
    """Build one radio map per floor from a multi-floor survey.

    ``beacons`` is the list of all surveyed beacons (across floors)
    and ``steps`` a list of ``{"true": (x, y, floor), "rssi": ...}``
    dicts — exactly the shape ``simulate_multifloor_walk`` returns.
    A convenience wrapper around
    ``MultiFloorFingerprintMap.from_survey`` matching
    ``build_fingerprint_map``.
    """
    return MultiFloorFingerprintMap.from_survey(beacons, steps)
