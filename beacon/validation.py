"""Per-floor beacon layout validation: can every floor triangulate?

The engine localises within one floor's 2D plane, so each floor
needs its own beacons — three at least, spread out enough that the
geometry pins a device down. A floor that fails that test does not
fail loudly today: with fewer than three beacons heard on the
winning floor the engine falls back to beacons from other floors,
whose cross-floor distances are inflated by the slab attenuation,
so positions on that floor degrade silently. A floor whose beacons
are clustered on one wall is just as quiet about it — the
estimates still come out, only with a very wide confidence
ellipse in the thin corners.

This module scores every floor before deployment, with the same
95% confidence-ellipse model as the placement advisor
(:mod:`beacon.placement`), and reports a verdict per floor:
``ok``, ``thin`` (it triangulates, but the worst point in the room
is looser than the limit), or ``cannot_triangulate`` (fewer than
three beacons, or a geometry — collinear or coincident beacons —
under which no test point gives a defined uncertainty). Each
verdict carries its warnings in plain language, so a ward team
knows which floor to fix and why.

The verdict is only as good as the model: it assumes the
log-distance path-loss model with the beacons' own exponents and
the stated RSSI noise, and it knows nothing about walls, metal
beds, or dead zones in the real ward — the same limits as the
placement advisor. A floor that validates ``ok`` still needs a
walked survey and calibration before the numbers are trusted.
"""

from dataclasses import dataclass

from .beacon import Beacon
from .fingerprint import grid_points
from .placement import (LayoutScore, _check_beacons, _check_count,
                        _check_positive, _check_room, _check_sigma,
                        score_layout)
from .rssi import _check_finite_number, _finite_float, _plain_str

_STATUSES = ("ok", "thin", "cannot_triangulate")


def _plain_items(value) -> tuple:
    """A list/tuple's carried items, as a plain tuple.

    Slicing through the builtin ``__getitem__`` (v0.179.0, as
    schedule's ``_plain_entries`` in v0.176.0) bypasses a
    subclass's ``__iter__``/``__len__`` overrides, so what is
    checked is what is stored, and a caller's list is copied
    rather than aliased. Callers check the container type
    first, with their own error message.
    """
    if isinstance(value, tuple):
        return tuple.__getitem__(value, slice(None))
    return tuple(list.__getitem__(value, slice(None)))

#: A floor whose worst 95% ellipse semi-major axis is above this
#: is ``thin``: it triangulates, but some corner of the room is
#: located loosely. 10 m is the default limit — the default
#: four-corner layout on a 20 x 12 m ward worsts at 8.33 m, while
#: the placement advisor's mean-optimal layout worsts at 11.16 m
#: at its far corner (it trades the worst point for the mean, as
#: the advisor's own notes say), so the default limit calls the
#: corners fine and the advised layout thin at that corner.
DEFAULT_MAX_WORST_SEMI_MAJOR_M = 10.0


@dataclass(frozen=True)
class FloorLayoutVerdict:
    """One floor's layout verdict.

    ``floor`` is the floor number and ``n_beacons`` how many
    beacons it carries. ``status`` is ``ok``, ``thin``, or
    ``cannot_triangulate``. ``score`` is the floor's
    :class:`beacon.placement.LayoutScore` over the test grid, or
    ``None`` when the floor cannot triangulate and so has no
    score. ``warnings`` are the plain-language reasons behind
    the status, empty when the floor is ``ok``.

    Validated at construction (v0.134.0); re-audited in
    v0.166.0 — whole input first (see ``__post_init__``).
    Re-audited again in v0.179.0: every field normalises to
    a plain builtin type.
    """

    floor: int
    n_beacons: int
    status: str
    score: LayoutScore | None
    warnings: tuple[str, ...] = ()

    def __post_init__(self):
        # Validated at construction (v0.134.0): the status must
        # agree with the score and warnings it carries — an
        # ``ok`` verdict with no score (or with warnings), a
        # ``thin`` one with nothing wrong, and a
        # ``cannot_triangulate`` one carrying a score all used
        # to build, and LayoutValidation.ok then read the
        # status alone. ``ok`` also means no degenerate test
        # point: validate_floor_layouts warns (and calls the
        # floor thin) whenever one is undefined.
        # Re-audited in v0.166.0, following the Beacon audit
        # (v0.165.0): every field's type is checked before the
        # beacon count's range, the status membership, a
        # warning's blankness or the status relations, so the
        # error names the field that is actually bad (zero
        # beacons beside a string warnings names the warnings;
        # a bogus status beside a non-score names the score).
        # Re-audited again in v0.179.0, following the
        # BatteryModel/ForecastCheck re-audit (v0.178.0): the
        # fields did not normalise to plain builtin types, and
        # subclasses can lie about the checks — a bogus status
        # whose __eq__ returns True passed membership, a
        # zero/two-beacon count whose __lt__ returns False
        # passed the count checks, a blank warning whose
        # strip() returns text passed blankness, a warnings
        # list/tuple subclass could carry warnings while
        # reporting none (or none while yielding some), and a
        # score whose degenerate_points is a falsy int
        # subclass carrying a positive count let an ok verdict
        # claim no degenerate points. Every field now
        # normalises to plain int/str/tuple in the type pass,
        # reading the carried value, and the count range,
        # membership, blankness and status relations read the
        # plain values.
        if (not isinstance(self.floor, int)
                or isinstance(self.floor, bool)):
            raise ValueError(
                f"floor must be an int: got {self.floor!r}")
        floor = int.__int__(self.floor)
        if (not isinstance(self.n_beacons, int)
                or isinstance(self.n_beacons, bool)):
            raise ValueError(
                f"n_beacons must be an int of at least 1: "
                f"got {self.n_beacons!r}")
        n_beacons = int.__int__(self.n_beacons)
        if not isinstance(self.status, str):
            raise ValueError(
                f"layout status must be one of {_STATUSES}: "
                f"got {self.status!r}")
        status = _plain_str(self.status)
        degenerate_points = 0
        if self.score is not None:
            if not isinstance(self.score, LayoutScore):
                raise ValueError(
                    f"not a LayoutScore: {self.score!r}")
            degenerate = self.score.degenerate_points
            if (not isinstance(degenerate, int)
                    or isinstance(degenerate, bool)):
                raise ValueError(
                    "degenerate_points must be an int: "
                    f"got {degenerate!r}")
            degenerate_points = int.__int__(degenerate)
        if not isinstance(self.warnings, (list, tuple)):
            raise ValueError(
                f"warnings must be non-empty strings: "
                f"got {self.warnings!r}")
        carried = _plain_items(self.warnings)
        if any(not isinstance(w, str) for w in carried):
            raise ValueError(
                f"warnings must be non-empty strings: "
                f"got {self.warnings!r}")
        warnings = tuple(_plain_str(w) for w in carried)
        # Then the count range, membership, blankness and the
        # status relations, on the plain carried values.
        _check_count(n_beacons, "n_beacons", 1)
        if status not in _STATUSES:
            raise ValueError(
                f"layout status must be one of {_STATUSES}: "
                f"got {self.status!r}")
        if any(not w.strip() for w in warnings):
            raise ValueError(
                f"warnings must be non-empty strings: "
                f"got {self.warnings!r}")
        if status == "cannot_triangulate":
            if self.score is not None or not warnings:
                raise ValueError(
                    "a cannot_triangulate verdict has no score "
                    "and says why in its warnings")
        else:
            if n_beacons < 3 or self.score is None:
                raise ValueError(
                    f"a {status} verdict triangulates: it "
                    f"needs at least 3 beacons and a score")
            if status == "ok" and (warnings or degenerate_points):
                raise ValueError(
                    "an ok verdict has no warnings and no "
                    "degenerate test points")
            if status == "thin" and not warnings:
                raise ValueError(
                    "a thin verdict says what is thin in its "
                    "warnings")
        object.__setattr__(self, "floor", floor)
        object.__setattr__(self, "n_beacons", n_beacons)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "warnings", warnings)


@dataclass(frozen=True)
class LayoutValidation:
    """The verdict for every floor in a building.

    ``verdicts`` are in floor order. ``ok`` is true only when
    every floor is ``ok``; ``warnings()`` collects every floor's
    warnings, and ``by_floor(floor)`` returns one floor's
    verdict (or ``None`` when the building has no such floor).
    ``sigma_rssi_db`` is the assumed RSSI noise the scores were
    quoted at, carried so a verdict keeps its assumption — the
    same layout validates ``ok`` at 2 dB and ``thin`` at 4 dB.

    Validated at construction (v0.134.0); re-audited in
    v0.166.0 — whole input first, sigma normalises to float
    (see ``__post_init__``). Re-audited again in v0.179.0:
    the verdicts normalise to a plain tuple and the floor
    order reads plain ints.
    """

    verdicts: tuple[FloorLayoutVerdict, ...]
    sigma_rssi_db: float = 2.0

    def __post_init__(self):
        # Validated at construction (v0.134.0): verdicts are a
        # non-empty floor-ordered tuple with one verdict per
        # floor — an empty validation used to read ``ok`` (all()
        # of nothing) and a duplicated floor carried two
        # verdicts by_floor could only ever return the first of.
        # Re-audited in v0.166.0, following the Beacon audit
        # (v0.165.0): every field's type and finiteness is
        # checked before the verdict count, the floor order or
        # the sigma's positivity, so the error names the field
        # that is actually bad (no verdicts beside a nan sigma
        # names the sigma; a duplicated floor beside a string
        # sigma names the sigma), and the sigma normalises to
        # float instead of an int riding in where
        # validate_floor_layouts' default is a float. A sigma
        # too large to convert (10**400) is a ValueError via
        # _finite_float.
        # Re-audited again in v0.179.0: a verdicts list/tuple
        # subclass could carry verdicts while reporting none
        # (an empty validation reading ok) or carry none
        # while yielding some, and each verdict's floor is
        # read as a plain int for the order/duplicate check.
        # The sigma already normalises to plain float through
        # _finite_float.
        if not isinstance(self.verdicts, (list, tuple)):
            raise ValueError(
                f"layout validation needs at least one verdict: "
                f"got {self.verdicts!r}")
        verdicts = _plain_items(self.verdicts)
        floors = []
        for verdict in verdicts:
            if not isinstance(verdict, FloorLayoutVerdict):
                raise ValueError(
                    f"not a FloorLayoutVerdict: {verdict!r}")
            if (not isinstance(verdict.floor, int)
                    or isinstance(verdict.floor, bool)):
                raise ValueError(
                    f"floor must be an int: got {verdict.floor!r}")
            floors.append(int.__int__(verdict.floor))
        sigma = _finite_float(self.sigma_rssi_db, "sigma_rssi_db")
        # Then the count, the floor order and positivity, on
        # the plain carried values.
        if not verdicts:
            raise ValueError(
                f"layout validation needs at least one verdict: "
                f"got {self.verdicts!r}")
        if floors != sorted(floors) or len(set(floors)) != len(floors):
            raise ValueError(
                f"verdicts must be one per floor, in floor "
                f"order: got floors {floors}")
        if sigma <= 0.0:
            raise ValueError(
                "sigma_rssi_db must be positive and finite: "
                f"got {self.sigma_rssi_db!r}")
        object.__setattr__(self, "verdicts", verdicts)
        object.__setattr__(self, "sigma_rssi_db", sigma)

    @property
    def ok(self) -> bool:
        return all(v.status == "ok" for v in self.verdicts)

    def warnings(self) -> list[str]:
        """Every floor's warnings, in floor order."""
        return [w for v in self.verdicts for w in v.warnings]

    def by_floor(self, floor: int) -> FloorLayoutVerdict | None:
        if not isinstance(floor, int) or isinstance(floor, bool):
            raise ValueError(
                f"floor must be an int: got {floor!r}")
        # Plain int (v0.179.0): an int subclass whose __eq__
        # returns True must not match the first verdict.
        plain_floor = int.__int__(floor)
        for verdict in self.verdicts:
            if int.__int__(verdict.floor) == plain_floor:
                return verdict
        return None


def validate_floor_layouts(
        beacons: list[Beacon], width: float, height: float,
        max_worst_semi_major: float = DEFAULT_MAX_WORST_SEMI_MAJOR_M,
        test_spacing: float = 1.0,
        sigma_rssi_db: float = 2.0,
        margin: float = 0.5) -> LayoutValidation:
    """Validate every floor's beacon layout for a room.

    ``beacons`` carry their floor (``Beacon.floor``, default 0);
    ``width`` and ``height`` are the room dimensions in metres,
    the same on every floor. Each floor is scored with
    :func:`beacon.placement.score_layout` over a test grid at
    ``test_spacing`` with the given ``margin`` and RSSI noise
    ``sigma_rssi_db``. The margin defaults to 0.5 m, the same as
    the placement advisor's test grid, so a beacon never lands
    exactly on a test point and is never reported as a coverage
    hole for merely coinciding with the grid. A floor with fewer
    than three beacons, or whose beacons give no test point a
    defined uncertainty, is ``cannot_triangulate``; a floor
    whose worst 95% ellipse semi-major axis exceeds
    ``max_worst_semi_major`` is ``thin``; the rest are ``ok``.
    Raises ValueError for no beacons, duplicated beacon ids,
    or dimensions, a limit, spacing, margin or
    ``sigma_rssi_db`` that are not positive finite numbers
    (margin may be 0) — the whole input is validated before
    any floor is scored (v0.134.0), so a bad input is a caller
    error and never a verdict: a nan limit used to validate
    every floor ``ok`` (no worst axis is above nan), an inf
    limit never called a floor thin, and a bad room, spacing
    or margin was caught per floor and reported as
    ``cannot_triangulate``, blaming collinear beacons. The
    only ``cannot_triangulate`` left is a genuinely thin
    floor: fewer than three beacons, or a geometry with no
    defined test point.
    """
    beacons = _check_beacons(
        beacons, 1, "validating a layout needs at least one beacon")
    _check_room(width, height)
    _check_positive(max_worst_semi_major, "max_worst_semi_major")
    _check_positive(test_spacing, "test_spacing")
    _check_finite_number(margin, "margin")
    if margin < 0:
        raise ValueError(f"margin must not be negative: got {margin!r}")
    _check_sigma(sigma_rssi_db)
    # The test grid itself, up front: a margin that leaves no
    # test point rejects the whole building, including floors
    # too thin to score, instead of surfacing per floor.
    grid_points(width, height, test_spacing, margin)

    by_floor: dict[int, list[Beacon]] = {}
    for beacon in beacons:
        by_floor.setdefault(beacon.floor, []).append(beacon)

    verdicts: list[FloorLayoutVerdict] = []
    for floor in sorted(by_floor):
        floor_beacons = by_floor[floor]
        n = len(floor_beacons)
        if n < 3:
            verdicts.append(FloorLayoutVerdict(
                floor=floor, n_beacons=n,
                status="cannot_triangulate", score=None,
                warnings=(f"floor {floor} has only {n} beacon"
                          f"{'s' if n != 1 else ''} — the engine needs "
                          f"3 to triangulate, so it falls back to "
                          f"beacons on other floors, whose cross-floor "
                          f"distances are inflated by the slab "
                          f"attenuation",)))
            continue
        try:
            score = score_layout(floor_beacons, width, height,
                                 test_spacing, sigma_rssi_db, margin)
        except ValueError:
            verdicts.append(FloorLayoutVerdict(
                floor=floor, n_beacons=n,
                status="cannot_triangulate", score=None,
                warnings=(f"floor {floor} has {n} beacons but no test "
                          f"point gives a defined uncertainty — the "
                          f"beacons are collinear or coincide, so the "
                          f"floor cannot triangulate",)))
            continue
        warnings: list[str] = []
        if score.degenerate_points:
            warnings.append(
                f"floor {floor} has {score.degenerate_points} of "
                f"{score.n_points} test points with undefined "
                f"uncertainty (on a beacon or on the beacon line)")
        if score.worst_semi_major > max_worst_semi_major:
            worst = score.worst_point
            where = (f" at ({worst[0]:.1f}, {worst[1]:.1f}) m"
                     if worst is not None else "")
            warnings.append(
                f"floor {floor}'s worst 95% error is "
                f"{score.worst_semi_major:.2f} m{where}, above the "
                f"{max_worst_semi_major:.1f} m limit — add a beacon "
                f"or move one toward that corner")
        verdicts.append(FloorLayoutVerdict(
            floor=floor, n_beacons=n,
            status="thin" if warnings else "ok", score=score,
            warnings=tuple(warnings)))
    return LayoutValidation(verdicts=tuple(verdicts),
                            sigma_rssi_db=sigma_rssi_db)
