"""Beacon placement advisor: where to mount the beacons.

A ward's beacons are usually screwed to the walls where it is
convenient, not where the geometry is good — and geometry is what
decides how well a device can be located. The confidence ellipse
from :mod:`beacon.uncertainty` measures that directly: at any point
in the room, the ellipse's semi-major axis is the worst-case
95% positioning error there, given the beacon layout and the RSSI
noise. A good layout keeps that axis small everywhere in the room,
not just in the middle.

This module scores a layout by that measure — the mean and worst
semi-major axis over a grid of test points — and picks a layout
greedily: the first beacon goes at the room centre, the second as
far from it as possible (two beacons cannot localise, so the
ellipse cannot rank them yet), and each further beacon goes where
it most reduces the objective over the test grid — the mean
semi-major axis by default, or the worst point's axis with
``objective="worst"`` for a ward that cares about its thinnest
corner more than its average. Adding a beacon can only add
information to the weighted least-squares system, so the mean
uncertainty never gets worse as beacons are added; the greedy
choice just takes the biggest improvement available at each step.
Greedy placement is also only a starting point — the first two
beacons are placed by spread, not by the ellipse, and no placed
beacon ever moves — so ``refine=True`` follows the greedy pass
with single-beacon relocations: each beacon in turn tries every
unused candidate spot, keeping any move that improves the
objective, until no single move does. That local search is what
actually rearranges a layout; the objective alone only re-ranks
the greedy additions (measured in the v0.117.0 notes).

The advice is only as good as the model: it assumes the
log-distance path-loss model with the beacons' own exponents and
the stated RSSI noise, and it knows nothing about walls, metal
beds, or dead zones in the real ward. Treat the suggested spots as
a starting point, then survey and calibrate.
"""

import math
from dataclasses import dataclass

from .beacon import Beacon
from .fingerprint import grid_points
from .rssi import _check_finite_number, _finite_float, _plain_str
from .uncertainty import PositionUncertainty, estimate_uncertainty

_OBJECTIVES = ("mean", "worst")


def _plain_items(value) -> tuple:
    """A list/tuple's carried items, as a plain tuple.

    Slicing through the builtin ``__getitem__`` (v0.180.0, as
    validation's ``_plain_items`` in v0.179.0) bypasses a
    subclass's ``__iter__``/``__len__``/``__getitem__``
    overrides, so what is checked is what is stored, and a
    caller's list is copied rather than aliased. Callers check
    the container type first, with their own error message.
    """
    if isinstance(value, tuple):
        return tuple.__getitem__(value, slice(None))
    return tuple(list.__getitem__(value, slice(None)))


# --- Placement / layout-validation input audit (v0.134.0) ----------
# Following the deployment/schedule audit (v0.133.0): the surfaces
# that advise where to mount beacons and validate a floor's layout
# took theirs on trust. A bool sigma scored at 1 dB, a float beacon
# count advised as that many beacons, ``refine="yes"`` refined and
# rode on the advice, a duplicated beacon id double-counted one
# beacon's geometry in every ellipse, a string crashed with
# TypeError/AttributeError far from the mistake, and hand-built
# scores/advice could claim a nan mean, a worst below the mean, or
# more degenerate points than the grid holds. In validation.py the
# same trust was worse: a nan worst-error limit validated every
# floor ``ok`` (nan compares False to everything, so no floor was
# ever above it), and a bad room/spacing/margin was caught by the
# per-floor ``except ValueError`` and reported as
# ``cannot_triangulate``, blaming collinear beacons for a caller
# error. Every surface now validates the whole input first and
# raises ValueError, so the only ValueError left inside scoring is
# a genuinely degenerate geometry. Coincident/collinear beacons
# with distinct ids stay a geometry verdict, not a caller error.


def _check_sigma(sigma_rssi_db: float) -> None:
    if (not isinstance(sigma_rssi_db, (int, float))
            or isinstance(sigma_rssi_db, bool)):
        raise ValueError(
            "sigma_rssi_db must be positive and finite: "
            f"got {sigma_rssi_db!r}")
    try:
        finite = math.isfinite(sigma_rssi_db)
    except OverflowError:  # an int too large to convert
        finite = False
    if not finite or sigma_rssi_db <= 0:
        raise ValueError(
            "sigma_rssi_db must be positive and finite: "
            f"got {sigma_rssi_db!r}")


def _check_positive(value, label: str) -> None:
    _check_finite_number(value, label)
    if value <= 0:
        raise ValueError(f"{label} must be positive: got {value!r}")


def _check_room(width, height) -> None:
    _check_positive(width, "width")
    _check_positive(height, "height")


def _check_beacons(beacons, minimum: int, need: str) -> list[Beacon]:
    """The beacon list whole: real beacons, unique ids, enough.

    A duplicated id used to double-count that beacon in every
    ellipse (the same physical beacon cannot vote twice), and a
    non-beacon crashed with AttributeError inside the scoring
    loop, where score_layout's degenerate-geometry handler could
    not tell it from a collinear layout.
    """
    if not isinstance(beacons, (list, tuple)):
        raise ValueError(
            f"beacons must be a list or tuple of Beacon: "
            f"got {beacons!r}")
    if len(beacons) < minimum:
        raise ValueError(need)
    seen = set()
    for beacon in beacons:
        if not isinstance(beacon, Beacon):
            raise ValueError(f"not a Beacon: {beacon!r}")
        if beacon.id in seen:
            raise ValueError(
                f"duplicate beacon id {beacon.id!r}: one beacon "
                f"cannot count twice in a layout")
        seen.add(beacon.id)
    return list(beacons)


def _check_count(value, label: str, minimum: int) -> None:
    if (not isinstance(value, int) or isinstance(value, bool)
            or value < minimum):
        raise ValueError(
            f"{label} must be an int of at least {minimum}: "
            f"got {value!r}")


@dataclass(frozen=True)
class LayoutScore:
    """How well a beacon layout covers a room.

    ``mean_semi_major`` / ``worst_semi_major`` are the mean and
    worst 95% ellipse semi-major axis in metres over the test
    grid; ``worst_point`` is where the worst axis occurs.
    ``degenerate_points`` counts test points where the ellipse is
    undefined — a point sitting exactly on a beacon, or a
    collinear geometry — which are left out of the mean and worst
    figures; ``n_points`` is the size of the test grid.

    Validated at construction (v0.134.0); re-audited in
    v0.164.0 — whole input first, numbers normalise to float
    (see ``__post_init__``). Re-audited again in v0.180.0:
    every field normalises to a plain builtin type.
    """

    mean_semi_major: float
    worst_semi_major: float
    worst_point: tuple[float, float] | None
    degenerate_points: int
    n_points: int

    def __post_init__(self):
        # Validated at construction (v0.134.0): a hand-built score
        # could claim a nan mean, a worst below its own mean, or
        # more degenerate points than the grid holds, and the
        # placement ranking and layout validator then planned
        # from a score no layout could have produced.
        # Re-audited in v0.164.0, following the
        # PlannerHeatmapSummary audit (v0.163.0): every field's
        # type and finiteness is checked before positivity,
        # count ranges or the score relations, so the error
        # names the field that is actually bad (a negative mean
        # beside a nan worst point names the point; a worst
        # below the mean beside a string count names the
        # count), and the numbers normalise to float, worst
        # point included, instead of ints riding in where
        # score_layout emits floats. A value too large to
        # convert (10**400) is a ValueError via _finite_float.
        # Re-audited again in v0.180.0, following the
        # BatteryTelemetry/FloorLayoutVerdict re-audit
        # (v0.179.0): the counts and the worst-point container
        # did not normalise to plain builtin types, and
        # subclasses can lie about the checks — a zero,
        # negative or grid-filling count whose comparisons
        # return False passed the count ranges, and a
        # worst-point list/tuple subclass could carry a pair
        # while reporting none (or carry none, or three
        # coordinates, while yielding a pair). The counts now
        # normalise to plain int and the point is read from
        # its carried items, so the ranges and relations read
        # the plain values. The axes already normalise to
        # plain float through _finite_float.
        mean = _finite_float(self.mean_semi_major,
                             "mean_semi_major")
        worst = _finite_float(self.worst_semi_major,
                              "worst_semi_major")
        if not isinstance(self.worst_point, (list, tuple)):
            raise ValueError(
                f"worst_point must be an (x, y) pair: "
                f"got {self.worst_point!r}")
        carried_point = _plain_items(self.worst_point)
        if len(carried_point) != 2:
            raise ValueError(
                f"worst_point must be an (x, y) pair: "
                f"got {self.worst_point!r}")
        worst_point = (
            _finite_float(carried_point[0], "worst_point x"),
            _finite_float(carried_point[1], "worst_point y"))
        counts = {}
        for label, value in (("degenerate_points",
                              self.degenerate_points),
                             ("n_points", self.n_points)):
            if (not isinstance(value, int)
                    or isinstance(value, bool)):
                raise ValueError(
                    f"{label} must be an int: got {value!r}")
            counts[label] = int.__int__(value)
        degenerate_points = counts["degenerate_points"]
        n_points = counts["n_points"]
        # Then positivity, the relations and the count ranges,
        # on the plain carried values.
        for label, value in (("mean_semi_major", mean),
                             ("worst_semi_major", worst)):
            if value <= 0.0:
                raise ValueError(
                    f"{label} must be positive: "
                    f"got {getattr(self, label)!r}")
        if worst < mean:
            raise ValueError(
                f"worst_semi_major ({self.worst_semi_major!r}) "
                f"cannot be below mean_semi_major "
                f"({self.mean_semi_major!r})")
        _check_count(n_points, "n_points", 1)
        _check_count(degenerate_points, "degenerate_points", 0)
        if degenerate_points >= n_points:
            raise ValueError(
                f"degenerate_points ({degenerate_points}) "
                f"must leave at least one defined point of "
                f"n_points ({n_points}): a layout with no "
                f"defined point has no score")
        if (n_points - degenerate_points == 1
                and mean != worst):
            raise ValueError(
                "with one defined test point the mean is that "
                "point's axis, so mean_semi_major must equal "
                "worst_semi_major")
        object.__setattr__(self, "mean_semi_major", mean)
        object.__setattr__(self, "worst_semi_major", worst)
        object.__setattr__(self, "worst_point", worst_point)
        object.__setattr__(self, "degenerate_points",
                           degenerate_points)
        object.__setattr__(self, "n_points", n_points)


@dataclass(frozen=True)
class PlacementAdvice:
    """A suggested beacon layout for a room.

    ``beacons`` are in placement order with ids ``P1`` .. ``Pn``;
    ``score`` is the layout's coverage over the test grid, and
    ``width`` / ``height`` are the room dimensions in metres.
    ``objective`` is the measure the layout was picked for
    (``"mean"`` or ``"worst"``) and ``refined`` says whether the
    single-beacon relocation pass ran after the greedy pass, so a
    consumer can tell a mean-optimal layout from a worst-case one
    without re-deriving it from the score. ``sigma_rssi_db`` is
    the RSSI noise the score assumes: the ellipse scales linearly
    with it, so a score quoted without its noise is meaningless.

    Validated at construction (v0.134.0); re-audited in
    v0.164.0 — whole input first, numbers normalise to float
    (see ``__post_init__``). Re-audited again in v0.180.0:
    every field normalises to a plain builtin type, and each
    beacon's id/position is read as plain values.
    """

    beacons: list[Beacon]
    score: LayoutScore
    width: float
    height: float
    objective: str = "mean"
    refined: bool = False
    sigma_rssi_db: float = 2.0

    def __post_init__(self):
        # Validated at construction (v0.134.0): the beacons are
        # the advised spots in order (ids P1..Pn, distinct spots
        # inside the room), the score is a real LayoutScore, and
        # the objective/refined/sigma the advice claims are the
        # ones it was picked under — ``refine="yes"`` used to
        # ride on the advice as its ``refined`` flag.
        # Re-audited in v0.164.0, following the
        # PlannerHeatmapSummary audit (v0.163.0): every field's
        # type and finiteness is checked before the beacon
        # count, positivity, objective membership or the
        # spot/room relations, so the error names the field
        # that is actually bad (an outside-room beacon beside
        # a non-score names the score; a bogus objective beside
        # a nan sigma names the sigma; two beacons beside a nan
        # width names the width), the numbers normalise to
        # float instead of ints riding in where
        # advise_placement emits floats, and a sigma too large
        # to convert (10**400) is a ValueError, not the
        # OverflowError _check_sigma's math.isfinite raised
        # (that helper is fixed too, so the other surfaces
        # sharing it raise ValueError as well).
        # Re-audited again in v0.180.0, following the
        # BatteryTelemetry/FloorLayoutVerdict re-audit
        # (v0.179.0): the beacons container and the objective
        # did not normalise to plain builtin types, and
        # subclasses can lie about the checks — a bogus
        # objective whose __eq__ returns True passed
        # membership, and a beacons list/tuple subclass could
        # carry beacons while reporting none (or carry none
        # while yielding some). Each beacon's id and position
        # are read as plain values too (a beacon can carry a
        # str-subclass id, whose equality lies in both
        # directions), so the duplicate, P1..Pn, spot and room
        # relations read what is really there. The dimensions
        # and sigma already normalise to plain float through
        # _finite_float, and refined is a plain bool by type.
        if not isinstance(self.beacons, (list, tuple)):
            raise ValueError(
                f"beacons must be a list or tuple of Beacon: "
                f"got {self.beacons!r}")
        beacons = list(_plain_items(self.beacons))
        plain_beacons = []
        for beacon in beacons:
            if not isinstance(beacon, Beacon):
                raise ValueError(f"not a Beacon: {beacon!r}")
            if not isinstance(beacon.id, str):
                raise ValueError(
                    f"beacon id must be a string: "
                    f"got {beacon.id!r}")
            plain_beacons.append((
                _plain_str(beacon.id),
                _finite_float(beacon.x, "beacon x"),
                _finite_float(beacon.y, "beacon y")))
        if not isinstance(self.score, LayoutScore):
            raise ValueError(f"not a LayoutScore: {self.score!r}")
        width = _finite_float(self.width, "width")
        height = _finite_float(self.height, "height")
        if not isinstance(self.objective, str):
            raise ValueError(
                f"objective must be 'mean' or 'worst', not "
                f"{self.objective!r}")
        objective = _plain_str(self.objective)
        if not isinstance(self.refined, bool):
            raise ValueError(
                f"refined must be a bool: got {self.refined!r}")
        sigma = _finite_float(self.sigma_rssi_db, "sigma_rssi_db")
        # Then the count, positivity, membership and the
        # spot/room relations, on the plain carried values.
        if len(beacons) < 3:
            raise ValueError(
                "placement advice needs at least 3 beacons")
        seen = set()
        for beacon_id, _x, _y in plain_beacons:
            if beacon_id in seen:
                raise ValueError(
                    f"duplicate beacon id {beacon_id!r}: one "
                    f"beacon cannot count twice in a layout")
            seen.add(beacon_id)
        for label, value in (("width", width),
                             ("height", height)):
            if value <= 0.0:
                raise ValueError(
                    f"{label} must be positive: "
                    f"got {getattr(self, label)!r}")
        if sigma <= 0.0:
            raise ValueError(
                "sigma_rssi_db must be positive and finite: "
                f"got {self.sigma_rssi_db!r}")
        if objective not in _OBJECTIVES:
            raise ValueError(
                f"objective must be 'mean' or 'worst', not "
                f"{self.objective!r}")
        spots = set()
        for index, (beacon_id, x, y) in enumerate(plain_beacons):
            if beacon_id != f"P{index + 1}":
                raise ValueError(
                    f"advised beacons are P1..Pn in placement "
                    f"order: beacon {index + 1} is {beacon_id!r}")
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError(
                    f"advised beacon {beacon_id!r} at "
                    f"({x!r}, {y!r}) is outside the "
                    f"{width!r} x {height!r} m room")
            if (x, y) in spots:
                raise ValueError(
                    f"advised beacons share the spot {(x, y)!r}")
            spots.add((x, y))
        object.__setattr__(self, "beacons", beacons)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "objective", objective)
        object.__setattr__(self, "sigma_rssi_db", sigma)


def placement_uncertainty(beacons: list[Beacon], x: float, y: float,
                          sigma_rssi_db: float = 2.0
                          ) -> PositionUncertainty:
    """95% confidence ellipse for a device at ``(x, y)``.

    The distances are the true geometric distances from the point
    to each beacon — no observation is involved, so this is the
    uncertainty a layout *would* give at that point, given the
    RSSI noise ``sigma_rssi_db`` in dB (default 2.0, matching the
    simulator's default noise). Each beacon contributes with its
    own path-loss exponent. Raises ValueError for fewer than
    three beacons, duplicated beacon ids, a non-finite point, a
    degenerate geometry, or a ``sigma_rssi_db`` that is not a
    positive finite number — the whole input is validated first
    (v0.134.0), so a bool point/sigma no longer reads as 1 and a
    duplicated beacon no longer votes twice.
    """
    beacons = _check_beacons(
        beacons, 3, "placement uncertainty needs at least 3 beacons")
    _check_finite_number(x, "x")
    _check_finite_number(y, "y")
    _check_sigma(sigma_rssi_db)
    positions = [b.position for b in beacons]
    distances = [math.hypot(x - b.x, y - b.y) for b in beacons]
    exponents = [b.path_loss_exponent for b in beacons]
    return estimate_uncertainty(positions, (x, y), distances,
                                exponents, sigma_rssi_db)


def score_layout(beacons: list[Beacon], width: float, height: float,
                 test_spacing: float = 1.0,
                 sigma_rssi_db: float = 2.0,
                 margin: float = 1.0) -> LayoutScore:
    """Score a beacon layout over a room.

    The test grid is :func:`beacon.fingerprint.grid_points` at
    ``test_spacing`` with the given ``margin``; each point gets
    its 95% ellipse semi-major axis from
    :func:`placement_uncertainty`. Points where the ellipse is
    undefined are counted in ``degenerate_points`` and left out
    of the mean and worst figures. Raises ValueError for fewer
    than three beacons, duplicated beacon ids, dimensions,
    spacing, margin or ``sigma_rssi_db`` that are not positive
    finite numbers (margin may be 0), or a margin that leaves
    no test point — the whole input is validated before any
    point is scored (v0.134.0), so a bad input is never counted
    as degenerate points, and the only ValueError inside the
    loop is a genuinely undefined ellipse.
    """
    beacons = _check_beacons(
        beacons, 3, "scoring a layout needs at least 3 beacons")
    _check_room(width, height)
    _check_positive(test_spacing, "test_spacing")
    _check_finite_number(margin, "margin")
    if margin < 0:
        raise ValueError(f"margin must not be negative: got {margin!r}")
    _check_sigma(sigma_rssi_db)
    points = grid_points(width, height, test_spacing, margin)
    semi_majors: list[float] = []
    worst_point: tuple[float, float] | None = None
    worst = 0.0
    degenerate = 0
    for point in points:
        try:
            unc = placement_uncertainty(beacons, point[0], point[1],
                                        sigma_rssi_db)
        except ValueError:
            degenerate += 1
            continue
        semi_majors.append(unc.semi_major)
        if unc.semi_major > worst:
            worst = unc.semi_major
            worst_point = point
    if not semi_majors:
        raise ValueError("no test point gave a defined uncertainty")
    return LayoutScore(
        mean_semi_major=sum(semi_majors) / len(semi_majors),
        worst_semi_major=worst,
        worst_point=worst_point,
        degenerate_points=degenerate,
        n_points=len(points))


def _score_key(score: LayoutScore,
               objective: str = "mean") -> tuple[int, float, float]:
    """Comparison key for a layout under ``objective``: fewer
    degenerate points first, so trials that leave a test point
    undefined never win over ones that cover the room, then the
    objective's own measure — the mean semi-major axis, or the
    worst point's axis for ``objective="worst"`` — with the other
    measure as the tiebreak, so equal worst points still prefer
    the better average (and vice versa)."""
    if objective == "worst":
        return (score.degenerate_points, score.worst_semi_major,
                score.mean_semi_major)
    return (score.degenerate_points, score.mean_semi_major,
            score.worst_semi_major)


def _improves(new: LayoutScore, current: LayoutScore,
              objective: str) -> bool:
    """Whether ``new`` beats ``current`` under ``objective`` by
    more than float noise on the primary measure, so the
    relocation pass cannot cycle on equal layouts."""
    if new.degenerate_points != current.degenerate_points:
        return new.degenerate_points < current.degenerate_points
    if objective == "worst":
        primary = current.worst_semi_major - new.worst_semi_major
    else:
        primary = current.mean_semi_major - new.mean_semi_major
    if abs(primary) > 1e-9:
        return primary > 0
    return _score_key(new, objective) < _score_key(current, objective)


def advise_placement(width: float, height: float, n_beacons: int,
                     candidate_spacing: float = 2.0,
                     test_spacing: float = 1.0,
                     sigma_rssi_db: float = 2.0,
                     objective: str = "mean",
                     refine: bool = False) -> PlacementAdvice:
    """Suggest where to mount ``n_beacons`` beacons in a room.

    Candidate spots are a grid over the ``width`` x ``height``
    room at ``candidate_spacing`` (1 m off the walls); the layout
    is scored over a test grid at ``test_spacing`` (0.5 m off the
    walls, so test points never sit on a candidate spot). The
    first beacon goes at the candidate nearest the room centre,
    the second at the candidate farthest from it, and each further
    beacon at the spot that most reduces the objective over the
    test grid: the mean 95% ellipse semi-major axis for
    ``objective="mean"`` (the default), or the worst test point's
    axis for ``objective="worst"``, which trades average coverage
    for the thinnest corner. With ``refine=True`` the greedy
    layout is then improved by single-beacon relocations — each
    beacon tries every unused candidate spot, keeping moves that
    improve the objective, until no single move does — because
    the greedy pass never moves a placed beacon and its first two
    placements are by spread, not by the ellipse. Raises
    ValueError for a beacon count that is not an int of at
    least three, dimensions/spacings/``sigma_rssi_db`` that are
    not positive finite numbers, a room too small for either
    grid's margin, an unknown objective, a non-bool ``refine``,
    or more beacons than candidate spots — the whole input is
    validated before the greedy pass (v0.134.0), so a float
    count no longer advises as that many beacons and
    ``refine="yes"`` no longer rides on the advice.
    """
    _check_room(width, height)
    if not isinstance(n_beacons, int) or isinstance(n_beacons, bool):
        raise ValueError(
            f"n_beacons must be an int: got {n_beacons!r}")
    if n_beacons < 3:
        raise ValueError("placement needs at least 3 beacons")
    _check_positive(candidate_spacing, "candidate_spacing")
    _check_positive(test_spacing, "test_spacing")
    _check_sigma(sigma_rssi_db)
    if objective not in _OBJECTIVES:
        raise ValueError(
            f"objective must be 'mean' or 'worst', not {objective!r}")
    if not isinstance(refine, bool):
        raise ValueError(f"refine must be a bool: got {refine!r}")
    candidates = grid_points(width, height, candidate_spacing,
                             margin=1.0)
    # The test grid too, up front: a room that fits candidate
    # spots but no test point is a caller error, not a discovery
    # halfway through the greedy pass.
    grid_points(width, height, test_spacing, margin=0.5)
    if n_beacons > len(candidates):
        raise ValueError(
            f"{n_beacons} beacons need at least {n_beacons} candidate "
            f"spots, only {len(candidates)} fit the room")
    centre = (width / 2.0, height / 2.0)

    def _dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # First beacon: nearest the room centre. Second: farthest from
    # the first, so the pair spans the room. Neither can be ranked
    # by the ellipse — two beacons cannot localise — so spread is
    # the honest criterion for both.
    first = min(candidates, key=lambda c: _dist(c, centre))
    placed = [first]
    remaining = [c for c in candidates if c != first]
    second = max(remaining, key=lambda c: _dist(c, first))
    placed.append(second)
    remaining.remove(second)

    def _score(spots):
        trial = [Beacon(f"P{i + 1}", x, y)
                 for i, (x, y) in enumerate(spots)]
        return score_layout(trial, width, height, test_spacing,
                            sigma_rssi_db, margin=0.5)

    # Greedy from the third beacon on: try every remaining spot,
    # keep the one that most reduces the objective.
    while len(placed) < n_beacons:
        best_spot = None
        best_score = None
        for spot in remaining:
            score = _score(placed + [spot])
            if best_score is None or _score_key(
                    score, objective) < _score_key(best_score,
                                                   objective):
                best_spot, best_score = spot, score
        placed.append(best_spot)
        remaining.remove(best_spot)

    if refine:
        # Single-beacon relocations until no move improves the
        # objective. Deterministic: beacons in placement order,
        # candidate spots in grid order, a move is kept as soon
        # as it improves, and the scan continues from there.
        current = _score(placed)
        improved = True
        while improved:
            improved = False
            for index in range(len(placed)):
                for spot in candidates:
                    if spot in placed:
                        continue
                    trial = list(placed)
                    trial[index] = spot
                    score = _score(trial)
                    if _improves(score, current, objective):
                        placed, current = trial, score
                        improved = True

    beacons = [Beacon(f"P{i + 1}", x, y)
               for i, (x, y) in enumerate(placed)]
    score = _score(placed)
    return PlacementAdvice(beacons=beacons, score=score,
                           width=width, height=height,
                           objective=objective, refined=refine,
                           sigma_rssi_db=sigma_rssi_db)
