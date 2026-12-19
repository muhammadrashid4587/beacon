"""Ward-map overlay: plot an exported live track on the ward plan.

A ward dashboard that received a live track as JSON or CSV (see
``beacon.export``) still has to picture where the device went. This
module renders that track as a self-contained SVG: the ward outline,
the beacons at their known positions, the track as a path through
the located points, and one confidence ellipse per point — the 95%
ellipse from the export, coloured by how wide it is, so a glance
shows where the track was tight and where it was guessing. A legend
explains the colours, and the header carries the floor, the step
counts and the coverage, so a track starved by dead beacons shows
up as thin rather than silently short.

With rows from more than one device — one device id per row, as
``beacon.export.track_rows(..., device=...)`` writes — the overlay
renders one series per device: each device gets its own dots,
trail and ellipses in its own colour, its own start and end
markers, and its drift alarms are read off that device's own
rows, so one tag's alarm never colours another tag's track. The
series are grouped the same way the replay groups them (see
:func:`_group_rows_by_device`), so the overlay and the replay
cannot disagree about which rows belong to which device. A row
with no device is one unnamed device, so a single-device track
renders exactly as before.

With the smoothed export's rows (see :func:`_smoothed_series`),
each device's smoothed track is drawn alongside its raw one as
a dashed series in that device's own colour, with a hollow dot
per smoothed point — the export's own (x, y), never a second
smoothing, so the map cannot disagree with the export about
where the smoothed track went — and a dashed 95% ellipse per
smoothed point, from the smoothed export's own smoothed
ellipse (see :func:`beacon.export.smooth_track_rows`), so the
map shows how much the smoothing trusts each revised position
too. With no smoothed rows the overlay renders exactly as
before.

The SVG is plain text with no dependencies, so a dashboard can
embed it, save it, or open it in a browser as-is. Rows on other
floors are not plotted on top of each other: the overlay renders
one floor, the most common floor in the track by default, or the
floor named explicitly.

Pure standard library, no dependencies.
"""

import math
import os
from dataclasses import dataclass
from xml.sax.saxutils import escape

from .beacon import Beacon
from .deployment import BeaconForecast, DeploymentPlan
from .export import load_track_csv, load_track_json
from .fingerprint import grid_points
from .placement import (_check_beacons, _check_count, _check_positive,
                        _check_room, _check_sigma,
                        placement_uncertainty)
from .rssi import _check_finite_number, _finite_float

# --- Coverage-heatmap / map-overlay input audit (v0.135.0) -------
# Following the placement/layout audit (v0.134.0): the heatmap and
# overlay surfaces took theirs on trust, and worse, swallowed the
# evidence. A bool sigma, a duplicated beacon id or a string
# ``beacons`` made every cell's placement_uncertainty raise, and
# coverage_heatmap's degenerate-geometry handler turned that into
# a ward of degenerate cells instead of a caller error; a nan
# cell summarised to a nan mean, a nan semi-major coloured very
# loose and a nan planner horizon coloured green; the overlay
# rendered a nan ward width, nan coverage in its header, negative
# ellipses and ``drift="yes"`` without complaint, and a hand-built
# summary could claim a worst below its mean. Every surface now
# validates the whole input first and raises ValueError, so the
# only ValueError left inside the heatmap loop is a genuinely
# degenerate geometry, and a rejected overlay renders no SVG (and
# write_map_overlay leaves any existing output file untouched).
# Rows are validated whole too — every row, not just the plotted
# floor's — on the fields the overlay reads; fields it never reads
# (beacons_used, forecasts, ...) stay the export's business.

_MILESTONES = ("rssi_loss", "extra_noise", "dark")
_VERDICTS = ("healthy", "battery-sag", "moved", "noisy", "uncertain")


def _check_point(value, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            f"{label} must be an (x, y) pair: got {value!r}")
    _check_finite_number(value[0], f"{label} x")
    _check_finite_number(value[1], f"{label} y")
    return tuple(value)


def _check_cells(cells, cell_type, label: str) -> list:
    """A heatmap's cells whole: real cells, one per grid point.

    A duplicated point double-counted that cell in the mean (and
    could move the planner's earliest), and a non-cell crashed
    with AttributeError inside the summary.
    """
    if not isinstance(cells, (list, tuple)):
        raise ValueError(
            f"{label} cells must be a list or tuple of "
            f"{cell_type.__name__}: got {cells!r}")
    seen = set()
    for cell in cells:
        if not isinstance(cell, cell_type):
            raise ValueError(f"not a {cell_type.__name__}: {cell!r}")
        if (cell.x, cell.y) in seen:
            raise ValueError(
                f"duplicate {label} cell at ({cell.x!r}, "
                f"{cell.y!r}): one grid point cannot count twice")
        seen.add((cell.x, cell.y))
    return list(cells)


def _check_plan(plan, beacons) -> dict:
    """The deployment plan whole, as beacon id -> forecast."""
    if not isinstance(plan, DeploymentPlan):
        raise ValueError(f"not a DeploymentPlan: {plan!r}")
    forecasts = {f.beacon_id: f for f in plan.forecasts}
    missing = sorted({b.id for b in beacons} - set(forecasts))
    if missing:
        raise ValueError(
            "no forecast in the plan for beacons: "
            + ", ".join(missing))
    return forecasts

# SVG canvas: the ward is drawn inside the margin, keeping its
# aspect ratio, so a 20 x 12 m ward does not stretch.
SVG_WIDTH = 860
SVG_HEIGHT = 560
MARGIN = 50

# Confidence colour by 95% ellipse semi-major axis: tight, loose,
# very loose. A point with no ellipse (degenerate geometry) is
# grey — its position is plotted, its confidence is not claimed.
CONFIDENCE_BANDS = (
    (2.0, "#2e7d32", "tight (semi-major \u2264 2 m)"),
    (5.0, "#e6a817", "loose (semi-major \u2264 5 m)"),
    (float("inf"), "#c0392b", "very loose (semi-major > 5 m)"),
)
NO_ELLIPSE_COLOUR = "#757575"
NO_ELLIPSE_LABEL = "no ellipse (degenerate geometry)"

BEACON_COLOUR = "#1565c0"
TRACK_COLOUR = "#212121"

# One colour per device in a multi-device track, in first-seen
# order — the same colours the replay uses for the same devices,
# so a tag is the same colour on the overlay and in the replay.
# The first is the replay's single-device dot colour; the overlay
# itself keeps TRACK_COLOUR for one unnamed device, so a
# single-device track renders exactly as before.
DEVICE_COLOURS = ("#d81b60", "#1565c0", "#2e7d32",
                  "#ef6c00", "#6a1b9a", "#00897b")

# A beacon's forecast status colours its diamond on a planner-aware
# overlay, so a dying beacon reads as dying at a glance: ok stays
# the beacon blue, degrading goes amber, dark goes red.
FORECAST_STATUS_COLOURS = {
    "ok": BEACON_COLOUR,
    "degrading": "#e6a817",
    "dark": "#c0392b",
}

# A beacon alarming at the end of the track gets a red ring and a
# red "!" badge on the overlay, so a dashboard sees the bad beacon
# at a glance. The same red as the very-loose ellipse band — red
# already means "do not trust this" on this map.
DRIFT_ALARM_COLOUR = "#c0392b"

HEATMAP_FILL_OPACITY = "0.22"

# Planner colour by hours until a cell's coverage first degrades:
# the earliest milestone (3 dB loss, 2 dB noise, or dark) among the
# three beacons nearest the cell. A cell whose beacons never drain
# has no horizon at all and gets its own teal, not the green of a
# cell that merely holds out past twelve hours.
PLANNER_BANDS = (
    (4.0, "#c0392b", "degrades within 4 h"),
    (12.0, "#e6a817", "degrades within 12 h"),
    (float("inf"), "#2e7d32", "degrades after 12 h"),
)
PLANNER_STABLE_COLOUR = "#00897b"
PLANNER_STABLE_LABEL = "never degrades (beacons do not drain)"


@dataclass(frozen=True)
class CoverageCell:
    """One heatmap cell: the positioning quality at ``(x, y)``.

    ``semi_major`` is the 95% confidence ellipse's semi-major axis
    in metres that the beacon layout would give at this cell (see
    :func:`beacon.placement.placement_uncertainty`) — ``None``
    where the ellipse is undefined, a degenerate geometry the
    heatmap makes no claim about.

    Validated at construction (v0.135.0): a nan position or a
    nan/negative axis summarised and coloured as if it were
    coverage. Re-audited in v0.161.0, following the recent
    constructor audits: every field's finiteness is checked
    before the axis's positivity, so the error names the field
    that is actually bad, and the numbers normalise to float —
    a hand-built ``CoverageCell(1, 2, 3)`` now carries the same
    floats ``coverage_heatmap`` emits, instead of ints riding
    into the summary and the overlay. A ``None`` axis (a
    degenerate cell) still constructs, as before.
    """

    x: float
    y: float
    semi_major: float | None

    def __post_init__(self):
        # Whole input first: all three fields' finiteness
        # before the semi-major axis's positivity.
        x = _finite_float(self.x, "cell x")
        y = _finite_float(self.y, "cell y")
        semi_major = None
        if self.semi_major is not None:
            semi_major = _finite_float(self.semi_major,
                                       "semi_major")
            if semi_major <= 0.0:
                raise ValueError(
                    f"semi_major must be positive: "
                    f"got {self.semi_major!r}")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "semi_major", semi_major)


@dataclass(frozen=True)
class HeatmapSummary:
    """A heatmap's coverage in one line.

    ``mean_semi_major`` / ``worst_semi_major`` are the mean and
    worst 95% ellipse semi-major axis over the cells that gave a
    defined ellipse; ``worst_point`` is where the worst axis
    occurs; ``degenerate_cells`` counts cells with no defined
    ellipse, left out of both figures; ``n_cells`` is the grid
    size; ``sigma_rssi_db`` is the assumed RSSI noise the cells
    were scored at, so a quoted summary keeps its assumption.

    Validated at construction (v0.135.0); re-audited in
    v0.162.0 — whole input first, numbers normalise to float
    (see ``__post_init__``).
    """

    mean_semi_major: float
    worst_semi_major: float
    worst_point: tuple[float, float] | None
    degenerate_cells: int
    n_cells: int
    sigma_rssi_db: float = 2.0

    def __post_init__(self):
        # Validated at construction (v0.135.0), like LayoutScore:
        # no nan mean, no worst below the mean, and the
        # degenerate count leaves a defined cell — a summary of
        # only degenerate cells is the error heatmap_summary
        # raises, not a summary. Re-audited in v0.162.0,
        # following the BeaconHealth/CoverageCell audit
        # (v0.161.0): every field's type and finiteness is
        # checked before positivity, count ranges or the
        # summary relations, so the error names the field that
        # is actually bad (a worst below the mean beside a nan
        # sigma names the sigma); the numbers normalise to
        # float, worst_point included, instead of ints riding
        # in where heatmap_summary emits floats; and a sigma
        # too large to convert (10**400) is a ValueError, not
        # the OverflowError _check_sigma's math.isfinite raised.
        mean = _finite_float(self.mean_semi_major,
                             "mean_semi_major")
        worst = _finite_float(self.worst_semi_major,
                              "worst_semi_major")
        point = _check_point(self.worst_point, "worst_point")
        worst_point = (_finite_float(point[0], "worst_point x"),
                       _finite_float(point[1], "worst_point y"))
        for label, value in (("degenerate_cells",
                              self.degenerate_cells),
                             ("n_cells", self.n_cells)):
            if (not isinstance(value, int)
                    or isinstance(value, bool)):
                raise ValueError(
                    f"{label} must be an int: got {value!r}")
        sigma = _finite_float(self.sigma_rssi_db,
                              "sigma_rssi_db")
        # Then positivity, count ranges and the relations.
        for label, value in (("mean_semi_major", mean),
                             ("worst_semi_major", worst)):
            if value <= 0.0:
                raise ValueError(
                    f"{label} must be positive: "
                    f"got {getattr(self, label)!r}")
        if sigma <= 0.0:
            raise ValueError(
                "sigma_rssi_db must be positive and finite: "
                f"got {self.sigma_rssi_db!r}")
        if worst < mean:
            raise ValueError(
                f"worst_semi_major ({self.worst_semi_major!r}) "
                f"cannot be below mean_semi_major "
                f"({self.mean_semi_major!r})")
        _check_count(self.n_cells, "n_cells", 1)
        _check_count(self.degenerate_cells, "degenerate_cells", 0)
        if self.degenerate_cells >= self.n_cells:
            raise ValueError(
                f"degenerate_cells ({self.degenerate_cells}) must "
                f"leave at least one defined cell of n_cells "
                f"({self.n_cells})")
        if (self.n_cells - self.degenerate_cells == 1
                and mean != worst):
            raise ValueError(
                "with one defined cell the mean is that cell's "
                "axis, so mean_semi_major must equal "
                "worst_semi_major")
        object.__setattr__(self, "mean_semi_major", mean)
        object.__setattr__(self, "worst_semi_major", worst)
        object.__setattr__(self, "worst_point", worst_point)
        object.__setattr__(self, "sigma_rssi_db", sigma)


def coverage_heatmap(beacons: list[Beacon], width_m: float = 20.0,
                     height_m: float = 12.0, spacing: float = 2.0,
                     sigma_rssi_db: float = 2.0
                     ) -> list[CoverageCell]:
    """Per-cell positioning quality for a beacon layout.

    The ward is gridded at ``spacing`` (1 m off the walls, so no
    cell sits on a corner beacon) and each cell gets the 95%
    ellipse semi-major axis the layout would give there, from
    :func:`beacon.placement.placement_uncertainty` — the same
    uncertainty model behind the placement advisor and the
    overlay's per-point ellipses, so the heatmap and the track
    agree about where the ward is well covered and where it is
    thin. Raises ValueError for fewer than three beacons,
    duplicated beacon ids, or dimensions, spacing or
    ``sigma_rssi_db`` that are not positive finite numbers — the
    whole input is validated first (v0.135.0), so a bool sigma or
    a duplicated beacon is a caller error, not a ward of
    degenerate cells: before, every cell's ellipse raised and the
    degenerate-geometry handler below swallowed it. The only
    ``None`` cells left are genuinely degenerate geometry
    (coincident or collinear beacons).
    """
    # Sigma first, as before: even too few beacons does not mask
    # a bad sigma.
    _check_sigma(sigma_rssi_db)
    beacons = _check_beacons(
        beacons, 3, "a coverage heatmap needs at least 3 beacons")
    _check_room(width_m, height_m)
    _check_positive(spacing, "spacing")
    points = grid_points(width_m, height_m, spacing)
    cells = []
    for x, y in points:
        try:
            unc = placement_uncertainty(beacons, x, y, sigma_rssi_db)
        except ValueError:
            cells.append(CoverageCell(x, y, None))
            continue
        cells.append(CoverageCell(x, y, unc.semi_major))
    return cells


def heatmap_summary(cells: list[CoverageCell],
                    sigma_rssi_db: float = 2.0) -> HeatmapSummary:
    """Summarise a heatmap: mean and worst semi-major axis.

    Cells with no defined ellipse are counted in
    ``degenerate_cells`` and left out of the mean and worst.
    ``sigma_rssi_db`` is the assumed RSSI noise the cells were
    scored at (the same value passed to :func:`coverage_heatmap`);
    it is carried on the summary, not re-derived from the cells.
    Raises ValueError when no cell gave a defined ellipse, on a
    duplicated grid point or a non-cell, or when
    ``sigma_rssi_db`` is not positive and finite — validated
    whole first (v0.135.0), so a nan cell no longer summarises
    to a nan mean.
    """
    _check_sigma(sigma_rssi_db)
    cells = _check_cells(cells, CoverageCell, "coverage heatmap")
    defined = [cell for cell in cells if cell.semi_major is not None]
    if not defined:
        raise ValueError("no heatmap cell gave a defined uncertainty")
    worst = max(defined, key=lambda cell: cell.semi_major)
    return HeatmapSummary(
        mean_semi_major=sum(cell.semi_major for cell in defined)
        / len(defined),
        worst_semi_major=worst.semi_major,
        worst_point=(worst.x, worst.y),
        degenerate_cells=len(cells) - len(defined),
        n_cells=len(cells), sigma_rssi_db=sigma_rssi_db)


@dataclass(frozen=True)
class PlannerCell:
    """One planner-heatmap cell: when its coverage first degrades.

    ``hours_to_degrade`` is the soonest of the three beacons
    nearest the cell reaching any forecast milestone — its RSSI
    loss crossing the threshold, its extra noise crossing the
    threshold, or going dark — so it is when the cell first starts
    losing the beacons it depends on, not when the ward as a whole
    goes blind. ``limiting_beacon`` names the beacon whose
    milestone it is, and ``limiting_milestone`` which one:
    ``"rssi_loss"``, ``"extra_noise"`` or ``"dark"``. All three are
    ``None`` when no beacon near the cell ever degrades — the cell
    is stable, not merely slow to fail.

    Validated at construction (v0.135.0); re-audited in
    v0.162.0 — whole input first, numbers normalise to float
    (see ``__post_init__``).
    """

    x: float
    y: float
    hours_to_degrade: float | None
    limiting_beacon: str | None
    limiting_milestone: str | None

    def __post_init__(self):
        # Validated at construction (v0.135.0): the horizon and
        # its limiting beacon/milestone agree — a stable cell
        # names neither, a degrading cell names both, at finite
        # hours from now (never is None, not inf, on a cell).
        # Re-audited in v0.162.0, following the
        # BeaconHealth/CoverageCell audit (v0.161.0): every
        # field's type and finiteness is checked before the
        # horizon's sign, milestone membership or the
        # stable/degrading relation, so the error names the
        # field that is actually bad (negative hours beside a
        # non-string limiting beacon names the beacon), and
        # the numbers normalise to float instead of ints
        # riding in where planner_heatmap emits floats.
        x = _finite_float(self.x, "cell x")
        y = _finite_float(self.y, "cell y")
        hours = None
        if self.hours_to_degrade is not None:
            hours = _finite_float(self.hours_to_degrade,
                                  "hours_to_degrade")
        if (self.limiting_beacon is not None
                and not isinstance(self.limiting_beacon, str)):
            raise ValueError(
                f"limiting_beacon must be a non-empty string: "
                f"got {self.limiting_beacon!r}")
        if (self.limiting_milestone is not None
                and not isinstance(self.limiting_milestone, str)):
            raise ValueError(
                f"limiting_milestone must be one of "
                f"{_MILESTONES}: got {self.limiting_milestone!r}")
        # Then the sign, membership and the relation.
        if hours is None:
            if (self.limiting_beacon is not None
                    or self.limiting_milestone is not None):
                raise ValueError(
                    "a cell that never degrades has no limiting "
                    f"beacon or milestone: got "
                    f"{self.limiting_beacon!r} / "
                    f"{self.limiting_milestone!r}")
        else:
            if hours < 0:
                raise ValueError(
                    f"hours_to_degrade must not be negative: got "
                    f"{self.hours_to_degrade!r}")
            if not self.limiting_beacon:
                raise ValueError(
                    f"limiting_beacon must be a non-empty string: "
                    f"got {self.limiting_beacon!r}")
            if self.limiting_milestone not in _MILESTONES:
                raise ValueError(
                    f"limiting_milestone must be one of "
                    f"{_MILESTONES}: got "
                    f"{self.limiting_milestone!r}")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "hours_to_degrade", hours)


@dataclass(frozen=True)
class PlannerHeatmapSummary:
    """A planner heatmap's degradation in one line.

    ``earliest_hours`` / ``earliest_point`` are when and where the
    ward's coverage first starts to degrade, ``earliest_beacon``
    and ``earliest_milestone`` say why; all four are ``None``
    when no cell degrades at all. ``never_degrade_cells`` counts
    the stable cells, ``n_cells`` the grid size.

    Validated at construction (v0.135.0); re-audited in
    v0.163.0 — whole input first, numbers normalise to float
    (see ``__post_init__``).
    """

    earliest_hours: float | None
    earliest_point: tuple[float, float] | None
    earliest_beacon: str | None
    earliest_milestone: str | None
    never_degrade_cells: int
    n_cells: int

    def __post_init__(self):
        # Validated at construction (v0.135.0): the earliest
        # degradation is all-or-nothing and agrees with the
        # stable count — every cell stable means no earliest,
        # an earliest means at least one cell degrades.
        # Re-audited in v0.163.0, following the
        # HeatmapSummary/PlannerCell audit (v0.162.0): every
        # field's type and finiteness is checked before the
        # hours' sign, milestone membership, count ranges or
        # the all-or-nothing/stable relations, so the error
        # names the field that is actually bad (negative hours
        # beside a non-string earliest beacon names the
        # beacon; a nan horizon beside a zero grid names the
        # horizon, not the count), and the numbers normalise
        # to float, earliest_point included, instead of ints
        # riding in where planner_heatmap_summary emits
        # floats. An hours/point value too large to convert
        # (10**400) is a ValueError via _finite_float, not an
        # OverflowError.
        hours = None
        if self.earliest_hours is not None:
            hours = _finite_float(self.earliest_hours,
                                  "earliest_hours")
        point = None
        if self.earliest_point is not None:
            checked = _check_point(self.earliest_point,
                                   "earliest_point")
            point = (_finite_float(checked[0],
                                   "earliest_point x"),
                     _finite_float(checked[1],
                                   "earliest_point y"))
        if (self.earliest_beacon is not None
                and not isinstance(self.earliest_beacon, str)):
            raise ValueError(
                f"earliest_beacon must be a non-empty string: "
                f"got {self.earliest_beacon!r}")
        if (self.earliest_milestone is not None
                and not isinstance(self.earliest_milestone, str)):
            raise ValueError(
                f"earliest_milestone must be one of "
                f"{_MILESTONES}: got "
                f"{self.earliest_milestone!r}")
        for label, value in (("never_degrade_cells",
                              self.never_degrade_cells),
                             ("n_cells", self.n_cells)):
            if (not isinstance(value, int)
                    or isinstance(value, bool)):
                raise ValueError(
                    f"{label} must be an int: got {value!r}")
        # Then the sign, presence, membership, count ranges
        # and the relations.
        if hours is not None and hours < 0:
            raise ValueError(
                f"earliest_hours must not be negative: got "
                f"{self.earliest_hours!r}")
        if hours is None:
            if (point is not None
                    or self.earliest_beacon is not None
                    or self.earliest_milestone is not None):
                raise ValueError(
                    "no earliest degradation means no earliest "
                    "point, beacon or milestone")
        else:
            if point is None:
                raise ValueError(
                    f"earliest_point must be an (x, y) pair: "
                    f"got {self.earliest_point!r}")
            if not self.earliest_beacon:
                raise ValueError(
                    f"earliest_beacon must be a non-empty "
                    f"string: got {self.earliest_beacon!r}")
            if self.earliest_milestone not in _MILESTONES:
                raise ValueError(
                    f"earliest_milestone must be one of "
                    f"{_MILESTONES}: got "
                    f"{self.earliest_milestone!r}")
        _check_count(self.n_cells, "n_cells", 1)
        _check_count(
            self.never_degrade_cells, "never_degrade_cells", 0)
        if self.never_degrade_cells > self.n_cells:
            raise ValueError(
                f"never_degrade_cells "
                f"({self.never_degrade_cells}) cannot exceed "
                f"n_cells ({self.n_cells})")
        if hours is None:
            if self.never_degrade_cells != self.n_cells:
                raise ValueError(
                    "with no earliest degradation every cell is "
                    f"stable: never_degrade_cells "
                    f"({self.never_degrade_cells}) must equal "
                    f"n_cells ({self.n_cells})")
        elif self.never_degrade_cells == self.n_cells:
            raise ValueError(
                "an earliest degradation means at least one cell "
                "degrades, so never_degrade_cells cannot equal "
                "n_cells")
        object.__setattr__(self, "earliest_hours", hours)
        object.__setattr__(self, "earliest_point", point)


def _earliest_milestone(forecast: BeaconForecast
                        ) -> tuple[float, str]:
    """A beacon's soonest forecast milestone, and which one it is.

    The three horizons are compared on the same clock — whichever
    comes first is when the beacon first starts lying or going
    quiet. On a tie the loss wins over the noise, and the noise
    over the dark, so the answer is deterministic.
    """
    candidates = (
        (forecast.hours_to_rssi_loss_db, "rssi_loss"),
        (forecast.hours_to_extra_noise_db, "extra_noise"),
        (forecast.hours_to_dark, "dark"),
    )
    return min(candidates, key=lambda candidate: candidate[0])


def _milestone_label(forecast: BeaconForecast, milestone: str) -> str:
    """The milestone in words, with the forecast's own thresholds."""
    if milestone == "rssi_loss":
        return f"{forecast.loss_threshold_db:g} dB loss"
    if milestone == "extra_noise":
        return f"{forecast.noise_threshold_db:g} dB noise"
    return "dark"


def _forecast_annotation(forecast: BeaconForecast) -> str:
    """One beacon's forecast as a short label for the overlay.

    The soonest milestone, in hours — ``"dark now"`` for a beacon
    already dark, ``"never degrades"`` for one that never drains.
    """
    if forecast.status == "dark":
        return "dark now"
    hours, milestone = _earliest_milestone(forecast)
    if math.isinf(hours):
        return "never degrades"
    if hours == 0.0:
        return f"{_milestone_label(forecast, milestone)} now"
    return (f"{_milestone_label(forecast, milestone)} "
            f"in {hours:.1f}h")


def _format_hours(value: float) -> str:
    """Hours for a legend line: one decimal, or ``never``."""
    return "never" if math.isinf(value) else f"{value:.1f}h"


def planner_colour(hours_to_degrade: float | None) -> str:
    """The planner colour for one cell's degradation horizon.

    ``None`` (the cell never degrades) is teal; otherwise the band
    the horizon falls in — red inside four hours, amber inside
    twelve, green beyond. Raises ValueError on a horizon that is
    not finite hours from now (v0.135.0): nan coloured green and
    a negative horizon red before.
    """
    if hours_to_degrade is None:
        return PLANNER_STABLE_COLOUR
    _check_finite_number(hours_to_degrade, "hours_to_degrade")
    if hours_to_degrade < 0:
        raise ValueError(
            f"hours_to_degrade must not be negative: got "
            f"{hours_to_degrade!r}")
    for limit, colour, _label in PLANNER_BANDS:
        if hours_to_degrade <= limit:
            return colour
    return PLANNER_BANDS[-1][1]  # pragma: no cover - inf band


def planner_heatmap(beacons: list[Beacon], plan: DeploymentPlan,
                    width_m: float = 20.0, height_m: float = 12.0,
                    spacing: float = 2.0) -> list[PlannerCell]:
    """Per-cell time until coverage degrades, from a deployment plan.

    The ward is gridded like :func:`coverage_heatmap` (``spacing``,
    1 m off the walls) and each cell gets the soonest forecast
    milestone among its three nearest beacons — the beacons whose
    RSSI would dominate the solve there, so the ones the cell
    depends on. A cell is stable (``hours_to_degrade`` ``None``)
    only when none of those three ever degrades. Raises ValueError
    for fewer than three beacons, duplicated beacon ids,
    dimensions or spacing that are not positive finite numbers,
    a ``plan`` that is not a DeploymentPlan, or a beacon in the
    layout with no forecast in the plan — a missing forecast is
    a gap in the plan, not a stable beacon. The whole input is
    validated first (v0.135.0).
    """
    beacons = _check_beacons(
        beacons, 3, "a planner heatmap needs at least 3 beacons")
    _check_room(width_m, height_m)
    _check_positive(spacing, "spacing")
    forecasts = _check_plan(plan, beacons)
    points = grid_points(width_m, height_m, spacing)
    cells = []
    for x, y in points:
        nearest = sorted(
            beacons,
            key=lambda b: math.hypot(b.x - x, b.y - y))[:3]
        best_hours: float | None = None
        best_beacon: str | None = None
        best_milestone: str | None = None
        for beacon in nearest:
            hours, milestone = _earliest_milestone(
                forecasts[beacon.id])
            if math.isinf(hours):
                continue
            if best_hours is None or hours < best_hours:
                best_hours, best_beacon, best_milestone = (
                    hours, beacon.id, milestone)
        cells.append(PlannerCell(
            x, y, best_hours, best_beacon, best_milestone))
    return cells


def planner_heatmap_summary(cells: list[PlannerCell]
                            ) -> PlannerHeatmapSummary:
    """Summarise a planner heatmap: the ward's first degradation.

    The earliest degrading cell wins; ties go to the first cell in
    grid order, so the answer is deterministic. Raises ValueError
    on an empty cell list, a duplicated grid point or a non-cell
    (v0.135.0).
    """
    cells = _check_cells(cells, PlannerCell, "planner heatmap")
    if not cells:
        raise ValueError("cannot summarise an empty planner heatmap")
    never = sum(1 for cell in cells
                if cell.hours_to_degrade is None)
    degrading = [cell for cell in cells
                 if cell.hours_to_degrade is not None]
    if not degrading:
        return PlannerHeatmapSummary(
            None, None, None, None, never, len(cells))
    earliest = min(degrading,
                   key=lambda cell: cell.hours_to_degrade)
    return PlannerHeatmapSummary(
        earliest_hours=earliest.hours_to_degrade,
        earliest_point=(earliest.x, earliest.y),
        earliest_beacon=earliest.limiting_beacon,
        earliest_milestone=earliest.limiting_milestone,
        never_degrade_cells=never,
        n_cells=len(cells))


def _drift_state_at_row(row: dict
                        ) -> dict[str, tuple[float, str | None]]:
    """The drift alarms on one track row.

    Returns beacon id -> (rolling mean residual in dB,
    classification verdict or None). Rows carry the alarms and
    classifications ``export_track_json`` / ``export_track_csv``
    write; a track recorded without a monitor carries empty
    lists, so nothing is marked — an unmarked beacon means no
    alarm was recorded, not that the beacon is healthy.
    """
    verdicts = {c["id"]: c["verdict"]
                for c in row.get("drift_classifications") or []}
    return {alarm["id"]: (alarm["mean_residual_db"],
                          verdicts.get(alarm["id"]))
            for alarm in row.get("drift_alarms") or []}


def _drift_state(floor_rows: list[dict]
                 ) -> dict[str, tuple[float, str | None]]:
    """The drift alarms on the track's last plotted row.

    The overlay shows the alarm state at the end of the track, not
    every alarm that fired mid-track: a beacon that alarmed and
    cleared is not marked. Returns beacon id -> (rolling mean
    residual in dB, classification verdict or None).
    """
    return _drift_state_at_row(floor_rows[-1])


def _drift_label(mean_residual_db: float, verdict: str | None) -> str:
    """One alarming beacon as a short label for the overlay.

    The rolling mean residual, with the classification verdict
    when the monitor gave one — ``healthy`` never rides along,
    since a beacon alarming past the 5 dB threshold cannot be
    healthy, and a label saying both would contradict itself.
    """
    label = f"ALARM {mean_residual_db:+.1f} dB"
    if verdict is not None and verdict != "healthy":
        label += f" \u00b7 {verdict}"
    return label


def confidence_colour(semi_major: float | None) -> str:
    """The confidence colour for one point's 95% ellipse.

    ``None`` (no ellipse) is grey; otherwise the band the
    semi-major axis falls in. Raises ValueError on an axis that
    is not positive and finite (v0.135.0): nan coloured very
    loose and a negative axis tight before.
    """
    if semi_major is None:
        return NO_ELLIPSE_COLOUR
    _check_positive(semi_major, "semi_major")
    for limit, colour, _label in CONFIDENCE_BANDS:
        if semi_major <= limit:
            return colour
    return CONFIDENCE_BANDS[-1][1]  # pragma: no cover - inf band


def _most_common_floor(rows: list[dict]) -> int:
    """The floor most rows are on — the overlay's floor by default."""
    counts: dict[int, int] = {}
    for row in rows:
        counts[row["floor"]] = counts.get(row["floor"], 0) + 1
    return max(counts, key=lambda floor: counts[floor])


def _group_rows_by_device(rows: list[dict]
                          ) -> list[tuple[str | None, list[dict]]]:
    """Rows grouped by device, in first-seen device order.

    A row with no ``device`` is the single unnamed device, so a
    one-device track groups as one series. Shared with the replay
    (see :func:`beacon.replay.render_track_replay`), so the
    overlay and the replay group the same rows the same way and
    can never disagree about which rows belong to which device.
    Interleaved rows group the same way as grouped rows — the
    grouping reads the device tag, not the file order.
    """
    grouped: list[tuple[str | None, list[dict]]] = []
    by_device: dict[str | None, list[dict]] = {}
    for row in rows:
        device = row.get("device")
        if device not in by_device:
            by_device[device] = []
            grouped.append((device, by_device[device]))
        by_device[device].append(row)
    return grouped


def _smoothed_series(floor_rows: list[dict],
                     smoothed_rows: list[dict] | None
                     ) -> list[tuple[str | None, list[dict]]] | None:
    """The smoothed rows aligned to the plotted raw series, or None.

    ``floor_rows`` are the raw rows already filtered to the plotted
    floor; ``smoothed_rows`` are the rows of the smoothed export
    of the same track (see :func:`beacon.export.smooth_track_rows`)
    — the same data the smoothed export file carries, so the
    overlay and the replay draw exactly what the export says and
    never a second smoothing of their own. Returns
    ``[(device, rows)]`` in the raw series' first-seen device
    order, or None when no smoothed rows were given. Raises
    ValueError when the smoothed rows are not the smoothing of
    this track: no smoothed points on the plotted floor, a device
    the raw track never had, a device missing, a different step
    count, or different timestamps — drawing those over this
    track would be a lie, so they are refused instead.
    """
    if smoothed_rows is None:
        return None
    floor = floor_rows[0]["floor"]
    smoothed_floor = [row for row in smoothed_rows
                      if row["floor"] == floor]
    if not smoothed_floor:
        raise ValueError(f"no smoothed points on floor {floor}")
    raw_series = _group_rows_by_device(floor_rows)
    smoothed_grouped = dict(_group_rows_by_device(smoothed_floor))
    extra = sorted({device for device in smoothed_grouped}
                   - {device for device, _ in raw_series},
                   key=lambda device: "" if device is None
                   else str(device))
    if extra:
        raise ValueError(
            "smoothed rows carry devices the track never had: "
            + ", ".join("unnamed device" if device is None
                        else str(device) for device in extra))
    aligned = []
    for device, device_rows in raw_series:
        if device not in smoothed_grouped:
            raise ValueError(
                "smoothed rows are missing device "
                + ("unnamed device" if device is None else str(device)))
        smoothed_device_rows = smoothed_grouped[device]
        if len(smoothed_device_rows) != len(device_rows):
            raise ValueError(
                "smoothed rows for device "
                + ("unnamed device" if device is None else str(device))
                + f" have {len(smoothed_device_rows)} steps, the raw "
                f"track has {len(device_rows)}")
        if ([row["t"] for row in smoothed_device_rows]
                != [row["t"] for row in device_rows]):
            raise ValueError(
                "smoothed rows for device "
                + ("unnamed device" if device is None else str(device))
                + " do not share the raw track's timestamps")
        aligned.append((device, smoothed_device_rows))
    return aligned



_ROW_FIELDS = ("t", "x", "y", "floor", "ellipse_semi_major_m",
               "ellipse_semi_minor_m", "ellipse_angle_deg",
               "coverage")


def _check_ellipse(row: dict, prefix: str, where: str) -> None:
    """One row's ellipse fields, each present value sane.

    A ``None`` axis is a degenerate geometry and stays legal
    (the point plots grey); a present axis must be positive and
    finite, the minor no wider than the major, and a present
    angle finite — a negative axis drew a negative-radius
    ellipse and a nan angle a nan transform before.
    """
    major = row.get(f"{prefix}semi_major_m")
    minor = row.get(f"{prefix}semi_minor_m")
    angle = row.get(f"{prefix}angle_deg")
    if major is not None:
        _check_positive(major, f"{where} {prefix}semi_major_m")
    if minor is not None:
        _check_positive(minor, f"{where} {prefix}semi_minor_m")
    if major is not None and minor is not None and minor > major:
        raise ValueError(
            f"{where} {prefix}semi_minor_m ({minor!r}) cannot "
            f"exceed {prefix}semi_major_m ({major!r})")
    if angle is not None:
        _check_finite_number(angle, f"{where} {prefix}angle_deg")


def _check_drift(row: dict, where: str, beacon_ids: set) -> None:
    """One row's drift alarms/classifications, when carried.

    Absent keys are a track recorded without a monitor and stay
    legal. A present list must be alarm/classification dicts
    with unique beacon ids, a finite mean residual and a known
    verdict — a duplicated alarm overwrote its twin in the
    badge state, and an alarm for a beacon not on the map was
    named in the legend with no badge to show for it.
    """
    alarms = row.get("drift_alarms")
    if alarms is not None:
        if not isinstance(alarms, (list, tuple)):
            raise ValueError(
                f"{where} drift_alarms must be a list: "
                f"got {alarms!r}")
        seen = set()
        for alarm in alarms:
            if not isinstance(alarm, dict):
                raise ValueError(
                    f"{where} drift alarm is not a dict: {alarm!r}")
            beacon_id = alarm.get("id")
            if not isinstance(beacon_id, str) or not beacon_id:
                raise ValueError(
                    f"{where} drift alarm id must be a non-empty "
                    f"string: got {beacon_id!r}")
            if beacon_id in seen:
                raise ValueError(
                    f"{where} has duplicate drift alarms for "
                    f"beacon {beacon_id!r}")
            seen.add(beacon_id)
            if beacon_id not in beacon_ids:
                raise ValueError(
                    f"{where} drift alarm names beacon "
                    f"{beacon_id!r}, which is not on the map")
            if "mean_residual_db" not in alarm:
                raise ValueError(
                    f"{where} drift alarm for {beacon_id!r} has "
                    f"no mean_residual_db")
            _check_finite_number(
                alarm["mean_residual_db"],
                f"{where} drift alarm mean_residual_db")
    classifications = row.get("drift_classifications")
    if classifications is not None:
        if not isinstance(classifications, (list, tuple)):
            raise ValueError(
                f"{where} drift_classifications must be a list: "
                f"got {classifications!r}")
        seen = set()
        for entry in classifications:
            if not isinstance(entry, dict):
                raise ValueError(
                    f"{where} drift classification is not a "
                    f"dict: {entry!r}")
            beacon_id = entry.get("id")
            if not isinstance(beacon_id, str) or not beacon_id:
                raise ValueError(
                    f"{where} drift classification id must be a "
                    f"non-empty string: got {beacon_id!r}")
            if beacon_id in seen:
                raise ValueError(
                    f"{where} has duplicate drift classifications "
                    f"for beacon {beacon_id!r}")
            seen.add(beacon_id)
            if entry.get("verdict") not in _VERDICTS:
                raise ValueError(
                    f"{where} drift verdict must be one of "
                    f"{_VERDICTS}: got {entry.get('verdict')!r}")


def _check_rows(rows, label: str, beacon_ids: set) -> list[dict]:
    """Track rows whole, on the fields the overlay reads.

    Every row is checked, not just the plotted floor's: a nan
    position, a bool floor, nan coverage in the header, a
    decreasing timestamp within a device (the S/E markers read
    first/last as start/end) or a coverage that changes within
    a device (the export writes one located share per device,
    and the header reads it off the first row) rejects the
    whole track before any SVG is built (v0.135.0). A missing
    field is a ValueError naming it, not a KeyError mid-render.
    """
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError(
            f"{label} must be a non-empty list of track rows: "
            f"got {rows!r}")
    coverage_by_device: dict = {}
    last_t_by_device: dict = {}
    for index, row in enumerate(rows):
        where = f"{label} row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{where} is not a dict: {row!r}")
        for field in _ROW_FIELDS:
            if field not in row:
                raise ValueError(f"{where} has no {field!r} field")
        _check_finite_number(row["t"], f"{where} t")
        _check_finite_number(row["x"], f"{where} x")
        _check_finite_number(row["y"], f"{where} y")
        if (not isinstance(row["floor"], int)
                or isinstance(row["floor"], bool)):
            raise ValueError(
                f"{where} floor must be an int: "
                f"got {row['floor']!r}")
        _check_finite_number(row["coverage"], f"{where} coverage")
        if not 0.0 < row["coverage"] <= 1.0:
            raise ValueError(
                f"{where} coverage must be in (0, 1]: a located "
                f"row means some of the walk was located, got "
                f"{row['coverage']!r}")
        device = row.get("device")
        if device is not None and (
                not isinstance(device, str) or not device):
            raise ValueError(
                f"{where} device must be a non-empty string or "
                f"None: got {device!r}")
        if coverage_by_device.setdefault(
                device, row["coverage"]) != row["coverage"]:
            raise ValueError(
                f"{where} coverage ({row['coverage']!r}) differs "
                f"from device {device!r}'s earlier rows "
                f"({coverage_by_device[device]!r}): one device "
                f"has one located share")
        if row["t"] < last_t_by_device.get(device, row["t"]):
            raise ValueError(
                f"{where} t ({row['t']!r}) goes backwards for "
                f"device {device!r} (previous "
                f"{last_t_by_device[device]!r})")
        last_t_by_device[device] = row["t"]
        _check_ellipse(row, "ellipse_", where)
        _check_ellipse(row, "smoothed_ellipse_", where)
        _check_drift(row, where, beacon_ids)
    return list(rows)


def _project(x: float, y: float, scale: float,
             width_m: float, height_m: float) -> tuple[float, float]:
    """Ward metres to SVG pixels; y is flipped, so up stays up."""
    return (MARGIN + x * scale, MARGIN + (height_m - y) * scale)


def render_map_overlay(rows: list[dict], beacons: list[Beacon],
                       width_m: float = 20.0, height_m: float = 12.0,
                       floor: int | None = None,
                       title: str | None = None,
                       heatmap: bool = False,
                       heatmap_spacing: float = 2.0,
                       sigma_rssi_db: float = 2.0,
                       plan: DeploymentPlan | None = None,
                       planner: bool = False,
                       drift: bool = False,
                       smoothed_rows: list[dict] | None = None) -> str:
    """Render an exported live track as a ward-map SVG string.

    ``rows`` are the row dicts ``load_track_json`` /
    ``load_track_csv`` return. ``beacons`` are the ward's beacons
    at their known positions; beacons on other floors are drawn
    too, since the plan is the same ward — only the track is
    filtered to one floor. ``width_m`` / ``height_m`` are the
    ward's size in metres. With ``heatmap`` the overlay also
    shades the ward grid by the positioning quality the beacon
    layout gives at each cell (see :func:`coverage_heatmap`),
    coloured by the same confidence bands as the per-point
    ellipses, so a dashboard can see at a glance where the ward
    is well covered and where a device would be guessing — before
    any device walks there. With ``plan`` (a ``DeploymentPlan``)
    the overlay becomes planner-aware: each beacon is annotated
    with its forecast horizon — when it first starts lying or
    goes dark — and its diamond is coloured by its forecast
    status (ok, degrading, dark), and the legend carries the
    plan's earliest dark and when the ward drops below three lit
    beacons. With ``planner`` the cells are shaded instead by
    when each cell's coverage first degrades (see
    :func:`planner_heatmap`), so the map shows not just the
    coverage now but when it will thin — that needs a plan, and
    it cannot be combined with ``heatmap``, since the two would
    paint the same cells in different colours. With ``drift`` a
    beacon alarming on the track's last plotted row is marked
    with a red ring and a red "!" badge, plus a label with its
    rolling mean residual in dB and the drift classification
    verdict when the monitor gave one, and the legend carries
    the alarm state at the end of the track — so a dashboard
    sees the beacon going bad without opening the export. The
    alarms are the monitor's own, consensus-referenced ones
    (see :class:`beacon.drift.DriftMonitor`): the badge marks
    what the monitor recorded, not a ground-truth diagnosis, and
    a track recorded without a monitor marks nothing.

    With ``smoothed_rows`` — the rows of the smoothed export of
    the same track, as ``load_track_json`` loads a
    ``export_smoothed_track_json`` file — each device's smoothed
    track is drawn alongside its raw one: a dashed trail in that
    device's own colour with a hollow dot per smoothed point, so
    the dashboard can see how much the smoothing steadied the
    path, and a dashed 95% ellipse per smoothed point — the
    smoothed export's own smoothed ellipse (see
    :func:`beacon.export.smooth_track_rows`), in the same
    device colour, so the map shows how much the smoothing
    trusts each revised position too — and the legend keys each
    device's smoothed series and the smoothed ellipse. A
    smoothed row with no smoothed ellipse (a moving-average
    smoothing, or a step whose smoothed covariance was
    degenerate) draws no ellipse rather than a made-up one.
    The smoothed rows are the export's own data (see
    :func:`_smoothed_series`): the overlay never smooths the raw
    rows itself, so it cannot disagree with the export, and a
    smoothed file from a different walk is refused instead of
    drawn. With no smoothed rows the overlay renders exactly as
    before — a single-device track is byte-identical to the
    render without smoothing.

    With rows from more than one device — each row carrying its
    ``device`` (see :func:`beacon.export.track_rows`) — the
    overlay renders one series per device: each device gets its
    own dots, trail and ellipses in its own colour, its own
    start and end markers, and the drift alarms are read off
    each device's own last row, so one tag's alarm never colours
    another tag's track; two devices alarming on the same beacon
    share that beacon's badge spot, and the label and the legend
    name each device's alarm separately. A row with no device
    is one unnamed device, so a single-device track renders
    exactly as before.

    Raises ValueError on an empty track, with no beacons, when
    the chosen floor has no located points, when ``planner`` is
    asked for without a plan, when both heatmaps are asked for,
    or when a beacon in the layout has no forecast in the plan.
    The whole input is validated first (v0.135.0): real beacons
    with unique ids, positive finite ward dimensions, spacing
    and sigma (checked even with both heatmaps off, so a bad
    knob is never silently ignored), bool ``heatmap`` /
    ``planner`` / ``drift``, an int ``floor``, a string
    ``title``, a real DeploymentPlan, and every row — the raw
    track's and the smoothed rows' — on the fields the overlay
    reads, so a nan ward, nan coverage or ``drift="yes"``
    renders no SVG instead of a plausible-looking lie.
    """
    beacons = _check_beacons(
        beacons, 1, "cannot render a map overlay with no beacons")
    _check_room(width_m, height_m)
    _check_positive(heatmap_spacing, "heatmap_spacing")
    _check_sigma(sigma_rssi_db)
    for label, flag in (("heatmap", heatmap),
                        ("planner", planner), ("drift", drift)):
        if not isinstance(flag, bool):
            raise ValueError(
                f"{label} must be a bool: got {flag!r}")
    if floor is not None and (
            not isinstance(floor, int)
            or isinstance(floor, bool)):
        raise ValueError(f"floor must be an int: got {floor!r}")
    if title is not None and (
            not isinstance(title, str) or not title.strip()):
        raise ValueError(
            f"title must be a non-empty string: got {title!r}")
    if planner and plan is None:
        raise ValueError(
            "a planner heatmap needs a deployment plan")
    if planner and heatmap:
        raise ValueError(
            "the coverage heatmap and the planner heatmap cannot "
            "shade the same cells")
    if heatmap or planner:
        # The heatmap grid must fit the ward and triangulate,
        # checked now rather than discovered mid-render.
        _check_beacons(
            beacons, 3,
            "a heatmap overlay needs at least 3 beacons")
        grid_points(width_m, height_m, heatmap_spacing)
    forecasts = None
    if plan is not None:
        forecasts = _check_plan(plan, beacons)
    beacon_ids = {b.id for b in beacons}
    rows = _check_rows(rows, "track", beacon_ids)
    if smoothed_rows is not None:
        smoothed_rows = _check_rows(
            smoothed_rows, "smoothed track", beacon_ids)
    if floor is None:
        floor = _most_common_floor(rows)
    floor_rows = [row for row in rows if row["floor"] == floor]
    if not floor_rows:
        raise ValueError(f"no located points on floor {floor}")
    # One series per device, in first-seen order — the same
    # grouping the replay uses, so the overlay and the replay
    # can never disagree about which rows belong to which
    # device. A single unnamed device is one series, so a
    # one-device track renders exactly as before.
    series = _group_rows_by_device(floor_rows)
    multi_device = len(series) > 1
    series_colours = [DEVICE_COLOURS[i % len(DEVICE_COLOURS)]
                      for i in range(len(series))]
    # The smoothed track, aligned to these series — the export's
    # own rows, never a second smoothing, so the overlay cannot
    # disagree with the smoothed export. None when no smoothed
    # rows were given, and the overlay renders exactly as before.
    smoothed = _smoothed_series(floor_rows, smoothed_rows)
    # Whether any smoothed point carries a smoothed ellipse at
    # all — the legend keys the smoothed ellipse only when one
    # is actually drawn, so a moving-average smoothing (which
    # has no covariance) gets no legend line for it.
    smoothed_has_ellipse = (
        smoothed is not None
        and any(row.get("smoothed_ellipse_semi_major_m") is not None
                and row.get("smoothed_ellipse_semi_minor_m") is not None
                for _, device_rows in smoothed
                for row in device_rows))
    # The drift alarms at the end of each device's own track —
    # beacon id -> [(device, mean residual, verdict)] in device
    # order — so one tag's alarm never colours another tag's
    # track. A track recorded without a monitor marks nothing.
    drift_marks: dict[str, list[tuple[str | None, float, str | None]]] = {}
    if drift:
        for device, device_rows in series:
            for beacon_id, (mean_db, verdict) in _drift_state(
                    device_rows).items():
                drift_marks.setdefault(beacon_id, []).append(
                    (device, mean_db, verdict))

    scale = min((SVG_WIDTH - 2 * MARGIN) / width_m,
                (SVG_HEIGHT - 2 * MARGIN) / height_m)
    ward_w = width_m * scale
    ward_h = height_m * scale
    if multi_device:
        heading = title or (f"Live track \u2014 floor {floor} "
                            f"({len(floor_rows)} points across "
                            f"{len(series)} devices)")
    else:
        coverage = floor_rows[0]["coverage"]
        heading = title or (f"Live track \u2014 floor {floor} "
                            f"({len(floor_rows)} points, "
                            f"coverage {coverage:.0%})")

    parts = [
        f"<title>{escape(heading)}</title>",
        f'<text x="{MARGIN}" y="28" font-family="sans-serif" '
        f'font-size="16" font-weight="bold">{escape(heading)}</text>',
        # Ward outline.
        f'<rect x="{MARGIN}" y="{MARGIN}" width="{ward_w:.1f}" '
        f'height="{ward_h:.1f}" fill="#fafafa" stroke="#212121" '
        f'stroke-width="2"/>',
    ]
    # 5 m gridlines, so the eye can read distances off the plan.
    grid_x = 5.0
    while grid_x < width_m:
        gx, _ = _project(grid_x, 0.0, scale, width_m, height_m)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{MARGIN}" x2="{gx:.1f}" '
            f'y2="{MARGIN + ward_h:.1f}" stroke="#e0e0e0" '
            f'stroke-width="1"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{MARGIN + ward_h + 16:.1f}" '
            f'font-family="sans-serif" font-size="10" fill="#757575" '
            f'text-anchor="middle">{grid_x:g} m</text>')
        grid_x += 5.0
    grid_y = 5.0
    while grid_y < height_m:
        _, gy = _project(0.0, grid_y, scale, width_m, height_m)
        parts.append(
            f'<line x1="{MARGIN}" y1="{gy:.1f}" '
            f'x2="{MARGIN + ward_w:.1f}" y2="{gy:.1f}" '
            f'stroke="#e0e0e0" stroke-width="1"/>')
        parts.append(
            f'<text x="{MARGIN - 6:.1f}" y="{gy + 3:.1f}" '
            f'font-family="sans-serif" font-size="10" fill="#757575" '
            f'text-anchor="end">{grid_y:g} m</text>')
        grid_y += 5.0

    # Coverage heatmap, under everything else: one shaded cell
    # per grid point, coloured by the same confidence bands as
    # the per-point ellipses. Degenerate cells are left unshaded
    # rather than coloured as if they were covered.
    summary = None
    planner_summary = None
    if heatmap:
        cells = coverage_heatmap(beacons, width_m, height_m,
                                 heatmap_spacing, sigma_rssi_db)
        summary = heatmap_summary(cells, sigma_rssi_db)
        cell_px = heatmap_spacing * scale
        for cell in cells:
            if cell.semi_major is None:
                continue
            cx, cy = _project(cell.x, cell.y, scale, width_m, height_m)
            parts.append(
                f'<rect x="{cx - cell_px / 2:.1f}" '
                f'y="{cy - cell_px / 2:.1f}" width="{cell_px:.1f}" '
                f'height="{cell_px:.1f}" '
                f'fill="{confidence_colour(cell.semi_major)}" '
                f'fill-opacity="{HEATMAP_FILL_OPACITY}" '
                f'data-heatmap-cell="{cell.x:g},{cell.y:g}"/>')

    # Planner heatmap, same grid, different question: not how good
    # the coverage is now, but when each cell first loses it. The
    # cell's colour is its degradation horizon, and the data
    # attributes say which beacon and which milestone limits it.
    if planner:
        planner_cells = planner_heatmap(
            beacons, plan, width_m, height_m, heatmap_spacing)
        planner_summary = planner_heatmap_summary(planner_cells)
        cell_px = heatmap_spacing * scale
        for cell in planner_cells:
            cx, cy = _project(cell.x, cell.y, scale, width_m, height_m)
            limiting = (
                f' data-limiting-beacon="{cell.limiting_beacon}"'
                f' data-limiting-milestone="{cell.limiting_milestone}"'
                if cell.limiting_beacon is not None else "")
            parts.append(
                f'<rect x="{cx - cell_px / 2:.1f}" '
                f'y="{cy - cell_px / 2:.1f}" width="{cell_px:.1f}" '
                f'height="{cell_px:.1f}" '
                f'fill="{planner_colour(cell.hours_to_degrade)}" '
                f'fill-opacity="{HEATMAP_FILL_OPACITY}" '
                f'data-planner-cell="{cell.x:g},{cell.y:g}"{limiting}/>')

    # Confidence ellipses, then the track path, then the points —
    # the path sits on top of the ellipses, the points on top of
    # the path. One series per device: each device's ellipses,
    # trail and dots carry its id and its colour, so the series
    # never merge into one zigzag path between devices. A single
    # unnamed device renders exactly as before — one trail in the
    # track colour, no device attributes anywhere.
    for row in floor_rows:
        if row["ellipse_semi_major_m"] is None:
            continue
        cx, cy = _project(row["x"], row["y"], scale, width_m, height_m)
        colour = confidence_colour(row["ellipse_semi_major_m"])
        angle = -(row["ellipse_angle_deg"] or 0.0)
        device_attr = (
            "" if not multi_device or row.get("device") is None
            else f' data-device="{escape(str(row["device"]))}"')
        parts.append(
            f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" '
            f'rx="{row["ellipse_semi_major_m"] * scale:.1f}" '
            f'ry="{row["ellipse_semi_minor_m"] * scale:.1f}" '
            f'fill="{colour}" fill-opacity="0.18" '
            f'stroke="{colour}" stroke-width="1" '
            f'transform="rotate({angle:.1f} {cx:.1f} {cy:.1f})"'
            f"{device_attr}/>")

    for (device, device_rows), colour in zip(series, series_colours):
        points = " ".join(
            f"{_project(row['x'], row['y'], scale, width_m, height_m)[0]:.1f},"
            f"{_project(row['x'], row['y'], scale, width_m, height_m)[1]:.1f}"
            for row in device_rows)
        stroke = colour if multi_device else TRACK_COLOUR
        device_attr = (
            "" if not multi_device or device is None
            else f' data-device="{escape(str(device))}"')
        trail_attr = ' data-trail="true"' if multi_device else ""
        parts.append(
            f'<polyline points="{points}" fill="none" '
            f'stroke="{stroke}" stroke-width="2"'
            f"{trail_attr}{device_attr}/>")
    for i, row in enumerate(floor_rows):
        cx, cy = _project(row["x"], row["y"], scale, width_m, height_m)
        colour = confidence_colour(row["ellipse_semi_major_m"])
        device_attr = (
            "" if not multi_device or row.get("device") is None
            else f' data-device="{escape(str(row["device"]))}"')
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" '
            f'fill="{colour}" data-t="{row["t"]}" '
            f'data-index="{i}"{device_attr}/>')
    # Start (S) and end (E) markers, one pair per device — a
    # device that starts late or walks fewer steps still gets
    # its own markers, at its own first and last points.
    markers = []
    if multi_device:
        for (device, device_rows), colour in zip(series, series_colours):
            device_attr = (
                "" if device is None
                else f' data-device="{escape(str(device))}"')
            markers.append((device_rows[0], "S", colour, device_attr))
            markers.append((device_rows[-1], "E", colour, device_attr))
    else:
        markers = [(floor_rows[0], "S", TRACK_COLOUR, ""),
                   (floor_rows[-1], "E", TRACK_COLOUR, "")]
    for row, label, stroke, device_attr in markers:
        px, py = _project(row["x"], row["y"],
                          scale, width_m, height_m)
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="#ffffff" '
            f'stroke="{stroke}" stroke-width="2"{device_attr}/>')
        parts.append(
            f'<text x="{px:.1f}" y="{py + 4:.1f}" font-family="sans-serif" '
            f'font-size="11" font-weight="bold" text-anchor="middle">'
            f'{label}</text>')

    # The smoothed track, one dashed series per device in that
    # device's own colour — the same colour as its raw trail, so
    # a tag is one colour on the map and the dash is what says
    # smoothed — with a hollow dot per smoothed point, and a
    # dashed 95% ellipse per smoothed point from the smoothed
    # export's own smoothed ellipse, in the same device colour.
    # The points are the smoothed export's own (x, y), projected
    # like the raw ones, so the dashed trail is the export's
    # track on the map, not a re-derivation of it. A smoothed
    # point with no smoothed ellipse draws no ellipse rather
    # than a made-up one.
    if smoothed is not None:
        for (device, device_rows), colour in zip(smoothed,
                                                 series_colours):
            points = " ".join(
                f"{_project(row['x'], row['y'], scale, width_m, height_m)[0]:.1f},"
                f"{_project(row['x'], row['y'], scale, width_m, height_m)[1]:.1f}"
                for row in device_rows)
            device_attr = (
                "" if not multi_device or device is None
                else f' data-device="{escape(str(device))}"')
            parts.append(
                f'<polyline points="{points}" fill="none" '
                f'stroke="{colour}" stroke-width="2" '
                f'stroke-dasharray="6 3" data-smoothed="true"'
                f"{device_attr}/>")
            for row in device_rows:
                if (row.get("smoothed_ellipse_semi_major_m") is None
                        or row.get("smoothed_ellipse_semi_minor_m")
                        is None):
                    continue
                cx, cy = _project(row["x"], row["y"], scale,
                                  width_m, height_m)
                angle = -(row.get("smoothed_ellipse_angle_deg") or 0.0)
                parts.append(
                    f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" '
                    f'rx="{row["smoothed_ellipse_semi_major_m"] * scale:.1f}" '
                    f'ry="{row["smoothed_ellipse_semi_minor_m"] * scale:.1f}" '
                    f'fill="{colour}" fill-opacity="0.12" '
                    f'stroke="{colour}" stroke-width="1" '
                    f'stroke-dasharray="4 2" '
                    f'transform="rotate({angle:.1f} {cx:.1f} {cy:.1f})" '
                    f'data-smoothed-ellipse="true"{device_attr}/>')
            for row in device_rows:
                cx, cy = _project(row["x"], row["y"], scale,
                                  width_m, height_m)
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" '
                    f'fill="#ffffff" stroke="{colour}" '
                    f'stroke-width="1.5" data-smoothed="true"'
                    f"{device_attr}/>")

    # Beacons: a diamond marker plus its id, so the track can be
    # read against the hardware that located it. With a plan, the
    # diamond is coloured by the beacon's forecast status and a
    # second line under it carries the forecast horizon, so the
    # map shows not just where the beacons are but when each one
    # starts lying or goes dark. With drift, a beacon alarming
    # on the last plotted row gets a red ring and a red "!"
    # badge, plus a line under it with its rolling mean residual
    # and the drift classification verdict — below the forecast
    # line when both are on, so the two annotations never
    # overwrite each other.
    for beacon in beacons:
        bx, by = _project(beacon.x, beacon.y, scale, width_m, height_m)
        diamond = BEACON_COLOUR
        annotation = ""
        if forecasts is not None:
            forecast = forecasts[beacon.id]
            diamond = FORECAST_STATUS_COLOURS[forecast.status]
            annotation = (
                f'<text x="{bx:.1f}" y="{by + 24:.1f}" '
                f'font-family="sans-serif" font-size="10" '
                f'fill="{diamond}" text-anchor="middle" '
                f'data-forecast="{escape(str(beacon.id))}">'
                f'{escape(_forecast_annotation(forecast))}</text>')
        ring = ""
        badge = ""
        drift_annotation = ""
        marks = drift_marks.get(beacon.id, [])
        if marks:
            ring = (
                f'<rect x="{bx - 9:.1f}" y="{by - 9:.1f}" width="18" '
                f'height="18" fill="none" stroke="{DRIFT_ALARM_COLOUR}" '
                f'stroke-width="2" '
                f'transform="rotate(45 {bx:.1f} {by:.1f})"/>')
            badge = (
                f'<circle cx="{bx + 13:.1f}" cy="{by - 13:.1f}" r="7" '
                f'fill="{DRIFT_ALARM_COLOUR}" '
                f'data-drift-alarm="{escape(str(beacon.id))}"/>'
                f'<text x="{bx + 13:.1f}" y="{by - 9:.1f}" '
                f'font-family="sans-serif" font-size="11" '
                f'font-weight="bold" fill="#ffffff" '
                f'text-anchor="middle">!</text>')
            # One label line per alarming device, stacked below
            # the forecast line when both are on — two devices
            # alarming on the same beacon share the badge spot,
            # and the lines name each device's alarm separately.
            # A single unnamed device keeps the one line it
            # always had, at the same height.
            base_y = by + 38 if forecasts is not None else by + 24
            lines = []
            for k, (device, mean_db, verdict) in enumerate(marks):
                verdict_attr = (
                    f' data-drift-verdict="{escape(verdict)}"'
                    if verdict is not None else "")
                label = _drift_label(mean_db, verdict)
                if multi_device and device is not None:
                    label = f"{device} \u00b7 {label}"
                lines.append(
                    f'<text x="{bx:.1f}" y="{base_y + 14 * k:.1f}" '
                    f'font-family="sans-serif" font-size="10" '
                    f'font-weight="bold" fill="{DRIFT_ALARM_COLOUR}" '
                    f'text-anchor="middle" '
                    f'data-drift-alarm-label="{escape(str(beacon.id))}"'
                    f"{verdict_attr}>"
                    f'{escape(label)}</text>')
            drift_annotation = "".join(lines)
        parts.append(
            f'<g data-beacon="{escape(str(beacon.id))}">'
            f'<rect x="{bx - 6:.1f}" y="{by - 6:.1f}" width="12" '
            f'height="12" fill="{diamond}" '
            f'transform="rotate(45 {bx:.1f} {by:.1f})"/>'
            f"{ring}"
            f'<text x="{bx:.1f}" y="{by - 12:.1f}" '
            f'font-family="sans-serif" font-size="12" '
            f'font-weight="bold" fill="{diamond}" '
            f'text-anchor="middle">{escape(str(beacon.id))}</text>'
            f"{annotation}"
            f"{drift_annotation}"
            f"{badge}"
            f"</g>")

    # Legend, bottom left under the ward.
    legend_y = MARGIN + ward_h + 34
    if drift_marks:
        # A drift label sits under a bottom-row beacon's diamond —
        # below the ward, where the legend starts — so the legend
        # drops a line per label line to clear them instead of
        # printing over them. One line per beacon in the single
        # device case, as before.
        legend_y += 14 * max(len(marks)
                             for marks in drift_marks.values())
    parts.append(
        f'<text x="{MARGIN}" y="{legend_y}" font-family="sans-serif" '
        f'font-size="12" font-weight="bold">Legend</text>')
    legend_items = [
        (BEACON_COLOUR, "beacon"),
        (TRACK_COLOUR, "track path (S start, E end)"),
    ]
    if multi_device:
        # One swatch per device, so the dots and trails can be
        # told apart without reading the device attributes.
        for (device, _device_rows), colour in zip(series,
                                                  series_colours):
            label = (f"{device} track" if device is not None
                     else "unnamed device track")
            legend_items.append((colour, label))
    if smoothed is not None:
        # One swatch per device's smoothed series, in the same
        # colour as its raw trail — the dash is what says
        # smoothed, so the legend says so too.
        for (device, _device_rows), colour in zip(smoothed,
                                                  series_colours):
            label = (f"{device} smoothed track (dashed)"
                     if device is not None
                     else "smoothed track (dashed)")
            legend_items.append((colour, label))
        if smoothed_has_ellipse:
            # One swatch for the smoothed ellipse, in the first
            # device's smoothed colour — the dashed outline is
            # what says smoothed, the same on every device.
            legend_items.append(
                (series_colours[0],
                 "smoothed 95% ellipse (dashed)"))
    if forecasts is not None:
        legend_items.append(
            (FORECAST_STATUS_COLOURS["degrading"], "beacon degrading"))
        legend_items.append(
            (FORECAST_STATUS_COLOURS["dark"], "beacon dark"))
    if drift:
        legend_items.append(
            (DRIFT_ALARM_COLOUR,
             "drift alarm (red ! badge, end of track)"))
    for _limit, colour, label in CONFIDENCE_BANDS:
        legend_items.append((colour, f"95% ellipse \u2014 {label}"))
    legend_items.append((NO_ELLIPSE_COLOUR, NO_ELLIPSE_LABEL))
    if planner:
        for _limit, colour, label in PLANNER_BANDS:
            legend_items.append(
                (colour, f"planner cell \u2014 {label}"))
        legend_items.append(
            (PLANNER_STABLE_COLOUR,
             f"planner cell \u2014 {PLANNER_STABLE_LABEL}"))
    lx = MARGIN
    for colour, label in legend_items:
        parts.append(
            f'<rect x="{lx}" y="{legend_y + 8}" width="12" height="12" '
            f'fill="{colour}"/>')
        parts.append(
            f'<text x="{lx + 17}" y="{legend_y + 18}" '
            f'font-family="sans-serif" font-size="11">{escape(label)}</text>')
        lx += 17 + len(label) * 6 + 24
        if lx > SVG_WIDTH - MARGIN - 120:
            lx = MARGIN
            legend_y += 24
    if summary is not None:
        legend_y += 24
        parts.append(
            f'<text x="{MARGIN}" y="{legend_y + 18}" '
            f'font-family="sans-serif" font-size="11" '
            f'fill="#757575">Coverage heatmap: mean 95% semi-major '
            f'{summary.mean_semi_major:.2f} m, worst '
            f'{summary.worst_semi_major:.2f} m at '
            f'({summary.worst_point[0]:g}, {summary.worst_point[1]:g}) m'
            f" — {summary.n_cells} cells"
            + (f", {summary.degenerate_cells} degenerate"
               if summary.degenerate_cells else "")
            + f", noise {summary.sigma_rssi_db:g} dB</text>")
    if plan is not None:
        # The forecasts are sorted soonest-dark first, so the
        # first one is the earliest dark; the ward goes below
        # three lit beacons when the second beacon goes dark.
        earliest = plan.forecasts[0] if plan.forecasts else None
        below_three = plan.hours_until_fewer_than(3)
        legend_y += 24
        parts.append(
            f'<text x="{MARGIN}" y="{legend_y + 18}" '
            f'font-family="sans-serif" font-size="11" '
            f'fill="#757575">Deployment plan: earliest dark '
            f'{_format_hours(plan.earliest_dark_hours)}'
            + (f" ({earliest.beacon_id})"
               if earliest is not None else "")
            + f"; below 3 lit beacons in {_format_hours(below_three)}"
            + "</text>")
    if planner_summary is not None:
        legend_y += 24
        if planner_summary.earliest_hours is None:
            planner_text = ("Planner heatmap: no cell degrades — "
                            f"{planner_summary.n_cells} cells stable")
        else:
            milestone = _milestone_label(
                forecasts[planner_summary.earliest_beacon],
                planner_summary.earliest_milestone)
            planner_text = (
                "Planner heatmap: earliest degradation "
                f"{planner_summary.earliest_hours:.1f}h at "
                f"({planner_summary.earliest_point[0]:g}, "
                f"{planner_summary.earliest_point[1]:g}) m "
                f"({planner_summary.earliest_beacon}, {milestone}); "
                f"{planner_summary.never_degrade_cells} of "
                f"{planner_summary.n_cells} cells never degrade")
        parts.append(
            f'<text x="{MARGIN}" y="{legend_y + 18}" '
            f'font-family="sans-serif" font-size="11" '
            f'fill="#757575">{escape(planner_text)}</text>')
    if drift:
        # The alarm state at the end of the track, in one line —
        # the same labels the badges carry, so the legend says
        # what the map marks even where the badges are small.
        # With several devices the line names each device's
        # alarms separately, so one tag's alarm never reads as
        # another's.
        legend_y += 24
        if multi_device:
            device_texts = []
            for device, device_rows in series:
                state = _drift_state(device_rows)
                name = device if device is not None else "unnamed device"
                if state:
                    alarm_text = ", ".join(
                        f"{beacon_id} {mean_db:+.1f} dB"
                        + (f" ({verdict})"
                           if verdict is not None
                           and verdict != "healthy" else "")
                        for beacon_id, (mean_db, verdict)
                        in state.items())
                    device_texts.append(f"{name}: {alarm_text}")
                else:
                    device_texts.append(f"{name}: none")
            drift_text = ("Drift alarms at end of track: "
                          + "; ".join(device_texts))
        elif drift_marks:
            # One mark per beacon in the single-device case — the
            # same line the overlay always carried.
            alarm_parts = []
            for beacon_id, marks in drift_marks.items():
                _device, mean_db, verdict = marks[0]
                alarm_parts.append(
                    f"{beacon_id} {mean_db:+.1f} dB"
                    + (f" ({verdict})"
                       if verdict is not None and verdict != "healthy"
                       else ""))
            drift_text = ("Drift alarms at end of track: "
                          + ", ".join(alarm_parts))
        else:
            drift_text = "Drift alarms at end of track: none"
        parts.append(
            f'<text x="{MARGIN}" y="{legend_y + 18}" '
            f'font-family="sans-serif" font-size="11" '
            f'fill="#757575">{escape(drift_text)}</text>')
    # The legend grows with the options (heatmap, planner), so the
    # canvas grows with it: the ward is drawn to the fixed
    # SVG_HEIGHT scale, and the height is the taller of that and
    # the legend's last line plus a margin, so no legend line is
    # ever clipped below the canvas.
    height = int(max(SVG_HEIGHT, legend_y + 18 + 12))
    parts.insert(
        0,
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{SVG_WIDTH}" height="{height}" '
        f'viewBox="0 0 {SVG_WIDTH} {height}" role="img">')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def load_track_for_overlay(path: str) -> list[dict]:
    """Read back an exported track for the overlay, by extension.

    ``.json`` reads a ``export_track_json`` file, ``.csv`` a
    ``export_track_csv`` file; anything else raises ValueError
    instead of guessing. A path that is not a non-empty string
    or path-like is a ValueError too (v0.135.0), not a TypeError
    from ``os.path``.
    """
    if not isinstance(path, (str, os.PathLike)) or not os.fspath(path):
        raise ValueError(
            f"track path must be a non-empty path: got {path!r}")
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".json":
        return load_track_json(path)
    if suffix == ".csv":
        return load_track_csv(path)
    raise ValueError(
        f"cannot render a map overlay from {path!r}: "
        f"expected a .json or .csv live-track export")


def write_map_overlay(track_path: str, beacons: list[Beacon],
                      output_path: str, width_m: float = 20.0,
                      height_m: float = 12.0,
                      floor: int | None = None,
                      heatmap: bool = False,
                      heatmap_spacing: float = 2.0,
                      sigma_rssi_db: float = 2.0,
                      plan: DeploymentPlan | None = None,
                      planner: bool = False,
                      drift: bool = False,
                      smoothed_rows: list[dict] | None = None) -> str:
    """Render the overlay for ``track_path`` and write it to
    ``output_path``. Returns the SVG string. With ``plan`` the
    overlay is planner-aware (see :func:`render_map_overlay`);
    ``planner`` shades the cells by when their coverage first
    degrades; ``drift`` marks the beacons alarming at the end of
    the track. With ``smoothed_rows`` — the rows of the smoothed
    export of the same track — each device's smoothed track is
    drawn as a dashed series alongside its raw one. The output
    path is checked and the SVG fully rendered before the file
    is opened (v0.135.0), so a rejected input leaves any
    existing output file untouched — the write is atomic with
    respect to validation."""
    if (not isinstance(output_path, (str, os.PathLike))
            or not os.fspath(output_path)):
        raise ValueError(
            f"output path must be a non-empty path: "
            f"got {output_path!r}")
    svg = render_map_overlay(load_track_for_overlay(track_path),
                             beacons, width_m=width_m,
                             height_m=height_m, floor=floor,
                             heatmap=heatmap,
                             heatmap_spacing=heatmap_spacing,
                             sigma_rssi_db=sigma_rssi_db,
                             plan=plan, planner=planner,
                             drift=drift, smoothed_rows=smoothed_rows)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(svg)
    return svg
