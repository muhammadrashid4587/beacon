"""Trilateration: estimate a position from distances to known points.

Given three or more beacons at known positions and estimated distances
to each, solve for the (x, y) position. The circle equations are
linearised by subtracting the first beacon's equation from the rest,
giving a 2-column linear system that is solved in the least-squares
sense via the normal equations. With exactly three beacons the result
is exact (up to floating-point error); with more beacons it is the
least-squares best fit.

Raises ValueError when fewer than three beacons are given or when the
beacons are collinear (the linearised system is singular, so the
position is not determined).

The linear solution seeds a Gauss-Newton refinement on the true
distance residuals. The linearisation distorts the noise (a small RSSI
error becomes a large distance error far from a beacon), so the raw
linear estimate is noisy; refining against the actual residuals
roughly halves the error on noisy data.

Gauss-Newton is a local optimiser: from a bad starting point it can
converge to a wrong local minimum, or diverge outright when the
distances are inconsistent (heavy RSSI noise can push the linear
solution thousands of metres away). So the refinement runs from
several seeds — the linear solution, the centroid of the beacons,
and each beacon's own position — and keeps the result with the
lowest sum of squared distance residuals. A bad initial guess can
no longer trap the refinement, which matters most for the Kalman
filter: it consumes these raw estimates, and one diverged estimate
would drag the filter's state far off track.
"""

import math


# --- trilaterate input audit (v0.149.0) ------------------------
# The ellipse helpers were audited in v0.148.0, but the solver
# they describe still took its inputs on trust. A bool distance
# or coordinate read as 1, a bytes beacon read as its byte
# values, a string/None/dict/set container or entry crashed
# with TypeError/KeyError, a nan/inf coordinate or distance was
# misreported as a non-finite position, and an int too large
# to convert crashed with OverflowError. The absolute
# determinant threshold was scale-dependent too: a tiny but
# perfectly determined layout (1e-200 m) read as collinear,
# and huge finite coordinates/distances (1e308) overflowed
# the normal equations into a non-finite misreport. The whole
# input is now validated first and raises ValueError, and the
# solve runs in coordinates scaled by the largest input
# magnitude, so huge/tiny layouts give their representable
# position, while int/tuple/list inputs, a zero distance and
# negative coordinates still solve.


def _finite_float(value, label: str) -> float:
    """One finite number, returned as a float. A bool is not a
    number here, and an int too large to convert is rejected
    rather than crashing with OverflowError."""
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)):
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    return float(value)


def _check_inputs(beacons, distances):
    """Both inputs whole, before any solving: lists/tuples of
    (x, y) finite pairs and matching non-negative finite
    distances, at least three of each. Every entry is checked
    even when the lengths mismatch, so the error names a bad
    entry rather than only the count."""
    if not isinstance(beacons, (list, tuple)):
        raise ValueError(
            f"beacons must be a list of (x, y) positions: "
            f"got {beacons!r}")
    if not isinstance(distances, (list, tuple)):
        raise ValueError(
            f"distances must be a list of distances: "
            f"got {distances!r}")
    checked_beacons = []
    for beacon in beacons:
        if (not isinstance(beacon, (list, tuple))
                or len(beacon) != 2):
            raise ValueError(
                f"beacon position must be an (x, y) pair of "
                f"finite numbers: got {beacon!r}")
        checked_beacons.append(
            (_finite_float(beacon[0], "beacon position"),
             _finite_float(beacon[1], "beacon position")))
    checked_distances = []
    for distance in distances:
        checked = _finite_float(distance, "distance")
        if checked < 0.0:
            raise ValueError(
                f"distances must be non-negative: "
                f"got {distance!r}")
        checked_distances.append(checked)
    if len(checked_beacons) != len(checked_distances):
        raise ValueError(
            "beacons and distances must have the same length")
    if len(checked_beacons) < 3:
        raise ValueError("trilateration needs at least 3 beacons")
    return checked_beacons, checked_distances



def trilaterate(beacons: list[tuple[float, float]],
                distances: list[float]) -> tuple[float, float]:
    """Estimate (x, y) from beacon positions and distances to them.

    ``beacons`` is a list of (x, y) positions in metres, ``distances``
    the matching distances in metres. Both are validated whole
    first (v0.149.0): lists/tuples of finite (x, y) pairs and
    non-negative finite distances, at least three, same length —
    a bool, string, nan/inf or huge-int entry raises ValueError
    instead of reading as 1, crashing, or poisoning the solve.
    The solve itself runs scaled by the largest input magnitude,
    so a tiny or huge layout gives its representable position
    instead of a scale-dependent collinear/non-finite misreport.
    """
    beacons, distances = _check_inputs(beacons, distances)
    # Two-stage scaling: first by the largest input magnitude
    # (so centring cannot overflow), then centre on the first
    # beacon and rescale by the layout's own span/distances —
    # a ward at a huge coordinate offset, or a tiny/huge ward,
    # then solves in units where its geometry is O(1) instead
    # of tripping a scale-dependent threshold.
    unit = max([abs(coord) for beacon in beacons for coord in beacon]
               + distances)
    if unit == 0.0:
        raise ValueError(
            "beacons are collinear; position is not determined")
    origin = (beacons[0][0] / unit, beacons[0][1] / unit)
    centred = [(x / unit - origin[0], y / unit - origin[1])
               for x, y in beacons]
    scaled_distances = [d / unit for d in distances]
    span = max([abs(coord) for beacon in centred for coord in beacon]
               + scaled_distances)
    if span == 0.0:
        raise ValueError(
            "beacons are collinear; position is not determined")
    scaled_beacons = [(x / span, y / span) for x, y in centred]
    scaled_distances = [d / span for d in scaled_distances]

    x1, y1 = scaled_beacons[0]
    d1 = scaled_distances[0]

    # Build A (2 columns) and b by subtracting the first circle equation
    # from each of the others:
    #   2*(xi - x1)*x + 2*(yi - y1)*y
    #       = d1^2 - di^2 + xi^2 - x1^2 + yi^2 - y1^2
    ata_00 = ata_01 = ata_11 = 0.0
    atb_0 = atb_1 = 0.0
    for (xi, yi), di in zip(scaled_beacons[1:], scaled_distances[1:]):
        a0 = 2.0 * (xi - x1)
        a1 = 2.0 * (yi - y1)
        b = d1 * d1 - di * di + xi * xi - x1 * x1 + yi * yi - y1 * y1
        ata_00 += a0 * a0
        ata_01 += a0 * a1
        ata_11 += a1 * a1
        atb_0 += a0 * b
        atb_1 += a1 * b

    det = ata_00 * ata_11 - ata_01 * ata_01
    # Relative to the normal matrix, not absolute: a far-away
    # point (distances dwarfing the span) is ill-conditioned
    # but determined, while a collinear layout has det ~ 0
    # against its own ata magnitudes at any scale.
    if ata_00 * ata_11 == 0.0 or abs(det) <= 1e-12 * ata_00 * ata_11:
        raise ValueError("beacons are collinear; position is not determined")

    x = (atb_0 * ata_11 - atb_1 * ata_01) / det
    y = (ata_00 * atb_1 - ata_01 * atb_0) / det
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("trilateration produced a non-finite position")
    # Multi-start refinement: Gauss-Newton from the linear solution,
    # the beacon centroid, and each beacon, keeping the result with
    # the lowest distance residual. One bad start cannot trap it.
    seeds = [(x, y)]
    seeds.append((sum(b[0] for b in scaled_beacons) / len(scaled_beacons),
                  sum(b[1] for b in scaled_beacons) / len(scaled_beacons)))
    seeds.extend(scaled_beacons)
    candidates = [_gauss_newton(scaled_beacons, scaled_distances, seed)
                  for seed in seeds]
    best = min(candidates,
               key=lambda p: _residual_sum(scaled_beacons,
                                           scaled_distances, p))
    result = ((origin[0] + best[0] * span) * unit,
              (origin[1] + best[1] * span) * unit)
    if not (math.isfinite(result[0]) and math.isfinite(result[1])):
        raise ValueError("trilateration produced a non-finite position")
    return result


def _residual_sum(beacons: list[tuple[float, float]],
                  distances: list[float],
                  point: tuple[float, float]) -> float:
    """Sum of squared distance residuals at ``point``."""
    return sum((math.hypot(point[0] - xi, point[1] - yi) - di) ** 2
               for (xi, yi), di in zip(beacons, distances))


def _gauss_newton(beacons: list[tuple[float, float]],
                  distances: list[float],
                  start: tuple[float, float],
                  iterations: int = 10) -> tuple[float, float]:
    """Refine ``start`` by minimising sum((|p - bi| - di)^2)."""
    x, y = start
    for _ in range(iterations):
        ata_00 = ata_01 = ata_11 = 0.0
        atb_0 = atb_1 = 0.0
        for (xi, yi), di in zip(beacons, distances):
            ri = math.hypot(x - xi, y - yi)
            if ri < 1e-9:
                continue
            residual = ri - di
            jx, jy = (x - xi) / ri, (y - yi) / ri
            ata_00 += jx * jx
            ata_01 += jx * jy
            ata_11 += jy * jy
            atb_0 += jx * residual
            atb_1 += jy * residual
        det = ata_00 * ata_11 - ata_01 * ata_01
        if abs(det) < 1e-12:
            break
        dx = -(atb_0 * ata_11 - atb_1 * ata_01) / det
        dy = -(ata_00 * atb_1 - ata_01 * atb_0) / det
        x += dx
        y += dy
        if abs(dx) + abs(dy) < 1e-9:
            break
    if not (math.isfinite(x) and math.isfinite(y)):
        return start
    return (x, y)
