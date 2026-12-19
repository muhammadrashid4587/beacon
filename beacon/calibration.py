"""Per-beacon calibration from a walked survey.

The positioning engine is only as accurate as its path-loss model:
each beacon needs its own ``rssi_at_1m`` and path-loss exponent ``n``
fitted to the real space (walls, people, metal beds all shift RSSI).
This module fits those two constants from survey data — a walk
through the space with known positions and the RSSI observed from
each beacon at each stop.

The model is linear in ``log10(d)``:

    RSSI(d) = rssi_at_1m - 10 * n * log10(d)

so fitting is ordinary least squares on ``x = log10(d)``:
``RSSI = a + b*x`` with ``a = rssi_at_1m`` and ``n = -b / 10``.
Pure standard library, no dependencies.

Typical use: walk the survey path once, record the RSSI seen from
each beacon at each known stop (the simulator produces steps in
exactly this shape), then calibrate:

    from beacon import calibrate_survey

    calibrated = calibrate_survey(beacons, survey_steps)
    engine = PositioningEngine(calibrated)
"""

import dataclasses
import math

from .beacon import Beacon
from .fingerprint import _check_beacons, _check_point, _check_steps
from .rssi import MIN_DISTANCE_M, _check_finite_number

MIN_DISTINCT_DISTANCES = 2

# --- fit_path_loss / calibrate_beacon input audit (v0.151.0) --
# The samples were validated in v0.131.0, but the fit arithmetic
# still ran unscaled on trust: a flat survey at a huge RSSI
# (1e308 dBm at both stops) overflowed the mean to inf, fitted
# slope nan, and raised a plain "overflow" ValueError — so
# calibrate_survey crashed instead of leaving that beacon
# unchanged as it does for any other non-decreasing RSSI — a
# representable huge fit ((1 m, 1e308), (10 m, -1e308) ->
# rssi_at_1m 1e308, exponent 2e307) was rejected the same way,
# a negative distance was reported before a later nan sample
# was even looked at, and calibrate_beacon leaked an inf
# distance when finite positions on opposite sides of the
# float range overflowed their difference, though the
# log-distance the fit actually needs is ~308.5. The fit now
# validates every sample whole before any sign check, runs
# the least squares on RSSI scaled by a power of two (and
# log-distances centred on the first sample), and
# calibrate_beacon derives an overflowing distance in
# log space, so representable extremes fit, a flat or rising
# RSSI is unfittable at any magnitude, and only a genuinely
# unrepresentable constant raises plain ValueError.


class _Unfittable(ValueError):
    """Samples are valid but cannot determine a fit (too few
    distinct distances, or RSSI not decreasing). calibrate_survey
    leaves such a beacon unchanged; invalid input raises plain
    ValueError and is never swallowed."""


def _fit_log_distances(xs, ys):
    """Least-squares (rssi_at_1m, exponent) for RSSI ``ys``
    against log10-distance ``xs``, scaled so extreme finite
    RSSI cannot overflow the means: ``ys`` are scaled by a
    power of two (exact) before centring, and ``xs`` are
    centred on the first sample so a clustered layout keeps
    its small differences. A non-decreasing RSSI is
    ``_Unfittable`` at any magnitude; a constant past the
    float range is a plain ValueError."""
    if len(xs) < 2:
        raise _Unfittable("calibration needs at least 2 samples")
    if len(set(xs)) < MIN_DISTINCT_DISTANCES:
        raise _Unfittable(
            "calibration needs at least 2 distinct distances")
    scale = max(abs(y) for y in ys)
    _, exponent_of_two = math.frexp(scale) if scale else (0.0, 0)
    scaled_ys = [math.ldexp(y, -exponent_of_two) for y in ys]
    dxs = [x - xs[0] for x in xs]
    n_samples = len(xs)
    mean_dx = sum(dxs) / n_samples
    mean_y = sum(scaled_ys) / n_samples
    sxx = sum((dx - mean_dx) ** 2 for dx in dxs)
    sxy = sum((dx - mean_dx) * (y - mean_y)
              for dx, y in zip(dxs, scaled_ys))
    if sxx == 0:
        raise _Unfittable(
            "calibration needs at least 2 distinct distances")
    slope = sxy / sxx  # in scaled-RSSI units
    if not slope < 0:
        raise _Unfittable(
            "RSSI does not decrease with distance in these samples; "
            "cannot fit a path-loss exponent"
        )
    try:
        exponent = math.ldexp(-slope / 10.0, exponent_of_two)
        intercept = math.ldexp(
            mean_y - slope * (xs[0] + mean_dx), exponent_of_two)
    except OverflowError:
        raise ValueError(
            "calibration samples overflow the fit: the fitted "
            "rssi_at_1m or path-loss exponent is not "
            "representable") from None
    if exponent == 0.0:
        # The decrease is real but below the smallest
        # subnormal exponent: no positive exponent can be
        # stored, so this is unfittable, not a 0.0 exponent
        # Beacon would reject.
        raise _Unfittable(
            "RSSI does not decrease with distance in these samples; "
            "cannot fit a path-loss exponent"
        )
    if not (math.isfinite(intercept) and math.isfinite(exponent)):
        raise ValueError(
            "calibration samples overflow the fit: "
            f"rssi_at_1m={intercept!r}, exponent={exponent!r}")
    return intercept, exponent


def fit_path_loss(samples: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit (rssi_at_1m, path_loss_exponent) to (distance_m, rssi_dbm) pairs.

    Ordinary least squares on RSSI against log10(distance). Returns
    ``(rssi_at_1m, n)``. Raises ValueError when the samples cannot
    determine a fit: fewer than two samples, fewer than two distinct
    distances, or RSSI that does not decrease with distance (which
    would give a non-positive path-loss exponent).

    Every sample is validated whole first (v0.131.0, sign checks
    deferred past the whole list in v0.151.0): a nan or inf
    distance/RSSI used to fit to ``(nan, nan)`` constants, a bool
    distance fitted as 1 m, and strings/non-pairs crashed with
    TypeError instead of raising ValueError. The fit itself runs
    scaled (v0.151.0), so a flat huge RSSI is unfittable rather
    than an overflow and a representable huge fit is returned.
    """
    if not isinstance(samples, (list, tuple)):
        raise ValueError(
            f"samples must be a list of (distance_m, rssi_dbm) "
            f"pairs: got {samples!r}")
    checked = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            raise ValueError(
                f"sample {index} must be a (distance_m, rssi_dbm) "
                f"pair: got {sample!r}")
        distance_m, rssi_dbm = sample
        _check_finite_number(distance_m, f"sample {index} distance_m")
        _check_finite_number(rssi_dbm, f"sample {index} rssi_dbm")
        checked.append((float(distance_m), float(rssi_dbm)))
    for index, (distance_m, _) in enumerate(checked):
        if distance_m <= 0:
            raise ValueError(
                f"distance must be positive: sample {index} "
                f"distance_m={distance_m!r}")
    return _fit_log_distances(
        [math.log10(distance_m) for distance_m, _ in checked],
        [rssi_dbm for _, rssi_dbm in checked])


def _log10_distance(beacon: Beacon, x: float, y: float) -> float:
    """log10 of the distance from ``beacon`` to ``(x, y)``,
    clamped at ``MIN_DISTANCE_M``. Finite positions on
    opposite sides of the float range overflow their
    difference to inf; their log-distance is still small
    (~308.5), so that case is derived from coordinates
    scaled by a power of two instead of leaking an inf
    distance into the fit (v0.151.0)."""
    distance = math.hypot(x - beacon.x, y - beacon.y)
    if math.isfinite(distance):
        return math.log10(max(distance, MIN_DISTANCE_M))
    coords = (x, float(beacon.x), y, float(beacon.y))
    _, exponent_of_two = math.frexp(max(abs(c) for c in coords))
    sx, sbx, sy, sby = (math.ldexp(c, -exponent_of_two)
                        for c in coords)
    scaled = math.hypot(sx - sbx, sy - sby)
    return max(math.log10(scaled)
               + exponent_of_two * math.log10(2.0),
               math.log10(MIN_DISTANCE_M))


def calibrate_beacon(beacon: Beacon,
                     samples: list[tuple[tuple[float, float], float]]
                     ) -> Beacon:
    """Return a new beacon with path-loss constants fitted to a survey.

    ``samples`` is a list of ``((x, y), rssi_dbm)`` pairs: the known
    position the RSSI was observed from, and the observed RSSI. The
    original beacon is unchanged (it is a frozen dataclass).

    Validated whole first (v0.131.0): a nan position or RSSI used
    to fit ``(nan, nan)`` constants onto the returned beacon. A
    sample taken at the beacon's own position is fitted at the
    model's minimum distance (``MIN_DISTANCE_M``, the same clamp
    ``distance_to_rssi`` applies) instead of failing the fit —
    through ``calibrate_survey`` that one stop used to leave the
    beacon silently uncalibrated. A sample so far away that the
    distance itself overflows the float range is fitted from
    its log-distance (v0.151.0) instead of failing on an inf
    distance the caller never supplied.
    """
    if not isinstance(beacon, Beacon):
        raise ValueError(f"not a Beacon: {beacon!r}")
    if not isinstance(samples, (list, tuple)):
        raise ValueError(
            f"samples must be a list of ((x, y), rssi_dbm) pairs: "
            f"got {samples!r}")
    checked = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            raise ValueError(
                f"sample {index} must be a ((x, y), rssi_dbm) "
                f"pair: got {sample!r}")
        position, rssi = sample
        x, y = _check_point(position, f"sample {index} position")
        _check_finite_number(rssi, f"sample {index} rssi_dbm")
        checked.append((float(x), float(y), float(rssi)))
    rssi_at_1m, exponent = _fit_log_distances(
        [_log10_distance(beacon, x, y) for x, y, _ in checked],
        [rssi for _, _, rssi in checked])
    return dataclasses.replace(beacon, rssi_at_1m=rssi_at_1m,
                               path_loss_exponent=exponent)


def calibrate_survey(beacons: list[Beacon],
                     steps: list[dict]) -> list[Beacon]:
    """Calibrate every beacon from a walked survey.

    ``steps`` is a list of ``{"true": (x, y), "rssi": {id: rssi}}``
    dicts — exactly the shape ``simulate_walk`` returns, so a
    simulated survey doubles as a test of the fit. A beacon with too
    little survey data (fewer than two distinct distances), or
    whose RSSI does not decrease with distance, is left unchanged
    rather than failing the whole survey.

    The whole survey is validated before any beacon is fitted
    (v0.131.0): an unknown beacon id was silently ignored, a nan
    position or RSSI fitted ``(nan, nan)`` constants, a
    multi-floor step silently left every beacon unchanged (the
    3-tuple unpack crashed inside the fit and was swallowed as
    "too little data"), and duplicate beacon ids shared one
    sample list. Invalid input now raises ValueError; only a
    genuinely unfittable beacon is left unchanged.
    """
    beacons = _check_beacons(beacons)
    _, checked = _check_steps(
        steps, [b.id for b in beacons], dimension=2)
    by_id: dict[str, list[tuple[tuple[float, float], float]]] = {
        b.id: [] for b in beacons
    }
    for position, rssi in checked:
        for beacon_id, value in rssi.items():
            by_id[beacon_id].append((position, value))
    calibrated = []
    for beacon in beacons:
        try:
            calibrated.append(calibrate_beacon(beacon, by_id[beacon.id]))
        except _Unfittable:
            calibrated.append(beacon)
    return calibrated
