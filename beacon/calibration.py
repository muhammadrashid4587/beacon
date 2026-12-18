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


class _Unfittable(ValueError):
    """Samples are valid but cannot determine a fit (too few
    distinct distances, or RSSI not decreasing). calibrate_survey
    leaves such a beacon unchanged; invalid input raises plain
    ValueError and is never swallowed."""


def fit_path_loss(samples: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit (rssi_at_1m, path_loss_exponent) to (distance_m, rssi_dbm) pairs.

    Ordinary least squares on RSSI against log10(distance). Returns
    ``(rssi_at_1m, n)``. Raises ValueError when the samples cannot
    determine a fit: fewer than two samples, fewer than two distinct
    distances, or RSSI that does not decrease with distance (which
    would give a non-positive path-loss exponent).

    Every sample is validated whole first (v0.131.0): a nan or
    inf distance/RSSI used to fit to ``(nan, nan)`` constants, a
    bool distance fitted as 1 m, and strings/non-pairs crashed
    with TypeError instead of raising ValueError.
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
        if distance_m <= 0:
            raise ValueError("distance must be positive")
        checked.append((distance_m, rssi_dbm))
    if len(checked) < 2:
        raise _Unfittable("calibration needs at least 2 samples")
    xs = [math.log10(distance_m) for distance_m, _ in checked]
    ys = [rssi_dbm for _, rssi_dbm in checked]
    if len(set(xs)) < MIN_DISTINCT_DISTANCES:
        raise _Unfittable(
            "calibration needs at least 2 distinct distances")

    n_samples = len(xs)
    mean_x = sum(xs) / n_samples
    mean_y = sum(ys) / n_samples
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if sxx == 0:
        raise _Unfittable(
            "calibration needs at least 2 distinct distances")
    slope = sxy / sxx
    if slope >= 0:
        raise _Unfittable(
            "RSSI does not decrease with distance in these samples; "
            "cannot fit a path-loss exponent"
        )
    intercept = mean_y - slope * mean_x
    exponent = -slope / 10.0
    if not (math.isfinite(intercept) and math.isfinite(exponent)):
        raise ValueError(
            "calibration samples overflow the fit: "
            f"rssi_at_1m={intercept!r}, exponent={exponent!r}")
    return intercept, exponent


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
    beacon silently uncalibrated.
    """
    if not isinstance(beacon, Beacon):
        raise ValueError(f"not a Beacon: {beacon!r}")
    if not isinstance(samples, (list, tuple)):
        raise ValueError(
            f"samples must be a list of ((x, y), rssi_dbm) pairs: "
            f"got {samples!r}")
    distances = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            raise ValueError(
                f"sample {index} must be a ((x, y), rssi_dbm) "
                f"pair: got {sample!r}")
        position, rssi = sample
        x, y = _check_point(position, f"sample {index} position")
        _check_finite_number(rssi, f"sample {index} rssi_dbm")
        distances.append(
            (max(math.hypot(x - beacon.x, y - beacon.y),
                 MIN_DISTANCE_M), rssi))
    rssi_at_1m, exponent = fit_path_loss(distances)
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
