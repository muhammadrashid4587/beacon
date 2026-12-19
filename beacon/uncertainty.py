"""Position uncertainty: a confidence ellipse for a trilateration estimate.

A trilateration result is only half the answer: a ward dashboard also
needs to know how much to trust it. A device heard by four beacons
spread around it is pinned down tightly; the same device heard by
three beacons clustered on one wall is well located along the wall
and barely located across it. This module turns that geometry into a
95% confidence ellipse around the estimate.

Derivation. The estimate minimises the squared distance residuals,
so near the solution the position error is approximately linear in
the distance errors, with Jacobian rows equal to the unit vectors
from each beacon to the estimate. Each distance comes from an RSSI
reading through the log-distance model, so an RSSI noise of
``sigma_rssi_db`` dB becomes a distance noise of

    sigma_d = sigma_rssi_db * d * ln(10) / (10 * n)

per beacon (``d`` is that beacon's estimated distance, ``n`` its
path-loss exponent — a steeper exponent means the same RSSI noise
moves the distance less). Weighting each Jacobian row by
``1 / sigma_d`` gives the weighted least-squares covariance
``C = (J^T W J)^-1``; its eigenvalues are the variances along the
ellipse axes, scaled by the 95% chi-square quantile for 2 degrees
of freedom (5.991), and the major axis points along the eigenvector
of the larger eigenvalue.

The ellipse describes one raw trilateration, not a filtered track:
it is the uncertainty of the geometry and the RSSI noise at this
step. A Kalman-filtered position has its own (smaller) covariance
that shrinks as the filter accumulates steps; the
Rauch-Tung-Striebel smoother's posterior covariance becomes its
95% ellipse through :func:`ellipse_from_covariance`, so a
smoothed track carries its own per-step ellipse too.
"""

import math
from dataclasses import dataclass

# 95% chi-square quantile, 2 degrees of freedom: a point drawn from
# the estimated 2-D Gaussian lands inside the scaled ellipse with
# probability 0.95.
_CHI2_95_2DOF = 5.991


# --- Uncertainty/ellipse helpers input audit (v0.148.0) ---------
# The filter positions were audited in v0.146.0/v0.147.0, but the
# ellipse helpers still took their inputs on trust.
# ``PositionUncertainty`` validated nothing: a bool axis read as
# 1.0, a nan axis produced a nan covariance and rms sigma, an inf
# axis an inf/nan covariance, a zero axis crashed ``contains``
# with ZeroDivisionError, a negative one contained points anyway
# (the axis is squared), a semi-minor above the semi-major rode
# through contradicting the names (the track export already
# rejects that triple), and a string/None/huge-int field crashed
# the helpers with TypeError/OverflowError — while
# ``ellipse_rms_sigma`` never looked at the angle at all, so a
# nan/inf/string angle passed. The helpers took a non-ellipse on
# trust too (AttributeError), and ``contains`` a bool/nan/inf
# point read as inside/outside and a three-tuple centre was read
# by its first two entries. ``ellipse_from_covariance`` crashed
# with TypeError on a scalar/None/string-entry covariance and
# OverflowError on a huge-int or huge near-singular one, read a
# bool diagonal as a variance, and returned inf axes for a huge
# diagonal covariance whose axes are perfectly representable.
# ``estimate_uncertainty`` crashed with TypeError/IndexError/
# OverflowError on None/string/scalar beacons, positions,
# distances and exponents, read bool coordinates/distances/
# exponents/sigma as 1, silently dropped a negative, zero or inf
# distance (an inf one still counted toward the three-beacon
# minimum while contributing nothing), misreported a nan
# beacon/position/distance/exponent and an inf exponent as a
# degenerate geometry or too few beacons, and its absolute
# determinant threshold was scale-dependent: a large but finite
# ``sigma_rssi_db`` (1e6) read as degenerate geometry, as did
# tiny distances, because the unnormalised weights under- or
# overflowed. Every helper now validates its whole input first
# and raises ValueError — including fields the outcome never
# reads, like the angle in the rms sigma — the covariance
# eigen-decomposition and the trilateration weights are computed
# scaled, so huge/tiny covariances, sigmas, distances and
# exponents give their representable ellipse instead of inf,
# nan or a degenerate misreport, while int/tuple inputs, a zero
# distance at a beacon, equal axes, any finite angle and a tiny
# positive axis still work.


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


def _positive_float(value, label: str) -> float:
    """One finite positive number, returned as a float."""
    try:
        checked = _finite_float(value, label)
    except ValueError:
        raise ValueError(
            f"{label} must be positive and finite: "
            f"got {value!r}") from None
    if checked <= 0.0:
        raise ValueError(
            f"{label} must be positive and finite: got {value!r}")
    return checked


def _check_pair(value, label: str) -> tuple[float, float]:
    """One (x, y) pair of finite numbers, returned as floats."""
    if (not isinstance(value, (list, tuple))
            or len(value) != 2):
        raise ValueError(
            f"{label} must be an (x, y) pair of finite "
            f"numbers: got {value!r}")
    return (_finite_float(value[0], label),
            _finite_float(value[1], label))


def _check_ellipse_fields(semi_major, semi_minor,
                          angle_deg) -> tuple[float, float, float]:
    """One ellipse triple whole: positive finite axes with the
    semi-minor no larger than the semi-major, and a finite angle
    (any finite angle — the ellipse is periodic in it)."""
    major = _positive_float(semi_major, "semi_major")
    minor = _positive_float(semi_minor, "semi_minor")
    angle = _finite_float(angle_deg, "angle_deg")
    if minor > major:
        raise ValueError(
            f"semi_minor ({semi_minor!r}) cannot exceed "
            f"semi_major ({semi_major!r})")
    return major, minor, angle


def _check_ellipse(ellipse) -> tuple[float, float, float]:
    """One ellipse whole, before any helper reads it — a
    non-ellipse, and an ellipse whose fields were forced past
    the constructor check, are both rejected."""
    if not isinstance(ellipse, PositionUncertainty):
        raise ValueError(
            f"ellipse must be a PositionUncertainty: "
            f"got {ellipse!r}")
    return _check_ellipse_fields(ellipse.semi_major,
                                 ellipse.semi_minor,
                                 ellipse.angle_deg)


@dataclass(frozen=True)
class PositionUncertainty:
    """A 95% confidence ellipse around a position estimate.

    ``semi_major`` / ``semi_minor`` are the ellipse half-axes in
    metres; ``angle_deg`` is the orientation of the semi-major axis
    in degrees from the +x axis. Ellipses this module produces
    carry the angle in (-90, 90]; a hand-built one may carry any
    finite angle, as the ellipse is periodic in it.

    Validated at construction (v0.148.0): the axes must be
    positive finite numbers with ``semi_minor`` no larger than
    ``semi_major``, and the angle a finite number, so a bad
    ellipse fails where it was made instead of producing a nan
    covariance or crashing a helper downstream.
    """

    semi_major: float
    semi_minor: float
    angle_deg: float

    def __post_init__(self):
        major, minor, angle = _check_ellipse_fields(
            self.semi_major, self.semi_minor, self.angle_deg)
        object.__setattr__(self, "semi_major", major)
        object.__setattr__(self, "semi_minor", minor)
        object.__setattr__(self, "angle_deg", angle)

    def contains(self, x: float, y: float,
                 centre: tuple[float, float]) -> bool:
        """True when ``(x, y)`` lies inside this ellipse centred at
        ``centre``. The point and centre are validated whole
        first (v0.148.0): each must be finite numbers, the centre
        an (x, y) pair."""
        major, minor, angle = _check_ellipse_fields(
            self.semi_major, self.semi_minor, self.angle_deg)
        px = _finite_float(x, "x")
        py = _finite_float(y, "y")
        cx, cy = _check_pair(centre, "centre")
        theta = math.radians(angle)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # Rotate into the ellipse's own axes, then check the
        # normalised distance against 1. The coordinates are
        # scaled by their largest magnitude first, so a point
        # and centre at opposite float extremes do not overflow
        # the subtraction into a wrong verdict.
        scale = max(abs(px), abs(py), abs(cx), abs(cy))
        if scale == 0.0:
            return True
        dx = px / scale - cx / scale
        dy = py / scale - cy / scale
        u = cos_t * dx + sin_t * dy
        v = -sin_t * dx + cos_t * dy
        term_u = 0.0 if u == 0.0 else u * (scale / major)
        term_v = 0.0 if v == 0.0 else v * (scale / minor)
        return math.hypot(term_u, term_v) <= 1.0


def ellipse_from_covariance(
        cov: list[list[float]]) -> PositionUncertainty:
    """95% confidence ellipse for a 2x2 position covariance.

    ``cov`` is the [[var_x, cov_xy], [cov_xy, var_y]] covariance
    of a position estimate — the Kalman filter's or the
    Rauch-Tung-Striebel smoother's posterior, for example. The
    eigenvalues are the variances along the ellipse axes, scaled
    by the 95% chi-square quantile for 2 degrees of freedom
    (5.991), and the major axis points along the eigenvector of
    the larger eigenvalue. Raises ValueError for a covariance
    that is not a symmetric 2x2 matrix of finite numbers, or one
    whose smaller eigenvalue is not positive — a degenerate
    covariance the ellipse cannot be drawn from. The
    eigen-decomposition is computed on the covariance scaled by
    its largest entry (v0.148.0), so a huge or tiny covariance
    gives its representable ellipse instead of inf axes or an
    overflow.
    """
    if (not isinstance(cov, (list, tuple)) or len(cov) != 2
            or any(not isinstance(row, (list, tuple))
                   or len(row) != 2 for row in cov)):
        raise ValueError(
            "covariance must be a symmetric 2x2 matrix: "
            f"got {cov!r}")
    entries = [[_finite_float(value, "covariance entry")
                for value in row] for row in cov]
    if entries[0][1] != entries[1][0]:
        raise ValueError(
            "covariance must be a symmetric 2x2 matrix: "
            f"got {cov!r}")
    c_00, c_01, c_11 = entries[0][0], entries[0][1], entries[1][1]
    scale_entry = max(abs(c_00), abs(c_01), abs(c_11))
    if scale_entry == 0.0:
        raise ValueError(
            "covariance is degenerate; uncertainty is not determined")
    s_00 = c_00 / scale_entry
    s_01 = c_01 / scale_entry
    s_11 = c_11 / scale_entry
    trace = s_00 + s_11
    disc = math.sqrt(max(0.0, (s_00 - s_11) ** 2 / 4.0 + s_01 ** 2))
    var_major = trace / 2.0 + disc
    var_minor = trace / 2.0 - disc
    if var_minor <= 0.0:
        raise ValueError(
            "covariance is degenerate; uncertainty is not determined")
    scale = math.sqrt(_CHI2_95_2DOF) * math.sqrt(scale_entry)
    semi_major = scale * math.sqrt(var_major)
    semi_minor = scale * math.sqrt(var_minor)
    # Orientation of the major axis: the eigenvector of the larger
    # eigenvalue, from atan2(2*c_01, c_00 - c_11) / 2 — read off
    # the scaled entries, which point the same way.
    angle_deg = 0.5 * math.degrees(
        math.atan2(2.0 * s_01, s_00 - s_11))
    return PositionUncertainty(semi_major=semi_major,
                               semi_minor=semi_minor,
                               angle_deg=angle_deg)


def ellipse_covariance(ellipse: PositionUncertainty
                         ) -> list[list[float]]:
    """The 2x2 covariance behind a 95% confidence ellipse.

    The inverse of :func:`ellipse_from_covariance`: the ellipse
    is the 95% interval of a 2-D Gaussian, so each axis's
    variance is ``(semi_axis / sqrt(5.991)) ** 2``, and the
    covariance is that diagonal matrix rotated by the ellipse's
    angle. A Kalman filter fed this covariance as its
    measurement noise trusts the step more along its strong
    axis than its weak one — the anisotropic smoother (see
    :func:`beacon.filter.KalmanFilter.update`). Raises
    ValueError for a non-ellipse or a bad ellipse triple
    (v0.148.0), or an ellipse so large its covariance is not
    representable as finite floats.
    """
    major, minor, angle = _check_ellipse(ellipse)
    theta = math.radians(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    try:
        var_major = (major / math.sqrt(_CHI2_95_2DOF)) ** 2
        var_minor = (minor / math.sqrt(_CHI2_95_2DOF)) ** 2
    except OverflowError:
        raise ValueError(
            "ellipse covariance is too large to represent: "
            f"got {ellipse!r}") from None
    cov = [[cos_t * cos_t * var_major + sin_t * sin_t * var_minor,
            cos_t * sin_t * (var_major - var_minor)],
           [cos_t * sin_t * (var_major - var_minor),
            sin_t * sin_t * var_major + cos_t * cos_t * var_minor]]
    if not all(math.isfinite(value) for row in cov for value in row):
        raise ValueError(
            "ellipse covariance is too large to represent: "
            f"got {ellipse!r}")
    return cov


def ellipse_rms_sigma(ellipse: PositionUncertainty) -> float:
    """The isotropic noise matching an ellipse's covariance, in
    metres: the root-mean-square of the standard deviations
    along the ellipse's axes.

    The ellipse is the 95% interval of a 2-D Gaussian, so each
    axis's variance is ``(semi_axis / sqrt(5.991)) ** 2``; the
    RMS of the two is the single standard deviation whose
    isotropic covariance has the same average variance as the
    ellipse's. It is geometry-dependent — a step located by
    beacons clustered on one side has a stretched ellipse and
    so a larger sigma than a step pinned down from all sides —
    which is what makes it the smoother's per-step noise (see
    :func:`beacon.export.smooth_track_rows`): the filter trusts
    each step as much as that step's own geometry earned, not
    as much as the walk's average. On the default demo walk it
    averages about 2.0 m (1.1–3.7 m per step), so the per-step
    noise is calibrated to the same measured error the scalar
    2 m was — it varies the noise per step instead of changing
    its average. Raises ValueError for a non-ellipse or a bad
    ellipse triple (v0.148.0) — the angle included, even though
    the sigma does not read it.
    """
    major, minor, _angle = _check_ellipse(ellipse)
    # hypot scaled by the major axis, so squaring a huge axis
    # does not overflow a sigma that is itself representable.
    return (major * math.hypot(1.0, minor / major)
            / math.sqrt(2.0 * _CHI2_95_2DOF))


def estimate_uncertainty(beacons: list[tuple[float, float]],
                         position: tuple[float, float],
                         distances: list[float],
                         path_loss_exponents: list[float] | None = None,
                         sigma_rssi_db: float = 2.0
                         ) -> PositionUncertainty:
    """95% confidence ellipse for a trilateration at ``position``.

    ``beacons`` are the (x, y) beacon positions and ``distances``
    their estimated distances to the device, in the same order.
    ``path_loss_exponents`` gives each beacon's exponent (default
    2.0 for all); ``sigma_rssi_db`` is the assumed RSSI noise
    standard deviation in dB (default 2.0, matching the simulator's
    default noise). Raises ValueError for fewer than three beacons
    or for a geometry whose covariance is singular (collinear
    beacons, or the estimate sitting exactly on a beacon).

    The whole input is validated first (v0.148.0): the beacon
    positions and ``position`` must be (x, y) pairs of finite
    numbers, the distances finite and non-negative, the exponents
    and ``sigma_rssi_db`` positive and finite — so a bad input is
    named as itself instead of crashing, reading as 1, silently
    dropping a beacon, or being misreported as a degenerate
    geometry. A zero distance, like an estimate sitting on a
    beacon, contributes no row: its distance noise is zero and
    its Jacobian row undefined, so that beacon cannot speak to
    the ellipse. The weights are normalised before the normal
    matrix is built, so a huge or tiny sigma, distance or
    exponent scales the ellipse instead of under- or overflowing
    the determinant into a degenerate misreport.
    """
    if not isinstance(beacons, (list, tuple)):
        raise ValueError(
            f"beacons must be a list of (x, y) pairs: "
            f"got {beacons!r}")
    if not isinstance(distances, (list, tuple)):
        raise ValueError(
            f"distances must be a list of finite non-negative "
            f"numbers: got {distances!r}")
    if (path_loss_exponents is not None
            and not isinstance(path_loss_exponents, (list, tuple))):
        raise ValueError(
            f"path_loss_exponents must be a list of positive "
            f"finite numbers: got {path_loss_exponents!r}")
    # Every element whole, before lengths are compared, so a bad
    # element is named even behind a length mismatch.
    checked_beacons = [_check_pair(beacon, "beacon position")
                       for beacon in beacons]
    checked_position = _check_pair(position, "position")
    checked_distances = []
    for distance in distances:
        checked = _finite_float(distance, "distance")
        if checked < 0.0:
            raise ValueError(
                f"distance must be non-negative and finite: "
                f"got {distance!r}")
        checked_distances.append(checked)
    checked_exponents = None
    if path_loss_exponents is not None:
        checked_exponents = [
            _positive_float(exponent, "path_loss_exponent")
            for exponent in path_loss_exponents]
    sigma = _positive_float(sigma_rssi_db, "sigma_rssi_db")
    if len(checked_beacons) != len(checked_distances):
        raise ValueError("beacons and distances must have the same length")
    if len(checked_beacons) < 3:
        raise ValueError("uncertainty needs at least 3 beacons")
    exponents = (checked_exponents if checked_exponents is not None
                 else [2.0] * len(checked_beacons))
    if len(exponents) != len(checked_beacons):
        raise ValueError(
            "path_loss_exponents must match beacons in length")

    # Weighted normal matrix J^T W J, built from the unit vectors
    # from each beacon to the estimate. A row's weight is
    # 1 / sigma_d, proportional to n / d with a factor common to
    # every row; the rows are normalised by the largest n / d
    # (in log space, so the ratio itself cannot over- or
    # underflow) and the common factor is folded back into the
    # ellipse axes at the end, which keeps the normal matrix and
    # its determinant at a scale where degeneracy is a property
    # of the geometry, not of the units.
    px, py = checked_position
    rows = []
    for (bx, by), d, n in zip(checked_beacons, checked_distances,
                              exponents):
        # The beacon-to-estimate offset, scaled by its largest
        # coordinate so opposite float extremes cannot overflow
        # the subtraction.
        coord_scale = max(abs(px), abs(py), abs(bx), abs(by))
        if coord_scale == 0.0:
            continue
        dx = px / coord_scale - bx / coord_scale
        dy = py / coord_scale - by / coord_scale
        r_scaled = math.hypot(dx, dy)
        if (r_scaled == 0.0
                or math.log(r_scaled) + math.log(coord_scale)
                < math.log(1e-9)):
            # The estimate sits on this beacon: the Jacobian row
            # is undefined, so this beacon cannot contribute.
            continue
        if d == 0.0:
            # A zero estimated distance has zero distance noise;
            # like the on-beacon row, it cannot contribute.
            continue
        rows.append((dx / r_scaled, dy / r_scaled,
                     math.log(n) - math.log(d)))
    if len(rows) < 3:
        raise ValueError(
            "uncertainty needs at least 3 beacons away from the estimate")
    max_log_weight = max(log_weight for _jx, _jy, log_weight in rows)
    jtwj_00 = jtwj_01 = jtwj_11 = 0.0
    for jx, jy, log_weight in rows:
        w = math.exp(log_weight - max_log_weight)
        jtwj_00 += w * w * jx * jx
        jtwj_01 += w * w * jx * jy
        jtwj_11 += w * w * jy * jy
    det = jtwj_00 * jtwj_11 - jtwj_01 * jtwj_01
    # Degeneracy read relative to the normal matrix's own scale:
    # an absolute threshold misreported a large sigma or tiny
    # distances as degenerate geometry.
    if det <= 1e-12 * ((jtwj_00 + jtwj_11) / 2.0) ** 2:
        raise ValueError(
            "beacon geometry is degenerate; uncertainty is not determined")

    # Covariance of the normalised system, then its 95% ellipse —
    # the same eigen-decomposition a filter covariance uses —
    # with the common weight factor folded back into the axes:
    # semi-axis scales by sigma * ln(10) / (10 * max(n / d)),
    # computed in log space so the factor cannot over- or
    # underflow ahead of the axes it scales.
    try:
        normalised = ellipse_from_covariance(
            [[jtwj_11 / det, -jtwj_01 / det],
             [-jtwj_01 / det, jtwj_00 / det]])
    except ValueError:
        raise ValueError(
            "beacon geometry is degenerate; uncertainty is not "
            "determined") from None
    log_axis_scale = (math.log(sigma)
                      + math.log(math.log(10) / 10.0)
                      - max_log_weight)
    try:
        semi_major = math.exp(math.log(normalised.semi_major)
                              + log_axis_scale)
        semi_minor = math.exp(math.log(normalised.semi_minor)
                              + log_axis_scale)
    except OverflowError:
        raise ValueError(
            "beacon geometry is degenerate; uncertainty is not "
            "determined") from None
    if semi_major == 0.0 or semi_minor == 0.0:
        raise ValueError(
            "beacon geometry is degenerate; uncertainty is not "
            "determined")
    return PositionUncertainty(semi_major=semi_major,
                               semi_minor=semi_minor,
                               angle_deg=normalised.angle_deg)
