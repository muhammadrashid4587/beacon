"""Smoothing filters for position estimates.

RSSI is noisy, so raw trilateration output jitters from step to step
even when the device is standing still. Two filters are provided:

- ``MovingAverageFilter``: a moving average over the last ``window``
  estimates. It trades a little lag for a much steadier position.
- ``KalmanFilter``: a constant-velocity Kalman filter. It models the
  device as moving at a steady velocity and weighs each new estimate
  against that prediction, so it tracks a walking device with less
  lag than the moving average and still smooths a stationary one.
  Its ``smooth`` method runs the Rauch-Tung-Striebel backward
  recursion over the recorded forward pass, revising each past
  position with the observations that came after it — for a
  recorded walk, where the future is already known.
"""

import math
import sys
from collections import deque

# Measured measurement noise for the smoother, in metres (standard
# deviation): on the default demo walk at 2 dB RSSI noise the live
# estimates err by about 2 m, so a filter that assumes the 1 m
# default understates the noise and its 95% ellipse is overconfident
# — only 20 of 40 true positions fell inside the smoothed ellipse
# on seed 7, against 33 of 40 inside the raw geometry ellipse.
# The smoothing path (see ``beacon.export.smooth_track_rows``)
# defaults to this measured value instead of the filter's 1 m
# default; the live filter keeps the 1 m default, since its
# positions carry no covariance-based ellipse of their own.
MEASURED_MEASUREMENT_NOISE_M = 2.0


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix product of two small dense matrices."""
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def _transpose(a: list[list[float]]) -> list[list[float]]:
    return [list(row) for row in zip(*a)]


def _matvec(a: list[list[float]], v: list[float]) -> list[float]:
    return [sum(row[k] * v[k] for k in range(len(v))) for row in a]


def _matinv(a: list[list[float]]) -> list[list[float]]:
    """Inverse of a small dense square matrix (Gauss-Jordan with
    partial pivoting). Raises ValueError on a singular matrix."""
    n = len(a)
    aug = [list(map(float, a[i])) + [1.0 if i == j else 0.0
                                     for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) == 0.0:
            raise ValueError("singular matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row != col and aug[row][col] != 0.0:
                factor = aug[row][col]
                aug[row] = [v - factor * w for v, w in
                            zip(aug[row], aug[col])]
    return [row[n:] for row in aug]


def _mat_sub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))]
            for i in range(len(a))]


def _symmetrise(cov: list[list[float]]) -> list[list[float]]:
    """A covariance averaged with its own transpose.

    A covariance is symmetric by definition, but the update
    arithmetic does not preserve that bit-for-bit: the short-form
    update ``(I - K H) P`` and the smoother's backward subtraction
    both drift off symmetry by rounding, and an asymmetric
    covariance feeds the next step a gain that is wrong in the
    last bits — and, with a strongly anisotropic measurement
    noise, wrong enough to drive the smoothed covariance
    degenerate (see :meth:`KalmanFilter.update`). Averaging
    with the transpose after each step keeps the stored
    covariances exactly symmetric at no cost to the maths.
    """
    n = len(cov)
    return [[0.5 * (cov[i][j] + cov[j][i]) for j in range(n)]
            for i in range(n)]


def _floor_position_block(cov: list[list[float]],
                          floor: float = 1e-6
                          ) -> tuple[list[list[float]], bool]:
    """Floor the 2x2 position block's eigenvalues at ``floor`` m^2.

    Returns the (possibly repaired) covariance and whether a
    repair happened. The Rauch-Tung-Striebel backward recursion
    subtracts one covariance from another, so floating-point
    rounding can leave the smoothed position block with a
    non-positive minor eigenvalue even when every forward
    covariance is positive definite — a degenerate covariance
    no ellipse can be drawn from. When that happens the block
    is rebuilt from its own eigen-decomposition with the minor
    variance raised to the floor (1 mm standard deviation), the
    smallest change that restores positive-definiteness, and
    the major variance raised to the floor too if it is smaller.
    A healthy block passes through untouched. On the demo walks
    the Joseph-form update and the symmetrisation below already
    keep every smoothed covariance healthy, so the floor never
    fires there — it is a backstop for other walks, not a
    correction to the numbers.
    """
    c_00, c_01, c_11 = cov[0][0], cov[0][1], cov[1][1]
    trace = c_00 + c_11
    disc = math.sqrt(max(0.0, (c_00 - c_11) ** 2 / 4.0 + c_01 ** 2))
    var_major = trace / 2.0 + disc
    var_minor = trace / 2.0 - disc
    if var_minor > 0.0:
        return cov, False
    var_minor = floor
    var_major = max(var_major, floor)
    angle = 0.5 * math.atan2(2.0 * c_01, c_00 - c_11)
    cos_t, sin_t = math.cos(angle), math.sin(angle)
    fixed = [list(row) for row in cov]
    fixed[0][0] = (cos_t * cos_t * var_major
                   + sin_t * sin_t * var_minor)
    fixed[0][1] = fixed[1][0] = cos_t * sin_t * (var_major - var_minor)
    fixed[1][1] = (sin_t * sin_t * var_major
                   + cos_t * cos_t * var_minor)
    return fixed, True


def _copy_state(state: list[float]) -> list[float]:
    return list(state)


def _copy_cov(cov: list[list[float]]) -> list[list[float]]:
    return [list(row) for row in cov]


# --- Filter constructor input audit (v0.143.0) -------------------
# Following the DriftMonitor audit (v0.142.0): the two filters
# every engine and smoothing path wraps still took their
# configuration on trust. A bool ``window`` read as a window of
# 1, a fractional, float, nan or inf one crashed inside the
# deque with TypeError, and a string/None one crashed comparing
# it; an int too large for a deque crashed with OverflowError.
# The Kalman noises were compared, not checked: a bool read as
# 1.0, a nan or inf ``process_noise``/``measurement_noise``
# passed the positivity comparison (nan compares False to
# everything) and constructed, then poisoned the second update
# to (nan, nan) — and every smoothed position after it — while
# a string/None one crashed with TypeError and an int too large
# to convert to float crashed with OverflowError building the
# noise matrices. Both constructors now validate the whole
# input first and raise ValueError before any state exists,
# while a window of 1, int noises and a tiny positive noise
# still construct and update.


def _check_window(window) -> None:
    """The moving-average window, before any history exists."""
    if (not isinstance(window, int)
            or isinstance(window, bool)
            or window < 1):
        raise ValueError(
            f"window must be an int of at least 1: got {window!r}")
    if window > sys.maxsize:
        raise ValueError(
            f"window is too large to hold: got {window!r}")


def _check_noise(value, label: str) -> None:
    """One Kalman noise variance: a finite positive number.

    An int is a legitimate variance, but one too large to
    convert to float is rejected here rather than crashing
    with OverflowError inside the noise matrices.
    """
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)):
        raise ValueError(
            f"{label} must be a finite positive number: "
            f"got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value <= 0:
        raise ValueError(
            f"{label} must be a finite positive number: "
            f"got {value!r}")


def _check_kalman_inputs(process_noise, measurement_noise) -> None:
    """Both Kalman noises whole, before any state exists, so a
    bad second noise cannot leave a half-built filter behind a
    good first one."""
    _check_noise(process_noise, "process_noise")
    _check_noise(measurement_noise, "measurement_noise")


# --- KalmanFilter.update per-step noise audit (v0.145.0) --------
# The constructor noises were audited in v0.143.0, but the
# per-step overrides in ``update`` were still compared, not
# checked: a bool ``measurement_noise`` read as 1.0, a nan or
# inf one passed the positivity comparison and poisoned the
# state, the history and every smoothed position after it to
# nan, a string/list one crashed with TypeError and an int too
# large to convert crashed with OverflowError. The covariance
# override was the same shape of hole: a bool or inf diagonal
# read as a variance (inf poisoning the track to nan), a
# string entry crashed in the determinant, a scalar covariance
# crashed on ``len()``, an int too large to convert crashed
# with OverflowError, a huge near-singular covariance
# overflowed squaring its off-diagonal, and a genuinely
# positive-definite tiny one ([[1e-200, 0], [0, 1e-200]]) was
# rejected because its determinant underflowed to 0.0. Both
# overrides are now validated whole — including the one that
# loses when both are given — before any state or history is
# touched, so a rejected step leaves the filter exactly as it
# was, while an int or tiny scalar noise, a tuple covariance
# with int entries and a tiny diagonal covariance still update.


def _check_measurement_covariance(covariance) -> list[list[float]]:
    """One per-step measurement covariance, whole: a symmetric
    positive-definite 2x2 matrix of finite numbers, returned
    as floats. Positive-definiteness is read as a correlation
    magnitude below 1 rather than a raw determinant, so a tiny
    covariance is not rejected by determinant underflow and a
    huge near-singular one is not crashed by overflow."""
    if (not isinstance(covariance, (list, tuple))
            or len(covariance) != 2
            or any(not isinstance(row, (list, tuple))
                   or len(row) != 2 for row in covariance)):
        raise ValueError(
            "measurement_covariance must be a symmetric "
            f"2x2 matrix: got {covariance!r}")
    entries = []
    for row in covariance:
        checked_row = []
        for value in row:
            if (not isinstance(value, (int, float))
                    or isinstance(value, bool)):
                raise ValueError(
                    "measurement_covariance entries must be "
                    f"finite numbers: got {value!r}")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(
                    "measurement_covariance entries must be "
                    f"finite numbers: got {value!r}")
            checked_row.append(float(value))
        entries.append(checked_row)
    if entries[0][1] != entries[1][0]:
        raise ValueError(
            "measurement_covariance must be a symmetric "
            f"2x2 matrix: got {covariance!r}")
    if (entries[0][0] <= 0.0 or entries[1][1] <= 0.0
            or abs(entries[0][1] / math.sqrt(entries[0][0])
                   / math.sqrt(entries[1][1])) >= 1.0):
        raise ValueError(
            "measurement_covariance must be positive "
            f"definite: got {covariance!r}")
    return entries


def _check_step_noise(measurement_noise,
                      measurement_covariance) -> list[list[float]] | None:
    """The per-step noise override whole, before any state or
    history is touched: both overrides are validated even
    when both are given (so the error names the one that is
    actually bad), then the both-given conflict is raised.
    Returns this step's R matrix, or None for the
    constructor's."""
    step_r = None
    if measurement_noise is not None:
        _check_noise(measurement_noise, "measurement_noise")
        step_r = [[float(measurement_noise), 0.0],
                  [0.0, float(measurement_noise)]]
    if measurement_covariance is not None:
        covariance_r = _check_measurement_covariance(
            measurement_covariance)
        if step_r is not None:
            raise ValueError(
                "measurement_noise and measurement_covariance "
                "cannot both be given")
        step_r = covariance_r
    return step_r


# --- KalmanFilter.update position audit (v0.146.0) -------------
# The per-step noises were audited in v0.145.0, but the position
# they weight was still taken on trust: a string ``"ab"`` was
# stored as the state and returned as the first position, a
# three-tuple was returned whole while only its first two
# entries were tracked, a bool read as 1, a nan or inf
# coordinate poisoned the state, the history and every
# smoothed position after it, a None/scalar/dict crashed with
# TypeError/KeyError, a one-tuple with IndexError, a string
# coordinate crashed on the second update, and an int too
# large to convert crashed with OverflowError there too. The
# position is now validated whole — together with the noise
# overrides, before any state or history is touched — so a
# rejected step leaves the filter exactly as it was, while an
# int pair, a list pair, negative and tiny coordinates still
# update.


def _check_position(position) -> tuple[float, float]:
    """One measured position, whole: an (x, y) pair of finite
    numbers, returned as floats."""
    if (not isinstance(position, (list, tuple))
            or len(position) != 2):
        raise ValueError(
            "position must be an (x, y) pair of finite "
            f"numbers: got {position!r}")
    checked = []
    for value in position:
        if (not isinstance(value, (int, float))
                or isinstance(value, bool)):
            raise ValueError(
                "position must be an (x, y) pair of finite "
                f"numbers: got {position!r}")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(
                "position must be an (x, y) pair of finite "
                f"numbers: got {position!r}")
        checked.append(float(value))
    return (checked[0], checked[1])


# --- MovingAverageFilter.update position audit (v0.147.0) ------
# The Kalman position was audited in v0.146.0, but the moving
# average still appended its position before ever looking at
# it: a three-tuple was stored whole while only its first two
# entries were averaged, a bool read as 1, a nan or inf
# coordinate poisoned every average until it aged out of the
# window, and a string, None, scalar, dict or one-tuple crashed
# with TypeError/KeyError/IndexError *after* the append — so
# the bad entry stayed in the history, evicting a good one
# from a full window and crashing or poisoning every later
# update too — while an int too large to convert crashed with
# OverflowError the same way. The position is now validated
# whole, with the same check the Kalman update uses, before
# the history is touched, so a rejected step leaves the
# filter exactly as it was, while an int pair, a list pair,
# negative and tiny coordinates still update.


class MovingAverageFilter:
    """Moving average over the last ``window`` (x, y) estimates.

    The configuration is validated at construction (v0.143.0)
    and raises ValueError eagerly — ``window`` must be an int
    of at least 1 — so a bad window fails where it was made
    instead of reading as 1 or crashing inside the deque.
    Each position is validated whole before it enters the
    history (v0.147.0): it must be an (x, y) pair of finite
    numbers, so a rejected step leaves the history untouched
    instead of poisoning every average until it ages out.
    """

    def __init__(self, window: int = 5):
        _check_window(window)
        self.window = window
        self._history: deque[tuple[float, float]] = deque(maxlen=window)

    def update(self, position: tuple[float, float]) -> tuple[float, float]:
        """Feed a new estimate, return the smoothed position.

        The position must be an (x, y) pair of finite numbers;
        it is validated whole before the history is touched
        (v0.147.0), so a rejected step neither enters the
        window nor evicts a good entry from a full one.
        """
        position = _check_position(position)
        self._history.append(position)
        n = len(self._history)
        return (
            sum(p[0] for p in self._history) / n,
            sum(p[1] for p in self._history) / n,
        )

    def reset(self) -> None:
        """Forget all history (e.g. when tracking a new device)."""
        self._history.clear()


class KalmanFilter:
    """Constant-velocity Kalman filter over (x, y) estimates.

    State is ``(x, y, vx, vy)`` with one step per observation
    (``dt = 1``). The filter predicts the next position from the
    estimated velocity, then corrects with the new measurement. The
    first update initialises the state at the measurement with zero
    velocity, so it returns the measurement unchanged.

    ``process_noise`` is the variance of the (unknown) acceleration
    between steps: larger values trust the measurements more and
    follow turns faster, smaller values smooth more. ``measurement_noise``
    is the variance of the position estimates the filter is fed:
    the default 1.0 (a 1 m standard deviation) is tuned for a walking
    device with ~1 m measurement noise, but the live estimates on
    the demo walk err by about 2 m, so the smoothing path uses
    ``MEASURED_MEASUREMENT_NOISE_M`` (2 m, variance 4.0) instead —
    a filter that assumes less noise than the estimates really
    carry reports a tighter posterior than it has earned.
    ``update`` also takes a per-step ``measurement_noise`` that
    overrides this value for one update: the smoothing path
    feeds each step its own geometry-derived variance, so the
    filter trusts geometrically strong steps more than weak
    ones instead of one isotropic number for the whole walk.
    It also takes a per-step ``measurement_covariance`` — the
    full 2x2 measurement covariance, so a step can be trusted
    more along one axis than the other (the live confidence
    ellipse's own covariance, via
    :func:`beacon.uncertainty.ellipse_covariance`). The
    covariance update is the Joseph form, ``(I - K H) P (I - K
    H)^T + K R K^T``, and every stored covariance is
    symmetrised: the short form ``(I - K H) P`` lost symmetry
    and positive-definiteness in the last bits, and with a
    strongly anisotropic ``R`` that was enough to drive 33–37
    of 40 smoothed covariances degenerate on the demo walks
    (the v0.56.0 attempt, abandoned) — the Joseph form plus
    symmetrisation keeps all 40 healthy. The full anisotropic
    weighting still measures worse than the per-step isotropic
    noise on the demo walks (see the README), so the smoothing
    path does not default to it; the parameter is the stable
    mechanism, not the default.

    The configuration is validated whole at construction
    (v0.143.0) and raises ValueError eagerly — both noises must
    be finite positive numbers — so a bad noise fails where it
    was made instead of poisoning every update to nan.
    """

    # State-transition (constant velocity, dt = 1) and observation
    # (position only) matrices.
    _F = [[1.0, 0.0, 1.0, 0.0],
          [0.0, 1.0, 0.0, 1.0],
          [0.0, 0.0, 1.0, 0.0],
          [0.0, 0.0, 0.0, 1.0]]
    _H = [[1.0, 0.0, 0.0, 0.0],
          [0.0, 1.0, 0.0, 0.0]]

    def __init__(self, process_noise: float = 0.1,
                 measurement_noise: float = 1.0):
        _check_kalman_inputs(process_noise, measurement_noise)
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        # Discrete white-noise acceleration model, dt = 1.
        q = process_noise
        self._Q = [[q / 4, 0.0, q / 2, 0.0],
                   [0.0, q / 4, 0.0, q / 2],
                   [q / 2, 0.0, q, 0.0],
                   [0.0, q / 2, 0.0, q]]
        self._R = [[measurement_noise, 0.0],
                   [0.0, measurement_noise]]
        self._state: list[float] | None = None
        self._covariance: list[list[float]] | None = None
        # Forward-pass history for trajectory smoothing: one entry
        # per update, (predicted state, predicted covariance,
        # filtered state, filtered covariance). ``smooth`` runs the
        # Rauch-Tung-Striebel backward recursion over it.
        self._history: list[tuple[
            list[float], list[list[float]],
            list[float], list[list[float]]]] = []

    def update(self, position: tuple[float, float],
               measurement_noise: float | None = None,
               measurement_covariance: list[list[float]] | None = None
               ) -> tuple[float, float]:
        """Feed a new estimate, return the filtered position.

        ``measurement_noise`` is this step's measurement-noise
        variance, overriding the constructor's value for this
        update only — the smoother's per-step geometry noise
        (see :func:`beacon.uncertainty.ellipse_rms_sigma`):
        a step whose live estimate is geometrically weak is fed
        with a larger variance, so the filter leans harder on
        its velocity model there, and a geometrically strong
        step with a smaller one. It must be a finite positive
        number when given; the constructor's value is used
        when it is not.

        ``measurement_covariance`` is instead the full 2x2
        measurement covariance for this step — the live
        confidence ellipse's own covariance (see
        :func:`beacon.uncertainty.ellipse_covariance`) — so
        the filter can trust a step more along its strong axis
        than its weak one. It must be a symmetric
        positive-definite 2x2 matrix of finite numbers; it
        cannot be given together with ``measurement_noise``.
        A diagonal covariance with equal entries is exactly
        the scalar override with that variance.

        Both overrides are validated whole before any state
        or history is touched (v0.145.0), so a rejected step
        leaves the filter exactly as it was instead of
        poisoning it to nan. The position itself is validated
        the same way (v0.146.0): it must be an (x, y) pair of
        finite numbers.
        """
        position = _check_position(position)
        step_r = _check_step_noise(measurement_noise,
                                   measurement_covariance)
        if step_r is None:
            step_r = self._R
        if self._state is None:
            # First observation: start here, at rest, with a wide
            # velocity covariance so the filter can learn the speed.
            self._state = [position[0], position[1], 0.0, 0.0]
            self._covariance = [[1.0, 0.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0, 0.0],
                                [0.0, 0.0, 100.0, 0.0],
                                [0.0, 0.0, 0.0, 100.0]]
            self._history.append((_copy_state(self._state),
                                  _copy_cov(self._covariance),
                                  _copy_state(self._state),
                                  _copy_cov(self._covariance)))
            return position
        state = self._state
        cov = self._covariance
        # Predict.
        state = _matvec(self._F, state)
        cov = _matmul(_matmul(self._F, cov), _transpose(self._F))
        cov = [[cov[i][j] + self._Q[i][j] for j in range(4)]
               for i in range(4)]
        cov = _symmetrise(cov)
        predicted_state = _copy_state(state)
        predicted_cov = _copy_cov(cov)
        # Update: innovation, its covariance, Kalman gain.
        hx = _matvec(self._H, state)
        innovation = [position[0] - hx[0], position[1] - hx[1]]
        s = _matmul(_matmul(self._H, cov), _transpose(self._H))
        s = [[s[i][j] + step_r[i][j] for j in range(2)] for i in range(2)]
        det = s[0][0] * s[1][1] - s[0][1] * s[1][0]
        if det == 0.0:
            raise ValueError("singular innovation covariance")
        s_inv = [[s[1][1] / det, -s[0][1] / det],
                 [-s[1][0] / det, s[0][0] / det]]
        gain = _matmul(_matmul(cov, _transpose(self._H)), s_inv)
        state = [state[i] + gain[i][0] * innovation[0]
                 + gain[i][1] * innovation[1] for i in range(4)]
        # Joseph form: P = (I - K H) P_pred (I - K H)^T + K R K^T.
        # The short form (I - K H) P_pred is algebraically the
        # same update, but it is not symmetric by construction:
        # rounding drifts it off symmetry and, with a strongly
        # anisotropic R, off positive-definiteness too — the
        # v0.56.0 anisotropic attempt degenerated 33–37 of 40
        # smoothed covariances on the demo walks through exactly
        # this. The Joseph form keeps the covariance symmetric
        # and positive semi-definite by construction, and the
        # explicit symmetrisation keeps it exactly symmetric.
        kh = _matmul(gain, self._H)
        i_kh = [[(1.0 if i == j else 0.0) - kh[i][j] for j in range(4)]
                for i in range(4)]
        cov = _matmul(_matmul(i_kh, cov), _transpose(i_kh))
        krk = _matmul(_matmul(gain, step_r), _transpose(gain))
        cov = [[cov[i][j] + krk[i][j] for j in range(4)]
               for i in range(4)]
        cov = _symmetrise(cov)
        self._state = state
        self._covariance = cov
        self._history.append((predicted_state, predicted_cov,
                              _copy_state(state), _copy_cov(cov)))
        return (state[0], state[1])

    def smooth(self) -> list[tuple[float, float]]:
        """Rauch-Tung-Striebel smoothed positions for the recorded
        history: one (x, y) per update so far.

        The forward filter is causal — each estimate only uses
        observations up to that step, so it lags behind turns and
        keeps some jitter. The smoother revises every past estimate
        with the observations that came after it, so a recorded walk
        comes out steadier and closer to the true path. The last
        smoothed position is the last filtered one (nothing comes
        after it to revise it with). Returns [] when no updates
        have been fed yet.
        """
        return [(x, y) for x, y, _ in self.smooth_with_covariance()]

    def smooth_with_covariance(
            self) -> list[tuple[float, float, list[list[float]]]]:
        """Rauch-Tung-Striebel smoothed positions with their
        posterior covariances: one (x, y, 2x2 covariance) per
        update so far.

        The same backward recursion as :meth:`smooth`, keeping
        the smoothed covariance at each step alongside the
        smoothed position — the covariance the smoother's own
        posterior gives the revised position, so a smoothed track
        can carry its own 95% ellipse (see
        :func:`beacon.uncertainty.ellipse_from_covariance`)
        instead of reusing the live estimate's. The covariance
        is the 2x2 position block of the smoothed 4x4 state
        covariance. Returns [] when no updates have been fed
        yet.

        Each smoothed covariance is symmetrised, and its
        position block's eigenvalues are floored at a small
        positive value (see :func:`_floor_position_block`):
        the backward step subtracts one covariance from
        another, so rounding can leave the result with a
        non-positive minor eigenvalue even when every forward
        covariance is healthy — with an anisotropic measurement
        noise that happened on 33–37 of 40 steps per demo walk
        before the Joseph-form update and this symmetrisation.
        """
        n = len(self._history)
        if n == 0:
            return []
        smoothed_states: list[list[float]] = [None] * n  # type: ignore[list-item]
        smoothed_covs: list[list[list[float]]] = [None] * n  # type: ignore[list-item]
        smoothed_states[-1] = self._history[-1][2]
        smoothed_covs[-1] = _symmetrise(self._history[-1][3])
        smoothed_covs[-1], _ = _floor_position_block(
            smoothed_covs[-1])
        for k in range(n - 2, -1, -1):
            _, _, filt_state, filt_cov = self._history[k]
            pred_state, pred_cov, _, _ = self._history[k + 1]
            # Smoother gain G = P_k|k F^T P_{k+1}|k^-1.
            gain = _matmul(_matmul(filt_cov, _transpose(self._F)),
                           _matinv(pred_cov))
            diff = [smoothed_states[k + 1][i] - pred_state[i]
                    for i in range(4)]
            smoothed_states[k] = [filt_state[i]
                                  + sum(gain[i][j] * diff[j]
                                        for j in range(4))
                                  for i in range(4)]
            cov_diff = _mat_sub(smoothed_covs[k + 1], pred_cov)
            smoothed_covs[k] = _symmetrise([
                [filt_cov[i][j]
                 + sum(gain[i][m] * cov_diff[m][l] * gain[j][l]
                       for m in range(4) for l in range(4))
                 for j in range(4)] for i in range(4)])
            smoothed_covs[k], _ = _floor_position_block(
                smoothed_covs[k])
        return [(s[0], s[1],
                 [[cov[0][0], cov[0][1]], [cov[1][0], cov[1][1]]])
                for s, cov in zip(smoothed_states, smoothed_covs)]

    @property
    def velocity(self) -> tuple[float, float]:
        """Current estimated velocity (m per step), (0, 0) before any update."""
        if self._state is None:
            return (0.0, 0.0)
        return (self._state[2], self._state[3])

    def reset(self) -> None:
        """Forget all state (e.g. when tracking a new device)."""
        self._state = None
        self._covariance = None
        self._history.clear()
