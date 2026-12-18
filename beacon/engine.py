"""Positioning engine: RSSI observations -> smoothed (x, y).

One engine instance tracks one device. Feed it a dict of
``{beacon_id: rssi_dbm}`` per step and it returns the smoothed
position estimate: RSSI to distance (path-loss model), trilateration,
then a constant-velocity Kalman filter (a moving average is still
available as an opt-out via ``filter="moving_average"``).

Multi-floor buildings: when the beacons span more than one floor,
the engine first votes on which floor the device is on (see
``beacon.floors``) and then localises within that floor, using only
that floor's beacons when at least three were heard. The floor only
changes when the winning floor's confidence clears
``floor_switch_confidence`` (0.6 by default); a low-confidence vote
keeps the current floor, so the reported floor does not flicker near
a stairwell. A floor change resets the smoothing filter — the device
has moved to a different plane, and the old floor's velocity state
would drag the new floor's estimates backwards. ``estimate`` still
returns ``(x, y)`` as before; ``estimate_with_floor`` returns a
``Position`` carrying the floor and its confidence.
"""

import math

from .beacon import Beacon
from .filter import KalmanFilter, MovingAverageFilter
from .floors import (DEFAULT_FLOOR_SWITCH_CONFIDENCE, FloorEstimate,
                     Position, estimate_floor as _vote_floor)
from .rssi import _check_finite_number, _check_rssi, rssi_to_distance
from .trilateration import trilaterate
from .uncertainty import PositionUncertainty, estimate_uncertainty


# --- PositioningEngine constructor input audit (v0.141.0) ---------
# Following the LiveTracker audit (v0.140.0): the engine every
# tracker wraps still took its configuration on trust. A string
# layout (``"ABCD"`` has length 4), a dict layout, a None layout
# and a non-``Beacon`` entry crashed with AttributeError/TypeError,
# and a duplicated beacon id silently overwrote the earlier beacon
# in the id dict — three beacons with a repeated id constructed an
# engine holding two, below the minimum it had just checked. A
# bool ``path_loss_exponent`` estimated at n=1, an inf one pinned
# every distance to 1 m (the ward centre), a string/zero/negative
# one constructed fine and only failed inside the first estimate,
# a bool ``filter_window`` read as a window of 1, a fractional or
# string one crashed inside the moving-average filter, and any
# window at all rode along unchecked under the Kalman filter,
# which never reads it. A bool ``floor_switch_confidence`` read as
# 1.0 and a string one crashed with TypeError. The constructor now
# validates the whole input first and raises ValueError before any
# state exists, while every shape the library legitimately passes
# still constructs: a tuple layout, an int exponent, an int
# confidence of 1, and a valid window under either filter.


def _check_engine_inputs(beacons, path_loss_exponent, filter_window,
                         filter, floor_switch_confidence) -> list:
    """The engine configuration whole, before any state exists.

    Returns the layout as a fresh list, so mutating the caller's
    list afterwards cannot rewrite a running engine's beacons.
    """
    if not isinstance(beacons, (list, tuple)):
        raise ValueError(
            f"beacons must be a list or tuple of Beacon: "
            f"got {beacons!r}")
    if len(beacons) < 3:
        raise ValueError("positioning needs at least 3 beacons")
    seen = set()
    for beacon in beacons:
        if not isinstance(beacon, Beacon):
            raise ValueError(f"not a Beacon: {beacon!r}")
        if beacon.id in seen:
            raise ValueError(
                f"duplicate beacon id {beacon.id!r}: one beacon "
                f"cannot count twice in a layout")
        seen.add(beacon.id)
    if path_loss_exponent is not None:
        _check_finite_number(path_loss_exponent,
                             "path_loss_exponent")
        if path_loss_exponent <= 0:
            raise ValueError(
                f"path_loss_exponent must be positive: "
                f"got {path_loss_exponent!r}")
    if (not isinstance(filter_window, int)
            or isinstance(filter_window, bool)
            or filter_window < 1):
        raise ValueError(
            f"filter_window must be an int of at least 1: "
            f"got {filter_window!r}")
    if filter not in ("kalman", "moving_average"):
        raise ValueError(
            f"unknown filter: {filter!r} "
            "(expected 'moving_average' or 'kalman')")
    _check_finite_number(floor_switch_confidence,
                         "floor_switch_confidence")
    if not 0.0 < floor_switch_confidence <= 1.0:
        raise ValueError(
            "floor_switch_confidence must be in (0, 1]: "
            f"got {floor_switch_confidence!r}")
    return list(beacons)


class PositioningEngine:
    """Estimate a device's position from RSSI observations.

    The configuration is validated whole at construction
    (v0.141.0) and raises ValueError eagerly — the layout must be
    a list or tuple of at least three ``Beacon`` with unique ids,
    ``path_loss_exponent`` (when given) a finite positive number,
    ``filter_window`` an int of at least 1 under either filter,
    ``filter`` one of ``"kalman"``/``"moving_average"``, and
    ``floor_switch_confidence`` a finite number in (0, 1] — so a
    bad configuration fails where it was made instead of crashing
    or silently estimating from a different ward on first use.
    """

    def __init__(self, beacons: list[Beacon],
                 path_loss_exponent: float | None = None,
                 filter_window: int = 5,
                 filter: str = "kalman",
                 floor_switch_confidence: float =
                 DEFAULT_FLOOR_SWITCH_CONFIDENCE):
        beacons = _check_engine_inputs(
            beacons, path_loss_exponent, filter_window, filter,
            floor_switch_confidence)
        self.beacons = {b.id: b for b in beacons}
        # None means "use each beacon's own calibrated exponent".
        # Passing a value overrides every beacon (the pre-calibration
        # behaviour, when all beacons shared one exponent).
        self.path_loss_exponent = path_loss_exponent
        # The filter in use ("kalman" by default, "moving_average"
        # as an opt-out); kept so callers can inspect the default.
        self.filter = filter
        if filter == "moving_average":
            self._filter = MovingAverageFilter(window=filter_window)
        else:
            self._filter = KalmanFilter()
        self.floor_switch_confidence = floor_switch_confidence
        # The floor the device is currently believed to be on, or
        # None before the first observation. A single-floor building
        # never leaves its only floor.
        self._current_floor: int | None = None

    @property
    def current_floor(self) -> int | None:
        """The floor the device is currently believed to be on
        (None before the first observation)."""
        return self._current_floor

    def _distances(self, observations: dict[str, float],
                   beacons: list[Beacon]) -> tuple[list, list]:
        """Beacon positions and path-loss distances for ``observations``,
        restricted to ``beacons``. Raises on an unknown beacon id."""
        positions: list[tuple[float, float]] = []
        distances: list[float] = []
        for beacon in beacons:
            if beacon.id not in observations:
                continue
            positions.append(beacon.position)
            exponent = (self.path_loss_exponent
                        if self.path_loss_exponent is not None
                        else beacon.path_loss_exponent)
            distances.append(rssi_to_distance(
                observations[beacon.id], beacon.rssi_at_1m, exponent))
        return positions, distances

    def _validate(self, observations) -> None:
        """Validate one observation set whole (v0.130.0).

        The one-shot ``estimate`` family took its readings on
        trust until this audit, the way ``feed()`` did before
        v0.129.0: an inf RSSI inverted to a 0 m distance and
        silently dragged the estimate to that beacon, a bool
        estimated as 1 dBm, a nan reached trilateration (or, in
        the floor vote, returned a nan confidence), and a string
        or a non-mapping crashed with TypeError/AttributeError.
        Unknown ids still raise — that was always this family's
        convention, unlike the stream's ignore — and every value
        must now be a finite number before any of the set is
        used, so a rejected set moves no floor and no filter.
        """
        _check_rssi(observations, self.beacons,
                    label="observations", reject_unknown=True)

    def estimate_raw(self, observations: dict[str, float]) -> tuple[float, float]:
        """Unfiltered position estimate from one set of observations.

        Raises ValueError on an unknown beacon id, a reading
        that is not a finite number, or fewer than three
        beacons heard (see ``_validate``)."""
        self._validate(observations)
        beacons = [self.beacons[beacon_id]
                   for beacon_id in observations]
        positions, distances = self._distances(observations, beacons)
        return trilaterate(positions, distances)

    def estimate_with_uncertainty(
            self, observations: dict[str, float],
            sigma_rssi_db: float = 2.0
            ) -> tuple[float, float, PositionUncertainty]:
        """Raw position estimate plus its 95% confidence ellipse.

        Like ``estimate_raw`` this is unfiltered — one observation
        set, all heard beacons — so the ellipse describes the
        geometry and RSSI noise of this step, not the filtered
        track. ``sigma_rssi_db`` is the assumed RSSI noise in dB
        (default 2.0, matching the simulator's default noise);
        it must be a positive finite number — a bool used to
        pass as sigma 1.0 and a string crashed with TypeError
        (v0.130.0). Observations are validated whole, as in
        ``estimate_raw``.
        """
        self._validate(observations)
        if (not isinstance(sigma_rssi_db, (int, float))
                or isinstance(sigma_rssi_db, bool)
                or not math.isfinite(sigma_rssi_db)
                or sigma_rssi_db <= 0):
            raise ValueError(
                "sigma_rssi_db must be positive and finite: "
                f"got {sigma_rssi_db!r}")
        beacons = [self.beacons[beacon_id]
                   for beacon_id in observations]
        positions, distances = self._distances(observations, beacons)
        exponents = [
            (self.path_loss_exponent
             if self.path_loss_exponent is not None
             else beacon.path_loss_exponent)
            for beacon in beacons]
        x, y = trilaterate(positions, distances)
        return (x, y, estimate_uncertainty(
            positions, (x, y), distances, exponents, sigma_rssi_db))

    def estimate_floor(self, observations: dict[str, float]) -> FloorEstimate:
        """Vote on which floor the device is on, from one observation
        set. Stateless: this is the raw vote, before the hysteresis
        in ``estimate_with_floor`` decides whether to switch."""
        return _vote_floor(observations, self.beacons)

    def _floor_for(self, vote: FloorEstimate) -> int:
        """The floor hysteresis would localise on, without moving
        any state: adopt the winner on the first observation,
        switch to a different winner only when its confidence
        clears the threshold, and otherwise keep the current
        floor. Pure, so ``estimate_with_floor`` can prove the
        whole estimate before committing to the switch."""
        if self._current_floor is None:
            return vote.floor
        if (vote.floor != self._current_floor
                and vote.confidence
                >= self.floor_switch_confidence):
            return vote.floor
        return self._current_floor

    def _decide_floor(self, vote: FloorEstimate) -> int:
        """Apply hysteresis to a floor vote (see ``_floor_for``):
        commit the floor it picks, resetting the filter on a
        switch — new plane, new filter state, since the old
        floor's velocity would drag the new floor's estimates
        backwards. Returns the floor to localise on."""
        floor = self._floor_for(vote)
        if floor != self._current_floor:
            if self._current_floor is not None:
                self._filter.reset()
            self._current_floor = floor
        return self._current_floor

    def estimate_with_floor(self, observations: dict[str, float]) -> Position:
        """Smoothed position estimate with the floor attached.

        Votes on the floor, localises within it using only that
        floor's beacons when at least three were heard, and falls
        back to all heard beacons when fewer than three were heard
        on the floor (their (x, y) geometry is still valid; the
        cross-floor distances are inflated by the slab, so the
        estimate degrades gracefully instead of raising).

        The set is validated whole and the raw position proved
        before any state moves (v0.130.0): before the audit a
        two-beacon set on another floor switched the current
        floor and reset the filter, then raised in
        trilateration, so the rejected estimate still moved the
        track. A rejected set now changes nothing — no floor
        switch, no filter update — and can be corrected and
        estimated again.
        """
        self._validate(observations)
        vote = self.estimate_floor(observations)
        floor = self._floor_for(vote)
        raw = self._raw_on_floor(observations, floor)
        self._decide_floor(vote)
        x, y = self._filter.update(raw)
        confidence = (vote.scores.get(floor, 0.0)
                      / sum(vote.scores.values()))
        return Position(x=x, y=y, floor=floor,
                        floor_confidence=confidence)

    def _raw_on_floor(self, observations, floor: int
                      ) -> tuple[float, float]:
        """Raw trilateration localising on ``floor``: that floor's
        heard beacons when at least three were heard, else every
        heard beacon (see ``estimate_with_floor``). Pure — the
        proof a caller runs before committing floor/filter
        state to the estimate."""
        on_floor = [b for b in self.beacons.values()
                    if b.floor == floor and b.id in observations]
        if len(on_floor) >= 3:
            positions, distances = self._distances(
                observations, on_floor)
        else:
            positions, distances = self._distances(
                observations,
                [self.beacons[i] for i in observations])
        return trilaterate(positions, distances)

    def estimate(self, observations: dict[str, float]) -> tuple[float, float]:
        """Smoothed position estimate from one set of observations.

        In a multi-floor building this first votes on the floor and
        localises within it; in a single-floor building the vote is
        trivial and the result is identical to before.
        """
        position = self.estimate_with_floor(observations)
        return (position.x, position.y)

    def smooth_walk(self, observations: list[dict[str, float]]
                    ) -> list[tuple[float, float]]:
        """Rauch-Tung-Striebel smoothed positions for a recorded walk.

        Runs the whole walk through the live (causal) filter, then
        revises every past position with the observations that came
        after it, so the returned path is steadier and closer to the
        true path than the step-by-step estimates. Returns one
        (x, y) per observation, in order; [] for an empty walk. An
        accepted walk resets the engine first, so a previous walk
        does not leak into this one. Requires the Kalman filter:
        the moving-average opt-out keeps no forward-pass history
        to smooth over. A walk that changes floor is rejected —
        split it per floor instead, since a floor change resets
        the filter and would leave only the final segment's
        history to smooth.

        The whole walk is validated and proved before the reset
        (v0.130.0): before the audit the engine reset first and
        fed steps one by one, so a bad step halfway — a nan RSSI,
        a floor change — raised with the previous track already
        destroyed and the filter half-fed. A rejected walk now
        changes nothing; ``observations`` must be a list (or
        tuple) of observation mappings, not a bare mapping,
        string or None.
        """
        if self.filter != "kalman":
            raise ValueError(
                "smooth_walk needs the Kalman filter "
                f"(engine uses {self.filter!r})")
        if not isinstance(observations, (list, tuple)):
            raise ValueError(
                "smooth_walk needs a list of observation "
                f"mappings: got {observations!r}")
        # Prove the walk on a simulated floor state: every set
        # valid, every raw position computable, one floor
        # throughout — all before the real reset.
        floors: set[int] = set()
        simulated: int | None = None
        for obs in observations:
            self._validate(obs)
            vote = self.estimate_floor(obs)
            if simulated is None:
                simulated = vote.floor
            elif (vote.floor != simulated
                  and vote.confidence
                  >= self.floor_switch_confidence):
                simulated = vote.floor
            floors.add(simulated)
            self._raw_on_floor(obs, simulated)
        if len(floors) > 1:
            raise ValueError(
                "smooth_walk does not support a walk that changes "
                "floor; split the walk per floor")
        self.reset()
        for obs in observations:
            self.estimate_with_floor(obs)
        return self._filter.smooth()

    def reset(self) -> None:
        """Forget filter history (e.g. when tracking a new device)."""
        self._filter.reset()
        self._current_floor = None
