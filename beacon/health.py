"""Beacon health: spot dead or drifting beacons from a walked survey.

A beacon that has died, been moved, or had its transmit power changed
poisons every position estimate it feeds: its RSSI no longer matches
the path-loss model the engine trusts, so trilateration bends toward
(or away from) a beacon that is lying. This module checks each beacon
against a survey — a walk through the space with known positions and
the RSSI observed from each beacon at each stop, exactly the shape
``simulate_walk`` returns — and reports, per beacon:

- ``ok``: heard throughout the survey and its RSSI matches the model
  (mean residual within the drift threshold).
- ``drifting``: heard, but its mean RSSI residual is larger than the
  threshold — the beacon moved, its transmit power changed, or
  something is shielding it. Recalibrate it, or exclude it.
- ``dead``: never heard during the survey. It is off, removed, or
  out of range everywhere the survey went.

The residual for one observation is ``observed RSSI - predicted
RSSI`` at the known position, using the beacon's own calibrated
``rssi_at_1m`` and path-loss exponent. A healthy beacon's residuals
average near zero (the simulator's 2 dB noise averages out over a
walk); a beacon whose transmit power rose 10 dB averages about
+10 dB. The default drift threshold is 5 dB.

Typical use: survey the ward, check health, then build the engine
from the healthy beacons only, so a dead or drifting beacon cannot
drag estimates around:

    from beacon import assess_beacon_health, healthy_beacons
    from beacon.simulate import rectangular_walk, simulate_walk

    survey = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                           noise_db=2.0, seed=7)
    report = assess_beacon_health(beacons, survey)
    engine = PositioningEngine(healthy_beacons(beacons, report))

``healthy_beacons`` keeps only the ``ok`` beacons. If fewer than
three beacons are healthy, ``PositioningEngine`` still raises — a
ward with two working beacons cannot be localised, and silently
continuing would be worse than failing loudly.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .beacon import Beacon
from .fingerprint import _check_beacons, _check_point
from .rssi import MIN_DISTANCE_M, _check_finite_number, _check_rssi, \
    _finite_float, distance_to_rssi

DEFAULT_DRIFT_THRESHOLD_DB = 5.0

_STATUSES = ("ok", "drifting", "dead")


@dataclass(frozen=True)
class BeaconHealth:
    """One beacon's health verdict from a survey.

    ``status`` is ``"ok"``, ``"drifting"``, or ``"dead"``.
    ``mean_residual_db`` is the mean of ``observed - predicted``
    RSSI over the steps where the beacon was heard, or ``None`` for
    a dead beacon (nothing was heard, so there is no residual).
    ``samples`` is how many survey steps heard the beacon;
    ``expected_samples`` is how many steps the survey had.

    Validated at construction (v0.132.0, the health/simulator
    input audit): a nan mean residual used to ride in an ``"ok"``
    verdict, a ``"dead"`` entry could claim samples and a
    residual, and ``healthy_beacons`` then silently dropped (or
    kept) beacons on a report no survey could have produced.
    Re-audited in v0.161.0, following the recent constructor
    audits: the whole input's types and finiteness are checked
    before status membership, ranges or the verdict relations,
    so the error names the field that is actually bad (a bogus
    status beside a nan mean residual names the residual); the
    mean residual normalises to float; and a ``"drifting"``
    verdict at exactly 0.0 dB no longer constructs — drifting
    means ``abs(mean)`` crossed a positive threshold, which no
    threshold does at zero. Beyond that the verdict is not
    cross-gated against a threshold the constructor cannot
    know: an ``"ok"`` verdict at a large mean (a survey run
    with a larger threshold) and a ``"drifting"`` verdict at a
    small non-zero mean (a smaller one) still construct.
    """

    id: str
    status: str
    mean_residual_db: float | None
    samples: int
    expected_samples: int

    def __post_init__(self):
        # Whole input first: every field's type and finiteness
        # before status membership, ranges or verdict relations.
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(
                f"beacon id must be a non-empty string: {self.id!r}")
        if not isinstance(self.status, str):
            raise ValueError(
                f"health status must be one of {_STATUSES}: "
                f"got {self.status!r}")
        for label, value in (("samples", self.samples),
                             ("expected_samples",
                              self.expected_samples)):
            if (not isinstance(value, int)
                    or isinstance(value, bool)):
                raise ValueError(
                    f"{label} must be a non-negative int: "
                    f"got {value!r}")
        mean_residual_db = None
        if self.mean_residual_db is not None:
            mean_residual_db = _finite_float(
                self.mean_residual_db, "mean_residual_db")
        # Then membership, ranges and the verdict relations.
        if self.status not in _STATUSES:
            raise ValueError(
                f"health status must be one of {_STATUSES}: "
                f"got {self.status!r}")
        for label, value in (("samples", self.samples),
                             ("expected_samples",
                              self.expected_samples)):
            if value < 0:
                raise ValueError(
                    f"{label} must be a non-negative int: "
                    f"got {value!r}")
        if self.expected_samples < 1:
            raise ValueError(
                "expected_samples must be at least 1: a health "
                "verdict needs a survey")
        if self.samples > self.expected_samples:
            raise ValueError(
                f"samples ({self.samples}) cannot exceed "
                f"expected_samples ({self.expected_samples})")
        if self.status == "dead":
            if self.samples != 0 or self.mean_residual_db is not None:
                raise ValueError(
                    "a dead beacon was heard on no step and has "
                    "no mean residual: got "
                    f"samples={self.samples!r}, "
                    f"mean_residual_db={self.mean_residual_db!r}")
        else:
            if self.samples < 1:
                raise ValueError(
                    f"a {self.status!r} beacon was heard on at "
                    "least one step: got samples=0")
            if mean_residual_db is None:
                raise ValueError(
                    "mean_residual_db must be a finite number: "
                    "got None")
            if (self.status == "drifting"
                    and mean_residual_db == 0.0):
                raise ValueError(
                    "a 'drifting' beacon's mean residual crossed "
                    "a positive drift threshold, so it cannot be "
                    f"0.0 dB: got {self.mean_residual_db!r}")
        object.__setattr__(self, "mean_residual_db",
                           mean_residual_db)


def _check_health_steps(steps, known_ids):
    """Walked survey steps whole, before any residual is taken.

    ``steps`` must be a non-empty list/tuple of mappings carrying
    ``true`` and ``rssi``; extra keys (the simulator's ``battery``
    true charge) stay ignored, as in ``DriftMonitor.feed``.
    ``true`` is a single-floor ``(x, y)`` of finite numbers — a
    multi-floor ``(x, y, floor)`` step is rejected, not misread.
    ``rssi`` maps known beacon ids to finite readings: an unknown
    id raises (this family's one-shot convention — a survey of
    only unknown ids used to report every beacon dead), but an
    empty ``rssi`` is kept: a stop that heard nothing is real
    dead-beacon evidence and counts toward ``expected_samples``,
    unlike a fingerprint cell, which it would leave phantom.

    Returns ``[((x, y), rssi), ...]`` normalised copies.
    """
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError(
            "health check needs at least one survey step: "
            f"got {steps!r}")
    known = set(known_ids)
    checked = []
    for index, step in enumerate(steps):
        label = f"step {index}"
        if not isinstance(step, Mapping):
            raise ValueError(
                f"{label} must be a mapping with 'true' and "
                f"'rssi': got {step!r}")
        missing = [key for key in ("true", "rssi") if key not in step]
        if missing:
            raise ValueError(
                f"{label} must carry 'true' and 'rssi': "
                f"missing {missing}")
        true = step["true"]
        if isinstance(true, (list, tuple)) and len(true) == 3:
            raise ValueError(
                "health check needs single-floor (x, y) survey "
                "points; multi-floor surveys are not supported")
        point = _check_point(true, f"{label} 'true'")
        rssi = step["rssi"]
        _check_rssi(rssi, known, label=f"{label} 'rssi'",
                    reject_unknown=True)
        checked.append((point, dict(rssi)))
    return checked


def assess_beacon_health(
        beacons: list[Beacon],
        steps: list[dict],
        drift_threshold_db: float = DEFAULT_DRIFT_THRESHOLD_DB
        ) -> list[BeaconHealth]:
    """Assess each beacon's health from a walked survey.

    ``steps`` is a list of ``{"true": (x, y), "rssi": {id: rssi}}``
    dicts — exactly the shape ``simulate_walk`` returns. Only
    single-floor ``(x, y)`` survey points are supported: a
    multi-floor survey's slab attenuation would look like drift,
    so those steps are rejected rather than misread. The beacons
    must likewise sit on one floor (any one floor — the survey is
    read as walked on it); beacons spanning floors cannot be
    assessed against a single-floor survey.

    The whole input is validated before any residual is taken
    (v0.132.0): a nan RSSI or position used to average into an
    ``"ok"`` verdict at a nan mean residual, an inf RSSI read as
    drifting at an inf residual, a bool read as 1 dBm, a string
    crashed mid-survey, an unknown beacon id was silently
    dropped (a survey of only unknown ids reported every beacon
    dead), duplicate beacon ids shared one residual list, and a
    nan/inf threshold classified everything ``ok`` (nan compares
    False to everything). Invalid input now raises ``ValueError``
    and no verdict is produced; a stop at a beacon's own position
    is scored at the model's minimum distance instead of
    crashing, and a step that heard nothing still counts toward
    ``expected_samples``.
    """
    beacons = _check_beacons(beacons)
    floors = {b.floor for b in beacons}
    if len(floors) != 1:
        raise ValueError(
            "health check needs beacons on a single floor; "
            f"got floors {sorted(floors)} — assess one floor's "
            "beacons against a survey walked on that floor")
    _check_finite_number(drift_threshold_db, "drift_threshold_db")
    if drift_threshold_db <= 0:
        raise ValueError("drift_threshold_db must be positive")
    checked = _check_health_steps(steps, [b.id for b in beacons])

    residuals: dict[str, list[float]] = {b.id: [] for b in beacons}
    by_id = {b.id: b for b in beacons}
    for (x, y), rssi in checked:
        for beacon_id, value in rssi.items():
            beacon = by_id[beacon_id]
            distance = max(math.hypot(x - beacon.x, y - beacon.y),
                           MIN_DISTANCE_M)
            predicted = distance_to_rssi(
                distance, beacon.rssi_at_1m,
                beacon.path_loss_exponent)
            residuals[beacon_id].append(value - predicted)

    report = []
    for beacon in beacons:
        heard = residuals[beacon.id]
        if not heard:
            report.append(BeaconHealth(
                id=beacon.id, status="dead", mean_residual_db=None,
                samples=0, expected_samples=len(checked)))
            continue
        mean_residual = sum(heard) / len(heard)
        status = ("drifting" if abs(mean_residual) > drift_threshold_db
                  else "ok")
        report.append(BeaconHealth(
            id=beacon.id, status=status,
            mean_residual_db=mean_residual,
            samples=len(heard), expected_samples=len(checked)))
    return report


def healthy_beacons(beacons: list[Beacon],
                    report: list[BeaconHealth]) -> list[Beacon]:
    """Return the beacons whose health status is ``"ok"``.

    Use the result to build a ``PositioningEngine`` that a dead or
    drifting beacon cannot poison. Raises ValueError when the report
    does not cover exactly the beacons given (a stale report from a
    different beacon set would silently drop the wrong beacons).

    The report is validated whole first (v0.132.0): a duplicated
    entry used to overwrite the earlier verdict for that beacon
    (an ``ok`` followed by a ``dead`` dropped a healthy beacon),
    an unknown status silently dropped its beacon as not-``ok``,
    and a non-report crashed with AttributeError/TypeError.
    """
    beacons = _check_beacons(beacons)
    if not isinstance(report, (list, tuple)):
        raise ValueError(
            f"health report must be a list of BeaconHealth: "
            f"got {report!r}")
    by_id: dict[str, BeaconHealth] = {}
    for entry in report:
        if not isinstance(entry, BeaconHealth):
            raise ValueError(f"not a BeaconHealth: {entry!r}")
        if entry.id in by_id:
            raise ValueError(
                f"health report has duplicate entries for beacon "
                f"{entry.id!r}")
        by_id[entry.id] = entry
    if set(by_id) != {b.id for b in beacons}:
        raise ValueError("health report does not match the beacons given")
    return [b for b in beacons if by_id[b.id].status == "ok"]
