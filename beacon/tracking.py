"""Live tracking mode: consume a stream of RSSI readings in real time.

The engine so far answers one-shot questions — one observation set,
one position. A ward dashboard needs the opposite: a device that
keeps reporting, and a position that keeps updating as readings
arrive. ``LiveTracker`` wraps a ``PositioningEngine`` and turns the
observation stream into a live track:

- Feed it each reading as it arrives — ``feed(rssi, t)`` — and it
  emits a ``LivePosition`` per reading: the smoothed (x, y) from
  the engine's filter, the floor, and the 95% confidence ellipse
  for that step's geometry.
- Readings are merged across beacons, so a reading that only hears
  two beacons still updates the track from the beacons heard a
  moment ago — BLE scans rarely hear every beacon on every scan.
- A reading older than ``stale_after`` seconds (5 s by default)
  ages out of the merged set, so a beacon that has gone quiet
  stops dragging the estimate towards where the device was when
  it was last heard.
- When fewer than three fresh beacons remain, trilateration is
  impossible and ``feed`` returns ``None`` instead of a made-up
  position; the last good position stays available as
  ``last_position`` until a fresh reading revives the track.
- A beacon unheard for longer than ``dark_after`` (10 s by
  default) counts as dark: it is already out of the estimate by
  then, and the fallback is recorded on the position as an
  ``ExcludedBeacon`` — which beacon went quiet and why — so the
  track degrades gracefully and a dashboard can see it doing so.
  A beacon heard again is not trusted back at once: it must be
  heard on ``readmit_after`` consecutive readings (3 by default)
  before it rejoins, so one stray scan cannot flap a dying
  beacon back into the estimate.
- With a ``DeploymentPlan`` attached, each live position also
  carries the planner's forecast flags — one per beacon, the
  soonest of its dark, 3 dB loss and 2 dB noise milestones with
  the hours remaining — and a plain-language alert for every
  beacon whose milestone falls inside the forecast window (24
  hours by default), so the track warns about a beacon about to
  start lying before it does.
- With a ``DriftMonitor`` attached, each live position also
  carries the monitor's drift alarms — the beacons whose rolling
  mean RSSI residual, measured against the consensus reference
  (see ``LiveTracker``), has crossed the 5 dB threshold — and a
  plain-language alert per alarming beacon, so a beacon going
  bad mid-shift is caught while the ward is running. The
  reference is the track's own estimate with the most
  disagreeing beacon left out, not ground truth, so the alarm
  names the beacon that disagrees with the consensus of the
  others; a beacon reading too quiet no longer drags the
  estimate with it, so it no longer alarms on the wrong
  beacon — see the README for the measured limits.

The stream format is JSON lines, one reading per line — the same
shape a BLE scanner would emit, and easy to pipe from anything:

    {"t": 0.0, "rssi": {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}}

Run it as a module: ``python -m beacon.tracking`` reads those lines
from stdin and prints one JSON line per reading with the live
position attached (``position`` is null on readings too thin to
locate). ``--demo`` runs a simulated walk through the tracker
instead, so the mode can be tried with no scanner at all.
"""

import argparse
import json
import math
import os
import statistics
import sys
from collections import deque
from dataclasses import dataclass, replace

from .battery import BatteryModel
from .beacon import Beacon
from .deployment import (DeploymentPlan, _hours_float,
                         plan_deployment)
from .drift import (DriftAlarm, DriftClassification, DriftMonitor,
                    RewalkConfirmation, _check_battery,
                    _check_finite_number, _check_rssi,
                    confirm_battery_sag)
from .engine import PositioningEngine
from .rssi import _finite_float, _plain_str, distance_to_rssi
from .schedule import (REASON_DARK, REASON_LOSS, REASON_NEVER, REASON_NOISE)
from .simulate import rectangular_walk, simulate_walk
from .uncertainty import PositionUncertainty

# A reading older than this many seconds no longer describes where
# the device is, so it leaves the merged observation set.
DEFAULT_STALE_AFTER_S = 5.0

# A beacon unheard for this long counts as dark: it has gone quiet
# mid-track, so the estimate is built without it and the fallback is
# recorded on the position. Longer than the stale window, so a dark
# beacon has already aged out of the merged set before it is called
# dark — the two windows never disagree about whether a beacon is
# in the estimate.
DEFAULT_DARK_AFTER_S = 10.0

# A dark beacon heard again must be heard on this many consecutive
# readings before it rejoins the estimate. One stray scan — a
# beacon flickering at the edge of range, or a single reflected
# packet — must not flap a dying beacon back in and out of the
# solve; three in a row says it is really back.
DEFAULT_READMIT_AFTER = 3

# Assumed RSSI noise for the confidence ellipse, matching the
# simulator's default noise and the engine's default.
DEFAULT_SIGMA_RSSI_DB = 2.0

# A beacon whose reported battery level is at or below this is
# treated as dead from a drained cell, not just unheard — the
# same level as ``BatteryModel``'s default cutoff, so the
# exclusion reason can name the battery as the cause.
BATTERY_EXHAUSTED_LEVEL = 0.05

# How far ahead a forecast milestone must fall to raise an alert
# on the live track, in hours. A beacon due a new cell within
# the next day is worth flagging while the ward is running; one
# due next week is a planning matter, not a live-track warning.
DEFAULT_FORECAST_WINDOW_HOURS = 24.0

# How many recent steps the drift reference's exclusion scores
# cover — the same 20 readings as the drift monitor's own
# window, so the reference exclusion is chosen on the same
# evidence the alarm reads.
DRIFT_CONSENSUS_WINDOW = 20

# How much better a challenger's fit must be before it displaces
# the drift reference's current exclusion: the challenger's mean
# score must be below this fraction of the incumbent's. A third
# better is well outside the tally's own noise (each step's score
# is a sum of three |residuals| near 2 dB, so a 20-step tally's
# relative noise is about a tenth), so the reference only moves
# when the evidence clearly says another beacon disagrees more —
# and on a healthy walk, where every exclusion fits about
# equally, it stays put instead of flip-flopping between
# references and inflating every beacon's residual spread.
DRIFT_CONSENSUS_SWITCH_MARGIN = 0.67

# How many scored steps the drift reference's exclusion tally
# needs before the monitor is fed: three quarters of the 20-step
# tally. The first pick is made on one step's scores, and on a
# beacon 8 dB too quiet it names the right beacon on only about
# a fifth of seeds then (22 in-sample, 24 out of sample) — the
# pick settles on the quiet beacon by step 9 or 10 on every seed
# for D, but A is the slowest to settle: 79% at step 9, 86% at
# step 10, 100% only at step 15 (C settles by step 3, B
# plateaus at 93% and never reaches 100%). Fifteen scored steps
# is the settle point the slowest beacon's pick curve gives, so
# the monitor's first fed reading is already against the settled
# reference on every beacon. The steps before the tally settles
# are not dropped: they are held back and fed once it settles,
# against the settled reference, so the monitor's history is the
# whole walk against one reference — dropping the held steps
# instead moves the level-drop gate to a shorter history and the
# steady offset reads battery-sag on 27 of 100 C seeds, against
# 2 when the whole walk is fed. A walk shorter than this never feeds its
# monitor: too short a walk to settle a reference is too short
# to alarm on.
DRIFT_CONSENSUS_SETTLE_STEPS = DRIFT_CONSENSUS_WINDOW * 3 // 4


# --- ExcludedBeacon / ForecastFlag / DriftAlarm audit (v0.155.0)
# LivePosition was audited in v0.154.0, but the nested result
# types it carries validated nothing themselves: an excluded
# beacon with an empty id or reason, a forecast flag claiming
# ``never`` in 3 hours (or a milestone in nan hours under a
# made-up status), and a drift alarm with a nan residual over
# zero samples all constructed, and only some of it was caught
# later at export. The three constructors now validate the
# whole input first — every field's type before any range,
# membership or consistency check, so the error names the
# field that is actually bad — and raise ValueError. A flag's
# consistency is deliberately the loose kind ``forecast_flags``
# itself emits as a track runs: ``hours`` is the soonest
# remaining horizon and the named milestone's horizon is that
# soonest (``never`` exactly when every horizon is inf), but
# the status is the plan-time status, so it need not agree
# with horizons elapsed time has since floored at zero, and a
# milestone floored at zero need not win the tie it now sits in.


@dataclass(frozen=True)
class ExcludedBeacon:
    """A beacon left out of a live position, and why.

    ``id`` is the beacon, ``reason`` says what happened to it —
    for a beacon that went dark mid-track, how long it has been
    unheard and the dark window it crossed, e.g.
    ``"no reading for 12.0s (dark after 10.0s)"``.

    Validated at construction (v0.155.0): both fields must be
    non-empty strings. Re-audited in v0.172.0 — both fields
    normalise to plain ``str`` (see ``__post_init__``).
    """

    id: str
    reason: str

    def __post_init__(self) -> None:
        # Whole input first: both fields' types before either
        # field's emptiness, so a non-string reason beside an
        # empty id names the reason.
        for label, value in (("id", self.id),
                             ("reason", self.reason)):
            if not isinstance(value, str):
                raise ValueError(
                    f"excluded beacon {label} must be a "
                    f"non-empty string: got {value!r}")
        # Re-audited in v0.172.0, following the
        # BatteryTelemetry/ForecastFlag audit (v0.171.0): the
        # fields did not normalise, and a str subclass can lie
        # about its truthiness — an empty id or reason whose
        # __bool__ returns True constructed, breaking the
        # non-empty invariant, while a non-empty one whose
        # __bool__ returns False was rejected. Emptiness is
        # now read on the plain str each field carries, and
        # the plain str is what is stored.
        plain = {label: _plain_str(value)
                 for label, value in (("id", self.id),
                                      ("reason", self.reason))}
        for label, value in plain.items():
            if not value:
                raise ValueError(
                    f"excluded beacon {label} must be a "
                    f"non-empty string: got {value!r}")
        for label, value in plain.items():
            object.__setattr__(self, label, value)

    def to_dict(self) -> dict:
        """JSON-friendly form, for the stream output and dashboards."""
        return {"id": self.id, "reason": self.reason}


@dataclass(frozen=True)
class ForecastFlag:
    """One beacon's deployment forecast, as seen on the live track.

    ``milestone`` names the soonest of the beacon's three forecast
    milestones — ``dark``, ``3 dB loss`` or ``2 dB noise`` — the
    same tie-breaking as the replacement schedule (going dark
    beats reading weak, reading weak beats reading noisy), or
    ``never`` when the beacon does not drain. ``hours`` is the
    time remaining until that milestone (``math.inf`` when never,
    0.0 when already past it), and the three horizons ride along
    so a dashboard can show why the date is what it is.
    ``status`` is the forecast's own status (``ok``, ``degrading``
    or ``dark``).

    Validated at construction (v0.155.0): a non-empty beacon
    id, a known milestone and status, and hour counts that are
    0 or more or ``math.inf`` (never), normalised to float,
    with ``hours`` the soonest horizon and the named
    milestone's horizon that soonest — ``never`` exactly when
    every horizon is inf. The status is not checked against
    the horizons: it is the plan-time status, and elapsed time
    floors the horizons at zero without rewriting it.
    Re-audited in v0.171.0 — whole input first, nan hours
    included (see ``__post_init__``). Re-audited again in
    v0.174.0 — every field normalises to its plain builtin
    type (see ``__post_init__``).
    """

    beacon_id: str
    milestone: str
    hours: float
    status: str
    hours_to_dark: float
    hours_to_rssi_loss_db: float
    hours_to_extra_noise_db: float

    def __post_init__(self) -> None:
        # Whole input first: every field's type, in declaration
        # order, before any range, membership or consistency
        # check below.
        # Re-audited in v0.171.0, following the
        # BatteryModel/ForecastCheck audit (v0.170.0): the type
        # pass ran whole, but nan hours were deferred to the
        # range pass, so an empty beacon beside nan hours named
        # the beacon and a bogus milestone beside a nan horizon
        # named the milestone, rather than the field that is
        # actually bad. _hours_float (the shared horizon check
        # the deployment/schedule audits use) rejects nan in
        # this pass, at its field's position, while +inf
        # (never) stays legitimate and the sign stays a
        # second-pass check.
        # Re-audited again in v0.174.0, following the
        # DriftClassification/LivePosition re-audit (v0.173.0):
        # the text fields did not normalise, and subclasses
        # can lie about the checks — an empty beacon_id whose
        # __bool__ returns True constructed, a bogus milestone
        # or status whose __eq__ returns True passed
        # membership (the bogus milestone then read as
        # ``never`` beside infinite horizons), and a falsy
        # non-empty id was rejected — while _hours_float
        # trusted a float subclass's __float__, so a horizon
        # carrying -5 could report and store 5.0. Emptiness,
        # membership and the milestone relations are now read
        # on the plain str each field carries, the hours
        # normalise through the re-audited _hours_float, and
        # the plain values are what is stored.
        if not isinstance(self.beacon_id, str):
            raise ValueError(
                "forecast flag beacon_id must be a non-empty "
                f"string: got {self.beacon_id!r}")
        beacon_id = _plain_str(self.beacon_id)
        if not isinstance(self.milestone, str):
            raise ValueError(
                "forecast flag milestone must be a string: "
                f"got {self.milestone!r}")
        milestone = _plain_str(self.milestone)
        hours = _hours_float(self.hours, "hours")
        if not isinstance(self.status, str):
            raise ValueError(
                "forecast flag status must be a string: "
                f"got {self.status!r}")
        status = _plain_str(self.status)
        horizons = tuple(
            _hours_float(value, label)
            for label, value in (
                ("hours_to_dark", self.hours_to_dark),
                ("hours_to_rssi_loss_db",
                 self.hours_to_rssi_loss_db),
                ("hours_to_extra_noise_db",
                 self.hours_to_extra_noise_db)))
        # Ranges, membership and consistency, once the whole
        # input is known to be the right shape, on plain values.
        if not beacon_id:
            raise ValueError(
                "forecast flag beacon_id must be a non-empty "
                f"string: got {beacon_id!r}")
        milestones = (REASON_DARK, REASON_LOSS, REASON_NOISE,
                      REASON_NEVER)
        if milestone not in milestones:
            raise ValueError(
                f"forecast flag milestone must be one of "
                f"{milestones}: got {milestone!r}")
        for label, value in (("hours", hours),) + tuple(zip(
                ("hours_to_dark", "hours_to_rssi_loss_db",
                 "hours_to_extra_noise_db"), horizons)):
            if value < 0.0:  # -inf included; nan already out
                raise ValueError(
                    f"{label} must be hours from now, 0 or "
                    f"more, or inf for never: got {value!r}")
        statuses = ("ok", "degrading", "dark")
        if status not in statuses:
            raise ValueError(
                f"forecast flag status must be one of "
                f"{statuses}: got {status!r}")
        soonest = min(horizons)
        if hours != soonest:
            raise ValueError(
                f"hours ({hours!r}) must be the soonest "
                f"forecast horizon ({soonest!r})")
        if milestone == REASON_NEVER:
            if not math.isinf(soonest):
                raise ValueError(
                    "milestone 'never' disagrees with finite "
                    f"horizons: soonest is {soonest!r} hours")
        else:
            if math.isinf(hours):
                raise ValueError(
                    f"milestone {milestone!r} disagrees "
                    "with infinite horizons: only 'never' "
                    "is inf hours away")
            named = horizons[milestones.index(milestone)]
            if named != hours:
                raise ValueError(
                    f"milestone {milestone!r} disagrees "
                    f"with the horizons: its horizon is "
                    f"{named!r} hours, not the soonest "
                    f"{hours!r}")
        object.__setattr__(self, "beacon_id", beacon_id)
        object.__setattr__(self, "milestone", milestone)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "hours", hours)
        for label, value in zip(
                ("hours_to_dark", "hours_to_rssi_loss_db",
                 "hours_to_extra_noise_db"), horizons):
            object.__setattr__(self, label, value)

    def to_dict(self) -> dict:
        """JSON-friendly form; never-reached horizons are null."""
        def _hours(value: float) -> float | None:
            return None if math.isinf(value) else value

        return {
            "beacon": self.beacon_id,
            "milestone": self.milestone,
            "hours": _hours(self.hours),
            "status": self.status,
            "hours_to_dark": _hours(self.hours_to_dark),
            "hours_to_rssi_loss_db": _hours(self.hours_to_rssi_loss_db),
            "hours_to_extra_noise_db": _hours(self.hours_to_extra_noise_db),
        }


def forecast_flags(plan: DeploymentPlan,
                   elapsed_s: float = 0.0) -> tuple[ForecastFlag, ...]:
    """One forecast flag per beacon in a deployment plan.

    ``elapsed_s`` is how long the track has been running since the
    plan was made, in seconds — the horizons shrink as the track
    runs, so a milestone that passes mid-track reads 0.0 hours
    remaining rather than going negative. A beacon that never
    drains keeps ``math.inf`` horizons and the ``never``
    milestone.
    """
    elapsed_h = elapsed_s / 3600.0

    def _remaining(value: float) -> float:
        return math.inf if math.isinf(value) else max(0.0, value - elapsed_h)

    flags = []
    for forecast in plan.forecasts:
        milestones = (
            (forecast.hours_to_dark, REASON_DARK),
            (forecast.hours_to_rssi_loss_db, REASON_LOSS),
            (forecast.hours_to_extra_noise_db, REASON_NOISE),
        )
        soonest, milestone = min(milestones, key=lambda m: m[0])
        if math.isinf(soonest):
            milestone = REASON_NEVER
        flags.append(ForecastFlag(
            beacon_id=forecast.beacon_id,
            milestone=milestone,
            hours=_remaining(soonest),
            status=forecast.status,
            hours_to_dark=_remaining(forecast.hours_to_dark),
            hours_to_rssi_loss_db=_remaining(
                forecast.hours_to_rssi_loss_db),
            hours_to_extra_noise_db=_remaining(
                forecast.hours_to_extra_noise_db),
        ))
    return tuple(flags)


def forecast_alerts(flags: tuple[ForecastFlag, ...],
                    window_hours: float) -> tuple[str, ...]:
    """The plain-language warnings for flags due inside a window.

    A flag alerts when its soonest milestone falls within
    ``window_hours`` — ``"D: 2 dB noise in 13.3h (ok)"``, or
    ``"D: 3 dB loss now (degrading)"`` when the milestone is
    already past. A beacon that never drains never alerts.
    """
    alerts = []
    for flag in flags:
        if math.isinf(flag.hours) or flag.hours > window_hours:
            continue
        when = "now" if flag.hours == 0.0 else f"in {flag.hours:.1f}h"
        alerts.append(f"{flag.beacon_id}: {flag.milestone} {when} "
                      f"({flag.status})")
    return tuple(alerts)


def drift_alerts(alarms: tuple[DriftAlarm, ...]) -> tuple[str, ...]:
    """The plain-language warnings for beacons currently alarming.

    One line per alarm — ``"A: RSSI +8.5 dB off calibration"`` —
    stating only what the alarm establishes (the rolling mean
    residual over the monitor's window). The drift classification
    (battery-sag, moved, noisy) is deliberately not in the alert:
    with the track's own estimate as the reference the verdict is
    a hint, not a diagnosis — a beacon reading too loud can read
    as moved, and a healthy beacon can inherit a verdict from a
    neighbour dragging the estimate — so the alert names the
    suspect and the size of the disagreement, and the
    classification is left to ``DriftMonitor.classify`` for
    inspection.
    """
    return tuple(
        f"{alarm.id}: RSSI {alarm.mean_residual_db:+.1f} dB off "
        f"calibration"
        for alarm in alarms)


# --- LivePosition constructor audit (v0.154.0) ------------------
# Position / FloorEstimate were audited in v0.153.0, but the
# result type the live tracker hands every caller validated
# nothing: a nan ``t``, a string coordinate, a bool floor
# (silently floor 1) and a ``floor_confidence`` of 2 all
# constructed, a string ``heard`` rode along to export as one
# beacon per character, duplicate heard / battery ids and a
# battery level of 2 were accepted, and list fields aliased
# the caller's list so mutating it afterwards rewrote the
# frozen position. The export audit (v0.137.0) caught some
# of this at export time,
# far from the mistake. The constructor now validates the
# whole input first — every field's type and finiteness before
# any range or consistency check, so the error names the field
# that is actually bad — and raises ValueError. List fields
# are copied to tuples (the export surface already accepted
# lists), numbers are normalised to float, and the nested
# result types are type-checked here; their own fields remain
# their own constructors' business.


def _plain_container(value, message: str) -> tuple:
    """A list/tuple field's carried entries, as a plain tuple.

    Slicing through the builtin ``__getitem__`` (v0.173.0)
    bypasses a subclass's ``__iter__``/``__len__`` overrides,
    so what is checked is what is stored, and a caller's list
    is copied rather than aliased."""
    if isinstance(value, tuple):
        return tuple.__getitem__(value, slice(None))
    if isinstance(value, list):
        return tuple(list.__getitem__(value, slice(None)))
    raise ValueError(f"{message}: got {value!r}")


def _check_id_tuple(value, label: str) -> tuple[str, ...]:
    # Type only, entries normalised to plain str; emptiness is
    # the caller's second pass, once the whole input's types
    # are known (v0.173.0).
    entries = _plain_container(
        value, f"{label} must be a tuple of beacon ids")
    plain = []
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError(
                f"{label} entries must be non-empty beacon "
                f"ids: got {entry!r}")
        plain.append(_plain_str(entry))
    return tuple(plain)


def _check_typed_tuple(value, label: str, entry_type) -> tuple:
    entries = _plain_container(
        value, f"{label} must be a tuple of "
               f"{entry_type.__name__}")
    if not all(isinstance(entry, entry_type)
               for entry in entries):
        raise ValueError(
            f"{label} must be a tuple of "
            f"{entry_type.__name__}: got {value!r}")
    return entries


def _check_text_tuple(value, label: str) -> tuple[str, ...]:
    # Type only, as _check_id_tuple; emptiness second pass.
    entries = _plain_container(
        value, f"{label} must be a tuple of strings")
    plain = []
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError(
                f"{label} entries must be non-empty strings: "
                f"got {entry!r}")
        plain.append(_plain_str(entry))
    return tuple(plain)


def _check_no_duplicates(ids, label: str) -> None:
    # Plain-text keys for strings (v0.173.0): a nested id
    # whose __repr__ lies must not hide a duplicate, nor
    # invent one. Repr keys otherwise, as in the export
    # audit: a nested id of an unhashable type must raise
    # ValueError here, not TypeError.
    seen = [_plain_str(beacon_id)
            if isinstance(beacon_id, str) else repr(beacon_id)
            for beacon_id in ids]
    if len(set(seen)) != len(seen):
        raise ValueError(f"{label} has duplicates: {ids!r}")


@dataclass(frozen=True)
class LivePosition:
    """One live position estimate, emitted per reading.

    ``t`` is the timestamp of the reading that produced it (seconds,
    same clock as the feed). ``x`` / ``y`` are the filter-smoothed
    metres on ``floor`` (``floor_confidence`` is the floor vote's
    confidence). ``uncertainty`` is the 95% confidence ellipse for
    this step's raw geometry — None when the geometry is degenerate
    (the filtered position is still valid). ``heard`` is the fresh
    beacons the estimate was built from, in id order. ``excluded``
    is the beacons left out because they went dark mid-track, with
    the reason each was excluded — empty when no beacon is dark,
    so a dashboard can tell a three-beacon estimate from a
    four-beacon one and why. ``battery`` is the battery level
    reported for each beacon at this step (0 to 1), as
    ``(id, level)`` pairs in id order — empty when the readings
    carried no battery state, so a track without batteries is
    unaffected. ``forecasts`` is one ``ForecastFlag`` per beacon
    in the deployment plan the tracker was given — the soonest
    forecast milestone per beacon with its hours remaining — and
    ``forecast_alerts`` the plain-language warnings for the
    beacons whose milestone falls inside the forecast window;
    both are empty when the tracker has no plan, so a track
    without a planner is unaffected. ``drift_alarms`` is the
    beacons currently alarming on the drift monitor the tracker
    was given — each with its rolling mean RSSI residual in dB
    and how many readings are in its window — and
    ``drift_alerts`` the plain-language warning per alarming
    beacon; both are empty when the tracker has no monitor, so a
    track without drift monitoring is unaffected.
    ``drift_classifications`` is every beacon's drift
    classification from that monitor at this step — the verdict
    (healthy, battery-sag, moved, noisy, uncertain) with the
    numbers it rests on — so a dashboard can see not just that a
    beacon is alarming but what the monitor thinks is wrong with
    it; empty when the tracker has no monitor. The verdict is a
    hint, not a diagnosis — the monitor's reference is the
    track's own estimate, not ground truth — so it rides on the
    position for inspection, never inside the alert text.
    ``rewalk_confirmations`` is, for each prior ``battery-sag``
    verdict the tracker was given as ``rewalk_of``, what this
    track so far says about it (confirmed, refuted or
    inconclusive, with the re-walk numbers) — empty when the
    tracker is not a re-walk of any prior verdict, so an
    ordinary track is unaffected. Early steps read
    inconclusive until the re-walk's reports can be compared
    and span the minimum sequence (see
    ``REWALK_MIN_REPORT_SPAN`` — without it every genuine
    drain read refuted at some early step); the outcome is
    recomputed per step, never latched, so a dashboard sees
    the evidence arrive rather than a verdict appearing from
    nowhere at the end.

    Validated at construction (v0.154.0): ``t``, ``x`` and
    ``y`` finite numbers, ``floor`` an int,
    ``floor_confidence`` a finite number in [0, 1] (0 is the
    hysteresis case), ``uncertainty`` a ``PositionUncertainty``
    or None, ``heard`` a tuple of distinct non-empty beacon
    ids, ``battery`` distinct ``(id, level)`` pairs with each
    level in [0, 1], and the remaining fields tuples of
    their stated entry types
    (lists are accepted and copied to tuples, so the frozen
    position cannot be rewritten through the caller's list).
    Re-audited in v0.173.0 — every field normalises to its
    plain builtin type (see ``__post_init__``).
    """

    t: float
    x: float
    y: float
    floor: int
    floor_confidence: float
    uncertainty: PositionUncertainty | None
    heard: tuple[str, ...]
    excluded: tuple[ExcludedBeacon, ...] = ()
    battery: tuple[tuple[str, float], ...] = ()
    forecasts: tuple[ForecastFlag, ...] = ()
    forecast_alerts: tuple[str, ...] = ()
    drift_alarms: tuple[DriftAlarm, ...] = ()
    drift_alerts: tuple[str, ...] = ()
    drift_classifications: tuple[DriftClassification, ...] = ()
    rewalk_confirmations: tuple[RewalkConfirmation, ...] = ()

    def __post_init__(self) -> None:
        # Whole input first: every field's type and finiteness,
        # in declaration order, before any emptiness, range or
        # consistency check below — a bad ``heard`` beside an
        # out-of-range confidence names ``heard``, not the
        # range, and an empty heard id beside a bad excluded
        # entry names the excluded entry.
        # Re-audited in v0.173.0, following the
        # ExcludedBeacon/DriftAlarm audit (v0.172.0): the floor
        # and the text entries did not normalise, and
        # subclasses can lie about the checks — an empty heard
        # id, battery id or alert whose __bool__ returns True
        # constructed, a duplicate heard id whose __repr__
        # lies hid from the duplicate check, and a falsy
        # non-empty entry was rejected — and emptiness was
        # read inside the tuple checks, before later fields'
        # types. Emptiness, ranges and duplicates are now
        # read on the plain str/int/float/container each field
        # carries (``int.__int__`` for the floor, since
        # ``int(value)`` would call the subclass's own
        # ``__int__``), and the plain values are stored.
        t = _finite_float(self.t, "t")
        x = _finite_float(self.x, "x")
        y = _finite_float(self.y, "y")
        if not isinstance(self.floor, int) or isinstance(
                self.floor, bool):
            raise ValueError(
                f"floor must be an int: got {self.floor!r}")
        floor = int.__int__(self.floor)
        confidence = _finite_float(
            self.floor_confidence, "floor_confidence")
        if self.uncertainty is not None and not isinstance(
                self.uncertainty, PositionUncertainty):
            raise ValueError(
                "uncertainty must be a PositionUncertainty or "
                f"None: got {self.uncertainty!r}")
        heard = _check_id_tuple(self.heard, "heard")
        excluded = _check_typed_tuple(
            self.excluded, "excluded", ExcludedBeacon)
        excluded_text = []
        for entry in excluded:
            if not isinstance(entry.id, str):
                raise ValueError(
                    "excluded entries must name a non-empty "
                    f"beacon id: got {entry.id!r}")
            if not isinstance(entry.reason, str):
                raise ValueError(
                    "excluded entries must carry a non-empty "
                    f"reason: got {entry.reason!r}")
            excluded_text.append((_plain_str(entry.id),
                                  _plain_str(entry.reason)))
        battery_entries = _plain_container(
            self.battery,
            "battery must be a tuple of (beacon id, level) "
            "pairs")
        battery = []
        for pair in battery_entries:
            pair = _plain_container(
                pair,
                "battery must be a tuple of (beacon id, "
                "level) pairs")
            if len(pair) != 2:
                raise ValueError(
                    "battery must be a tuple of (beacon id, "
                    f"level) pairs: got {self.battery!r}")
            beacon_id, level = pair
            if not isinstance(beacon_id, str):
                raise ValueError(
                    "battery entries must name a non-empty "
                    f"beacon id: got {beacon_id!r}")
            beacon_id = _plain_str(beacon_id)
            battery.append((beacon_id, _finite_float(
                level, f"battery level for beacon "
                       f"{beacon_id!r}")))
        battery = tuple(battery)
        forecasts = _check_typed_tuple(
            self.forecasts, "forecasts", ForecastFlag)
        forecast_alerts = _check_text_tuple(
            self.forecast_alerts, "forecast_alerts")
        drift_alarms = _check_typed_tuple(
            self.drift_alarms, "drift_alarms", DriftAlarm)
        drift_alerts = _check_text_tuple(
            self.drift_alerts, "drift_alerts")
        drift_classifications = _check_typed_tuple(
            self.drift_classifications, "drift_classifications",
            DriftClassification)
        rewalk_confirmations = _check_typed_tuple(
            self.rewalk_confirmations, "rewalk_confirmations",
            RewalkConfirmation)
        # Emptiness, ranges and consistency, once the whole
        # input is known to be the right shape, on plain
        # values.
        for entry in heard:
            if not entry:
                raise ValueError(
                    "heard entries must be non-empty beacon "
                    f"ids: got {entry!r}")
        for beacon_id, reason in excluded_text:
            if not beacon_id:
                raise ValueError(
                    "excluded entries must name a non-empty "
                    f"beacon id: got {beacon_id!r}")
            if not reason:
                raise ValueError(
                    "excluded entries must carry a non-empty "
                    f"reason: got {reason!r}")
        for beacon_id, _level in battery:
            if not beacon_id:
                raise ValueError(
                    "battery entries must name a non-empty "
                    f"beacon id: got {beacon_id!r}")
        for label, alerts in (
                ("forecast_alerts", forecast_alerts),
                ("drift_alerts", drift_alerts)):
            for entry in alerts:
                if not entry:
                    raise ValueError(
                        f"{label} entries must be non-empty "
                        f"strings: got {entry!r}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"floor_confidence must be in [0, 1]: "
                f"got {confidence!r}")
        for beacon_id, level in battery:
            if not 0.0 <= level <= 1.0:
                raise ValueError(
                    f"battery level must be in [0, 1]: "
                    f"got {level!r} for beacon {beacon_id!r}")
        _check_no_duplicates(heard, "heard")
        _check_no_duplicates(
            [beacon_id for beacon_id, _ in excluded_text],
            "excluded")
        _check_no_duplicates(
            [beacon_id for beacon_id, _ in battery], "battery")
        _check_no_duplicates(
            [flag.beacon_id for flag in forecasts], "forecasts")
        _check_no_duplicates(
            [alarm.id for alarm in drift_alarms], "drift_alarms")
        _check_no_duplicates(
            [entry.id for entry in drift_classifications],
            "drift_classifications")
        _check_no_duplicates(
            [entry.id for entry in rewalk_confirmations],
            "rewalk_confirmations")
        # No heard/excluded disjointness check: a dark beacon
        # heard again sits in both while its readmission
        # streak runs (``heard`` is the fresh set the estimate
        # was built from, ``excluded`` records it is not
        # trusted back yet), so the tracker itself emits that
        # overlap and the constructor must accept it.
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "floor", floor)
        object.__setattr__(self, "floor_confidence", confidence)
        object.__setattr__(self, "heard", heard)
        object.__setattr__(self, "excluded", excluded)
        object.__setattr__(self, "battery", battery)
        object.__setattr__(self, "forecasts", forecasts)
        object.__setattr__(self, "forecast_alerts",
                           forecast_alerts)
        object.__setattr__(self, "drift_alarms", drift_alarms)
        object.__setattr__(self, "drift_alerts", drift_alerts)
        object.__setattr__(self, "drift_classifications",
                           drift_classifications)
        object.__setattr__(self, "rewalk_confirmations",
                           rewalk_confirmations)

    def to_dict(self) -> dict:
        """JSON-friendly form, for the stream output and dashboards."""
        return {
            "t": self.t,
            "x": self.x,
            "y": self.y,
            "floor": self.floor,
            "floor_confidence": self.floor_confidence,
            "uncertainty": (
                None if self.uncertainty is None else {
                    "semi_major": self.uncertainty.semi_major,
                    "semi_minor": self.uncertainty.semi_minor,
                    "angle_deg": self.uncertainty.angle_deg,
                }),
            "heard": list(self.heard),
            "excluded": [b.to_dict() for b in self.excluded],
            "battery": {beacon_id: level
                        for beacon_id, level in self.battery},
            "forecasts": [flag.to_dict() for flag in self.forecasts],
            "forecast_alerts": list(self.forecast_alerts),
            "drift_alarms": [alarm.to_dict()
                             for alarm in self.drift_alarms],
            "drift_alerts": list(self.drift_alerts),
            "drift_classifications": [c.to_dict() for c in
                                      self.drift_classifications],
            "rewalk_confirmations": [c.to_dict() for c in
                                     self.rewalk_confirmations],
        }


def _check_feed_inputs(rssi, t, battery, known) -> None:
    """Validate one ``feed`` reading whole, before any state moves.

    ``MultiDeviceTracker.feed`` runs this before creating the
    device's tracker, so a rejected first reading does not
    create a device; ``LiveTracker.feed`` runs it before the
    timestamp, sequence, battery and merged readings move, so
    a rejected reading changes nothing and the caller can fix
    it and feed it again (v0.129.0). Before the audit a nan
    ``t`` passed the backwards check (nan compares False),
    returned None and set the plan clock to nan; an inf ``t``
    wedged the track (every later reading "went backwards");
    a nan/inf/bool RSSI poisoned or silently bent the estimate;
    and a battery level the drift monitor rejected was stored
    first and rode on every later position."""
    _check_finite_number(t, "t")
    _check_rssi(rssi, known)
    if battery is not None:
        _check_battery(battery, known)


# --- LiveTracker constructor / run_demo input audit (v0.140.0) --
# Following the MultiDeviceTracker audit (v0.139.0): the
# single-device tracker and its demo were the surfaces still
# taking their configuration on trust. A string/None ``engine``
# constructed fine and crashed with AttributeError on the first
# feed; a bool tunable read as 1 (``stale_after=True`` is a
# 1-second stale window, a bool ``readmit_after``/sigma/forecast
# window likewise), a fractional ``readmit_after`` rode along,
# and a string tunable crashed with TypeError; a string
# ``plan``/``drift_monitor`` crashed on the first feed — as did
# a plan forecasting beacons the engine does not have (flags
# for a phantom beacon on every position) or missing ones (a
# beacon silently never flagged), and a drift monitor built
# from a different layout (verdicts against geometry the ward
# does not have); and ``rewalk_of`` took a string/None/entry
# that is not a classification into an AttributeError/TypeError,
# and a prior verdict from another floor would have been
# confirmed against this floor's classification. ``run_demo``
# had the same holes plus its own: a bool stale window ran, a
# string ``drift_beacon`` (``"A:12"``) and a string drain
# crashed with TypeError, a three-tuple crashed unpacking, a
# bool drift offset ran as +1 dB, and ``output_stream=None``
# printed the demo to stdout instead of failing. Both surfaces
# now validate the whole input first and raise ValueError —
# the constructor before any state exists, the demo before any
# walk is simulated or any line printed, so a rejected demo
# writes nothing — while every shape the CLI and the library
# legitimately pass still runs: int tunables, a plan/monitor
# for exactly the engine's beacons, a list ``rewalk_of`` (a
# non-``battery-sag`` prior still reads inconclusive, as
# ``confirm_battery_sag`` defines), an int drain, and a list
# ``drift_beacon`` pair.


def _check_positive_finite(value, label: str) -> None:
    _check_finite_number(value, label)
    if value <= 0:
        raise ValueError(
            f"{label} must be positive and finite: got {value!r}")


def _check_live_tracker_inputs(engine, stale_after, dark_after,
                               readmit_after, sigma_rssi_db, plan,
                               forecast_window_hours,
                               drift_monitor,
                               rewalk_of) -> tuple:
    """The tracker configuration whole, before any state exists.

    Returns ``rewalk_of`` as a fresh tuple, so mutating the
    caller's list afterwards cannot rewrite a running
    tracker's priors.
    """
    if not isinstance(engine, PositioningEngine):
        raise ValueError(
            f"engine must be a PositioningEngine: got {engine!r}")
    beacons = engine.beacons
    if not isinstance(beacons, dict) or len(beacons) < 3:
        raise ValueError("positioning needs at least 3 beacons")
    for beacon_id, beacon in beacons.items():
        if not isinstance(beacon, Beacon) or beacon.id != beacon_id:
            raise ValueError(
                f"engine layout entry {beacon_id!r} is not that "
                f"beacon: got {beacon!r}")
    _check_positive_finite(stale_after, "stale_after")
    _check_positive_finite(dark_after, "dark_after")
    if dark_after < stale_after:
        raise ValueError(
            f"dark_after ({dark_after}) must be at least "
            f"stale_after ({stale_after}): a beacon still fresh "
            "enough to localise from cannot count as dark")
    if (not isinstance(readmit_after, int)
            or isinstance(readmit_after, bool)
            or readmit_after < 1):
        raise ValueError(
            f"readmit_after must be an int of at least 1: "
            f"got {readmit_after!r}")
    _check_positive_finite(sigma_rssi_db, "sigma_rssi_db")
    if plan is not None:
        if not isinstance(plan, DeploymentPlan):
            raise ValueError(f"not a DeploymentPlan: {plan!r}")
        forecast_ids = {f.beacon_id for f in plan.forecasts}
        if forecast_ids != set(beacons):
            missing = sorted(set(beacons) - forecast_ids)
            unknown = sorted(forecast_ids - set(beacons))
            raise ValueError(
                "plan must forecast exactly the engine's beacons: "
                f"missing {missing}, unknown {unknown}")
    _check_positive_finite(forecast_window_hours,
                           "forecast_window_hours")
    if drift_monitor is not None:
        if not isinstance(drift_monitor, DriftMonitor):
            raise ValueError(
                f"not a DriftMonitor: {drift_monitor!r}")
        # The monitor predicts each beacon's RSSI from its own
        # copy of the layout, so the same ids at different
        # positions (or calibration) would verdict against
        # geometry the ward does not have.
        if drift_monitor._beacons != beacons:
            raise ValueError(
                "drift_monitor must be built from the same "
                "beacons as the engine: got "
                f"{sorted(drift_monitor._beacons)} for layout "
                f"{sorted(beacons)}")
    if not isinstance(rewalk_of, (list, tuple)):
        raise ValueError(
            "rewalk_of must be a list or tuple of "
            f"DriftClassification: got {rewalk_of!r}")
    if rewalk_of and drift_monitor is None:
        raise ValueError(
            "rewalk_of needs a drift_monitor: the "
            "confirmations read this track's own "
            "classifications")
    seen_prior = set()
    for prior in rewalk_of:
        if not isinstance(prior, DriftClassification):
            raise ValueError(
                f"rewalk_of entry is not a DriftClassification: "
                f"{prior!r}")
        if prior.id in seen_prior:
            raise ValueError(
                f"rewalk_of names beacon {prior.id!r} twice")
        seen_prior.add(prior.id)
        if prior.id not in beacons:
            raise ValueError(
                f"rewalk_of names unknown beacon {prior.id!r}")
        if prior.floor != beacons[prior.id].floor:
            raise ValueError(
                f"rewalk_of verdict for beacon {prior.id!r} is "
                f"from floor {prior.floor!r}, but the beacon is "
                f"on floor {beacons[prior.id].floor}: a "
                "confirmation compares one floor's verdict "
                "against the same floor's re-walk")
    return tuple(rewalk_of)


class LiveTracker:
    """Turn a stream of RSSI readings into a live position track.

    ``engine`` is the ``PositioningEngine`` doing the localisation;
    one tracker tracks one device. ``stale_after`` is how long a
    reading stays in the merged observation set, in seconds.
    ``dark_after`` is how long a beacon may go unheard before it
    counts as dark: past that window it is excluded from the
    estimate and recorded on the position as an ``ExcludedBeacon``
    (with why), so a beacon dying mid-track degrades the track
    instead of breaking it — and a dashboard can see which beacon
    went quiet. ``dark_after`` must be at least ``stale_after``,
    since a beacon still fresh enough to localise from cannot be
    called dark. ``readmit_after`` is how many consecutive readings
    must hear a dark beacon again before it rejoins the estimate:
    a beacon that flickers back for one scan stays excluded, so a
    dying beacon cannot flap in and out of the solve.
    ``sigma_rssi_db`` is the assumed RSSI noise for the confidence
    ellipse (default 2.0 dB, matching the simulator).
    ``plan`` is an optional ``DeploymentPlan``: when one is given,
    each live position carries one forecast flag per beacon — the
    soonest of its dark, 3 dB loss and 2 dB noise milestones, with
    the hours remaining — and a plain-language alert for every
    beacon whose milestone falls inside ``forecast_window_hours``
    (24 hours by default), so a dashboard watching the track sees
    a beacon about to start lying before it does. The plan is
    taken as made at the first reading's timestamp, so the
    horizons shrink as the track runs.
    ``drift_monitor`` is an optional ``DriftMonitor`` (built from
    the same beacons as the engine): when one is given, every
    located step feeds it the step's fresh readings together with
    a reference position, and the position carries the beacons
    currently alarming plus a plain-language alert per alarming
    beacon — and every beacon's drift classification at that step,
    so the position also says what the monitor thinks is wrong
    with each beacon, not just which ones are alarming. The
    reference is not the live estimate itself: a beacon reading
    too quiet drags the live estimate with it, so its own
    residual shrinks and the healthy beacons' residuals inflate
    until the monitor alarms on the wrong beacon. Instead the
    tracker fits the position once per beacon with that beacon
    left out, scores each fit by how well the remaining beacons
    agree with it, and feeds the monitor the best fit — the
    position the consensus of the others produces — so the
    disagreeing beacon's residual stays at its full size and the
    alarm lands on it. The exclusion is chosen on a rolling
    20-step tally of the scores and only changes when a
    challenger fits a third better, so the reference does not
    flip-flop between beacons on a healthy walk. The monitor is
    not fed until the tally settles — fifteen scored steps, the
    point the slowest beacon's pick curve reaches the right
    exclusion on every seed — and the steps before it settles
    are held back and fed in order against the settled
    reference, so the monitor's history is the whole walk
    against one reference: feeding from the first step alarms
    on the wrong beacon while the pick is still flipping, and
    dropping the held steps trades one beacon's fake decline
    for another's. A walk too short to settle never feeds its
    monitor. The reference can still change hands later — a
    beacon going bad mid-walk — and when the new pick beats
    every other exclusion by the same third the monitor's
    rolling window and its long history restart against the
    new reference, so no window and no long check ever
    straddles a real change of reference: a window straddling
    it mixes two references and its spread carries the step,
    which reads a healthy beacon as moved, and a long history
    straddling it reads the step as a decline, which names a
    beacon that went quiet in one step a battery sag. A flip
    between near-equal fits is noise, not a change of reference,
    and the window is left alone — restarting it against a pick
    that is itself a noise draw throws the window away for
    nothing. The monitor is still a consistency check on the
    live track, and the reliable per-beacon verdict still comes
    from feeding it a reference position (a reference tag at a
    known spot) directly. Only
    the beacons on the track's current floor are fed to the
    monitor, since a beacon heard through a slab would read as
    drift. ``rewalk_of`` is the prior walk's classifications
    this track re-walks (see ``confirm_battery_sag``): give it
    the ``battery-sag`` verdicts under check and every live
    position carries their confirmations as this track's
    evidence accumulates, so a verdict and its re-walk travel
    together in the track and its export instead of being
    joined by hand afterwards. It needs a ``drift_monitor``
    (the confirmations read this track's own classifications),
    each beacon may appear once, and every prior verdict must
    name a beacon in the layout. Resetting the tracker keeps
    ``rewalk_of`` — it is configuration, like the plan — while
    the monitor's evidence starts over, so a reset re-walk
    reads inconclusive until its reports accumulate again.

    The configuration is validated whole at construction
    (v0.140.0) and raises ValueError eagerly — an ``engine``
    that is not a ``PositioningEngine`` over at least three
    beacons, a bool/string/non-finite tunable, a fractional
    ``readmit_after``, a ``plan`` that is not a
    ``DeploymentPlan`` forecasting exactly the engine's
    beacons, a ``drift_monitor`` not built from exactly those
    beacons, or a ``rewalk_of`` that is not a list/tuple of
    classifications naming layout beacons once each, on their
    own floor, with a monitor attached — instead of
    constructing fine and failing, or silently poisoning the
    track, on the first reading.
    """

    def __init__(self, engine: PositioningEngine,
                 stale_after: float = DEFAULT_STALE_AFTER_S,
                 dark_after: float = DEFAULT_DARK_AFTER_S,
                 readmit_after: int = DEFAULT_READMIT_AFTER,
                 sigma_rssi_db: float = DEFAULT_SIGMA_RSSI_DB,
                 plan: DeploymentPlan | None = None,
                 forecast_window_hours: float
                 = DEFAULT_FORECAST_WINDOW_HOURS,
                 drift_monitor: DriftMonitor | None = None,
                 rewalk_of: tuple[DriftClassification, ...] = ()):
        # The whole configuration, eagerly (v0.128.0 for the
        # finite tunables, v0.140.0 for the rest): anything not
        # checked here used to construct fine and fail — or
        # silently poison the track — on the first reading
        # instead of at the mistake.
        rewalk_of = _check_live_tracker_inputs(
            engine, stale_after, dark_after, readmit_after,
            sigma_rssi_db, plan, forecast_window_hours,
            drift_monitor, rewalk_of)
        self.engine = engine
        self._stale_after = stale_after
        self._dark_after = dark_after
        self._readmit_after = readmit_after
        self._sigma_rssi_db = sigma_rssi_db
        self._plan = plan
        self._forecast_window_hours = forecast_window_hours
        self._drift_monitor = drift_monitor
        self._rewalk_of = rewalk_of
        # Timestamp of the first reading, when the plan is taken as
        # made — the forecast horizons count down from here.
        self._plan_t0: float | None = None
        # Beacon id -> (rssi, t) of its most recent reading.
        self._latest: dict[str, tuple[float, float]] = {}
        # Beacon id -> t of its most recent reading, kept even
        # after the reading ages out, so a beacon that goes quiet
        # can be recognised as dark rather than never-heard.
        self._seen: dict[str, float] = {}
        # Beacon id -> last reported battery level (0 to 1), from
        # the most recent reading that carried battery state.
        # Empty when the readings carry none, so a track without
        # batteries is unaffected.
        self._battery: dict[str, float] = {}
        # Beacon id -> (consecutive readings that heard it since it
        # went dark, whether it has been heard at all since going
        # dark). A dark beacon leaves this dict — rejoins the
        # estimate — only once the streak reaches ``readmit_after``;
        # a missed reading resets the streak to 0 but keeps the
        # beacon dark, so only consecutive hearings bring it back.
        self._dark: dict[str, tuple[int, bool]] = {}
        self._last_t: float | None = None
        self._last: LivePosition | None = None
        # Feed steps so far, counting from 1 — the sequence a
        # battery report arriving on a step is stamped with, so
        # the drift monitor can align reports with steps even
        # though it is fed held readings in a flush (its own
        # observation count lags the track until the consensus
        # tally settles, then catches up in one go). Forgotten
        # on reset, with the monitor's reports.
        self._feed_seq = 0
        # The drift reference's exclusion scores: beacon id ->
        # the last DRIFT_CONSENSUS_WINDOW per-step scores for the
        # fit that leaves that beacon out. The incumbent exclusion
        # is the beacon the monitor's reference currently leaves
        # out; both are forgotten on reset, so a new device starts
        # with no opinion about which beacon disagrees.
        self._drift_exclusion_scores: dict[str, deque[float]] = {}
        self._drift_exclusion: str | None = None
        # Steps held back from the drift monitor while the
        # consensus tally settles: (readings on the step's
        # floor, floor, live position), in step order. Once the
        # tally settles they are fed in order against the
        # settled reference, so the monitor's history is the
        # whole walk against one reference instead of starting
        # mid-walk. Forgotten on reset, with the tally.
        self._drift_pending: list[tuple[dict[str, float], int,
                                       tuple[float, float]]] = []
        # Whether the consensus tally has settled — set the
        # first time every scored exclusion holds its settle
        # share of steps. Once set it stays set for the track:
        # the reference may still change hands later (a beacon
        # going bad mid-walk), and when it does the monitor's
        # rolling window and its long history restart against
        # the new reference — see _drift_alarms_at — so no
        # window and no long check ever straddles the change.
        self._drift_settled = False
        # Whether the consensus exclusion changed hands since
        # the monitor was last fed — set in _drift_reference,
        # consumed in _drift_alarms_at, where the rolling
        # window and the long history restart against the new
        # reference.
        self._drift_reference_changed = False
        # The exclusion a non-decisive switch moved the
        # reference to, awaiting a decisive re-test — set in
        # _drift_reference when a switch changes hands without
        # clearing the decisive margin, cleared when the
        # re-test fires the restart, when the pick moves on
        # again, or on reset. A flip whose pick never turns
        # decisive leaves it armed until the pick moves or
        # the track is reset; the re-test only ever fires on
        # the pending pick, never on a pick the reference did
        # not change hands to, so a reference that never
        # changed hands is never restarted.
        self._drift_pending_flip: str | None = None

    @property
    def last_position(self) -> LivePosition | None:
        """The most recent live position, or None before the first
        locatable reading."""
        return self._last

    @property
    def heard(self) -> tuple[str, ...]:
        """The beacons currently fresh enough to localise from,
        in id order."""
        return tuple(sorted(self._latest))

    def _excluded_at(self, t: float) -> tuple[ExcludedBeacon, ...]:
        """The beacons currently dark at time ``t``, in id order.

        A beacon stays dark until it has been heard on
        ``readmit_after`` consecutive readings: one heard again
        but still short of that count is excluded with a reason
        saying how many fresh readings it still needs, so a
        dashboard can see it coming back rather than vanishing
        from the list on a single stray scan. A beacon never
        heard is not excluded — there is nothing to fall back
        from, it simply was never part of the track. When the
        readings carry battery state and a dark beacon's last
        reported level is at or below the exhausted level, the
        reason names the battery as the cause ("battery exhausted
        at 0.04 — ...") instead of only the silence, so a
        dashboard can tell a beacon that died from a drained cell
        from one that was shielded or unplugged."""
        excluded = []
        for beacon_id, (heard_again, ever_heard) in sorted(
                self._dark.items()):
            if ever_heard:
                excluded.append(ExcludedBeacon(
                    id=beacon_id,
                    reason=(f"heard again, {heard_again} of "
                            f"{self._readmit_after} fresh readings "
                            "to re-admit")))
            else:
                reason = (f"no reading for "
                          f"{t - self._seen[beacon_id]:.1f}s "
                          f"(dark after {self._dark_after:.1f}s)")
                level = self._battery.get(beacon_id)
                if (level is not None
                        and level <= BATTERY_EXHAUSTED_LEVEL):
                    reason = (f"battery exhausted at {level:.2f} — "
                              f"{reason}")
                excluded.append(ExcludedBeacon(
                    id=beacon_id, reason=reason))
        return tuple(excluded)

    def _update_dark(self, heard_now: set[str], t: float) -> None:
        """Maintain the dark set after one reading at time ``t``.

        ``heard_now`` is the beacons heard in this reading. A dark
        beacon heard again counts one step towards re-admission; a
        reading that misses it breaks the streak, so only
        consecutive hearings bring it back. A beacon heard before
        and now silent past ``dark_after`` goes dark. Runs before
        the position is computed, so the exclusion on this step's
        position already reflects the reading that produced it."""
        for beacon_id in list(self._dark):
            streak, _ = self._dark[beacon_id]
            if beacon_id in heard_now:
                streak += 1
                if streak >= self._readmit_after:
                    del self._dark[beacon_id]
                else:
                    self._dark[beacon_id] = (streak, True)
            else:
                # Missed again: the streak resets, but whether the
                # beacon has been heard at all since going dark is
                # unchanged — a beacon never heard back keeps the
                # silence reason, not the re-admission one.
                self._dark[beacon_id] = (0, self._dark[beacon_id][1])
        for beacon_id, last_seen in self._seen.items():
            if (beacon_id not in self._dark
                    and t - last_seen > self._dark_after):
                self._dark[beacon_id] = (0, False)

    @property
    def excluded(self) -> tuple[ExcludedBeacon, ...]:
        """The beacons currently dark — heard before, unheard for
        longer than ``dark_after`` — in id order. Empty before the
        first reading."""
        if self._last_t is None:
            return ()
        return self._excluded_at(self._last_t)

    def _forecasts_at(self, t: float) -> tuple[ForecastFlag, ...]:
        """The plan's forecast flags at time ``t`` — one per beacon,
        with the hours remaining counted down from the first
        reading. Empty when the tracker has no plan."""
        if self._plan is None or self._plan_t0 is None:
            return ()
        return forecast_flags(self._plan, t - self._plan_t0)

    @property
    def forecasts(self) -> tuple[ForecastFlag, ...]:
        """The plan's forecast flags at the latest reading — one
        per beacon, soonest milestone first in plan order. Empty
        before the first reading, or when the tracker has no plan."""
        if self._last_t is None:
            return ()
        return self._forecasts_at(self._last_t)

    @property
    def forecast_alerts(self) -> tuple[str, ...]:
        """The plain-language warnings for beacons whose soonest
        forecast milestone falls inside the forecast window, at
        the latest reading. Empty before the first reading, or
        when the tracker has no plan."""
        return forecast_alerts(self.forecasts,
                               self._forecast_window_hours)

    @property
    def drift_monitor(self) -> DriftMonitor | None:
        """The drift monitor attached to this tracker, or None."""
        return self._drift_monitor

    @property
    def drift_alarms(self) -> tuple[DriftAlarm, ...]:
        """The beacons currently alarming on the drift monitor, in
        beacon order. Empty before the first located reading, or
        when the tracker has no monitor."""
        if self._drift_monitor is None:
            return ()
        return tuple(self._drift_monitor.alarms())

    @property
    def drift_alerts(self) -> tuple[str, ...]:
        """The plain-language warnings for the beacons currently
        alarming on the drift monitor. Empty when nothing alarms,
        or when the tracker has no monitor."""
        return drift_alerts(self.drift_alarms)

    def drift_classifications(self) -> tuple[DriftClassification, ...]:
        """Every beacon's drift classification from the attached
        monitor, in beacon order — the verdict (healthy,
        battery-sag, moved, noisy, uncertain) with the evidence
        behind it. Empty when the tracker has no monitor. The
        verdicts are a hint, not a diagnosis: with the track's own
        estimate as the reference, a beacon reading too loud can
        read as moved and a healthy beacon can inherit a verdict
        from a neighbour dragging the estimate."""
        if self._drift_monitor is None:
            return ()
        return tuple(self._drift_monitor.classifications())

    def rewalk_confirmations(
            self,
            classifications: tuple[DriftClassification, ...]
            | None = None) -> tuple[RewalkConfirmation, ...]:
        """What this track so far says about each prior verdict
        in ``rewalk_of``, in the order they were given — one
        ``RewalkConfirmation`` per prior, computed by
        ``confirm_battery_sag`` against this track's current
        classification of the same beacon. Empty when the
        tracker is not a re-walk. ``classifications`` may pass
        the step's already-computed classifications so ``feed``
        does not classify twice."""
        if not self._rewalk_of:
            return ()
        if classifications is None:
            classifications = self.drift_classifications()
        current = {c.id: c for c in classifications}
        return tuple(
            confirm_battery_sag(prior, current[prior.id])
            for prior in self._rewalk_of
            if prior.id in current)

    def feed(self, rssi: dict[str, float], t: float,
             battery: dict[str, float] | None = None) -> LivePosition | None:
        """Feed one reading and return the live position it gives.

        ``rssi`` maps beacon id to RSSI in dBm (a partial scan is
        fine — only the beacons heard need be present), ``t`` is the
        reading's timestamp in seconds. ``battery`` maps beacon id
        to its reported battery level (0 to 1) at this reading,
        when the readings carry battery state — the levels are
        attached to the live position, fed to the drift monitor
        as telemetry (the evidence that separates a draining
        battery from a step change in the raw route's mean-gate
        band), and a beacon that goes dark
        with an exhausted level is excluded with the battery named
        as the cause. Unknown beacon ids are ignored rather than
        failing the stream. Timestamps must not go backwards: a
        reading older than the previous one is a replayed or
        misordered scan, not a live one. When the tracker was
        given a deployment plan, the position also carries one
        forecast flag per beacon — the soonest milestone with its
        hours remaining — and an alert for every beacon whose
        milestone falls inside the forecast window. When the
        tracker was given a drift monitor, the position also
        carries the beacons currently alarming on it — each
        beacon's rolling mean RSSI residual measured against the
        consensus reference (the position the other beacons
        agree on, with the most disagreeing beacon left out) —
        with a plain-language alert per alarming beacon.

        Returns the live position, or None when fewer than three
        fresh beacons remain — trilateration needs three, and a
        made-up position is worse than no position.

        The reading is validated whole before any of it lands
        (v0.129.0): ``t`` and every known beacon's RSSI must be
        finite numbers (a bool is not a reading, a string is
        not coerced), ``battery`` levels must be finite
        fractions in [0, 1], and unknown beacon ids stay
        ignored, values and all. A rejected reading raises
        ValueError and changes nothing — no timestamp advance,
        no stored battery, no merged reading — so it can be
        corrected and fed again. An empty ``rssi`` is a scan
        that heard nothing: accepted, it ages the merged
        readings and returns None while fewer than three stay
        fresh.
        """
        _check_feed_inputs(rssi, t, battery, self.engine.beacons)
        if self._last_t is not None and t < self._last_t:
            raise ValueError(
                f"timestamps must not go backwards: {t} after {self._last_t}")
        self._last_t = t
        self._feed_seq += 1
        if self._plan_t0 is None:
            # The plan counts down from the first reading.
            self._plan_t0 = t
        if battery is not None:
            for beacon_id, level in battery.items():
                if beacon_id in self.engine.beacons:
                    self._battery[beacon_id] = level
            if self._drift_monitor is not None:
                # Telemetry is the beacon's own report, tied to
                # no position reference, so it is fed at once —
                # not held with the steps waiting for the
                # consensus reference to settle, and never
                # restarted when that reference changes hands.
                self._drift_monitor.observe_battery(
                    battery, seq=self._feed_seq)
        heard_now = set()
        for beacon_id, value in rssi.items():
            if beacon_id not in self.engine.beacons:
                continue
            heard_now.add(beacon_id)
            self._latest[beacon_id] = (value, t)
            self._seen[beacon_id] = t
        # A dark beacon heard again counts towards re-admission,
        # a beacon silent past the dark window goes dark — before
        # the position is computed, so this step's exclusion list
        # already reflects the reading that produced it.
        self._update_dark(heard_now, t)
        # Age out readings that no longer describe where the device
        # is: a beacon heard a while ago must not anchor the track.
        self._latest = {
            beacon_id: reading
            for beacon_id, reading in self._latest.items()
            if t - reading[1] <= self._stale_after}
        fresh = {beacon_id: reading[0]
                 for beacon_id, reading in self._latest.items()}
        if len(fresh) < 3:
            return None
        position = self.engine.estimate_with_floor(fresh)
        # The ellipse describes this step's raw geometry, from the
        # same beacon subset the engine localised on: the winning
        # floor's beacons when at least three were heard there, else
        # every heard beacon (the engine's own fallback).
        on_floor = [b for b in self.engine.beacons.values()
                    if b.floor == position.floor and b.id in fresh]
        subset = (on_floor if len(on_floor) >= 3
                  else [self.engine.beacons[i] for i in fresh])
        try:
            _, _, uncertainty = self.engine.estimate_with_uncertainty(
                {b.id: fresh[b.id] for b in subset},
                sigma_rssi_db=self._sigma_rssi_db)
        except ValueError:
            # Degenerate geometry (collinear beacons, or the estimate
            # sitting on a beacon): the filtered position is still
            # valid, it just has no ellipse this step.
            uncertainty = None
        forecasts = self._forecasts_at(t)
        alarms = self._drift_alarms_at(position, heard_now, rssi)
        classifications = self.drift_classifications()
        live = LivePosition(
            t=t, x=position.x, y=position.y, floor=position.floor,
            floor_confidence=position.floor_confidence,
            uncertainty=uncertainty, heard=tuple(sorted(fresh)),
            excluded=self._excluded_at(t),
            battery=tuple(sorted(self._battery.items())),
            forecasts=forecasts,
            forecast_alerts=forecast_alerts(
                forecasts, self._forecast_window_hours),
            drift_alarms=alarms,
            drift_alerts=drift_alerts(alarms),
            drift_classifications=classifications,
            rewalk_confirmations=self.rewalk_confirmations(
                classifications))
        self._last = live
        return live

    def _drift_reference(self, heard: dict[str, float],
                         position) -> tuple[float, float] | None:
        """The position the drift monitor measures residuals
        against for this step, or None when the reference is not
        settled yet and the monitor must not be fed.

        ``heard`` is this step's readings from the beacons on the
        track's current floor, ``position`` the live position just
        computed. Each beacon in turn is left out, the position
        is fitted from the rest, and the fit is scored by the sum
        of the remaining beacons' |residuals| against it — a fit
        that leaves the disagreeing beacon out fits the rest
        well, while a fit that keeps it in has to compromise
        between its reading and theirs. The scores accumulate in
        a rolling 20-step tally per exclusion, and the reference
        is the incumbent exclusion's fit — the exclusion only
        changes when a challenger fits a third better, so one
        noisy step cannot flip the reference. The scores are
        compared as means, so a beacon heard less often is not
        favoured for having a shorter tally. The tally still
        scores every exclusion on every step before it settles,
        but the monitor is only fed once every scored exclusion
        holds at least DRIFT_CONSENSUS_SETTLE_STEPS scores: the
        first pick is made on one step's evidence and is wrong
        most of the time, so feeding from step 0 alarms on the
        wrong beacon for the first dozen frames and writes the
        pick's flip into the fed history as a fake decline. The
        caller holds the steps before the tally settles and feeds
        them once it does, against the settled reference — the
        None return is the signal to hold, not to drop. When the
        exclusion changes hands after the tally has settled, this
        method records the change in ``_drift_reference_changed``
        and the caller restarts the monitor's rolling window and
        its long history against the new reference, so no window
        and no long check ever straddles the change. The restart
        fires at the switch only when the new pick beats every
        other exclusion by the same third; a switch that does not
        clear that margin arms ``_drift_pending_flip`` instead,
        and the pick is re-tested on every later settled step —
        the tally window still holds pre-change steps at the
        switch, so a real change of reference can turn decisive
        a few steps later as the window turns over, and the
        restart fires then, late rather than never. A pending
        flip whose pick moves on again is dropped, and a pick
        that never turns decisive is never restarted.
        When fewer than four beacons were heard on this floor no
        exclusion leaves three to fit from, so the live position
        is the reference — the old behaviour — and when a fit
        fails (degenerate geometry) that exclusion is skipped
        for the step.
        """
        if len(heard) < 4:
            return (position.x, position.y)
        fits: dict[str, tuple[float, float]] = {}
        for excluded in heard:
            subset = {beacon_id: value
                      for beacon_id, value in heard.items()
                      if beacon_id != excluded}
            try:
                fit = self.engine.estimate_raw(subset)
                score = 0.0
                for beacon_id, observed in subset.items():
                    beacon = self.engine.beacons[beacon_id]
                    exponent = (self.engine.path_loss_exponent
                                if self.engine.path_loss_exponent
                                is not None
                                else beacon.path_loss_exponent)
                    distance = math.hypot(
                        fit[0] - beacon.x, fit[1] - beacon.y)
                    predicted = distance_to_rssi(
                        distance, beacon.rssi_at_1m, exponent)
                    score += abs(observed - predicted)
            except ValueError:
                continue
            fits[excluded] = fit
            scores = self._drift_exclusion_scores.setdefault(
                excluded, deque(maxlen=DRIFT_CONSENSUS_WINDOW))
            scores.append(score)
        if not fits:
            return (position.x, position.y)
        means = {excluded: (sum(self._drift_exclusion_scores[excluded])
                            / len(self._drift_exclusion_scores[excluded]))
                 for excluded in fits}
        best = min(means, key=lambda excluded: means[excluded])
        if (self._drift_exclusion is None
                or self._drift_exclusion not in means):
            self._drift_exclusion = best
        elif (best != self._drift_exclusion
                and means[best] < DRIFT_CONSENSUS_SWITCH_MARGIN
                * means[self._drift_exclusion]):
            self._drift_exclusion = best
            # The reference changed hands after the monitor was
            # already being fed: the rolling window and the long
            # history straddle the change, mixing two references,
            # so _drift_alarms_at restarts both against the new
            # one — but only when the new pick beats every
            # other exclusion by the same margin, not just the
            # incumbent (see the decisive test below). A flip
            # between near-equal fits is noise, and the window
            # is left alone. Nothing was fed yet when the tally
            # is still settling, so a change before the first
            # feed is not a change of hands: the held steps are
            # fed against the settled reference below.
            if self._drift_settled and len(means) >= 2:
                runner_up = min(score for excluded, score
                                in means.items()
                                if excluded != best)
                if (means[best] < DRIFT_CONSENSUS_SWITCH_MARGIN
                        * runner_up):
                    self._drift_reference_changed = True
                    self._drift_pending_flip = None
                else:
                    # The reference changed hands, but the new
                    # pick does not beat every other exclusion
                    # by the same third — the tally window still
                    # holds pre-change steps, so the flip may
                    # yet turn decisive as the window turns
                    # over. Remember it: the re-test below runs
                    # the same decisive test on this pick at
                    # every later settled step, and fires the
                    # restart the moment it passes, instead of
                    # testing only at the switch instant, when
                    # the window has not caught up yet.
                    self._drift_pending_flip = best
        # The tally is still settling: every scored exclusion
        # needs its settle share of steps before the monitor is
        # fed, so the first fed reading is already against the
        # settled reference. The pick keeps updating above, so
        # when the tally settles the reference is the settled
        # pick, not the first step's guess.
        if min(len(self._drift_exclusion_scores[excluded])
               for excluded in fits) < DRIFT_CONSENSUS_SETTLE_STEPS:
            return None
        self._drift_settled = True
        if self._drift_pending_flip is not None:
            if self._drift_exclusion != self._drift_pending_flip:
                # The pick moved on again before the pending flip
                # turned decisive — a flip that does not hold is
                # noise, and the pick that replaced it arms its
                # own pending (or fires decisively) above, so
                # there is nothing left to re-test here.
                self._drift_pending_flip = None
            elif (self._drift_pending_flip in means
                    and len(means) >= 2):
                # The pending flip, re-tested: the tally window
                # has turned over enough post-change steps that
                # the new pick now beats every other exclusion
                # by a third. The reference changed hands at the
                # switch, so the window and the long history
                # straddle it — restart both against the new
                # reference, late rather than never. A flip
                # whose pick never turns decisive is left alone:
                # the same gate that decides a real change of
                # reference is the one the restart uses, and a
                # noise flip's tally does not clear it (measured
                # on the 100-seed sweeps: the re-test fires on
                # 3-5 of 100 healthy one-loop seeds, against
                # 23 of 100 mid-walk-quiet ones).
                runner_up = min(score for excluded, score
                                in means.items()
                                if excluded != self._drift_pending_flip)
                if (means[self._drift_pending_flip]
                        < DRIFT_CONSENSUS_SWITCH_MARGIN * runner_up):
                    self._drift_reference_changed = True
                    self._drift_pending_flip = None
        return fits[self._drift_exclusion]

    def _drift_reference_for(self, heard: dict[str, float],
                             live: tuple[float, float]
                             ) -> tuple[float, float]:
        """The consensus reference for a held-back step, now
        that the tally has settled: the position fitted from
        this step's readings with the settled exclusion left
        out. Falls back to the step's live position when too
        few beacons were heard for an exclusion, or when the
        fit fails — the same fallback the live path uses.
        """
        if len(heard) < 4 or self._drift_exclusion is None:
            return live
        subset = {beacon_id: value
                  for beacon_id, value in heard.items()
                  if beacon_id != self._drift_exclusion}
        try:
            return self.engine.estimate_raw(subset)
        except ValueError:
            return live

    def _drift_alarms_at(self, position, heard_now: set[str],
                         rssi: dict[str, float]
                         ) -> tuple[DriftAlarm, ...]:
        """Feed this step to the drift monitor and return the
        beacons alarming now. Empty when the tracker has no
        monitor.

        The monitor gets the consensus reference — the position
        the other beacons agree on, with the most disagreeing
        beacon left out — and the beacons heard in this reading
        that sit on the track's current floor. The monitor is
        floor-aware, so the position carries the floor it was
        estimated on; the same-floor filter stays as defence in
        depth, so a beacon heard through a slab never reaches
        the monitor at all. A step too thin to locate never
        reaches here, so the monitor is only fed positions the
        tracker actually produced. While the consensus tally is
        still settling the step is held back, not dropped: once
        the tally settles the held steps are fed in order
        against the settled reference, then the current step,
        so the monitor's history is the whole walk against one
        reference and the early frames carry no alarms, rather
        than alarms on the wrong beacon while the pick is still
        flipping. A step with too few beacons heard for an
        exclusion is held back the same way when a consensus is
        still forming, and fed against its live position when
        the tally settles; when no consensus ever forms — fewer
        than four beacons heard on every step — there is
        nothing to settle, so the step is fed live as before.
        The reference can still change hands after the tally has
        settled — a beacon going bad mid-walk — and when the new
        pick beats every other exclusion by the same third the
        monitor's rolling window and its long history restart
        against the new reference, so no window and no long
        check ever straddles a real change of reference: a
        window straddling it mixes two references and its
        spread carries the step, which reads a healthy beacon
        as moved, and a long history straddling it reads the
        step as a decline, which names a beacon that went
        quiet in one step a battery sag. A switch that does not
        clear the margin at the switch instant is re-tested on
        every later settled step, and the restart fires the
        moment the pick turns decisive — the tally window still
        holds pre-change steps at the switch, so a real change
        can turn decisive a few steps later. The restart throws
        the window and the history away — and with them, a
        genuine decline's pre-change readings: a real sag
        spanning the change loses the evidence from before it,
        and the long checks go silent until the post-change
        history grows long enough to speak again. A flip between near-equal
        fits is noise, and the window is left alone: restarting
        it against a pick that is itself a noise draw throws
        the window away for nothing.
        """
        if self._drift_monitor is None:
            return ()
        heard = {beacon_id: rssi[beacon_id] for beacon_id in heard_now
                 if self.engine.beacons[beacon_id].floor
                 == position.floor}
        reference = self._drift_reference(heard, position)
        if reference is None or not self._drift_settled:
            # Still settling (or a thin step while a consensus
            # is forming): hold this step for the flush. When
            # no consensus ever forms the tally stays empty and
            # _drift_reference returns the live position with
            # _drift_settled False — but then nothing is held
            # back either, so feed live as before.
            if self._drift_pending or self._drift_exclusion_scores:
                self._drift_pending.append(
                    (heard, position.floor,
                     (position.x, position.y)))
                return ()
            reference = (position.x, position.y)
        if self._drift_reference_changed:
            # The consensus exclusion changed hands since the
            # monitor was last fed: the rolling window straddles
            # the change, mixing two references, so restart it
            # against the new reference — the window rebuilds
            # from the change instead of carrying the step,
            # which reads a healthy beacon as moved — and
            # restart the long history with it, so the level
            # drop, the late decline and the revisit delta do
            # not read the step as a decline and name a beacon
            # that went quiet in one step a battery sag. Only
            # this floor's windows and history restart: another
            # floor's windows were fed against that floor's own
            # reference, and clearing them would unmonitor a
            # floor the walk has already left. The cost is the
            # pre-change evidence: a genuine decline spanning
            # the change loses its earlier readings, and the
            # long checks go silent until the post-change
            # history grows long enough to speak again.
            self._drift_monitor.reset_windows(position.floor)
            self._drift_monitor.reset_long_history(position.floor)
            self._drift_reference_changed = False
        if self._drift_pending:
            # The tally has settled: feed the held steps first,
            # in order, each against the settled reference,
            # then the current step below.
            for held_heard, held_floor, held_live in self._drift_pending:
                held_reference = self._drift_reference_for(
                    held_heard, held_live)
                self._drift_monitor.observe(
                    (held_reference[0], held_reference[1], held_floor),
                    held_heard)
            self._drift_pending.clear()
        self._drift_monitor.observe(
            (reference[0], reference[1], position.floor), heard)
        return tuple(self._drift_monitor.alarms())

    def reset(self) -> None:
        """Forget the track (e.g. when tracking a new device)."""
        self._latest.clear()
        self._seen.clear()
        self._dark.clear()
        self._battery.clear()
        self._last_t = None
        self._last = None
        self._feed_seq = 0
        self._drift_exclusion_scores.clear()
        self._drift_exclusion = None
        self._drift_pending.clear()
        self._drift_settled = False
        self._drift_reference_changed = False
        self._drift_pending_flip = None
        self._plan_t0 = None
        if self._drift_monitor is not None:
            self._drift_monitor.reset()
        self.engine.reset()


@dataclass(frozen=True)
class TrackReport:
    """How a live track scored against ground truth.

    ``steps`` is how many ground-truth steps were scored,
    ``located`` how many of them produced a live position, and
    ``coverage`` is ``located / steps`` — the share of the walk the
    tracker actually located, so a track starved by dead beacons
    shows up as low coverage rather than silently short. The error
    figures are the Euclidean distance between the live position
    and the true position, over the located steps only: mean,
    median, 90th percentile, and worst step. ``floor_accuracy`` is
    the share of located steps whose floor was right, or None when
    the ground truth carries no floors.

    Validated at construction (v0.158.0), following the
    ``DriftClassification`` (v0.156.0) and
    ``RewalkConfirmation`` (v0.157.0) audits: at least one step
    and one located step (the scorer refuses a walk with
    nothing located rather than reporting zeroes), no more
    located than scored, finite numbers normalised to float —
    coverage in (0, 1] and exactly ``located / steps``, the
    error figures not negative with median no worse than the
    90th percentile, neither worse than the worst step, and
    the mean no worse than the worst step either — and a
    floor accuracy of None or in [0, 1]. The whole input's
    types and finiteness are checked before any range or
    consistency, so the error names the field that is
    actually bad. Beyond those definitional relations the
    figures are not cross-gated: a mean above the 90th
    percentile (a skewed walk) or below the median, and a
    floor accuracy that is not a whole share of the located
    steps, still construct as before.
    """

    steps: int
    located: int
    coverage: float
    mean_error_m: float
    median_error_m: float
    p90_error_m: float
    max_error_m: float
    floor_accuracy: float | None

    def __post_init__(self) -> None:
        # Whole input first: every field's type and finiteness
        # before any range or consistency, so a nan mean beside
        # zero steps names the mean.
        for field in ("steps", "located"):
            value = getattr(self, field)
            if (not isinstance(value, int)
                    or isinstance(value, bool)):
                raise ValueError(
                    f"track report {field} must be an int of "
                    f"at least 1: got {value!r}")
        numbers = {}
        for field in ("coverage", "mean_error_m",
                      "median_error_m", "p90_error_m",
                      "max_error_m"):
            numbers[field] = _finite_float(
                getattr(self, field), field)
        if self.floor_accuracy is not None:
            numbers["floor_accuracy"] = _finite_float(
                self.floor_accuracy, "floor_accuracy")
        # Then ranges and the definitional relations.
        for field in ("steps", "located"):
            if getattr(self, field) < 1:
                raise ValueError(
                    f"track report {field} must be an int of "
                    f"at least 1: got {getattr(self, field)!r}")
        if self.located > self.steps:
            raise ValueError(
                f"track report located ({self.located!r}) "
                f"exceeds steps ({self.steps!r})")
        if not 0.0 < numbers["coverage"] <= 1.0:
            raise ValueError(
                "track report coverage must be in (0.0, 1.0]: "
                f"got {self.coverage!r}")
        if numbers["coverage"] != self.located / self.steps:
            raise ValueError(
                f"track report coverage ({self.coverage!r}) "
                "is not located / steps "
                f"({self.located / self.steps!r})")
        for field in ("mean_error_m", "median_error_m",
                      "p90_error_m", "max_error_m"):
            if numbers[field] < 0:
                raise ValueError(
                    f"track report {field} must not be "
                    f"negative: got {getattr(self, field)!r}")
        if numbers["median_error_m"] > numbers["p90_error_m"]:
            raise ValueError(
                "track report median_error_m "
                f"({self.median_error_m!r}) exceeds "
                f"p90_error_m ({self.p90_error_m!r})")
        for field in ("mean_error_m", "p90_error_m"):
            if numbers[field] > numbers["max_error_m"]:
                raise ValueError(
                    f"track report {field} "
                    f"({getattr(self, field)!r}) exceeds "
                    f"max_error_m ({self.max_error_m!r})")
        if "floor_accuracy" in numbers and not (
                0.0 <= numbers["floor_accuracy"] <= 1.0):
            raise ValueError(
                "track report floor_accuracy must be in "
                f"[0.0, 1.0]: got {self.floor_accuracy!r}")
        for field, value in numbers.items():
            object.__setattr__(self, field, value)

    def to_dict(self) -> dict:
        """JSON-friendly form, for dashboards and regression logs."""
        return {
            "steps": self.steps,
            "located": self.located,
            "coverage": self.coverage,
            "mean_error_m": self.mean_error_m,
            "median_error_m": self.median_error_m,
            "p90_error_m": self.p90_error_m,
            "max_error_m": self.max_error_m,
            "floor_accuracy": self.floor_accuracy,
        }


def _score_positions(
        positions: list[LivePosition | None],
        truth: list[tuple[float, float] | tuple[float, float, int]]
        ) -> tuple[list[float], int, int]:
    """The per-step errors behind a track report.

    Returns the Euclidean error of every located step (in order),
    how many steps were located, and how many of those got the
    floor right. ``None`` positions are skipped, not scored — a
    step too thin to locate has no error to summarise.
    """
    errors: list[float] = []
    floors_right = 0
    located = 0
    for position, point in zip(positions, truth):
        if position is None:
            continue
        located += 1
        errors.append(math.hypot(position.x - point[0],
                                 position.y - point[1]))
        if len(point) == 3 and position.floor == point[2]:
            floors_right += 1
    return errors, located, floors_right


def _report_from_errors(errors: list[float], steps: int, located: int,
                        floors_right: int, has_floor: bool) -> TrackReport:
    """Build a ``TrackReport`` from a scored error list.

    Raises ValueError when no step was located — with nothing
    located there is no error to summarise, and a report of
    zeroes would hide the failure.
    """
    if not errors:
        raise ValueError("no step was located, nothing to score")
    errors = sorted(errors)
    p90_index = max(0, math.ceil(0.9 * len(errors)) - 1)
    return TrackReport(
        steps=steps,
        located=located,
        coverage=located / steps,
        mean_error_m=statistics.fmean(errors),
        median_error_m=statistics.median(errors),
        p90_error_m=errors[p90_index],
        max_error_m=errors[-1],
        floor_accuracy=(floors_right / located
                        if has_floor else None),
    )


@dataclass(frozen=True)
class MultiDeviceTrackReport:
    """How every device's recorded track scored against truth.

    ``by_device`` is one :class:`TrackReport` per device id, each
    scored against that device's own ground truth, and ``overall``
    is the same report over every device's located steps pooled
    together — so one tag's bad walk cannot hide inside another
    tag's good one, and the ward still gets a single number.
    ``overall.floor_accuracy`` is only set when every device's
    truth carries floors; a device whose truth has no floors
    still gets its own report, with ``floor_accuracy`` None.

    Validated at construction (v0.159.0), following the
    ``TrackReport`` (v0.158.0) audit: ``by_device`` a non-empty
    dict of non-empty string device ids to ``TrackReport``\\ s
    and ``overall`` a ``TrackReport``, agreeing as the pooled
    report the scorer builds — overall steps and located steps
    are the per-device sums, its mean is the located-weighted
    mean of the per-device means, its median and 90th
    percentile lie within the per-device medians and 90th
    percentiles (a pooled quantile cannot sit outside every
    device's), its worst step is the worst device's, and its
    floor accuracy is set exactly when every device's is, as
    their located-weighted share. The whole input's types are
    checked before any emptiness or consistency, so the error
    names the field that is actually bad, and ``by_device`` is
    copied, so later mutation of the caller's dict does not
    rewrite the frozen report. Beyond those pooled relations
    the figures are not cross-gated: a median or 90th
    percentile anywhere inside the per-device range, rather
    than the exact pooled quantile, still constructs.
    """

    by_device: dict[str, TrackReport]
    overall: TrackReport

    def __post_init__(self) -> None:
        # Whole input first: every field's type before any
        # emptiness or consistency, so a string overall beside
        # an empty by_device names the overall.
        if not isinstance(self.by_device, dict):
            raise ValueError(
                "multi-device track report by_device must be a "
                "non-empty dict of device id to TrackReport: "
                f"got {self.by_device!r}")
        for device_id, report in self.by_device.items():
            if not isinstance(device_id, str) or not device_id:
                raise ValueError(
                    "multi-device track report by_device keys "
                    "must be non-empty string device ids: "
                    f"got {device_id!r}")
            if not isinstance(report, TrackReport):
                raise ValueError(
                    "multi-device track report by_device"
                    f"[{device_id!r}] must be a TrackReport: "
                    f"got {report!r}")
        if not isinstance(self.overall, TrackReport):
            raise ValueError(
                "multi-device track report overall must be a "
                f"TrackReport: got {self.overall!r}")
        # Then emptiness and the pooled relations.
        if not self.by_device:
            raise ValueError(
                "multi-device track report by_device must be a "
                "non-empty dict of device id to TrackReport: "
                f"got {self.by_device!r}")
        reports = list(self.by_device.values())
        overall = self.overall
        for field in ("steps", "located"):
            total = sum(getattr(report, field)
                        for report in reports)
            if getattr(overall, field) != total:
                raise ValueError(
                    f"multi-device track report overall {field} "
                    f"({getattr(overall, field)!r}) is not the "
                    f"sum over by_device ({total!r})")
        # The located-weighted mean, scaled by the worst
        # device mean so huge errors cannot overflow the sum.
        scale = max(report.mean_error_m for report in reports)
        if scale > 0.0:
            mean = scale * math.fsum(
                (report.mean_error_m / scale)
                * (report.located / overall.located)
                for report in reports)
        else:
            mean = 0.0
        if not math.isclose(overall.mean_error_m, mean,
                            rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                "multi-device track report overall "
                f"mean_error_m ({overall.mean_error_m!r}) is "
                "not the located-weighted mean over by_device "
                f"({mean!r})")
        for field in ("median_error_m", "p90_error_m"):
            low = min(getattr(report, field)
                      for report in reports)
            high = max(getattr(report, field)
                       for report in reports)
            if not low <= getattr(overall, field) <= high:
                raise ValueError(
                    "multi-device track report overall "
                    f"{field} ({getattr(overall, field)!r}) "
                    "lies outside the by_device range "
                    f"[{low!r}, {high!r}]")
        worst = max(report.max_error_m for report in reports)
        if overall.max_error_m != worst:
            raise ValueError(
                "multi-device track report overall "
                f"max_error_m ({overall.max_error_m!r}) is not "
                f"the worst by_device max_error_m ({worst!r})")
        if any(report.floor_accuracy is None
               for report in reports):
            if overall.floor_accuracy is not None:
                raise ValueError(
                    "multi-device track report overall "
                    "floor_accuracy must be None when a "
                    "by_device report has none: "
                    f"got {overall.floor_accuracy!r}")
        elif overall.floor_accuracy is None:
            raise ValueError(
                "multi-device track report overall "
                "floor_accuracy must be set when every "
                "by_device report has one: got None")
        else:
            share = math.fsum(
                report.floor_accuracy * report.located
                for report in reports) / overall.located
            if not math.isclose(overall.floor_accuracy, share,
                                rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    "multi-device track report overall "
                    "floor_accuracy "
                    f"({overall.floor_accuracy!r}) is not the "
                    "located-weighted share over by_device "
                    f"({share!r})")
        object.__setattr__(self, "by_device",
                           dict(self.by_device))

    def to_dict(self) -> dict:
        """JSON-friendly form, for dashboards and regression logs."""
        return {
            "by_device": {device_id: report.to_dict()
                          for device_id, report in self.by_device.items()},
            "overall": self.overall.to_dict(),
        }


def evaluate_multi_device_track(
        tracks: dict[str, list[LivePosition | None]],
        truths: dict[str, list[tuple[float, float]
                            | tuple[float, float, int]]]
        ) -> MultiDeviceTrackReport:
    """Score every device's recorded track against its own truth.

    ``tracks`` is one recorded track per device id — the lists
    :meth:`beacon.multi_device.MultiDeviceTracker.tracks` returns,
    one ``LivePosition`` (or None, for a reading too thin to
    locate) per reading, in feed order — and ``truths`` is the
    matching ground truth per device, one ``(x, y)`` per step, or
    ``(x, y, floor)`` when the walk changes floor. Each device is
    scored with :func:`evaluate_live_track`, so the same rules
    apply per device: the two lists for a device must be the same
    length, a device's truth must not mix two- and three-tuples,
    and a device with nothing located raises instead of reporting
    zeroes. The overall report pools every device's located
    errors, so its 90th percentile and worst step are computed
    over the pooled errors, not averaged from the per-device
    figures.

    Raises ValueError on an empty set of tracks, or when the
    tracks and the truths name different devices.
    """
    if not tracks:
        raise ValueError("cannot score an empty set of tracks")
    if set(tracks) != set(truths):
        raise ValueError(
            f"tracks name {sorted(tracks)} but truths name "
            f"{sorted(truths)}")
    by_device: dict[str, TrackReport] = {}
    all_errors: list[float] = []
    total_steps = 0
    total_located = 0
    total_floors_right = 0
    all_have_floor = True
    for device_id, positions in tracks.items():
        truth = truths[device_id]
        report = evaluate_live_track(positions, truth)
        by_device[device_id] = report
        errors, located, floors_right = _score_positions(positions,
                                                         truth)
        all_errors.extend(errors)
        total_steps += len(truth)
        total_located += located
        total_floors_right += floors_right
        all_have_floor = all_have_floor and len(truth[0]) == 3
    overall = _report_from_errors(all_errors, total_steps,
                                  total_located, total_floors_right,
                                  all_have_floor)
    return MultiDeviceTrackReport(by_device=by_device, overall=overall)


def evaluate_smoothed_multi_device_track(
        tracks: dict[str, list[LivePosition | None]],
        truths: dict[str, list[tuple[float, float]
                            | tuple[float, float, int]]],
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> MultiDeviceTrackReport:
    """Score every device's recorded track against its own truth,
    after smoothing.

    The same report shape as :func:`evaluate_multi_device_track`
    — one :class:`TrackReport` per device plus the overall report
    over every device's located steps pooled together — but over
    the smoothed positions, so a ward can see what the smoothed
    track the overlay and the replay draw is actually worth
    against the raw track's report. Each device's located steps
    are re-run through the smoother (Rauch-Tung-Striebel by
    default, ``"moving_average"`` as the same opt-out the engine
    offers) and scored against that device's own ground truth;
    a step too thin to locate stays unlocated, so the coverage
    is the raw track's and the smoothed report never claims a
    step the tracker never located.

    ``measurement_noise_m`` is the smoother's measurement-noise
    standard deviation in metres (see
    :func:`beacon.export.smooth_track_rows`): it defaults to
    the per-step geometry noise, so the smoothed positions the
    report scores are the ones the overlay and the replay draw
    from the smoothed export.

    The smoothing is the same :func:`beacon.export.smooth_track_rows`
    the smoothed export uses — the track's rows are smoothed and
    written back onto the track's located steps in order, with
    everything but the (x, y) untouched — so the report scores
    exactly the positions the overlay and the replay draw from
    the smoothed export, and the scoring itself is the shared
    :func:`evaluate_multi_device_track`, so the raw and smoothed
    reports cannot disagree about what counts as an error. The
    import is local because ``beacon.export`` imports this module
    for ``LivePosition``; a top-level import would be circular.

    Raises ValueError on the same inputs the raw scorer rejects
    — an empty set of tracks, tracks and truths naming different
    devices, or a device with nothing located — and on an unknown
    smoothing method, from the smoother.
    """
    from .export import smooth_track_rows, track_rows
    smoothed_tracks: dict[str, list[LivePosition | None]] = {}
    for device_id, positions in tracks.items():
        rows = track_rows(positions)
        if not rows:
            # Nothing located: no rows to smooth, and the shared
            # scorer raises on it exactly as it would for the raw
            # track, instead of reporting zeroes.
            smoothed_tracks[device_id] = list(positions)
            continue
        smoothed_rows = iter(
            smooth_track_rows(rows, method=method, window=window,
                              measurement_noise_m=measurement_noise_m))
        smoothed_positions: list[LivePosition | None] = []
        for position in positions:
            if position is None:
                smoothed_positions.append(None)
                continue
            smoothed = next(smoothed_rows)
            smoothed_positions.append(
                replace(position, x=smoothed["x"], y=smoothed["y"]))
        smoothed_tracks[device_id] = smoothed_positions
    return evaluate_multi_device_track(smoothed_tracks, truths)


def evaluate_smoothed_live_track(
        positions: list[LivePosition | None],
        truth: list[tuple[float, float] | tuple[float, float, int]],
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> TrackReport:
    """Score one live track against ground truth, after smoothing.

    The single-device form of
    :func:`evaluate_smoothed_multi_device_track` — the same
    report shape as :func:`evaluate_live_track`, but over the
    smoothed positions, so the demo summary can show what the
    smoothed track the overlay and the replay draw is actually
    worth against the raw track's numbers. The located steps
    are re-run through the smoother (Rauch-Tung-Striebel by
    default, ``"moving_average"`` as the same opt-out the engine
    offers) and scored against the ground truth; a step too thin
    to locate stays unlocated, so the coverage is the raw
    track's and the smoothed report never claims a step the
    tracker never located.

    ``measurement_noise_m`` is the smoother's measurement-noise
    standard deviation in metres (see
    :func:`beacon.export.smooth_track_rows`): it defaults to
    the per-step geometry noise, so the smoothed positions the
    report scores are the ones the overlay and the replay draw
    from the smoothed export.

    The smoothing is the same :func:`beacon.export.smooth_track_rows`
    the smoothed export uses, and the scoring is the shared
    :func:`evaluate_live_track` itself, so the raw and smoothed
    reports cannot disagree about what counts as an error. The
    import is local because ``beacon.export`` imports this module
    for ``LivePosition``; a top-level import would be circular.

    Raises ValueError on the same inputs the raw scorer rejects
    — an empty walk, mismatched lengths, mixed truth shapes, or
    nothing located — and on an unknown smoothing method, from
    the smoother.
    """
    from .export import smooth_track_rows, track_rows
    rows = track_rows(positions)
    if not rows:
        # Nothing located: no rows to smooth, and the shared
        # scorer raises on it exactly as it would for the raw
        # track, instead of reporting zeroes.
        return evaluate_live_track(positions, truth)
    smoothed_rows = iter(
        smooth_track_rows(rows, method=method, window=window,
                          measurement_noise_m=measurement_noise_m))
    smoothed_positions: list[LivePosition | None] = []
    for position in positions:
        if position is None:
            smoothed_positions.append(None)
            continue
        smoothed = next(smoothed_rows)
        smoothed_positions.append(
            replace(position, x=smoothed["x"], y=smoothed["y"]))
    return evaluate_live_track(smoothed_positions, truth)


def format_report_line(label: str, report: TrackReport) -> str:
    """One summary line for one ``TrackReport``.

    The same fields as the single-device demo summary in
    ``beacon.cli`` — steps, located steps, coverage, mean,
    median, 90th percentile and worst error — with the floor
    accuracy appended when the truth carried floors.
    """
    line = (f"{label}: steps: {report.steps}  "
            f"located: {report.located}  "
            f"coverage: {report.coverage:.2f}  "
            f"mean error: {report.mean_error_m:.2f} m  "
            f"median: {report.median_error_m:.2f} m  "
            f"p90: {report.p90_error_m:.2f} m  "
            f"worst: {report.max_error_m:.2f} m")
    if report.floor_accuracy is not None:
        line += f"  floor accuracy: {report.floor_accuracy:.2f}"
    return line


def format_multi_device_report(report: MultiDeviceTrackReport) -> str:
    """The multi-device track report as printable text.

    One line per device, in first-seen order, plus the overall
    line over every device's located steps pooled together —
    the same fields per line as the single-device demo summary,
    so the per-device lines and the overall line read the same
    way and a ward can compare a tag against the ward at a
    glance.
    """
    lines = [format_report_line(device_id, device_report)
             for device_id, device_report in report.by_device.items()]
    lines.append(format_report_line("overall", report.overall))
    return "\n".join(lines)


def evaluate_live_track(
        positions: list[LivePosition | None],
        truth: list[tuple[float, float] | tuple[float, float, int]]
        ) -> TrackReport:
    """Score a live track against ground truth, step by step.

    ``positions`` is the track — one ``LivePosition`` (or None, for
    a step too thin to locate) per step, in order — and ``truth``
    is the matching ground truth, one ``(x, y)`` per step, or
    ``(x, y, floor)`` when the walk changes floor. The two lists
    must be the same length: feed a recorded walk through a
    ``LiveTracker`` step by step and collect the positions it
    returns, in the same order as the walk's steps.

    Raises ValueError on an empty walk, on mismatched lengths, on
    truth entries that mix two- and three-tuples, or when no step
    was located at all — with no located steps there is no error
    to summarise, and a report of zeroes would hide the failure.
    """
    if not truth:
        raise ValueError("cannot score an empty walk")
    if len(positions) != len(truth):
        raise ValueError(
            f"positions ({len(positions)}) and truth ({len(truth)}) "
            "must have the same length")
    has_floor = [len(point) == 3 for point in truth]
    if any(has_floor) and not all(has_floor):
        raise ValueError(
            "truth must be all (x, y) or all (x, y, floor), not mixed")
    errors, located, floors_right = _score_positions(positions, truth)
    return _report_from_errors(errors, len(truth), located,
                               floors_right, all(has_floor))


def parse_line(line: str) -> tuple[float, dict[str, float]]:
    """Parse one stream line: ``{"t": ..., "rssi": {...}}``.

    Returns ``(t, rssi)``. Raises ValueError on a line that is not
    JSON, or that lacks a numeric ``t`` or a ``rssi`` object.
    Non-finite values are rejected too (v0.128.0): Python's JSON
    parser accepts ``NaN``/``Infinity`` literals, and a nan
    timestamp or RSSI used to poison the track instead of
    failing the line.
    """
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not a JSON line: {line.strip()!r}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"stream line must be a JSON object: {line.strip()!r}")
    t = record.get("t")
    rssi = record.get("rssi")
    if not isinstance(t, (int, float)) or isinstance(t, bool):
        raise ValueError(f"stream line needs a numeric 't': {line.strip()!r}")
    if not math.isfinite(t):
        raise ValueError(f"stream line 't' must be finite: {line.strip()!r}")
    if not isinstance(rssi, dict) or not rssi:
        raise ValueError(f"stream line needs a 'rssi' object: {line.strip()!r}")
    readings = {}
    for beacon_id, value in rssi.items():
        if (not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)):
            raise ValueError(
                f"stream line RSSI for {beacon_id!r} must be a "
                f"finite number: {line.strip()!r}")
        readings[str(beacon_id)] = float(value)
    return float(t), readings


def format_output(t: float, position: LivePosition | None,
                  heard: tuple[str, ...],
                  excluded: tuple[ExcludedBeacon, ...] = (),
                  forecasts: tuple[ForecastFlag, ...] = (),
                  forecast_alerts: tuple[str, ...] = (),
                  drift_alarms: tuple[DriftAlarm, ...] = (),
                  drift_alerts: tuple[str, ...] = ()) -> dict:
    """One output line per input line: the live position, or null
    when the reading was too thin to locate, with the fresh beacons
    listed either way so a dashboard can see the track starving —
    and the dark beacons excluded from the estimate, so it can see
    why the track is running on fewer beacons than it started
    with. When the tracker has a deployment plan, a null line
    still carries the forecast flags and alerts, so a dashboard
    sees a beacon about to go dark even on a step that could not
    be located; a located position carries them in its own dict.
    The same holds for the drift monitor: a null line still
    carries the beacons currently alarming, so a dashboard sees a
    beacon going bad even on a step that could not be located.
    """
    if position is None:
        line = {"t": t, "position": None, "heard": list(heard),
                "excluded": [b.to_dict() for b in excluded]}
        if forecasts:
            line["forecasts"] = [flag.to_dict() for flag in forecasts]
            line["forecast_alerts"] = list(forecast_alerts)
        if drift_alarms:
            line["drift_alarms"] = [alarm.to_dict()
                                    for alarm in drift_alarms]
            line["drift_alerts"] = list(drift_alerts)
        return line
    return {"t": t, "position": position.to_dict(),
            "heard": list(heard)}


def default_beacons() -> list[Beacon]:
    """Four beacons, one in each corner of the default 20 x 12 m ward."""
    return [
        Beacon("A", 0.0, 0.0),
        Beacon("B", 20.0, 0.0),
        Beacon("C", 20.0, 12.0),
        Beacon("D", 0.0, 12.0),
    ]


def run_demo(stale_after: float, dark_after: float,
             readmit_after: int,
             sigma_rssi_db: float, output_stream,
             battery_drain_per_hour: float = 0.0,
             plan: DeploymentPlan | None = None,
             forecast_window_hours: float
             = DEFAULT_FORECAST_WINDOW_HOURS,
             drift_monitor: DriftMonitor | None = None,
             drift_beacon: tuple[str, float] | None = None
             ) -> list[LivePosition | None]:
    """Feed a simulated ward walk through the tracker at 1 Hz and
    print one JSON line per step — the mode with no scanner needed.
    With ``battery_drain_per_hour`` above zero, beacon D drains
    at that rate from a full cell, so the walk shows a beacon
    degrading and then going dark mid-track — its battery level
    rides on each live position. With ``plan`` given, each live
    position also carries the plan's forecast flags per beacon,
    with an alert for every beacon whose soonest milestone falls
    inside ``forecast_window_hours``. With ``drift_monitor``
    given, each live position also carries the beacons currently
    alarming on it; ``drift_beacon`` is a ``(id, dB)`` pair that
    offsets one beacon's RSSI by that many dB for the whole demo
    walk, so the demo can show a beacon going bad mid-track.
    Returns the recorded track, so the caller can export it.
    A non-finite drain or drift offset, or a drift beacon the
    ward does not have, is a ValueError (v0.128.0): a nan drain
    used to read as no drain at all, and a nan offset poisoned
    every reading from that beacon. The whole input is
    validated before any walk is simulated or any line printed
    (v0.140.0) — the tracker tunables, plan and drift monitor
    to the constructor's standard, a ``battery_drain_per_hour``
    that is not a finite non-negative number, a
    ``drift_beacon`` that is not an (id, finite offset) pair
    naming a ward beacon, and an ``output_stream`` with no
    ``write`` (``None`` used to print the demo to stdout) all
    raise ValueError and write nothing."""
    if not callable(getattr(output_stream, "write", None)):
        raise ValueError(
            f"output_stream must be a writable stream: "
            f"got {output_stream!r}")
    _check_finite_number(battery_drain_per_hour,
                         "battery_drain_per_hour")
    if battery_drain_per_hour < 0:
        raise ValueError(
            "battery_drain_per_hour must be finite and "
            f"non-negative: got {battery_drain_per_hour!r}")
    beacons = default_beacons()
    if drift_beacon is not None:
        if (not isinstance(drift_beacon, (list, tuple))
                or len(drift_beacon) != 2):
            raise ValueError(
                f"drift_beacon must be an (id, offset_db) pair: "
                f"got {drift_beacon!r}")
        if drift_beacon[0] not in {b.id for b in beacons}:
            raise ValueError(
                f"unknown beacon: {drift_beacon[0]!r}")
        _check_finite_number(drift_beacon[1],
                             "drift_beacon offset")
    engine = PositioningEngine(beacons)
    _check_live_tracker_inputs(
        engine, stale_after, dark_after, readmit_after,
        sigma_rssi_db, plan, forecast_window_hours,
        drift_monitor, ())
    batteries = None
    if battery_drain_per_hour > 0:
        batteries = {"D": BatteryModel(
            drain_rate_per_hour=battery_drain_per_hour)}
    steps = simulate_walk(rectangular_walk(20.0, 12.0, 10), beacons,
                          noise_db=2.0, seed=7, batteries=batteries)
    if drift_beacon is not None:
        beacon_id, offset_db = drift_beacon
        for step in steps:
            if beacon_id in step["rssi"]:
                step["rssi"][beacon_id] += offset_db
    tracker = LiveTracker(engine,
                          stale_after=stale_after,
                          dark_after=dark_after,
                          readmit_after=readmit_after,
                          sigma_rssi_db=sigma_rssi_db,
                          plan=plan,
                          forecast_window_hours=forecast_window_hours,
                          drift_monitor=drift_monitor)
    positions: list[LivePosition | None] = []
    for i, step in enumerate(steps):
        t = float(i)
        position = tracker.feed(step["rssi"], t,
                                battery=step.get("battery"))
        positions.append(position)
        print(json.dumps(format_output(t, position, tracker.heard,
                                       tracker.excluded,
                                       tracker.forecasts,
                                       tracker.forecast_alerts,
                                       tracker.drift_alarms,
                                       tracker.drift_alerts)),
              file=output_stream)
    return positions


def _parse_battery_levels(spec: str) -> dict[str, float]:
    """Parse ``--battery-levels``: ``"A=0.9,B=0.6"`` to a dict.

    A beacon listed twice is an error, not a silent overwrite
    of the first level by the second — the same audit
    ``beacon.cli`` got in v0.127.0, applied to the tracking
    CLIs' own copy of the parser in v0.128.0.
    """
    levels = {}
    for part in spec.split(","):
        beacon_id, level_text = part.split("=", 1)
        beacon_id = beacon_id.strip()
        if beacon_id in levels:
            raise ValueError(
                f"duplicate beacon in --battery-levels: "
                f"{beacon_id!r}")
        levels[beacon_id] = float(level_text)
    return levels


def _deployment_plan(args: argparse.Namespace) -> DeploymentPlan:
    """Build the deployment plan for the default ward.

    Every beacon drains at ``--drain-rate`` per hour from its
    ``--battery-levels`` charge (1.0, fresh, unless listed).
    Raises ValueError for a bad levels spec, an unknown beacon,
    or a level the battery model rejects.
    """
    beacons = default_beacons()
    known_ids = {b.id for b in beacons}
    try:
        levels = _parse_battery_levels(args.battery_levels) \
            if args.battery_levels is not None else {}
    except ValueError as exc:
        if "duplicate" in str(exc):
            raise
        raise ValueError(
            "--battery-levels takes ID=LEVEL,... e.g. A=0.9,D=0.2")
    unknown = sorted(set(levels) - known_ids)
    if unknown:
        raise ValueError(f"unknown beacon: {unknown[0]!r}")
    return plan_deployment(
        {b.id: BatteryModel(drain_rate_per_hour=args.drain_rate)
         for b in beacons},
        levels=levels)


def _reject_flags_off_surface(parser, checks) -> None:
    """Reject flags the selected surface cannot use (v0.128.0).

    The ``beacon.cli`` mode-flag audit (v0.127.0) applied to the
    tracking CLIs: a flag typed off its surface used to be
    silently ignored — ``--battery-drain-per-hour`` on a stream,
    ``--drift-beacon`` without ``--demo``, the forecast inputs
    without ``--forecast``, ``--smoothing-noise-m`` with no
    smoothed output to smooth. ``checks`` is ``(flag, present,
    usable, needs)`` rows; every offending flag is named in one
    exit-2 error. A flag typed at its default asks for nothing
    and stays accepted (the callers encode that in ``present``);
    a flag whose presence is the request (``--battery-levels
    A=1.0``, ``--smoothing-noise-m 2``) is rejected off its
    surface, as in ``beacon.cli``.
    """
    problems = [f"{flag} needs {needs}"
                for flag, present, usable, needs in checks
                if present and not usable]
    if problems:
        parser.error("; ".join(problems))


def _reject_duplicate_output_paths(parser, outputs, inputs=()) -> None:
    """Reject two outputs (or an output and an input) at one path.

    ``--export-json X --export-csv X`` used to write the JSON,
    then overwrite it with the CSV, exit 0 — the first flag's
    output silently destroyed. ``outputs``/``inputs`` are
    ``(flag, path)`` rows; paths compare after ``abspath``, so
    ``./x.json`` and ``x.json`` still collide.
    """
    seen = {}
    for flag, path in inputs:
        if path is not None:
            seen.setdefault(os.path.abspath(path), flag)
    for flag, path in outputs:
        if path is None:
            continue
        key = os.path.abspath(path)
        if key in seen:
            parser.error(
                f"{flag} and {seen[key]} name the same path "
                f"{path!r}; one would overwrite the other")
        seen[key] = flag


def main(argv=None, input_stream=None, output_stream=None) -> int:
    """Stream entry point: read JSON-line readings from stdin, print
    one JSON line per reading with the live position attached.

    ``--demo`` runs a simulated walk instead of reading stdin.
    ``--stale-after`` (seconds), ``--dark-after`` (seconds),
    ``--readmit-after`` (readings) and ``--sigma-rssi`` (dB) tune
    the tracker. ``--forecast`` attaches the deployment plan to
    the tracker, so each live position carries the planner's
    forecast flags per beacon, with an alert for every beacon
    whose soonest milestone falls inside
    ``--forecast-window-hours``; ``--drain-rate`` and
    ``--battery-levels`` build that plan for the default ward.
    ``--drift`` attaches a drift monitor to the tracker, so each
    live position carries the beacons currently alarming on
    drift, with an alert per alarming beacon; ``--drift-beacon``
    (demo only) offsets one beacon's RSSI so the demo shows a
    beacon going bad mid-track.
    ``--export-json`` / ``--export-csv`` save the recorded track
    (one row per located position) to a file a ward dashboard can
    consume, in either mode. ``--export-smoothed-json`` /
    ``--export-smoothed-csv`` save the same track with its
    positions smoothed (Rauch-Tung-Striebel), alongside the raw
    export, so a dashboard can replay the steadier path.
    ``--smoothing-noise-m`` sets one scalar measurement-noise
    stddev in metres for the smoother behind those smoothed
    exports (omit it for the per-step geometry noise; 1.0
    reproduces the pre-0.54.0 numbers, 2.0 the v0.54.0/v0.55.0
    calibrated ones).
    ``input_stream`` / ``output_stream``
    exist so tests can drive the stream without touching
    sys.stdin / sys.stdout.

    Flag audit (v0.128.0, following ``beacon.cli`` v0.127.0):
    every flag must belong to the selected surface — the demo
    knobs (``--battery-drain-per-hour``, ``--drift-beacon``)
    need ``--demo``, the forecast inputs need ``--forecast``,
    ``--smoothing-noise-m`` needs a smoothed export — and a
    non-finite value for any numeric flag is an error (exit
    2), where ``nan``/``inf`` used to pass the ``<= 0`` checks
    and poison or silently no-op the track. Two export flags
    naming one path, and an unwritable export path, are
    errors instead of a silent overwrite or a traceback.
    """
    parser = argparse.ArgumentParser(
        description="Live BLE indoor-positioning tracker: read RSSI "
        "readings as JSON lines and print a live position per reading.")
    parser.add_argument("--demo", action="store_true",
                        help="run a simulated walk instead of reading stdin")
    parser.add_argument("--stale-after", type=float,
                        default=DEFAULT_STALE_AFTER_S,
                        help="seconds before a reading ages out "
                        f"(default: {DEFAULT_STALE_AFTER_S})")
    parser.add_argument("--dark-after", type=float,
                        default=DEFAULT_DARK_AFTER_S,
                        help="seconds unheard before a beacon counts "
                        "as dark and is recorded as excluded "
                        f"(default: {DEFAULT_DARK_AFTER_S})")
    parser.add_argument("--readmit-after", type=int,
                        default=DEFAULT_READMIT_AFTER,
                        help="consecutive readings hearing a dark "
                        "beacon again before it rejoins the estimate "
                        f"(default: {DEFAULT_READMIT_AFTER})")
    parser.add_argument("--sigma-rssi", type=float,
                        default=DEFAULT_SIGMA_RSSI_DB,
                        help="assumed RSSI noise in dB for the confidence "
                        f"ellipse (default: {DEFAULT_SIGMA_RSSI_DB})")
    parser.add_argument("--smoothing-noise-m", type=float,
                        default=None,
                        help="one scalar measurement-noise stddev in "
                        "metres for the smoother behind "
                        "--export-smoothed-json / --export-smoothed-csv "
                        "(omit it for the per-step geometry noise; 1.0 "
                        "reproduces the pre-0.54.0 numbers, 2.0 the "
                        "v0.54.0/v0.55.0 calibrated ones)")
    parser.add_argument("--battery-drain-per-hour", type=float, default=0.0,
                        help="demo only: drain beacon D's battery at "
                        "this fraction of a full charge per hour, so "
                        "the walk shows a beacon degrading and going "
                        "dark mid-track (default: 0, no battery drain)")
    parser.add_argument("--forecast", action="store_true",
                        help="attach the deployment plan to the tracker, "
                        "so each live position carries the planner's "
                        "forecast flags per beacon")
    parser.add_argument("--drift", action="store_true",
                        help="attach a drift monitor to the tracker, "
                        "so each live position carries the beacons "
                        "currently alarming on drift")
    parser.add_argument("--drift-beacon", default=None, metavar="SPEC",
                        help="demo only: offset one beacon's RSSI by "
                        "this many dB for the whole demo walk, "
                        "e.g. A:12 — so the demo shows a beacon "
                        "going bad mid-track (needs --drift)")
    parser.add_argument("--forecast-window-hours", type=float,
                        default=DEFAULT_FORECAST_WINDOW_HOURS,
                        help="hours ahead a forecast milestone must fall "
                        "to alert on the live track "
                        f"(default: {DEFAULT_FORECAST_WINDOW_HOURS})")
    parser.add_argument("--drain-rate", type=float, default=0.05,
                        help="with --forecast: every default beacon's "
                        "battery drain per hour "
                        "(default: 0.05)")
    parser.add_argument("--battery-levels", default=None, metavar="SPEC",
                        help="with --forecast: measured charges, "
                        "e.g. A=0.9,B=0.6,C=0.4,D=0.2 "
                        "(default: all fresh)")
    parser.add_argument("--export-json", default=None, metavar="PATH",
                        help="save the recorded track as JSON to PATH "
                        "(one row per located position)")
    parser.add_argument("--export-csv", default=None, metavar="PATH",
                        help="save the recorded track as CSV to PATH "
                        "(one row per located position)")
    parser.add_argument("--export-smoothed-json", default=None,
                        metavar="PATH",
                        help="save the recorded track as JSON to PATH "
                        "with its positions smoothed "
                        "(Rauch-Tung-Striebel) — the smoothed export "
                        "alongside the raw one")
    parser.add_argument("--export-smoothed-csv", default=None,
                        metavar="PATH",
                        help="save the recorded track as CSV to PATH "
                        "with its positions smoothed "
                        "(Rauch-Tung-Striebel)")
    args = parser.parse_args(argv)
    # Finite first: ``nan <= 0`` is False, so every check below
    # used to wave nan (and most waved inf) through (v0.128.0).
    if not math.isfinite(args.stale_after) or args.stale_after <= 0:
        parser.error("--stale-after must be positive and finite")
    if not math.isfinite(args.dark_after) or args.dark_after <= 0:
        parser.error("--dark-after must be positive and finite")
    if args.dark_after < args.stale_after:
        parser.error("--dark-after must be at least --stale-after")
    if args.readmit_after < 1:
        parser.error("--readmit-after must be at least 1")
    if not math.isfinite(args.sigma_rssi) or args.sigma_rssi <= 0:
        parser.error("--sigma-rssi must be positive and finite")
    if (args.smoothing_noise_m is not None
            and (not math.isfinite(args.smoothing_noise_m)
                 or args.smoothing_noise_m <= 0)):
        parser.error(
            "--smoothing-noise-m must be positive and finite")
    if (not math.isfinite(args.battery_drain_per_hour)
            or args.battery_drain_per_hour < 0):
        parser.error("--battery-drain-per-hour must be finite "
                     "and non-negative")
    if (not math.isfinite(args.forecast_window_hours)
            or args.forecast_window_hours <= 0):
        parser.error(
            "--forecast-window-hours must be positive and finite")
    if not math.isfinite(args.drain_rate) or args.drain_rate < 0:
        parser.error(
            "--drain-rate must be finite and non-negative")
    _reject_flags_off_surface(parser, (
        ("--battery-drain-per-hour",
         args.battery_drain_per_hour != 0.0, args.demo, "--demo"),
        ("--drift-beacon", args.drift_beacon is not None,
         args.demo and args.drift, "--demo --drift"),
        ("--forecast-window-hours",
         args.forecast_window_hours != DEFAULT_FORECAST_WINDOW_HOURS,
         args.forecast, "--forecast"),
        ("--drain-rate", args.drain_rate != 0.05,
         args.forecast, "--forecast"),
        ("--battery-levels", args.battery_levels is not None,
         args.forecast, "--forecast"),
        ("--smoothing-noise-m", args.smoothing_noise_m is not None,
         args.export_smoothed_json is not None
         or args.export_smoothed_csv is not None,
         "--export-smoothed-json or --export-smoothed-csv"),
    ))
    _reject_duplicate_output_paths(parser, (
        ("--export-json", args.export_json),
        ("--export-csv", args.export_csv),
        ("--export-smoothed-json", args.export_smoothed_json),
        ("--export-smoothed-csv", args.export_smoothed_csv),
    ))
    plan = None
    if args.forecast:
        try:
            plan = _deployment_plan(args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    drift_monitor = None
    drift_beacon = None
    if args.drift:
        drift_monitor = DriftMonitor(default_beacons())
    if args.drift_beacon is not None:
        try:
            beacon_id, offset_text = args.drift_beacon.split(":", 1)
            offset_db = float(offset_text)
        except ValueError:
            parser.error("--drift-beacon takes ID:DB, e.g. A:12")
        if not math.isfinite(offset_db):
            parser.error("--drift-beacon offset must be finite")
        if beacon_id not in {b.id for b in default_beacons()}:
            parser.error(f"unknown beacon: {beacon_id!r}")
        drift_beacon = (beacon_id, offset_db)

    if args.demo:
        positions = run_demo(args.stale_after, args.dark_after,
                             args.readmit_after, args.sigma_rssi,
                             output_stream or sys.stdout,
                             battery_drain_per_hour
                             =args.battery_drain_per_hour,
                             plan=plan,
                             forecast_window_hours
                             =args.forecast_window_hours,
                             drift_monitor=drift_monitor,
                             drift_beacon=drift_beacon)
        try:
            _export_track(positions, args.export_json, args.export_csv,
                          args.export_smoothed_json,
                          args.export_smoothed_csv,
                          measurement_noise_m=args.smoothing_noise_m)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0

    tracker = LiveTracker(PositioningEngine(default_beacons()),
                          stale_after=args.stale_after,
                          dark_after=args.dark_after,
                          readmit_after=args.readmit_after,
                          sigma_rssi_db=args.sigma_rssi,
                          plan=plan,
                          forecast_window_hours
                          =args.forecast_window_hours,
                          drift_monitor=drift_monitor)
    source = input_stream if input_stream is not None else sys.stdin
    sink = output_stream if output_stream is not None else sys.stdout
    positions = []
    for line in source:
        if not line.strip():
            continue
        try:
            t, rssi = parse_line(line)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        position = tracker.feed(rssi, t)
        positions.append(position)
        print(json.dumps(format_output(t, position, tracker.heard,
                                       tracker.excluded,
                                       tracker.forecasts,
                                       tracker.forecast_alerts,
                                       tracker.drift_alarms,
                                       tracker.drift_alerts)),
              file=sink)
    try:
        _export_track(positions, args.export_json, args.export_csv,
                      args.export_smoothed_json, args.export_smoothed_csv,
                      measurement_noise_m=args.smoothing_noise_m)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def _export_track(positions: list[LivePosition | None],
                  json_path: str | None, csv_path: str | None,
                  smoothed_json_path: str | None = None,
                  smoothed_csv_path: str | None = None,
                  measurement_noise_m: float | None = None
                  ) -> None:
    """Save a recorded track to the requested export files, if
    any. A track with no steps (an empty stream) has nothing to
    export, so the flags are quietly skipped rather than
    failing a run that streamed nothing. The import is local:
    ``beacon.export`` imports this module for ``LivePosition``,
    so a top-level import here would be circular.
    ``measurement_noise_m`` is the smoother's measurement-noise
    standard deviation in metres for the smoothed exports (see
    :func:`beacon.export.smooth_track_rows`)."""
    from .export import (export_smoothed_track_csv,
                         export_smoothed_track_json, export_track_csv,
                         export_track_json)

    if not positions:
        return
    if json_path is not None:
        export_track_json(positions, json_path)
    if csv_path is not None:
        export_track_csv(positions, csv_path)
    if smoothed_json_path is not None:
        export_smoothed_track_json(positions, smoothed_json_path,
                                   measurement_noise_m=measurement_noise_m)
    if smoothed_csv_path is not None:
        export_smoothed_track_csv(positions, smoothed_csv_path,
                                  measurement_noise_m=measurement_noise_m)


if __name__ == "__main__":
    raise SystemExit(main())
