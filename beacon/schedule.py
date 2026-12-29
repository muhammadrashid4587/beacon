"""Battery-swap replacement schedule: when to change each cell.

The deployment planner forecasts when each beacon goes dark and
when it starts lying first; a ward still needs that as a work
order — which beacon to swap, by when, and why. ``replacement_
schedule`` turns a ``DeploymentPlan`` into that list: one entry
per beacon, soonest swap first, each with the forecast horizon
that drives it (the beacon goes dark, its RSSI loss crosses
3 dB, or its extra noise crosses 2 dB — whichever comes first,
since a beacon that is already lying needs a new cell just as
much as one that is about to go quiet).

The recommended swap is by the first milestone, not by the dark:
by the time a beacon goes dark it has already been pulling
estimates off for hours. ``lead_time_hours`` pulls every swap
earlier by the same margin — order the cells a day ahead and
the schedule says so — floored at zero, so a beacon already
past its milestone is due now, not in the past. A beacon that
never drains never needs a swap, and says so with ``math.inf``
and the reason ``never`` rather than a made-up date.

Pure standard library, no dependencies.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from .deployment import (DeploymentPlan, MIN_BEACONS_TO_TRIANGULATE,
                         _check_beacon_id, _hours_float,
                         _status_for)
from .rssi import _check_finite_number, _plain_str

_STATUSES = ("ok", "degrading", "dark")

# Reasons a beacon is due a swap, in the order they win a tie:
# going dark beats reading weak, and reading weak beats reading
# noisy — the more severe failure drives the work order.
REASON_DARK = "dark"
REASON_LOSS = "3 dB loss"
REASON_NOISE = "2 dB noise"
REASON_NEVER = "never"


def _reason_for(hours_to_dark: float, hours_to_rssi_loss_db: float,
                hours_to_extra_noise_db: float) -> str:
    """The milestone that drives a swap, ties to the severer
    failure: dark beats loss beats noise, and a beacon that
    reaches none of them never needs a swap."""
    soonest_hours, reason = min(
        ((hours_to_dark, REASON_DARK),
         (hours_to_rssi_loss_db, REASON_LOSS),
         (hours_to_extra_noise_db, REASON_NOISE)),
        key=lambda milestone: milestone[0])
    return REASON_NEVER if math.isinf(soonest_hours) else reason


def _plain_entries(entries) -> tuple:
    """An entries list/tuple's carried entries, as a plain tuple.

    Slicing through the builtin ``__getitem__`` (v0.176.0, as
    deployment's ``_plain_forecasts`` in v0.175.0) bypasses a
    subclass's ``__iter__``/``__len__`` overrides, so what is
    checked is what is stored, and a caller's list is copied
    rather than aliased.
    """
    if isinstance(entries, tuple):
        return tuple.__getitem__(entries, slice(None))
    if isinstance(entries, list):
        return tuple(list.__getitem__(entries, slice(None)))
    raise ValueError(
        "replacement schedule needs at least one entry: "
        f"got {entries!r}")


@dataclass(frozen=True)
class SwapEntry:
    """One beacon's recommended battery swap.

    ``swap_by_hours`` is the hours from now until the swap is due
    — the soonest of the beacon's forecast milestones, less any
    lead time — or ``math.inf`` when the beacon never needs one.
    ``reason`` names the milestone that drives the date: ``dark``,
    ``3 dB loss``, ``2 dB noise``, or ``never``. The three
    horizons ride along so a dashboard can show why the date is
    what it is, and ``status`` is the forecast's own status
    (``ok``, ``degrading`` or ``dark``).

    Validated at construction (v0.133.0, the deployment/schedule
    input audit): a hand-built entry could claim a nan swap-by
    under a made-up reason, a ``never`` swap for a beacon going
    dark tomorrow, or a swap due after the milestone that drives
    it — and a dashboard or work order would print it as real.
    The reason must be the soonest milestone (dark wins a tie,
    then loss, then noise, as ``replacement_schedule`` picks
    it), ``never`` exactly when every horizon is ``math.inf``,
    the swap no later than that milestone (lead time only pulls
    it earlier), and the status must agree with the horizons.

    Re-audited in v0.168.0 — whole input first, numbers
    normalise to float (see ``__post_init__``). Re-audited
    again in v0.176.0 — every field normalises to its plain
    builtin type (see ``__post_init__``).
    """

    beacon_id: str
    swap_by_hours: float
    reason: str
    hours_to_dark: float
    hours_to_rssi_loss_db: float
    hours_to_extra_noise_db: float
    status: str

    def __post_init__(self):
        # Re-audited in v0.168.0, following the
        # BeaconForecast/DeploymentPlan audit (v0.167.0):
        # every field's type and finiteness is checked before
        # the id's emptiness, any sign, the reason/status
        # membership or the reason/swap/status relations, so
        # the error names the field that is actually bad (an
        # empty id beside a nan swap-by names the swap-by; a
        # negative swap-by beside a string horizon names the
        # horizon; a reason that disagrees with the horizons
        # beside a non-string status names the status), a
        # horizon too large to convert (10**400) is a
        # ValueError rather than OverflowError, and the hours
        # normalise to float instead of ints riding in where
        # replacement_schedule emits floats.
        # Re-audited again in v0.176.0, following the
        # BeaconForecast/DeploymentPlan re-audit (v0.175.0):
        # the text fields did not normalise, and subclasses
        # can lie about the checks — a bogus reason or status
        # whose __eq__ returns True passed membership (only
        # the horizon-agreement checks caught it, naming the
        # wrong fault), and a falsy non-empty id, reason or
        # status was stored as the subclass it arrived as.
        # Emptiness, membership and the reason/status
        # agreements are now read on the plain str each field
        # carries, the hours already normalise through
        # _hours_float, and the plain values are what is
        # stored.
        if not isinstance(self.beacon_id, str):
            raise ValueError(
                "beacon id must be a non-empty string: "
                f"{self.beacon_id!r}")
        beacon_id = _plain_str(self.beacon_id)
        swap_by = _hours_float(self.swap_by_hours, "swap_by_hours")
        reasons = (REASON_DARK, REASON_LOSS, REASON_NOISE,
                   REASON_NEVER)
        if not isinstance(self.reason, str):
            raise ValueError(
                f"swap reason must be one of {reasons}: "
                f"got {self.reason!r}")
        reason = _plain_str(self.reason)
        hours = {}
        for label, value in (
                ("hours_to_dark", self.hours_to_dark),
                ("hours_to_rssi_loss_db",
                 self.hours_to_rssi_loss_db),
                ("hours_to_extra_noise_db",
                 self.hours_to_extra_noise_db)):
            hours[label] = _hours_float(value, label)
        if not isinstance(self.status, str):
            raise ValueError(
                f"swap status must be one of {_STATUSES}: "
                f"got {self.status!r}")
        status = _plain_str(self.status)
        # Then the emptiness, signs, membership and relations,
        # on plain values.
        _check_beacon_id(beacon_id)
        if swap_by < 0:
            raise ValueError(
                "swap_by_hours must be hours from now, 0 or "
                f"more, or inf for never: got {self.swap_by_hours!r}")
        if reason not in reasons:
            raise ValueError(
                f"swap reason must be one of {reasons}: "
                f"got {reason!r}")
        for label, value in hours.items():
            if value < 0:
                raise ValueError(
                    f"{label} must be hours from now, 0 or "
                    f"more, or inf for never: got "
                    f"{getattr(self, label)!r}")
        expected = _reason_for(hours["hours_to_dark"],
                               hours["hours_to_rssi_loss_db"],
                               hours["hours_to_extra_noise_db"])
        if reason != expected:
            raise ValueError(
                f"reason {reason!r} disagrees with the "
                "horizons "
                f"(dark={self.hours_to_dark!r}, "
                f"loss={self.hours_to_rssi_loss_db!r}, "
                f"noise={self.hours_to_extra_noise_db!r}): "
                f"expected {expected!r}")
        soonest = min(hours.values())
        if math.isinf(soonest):
            if not math.isinf(swap_by):
                raise ValueError(
                    "a beacon that never reaches a milestone "
                    "never needs a swap: swap_by_hours must be "
                    f"inf, got {self.swap_by_hours!r}")
        elif swap_by > soonest:
            raise ValueError(
                f"swap_by_hours ({self.swap_by_hours!r}) cannot "
                "fall after the soonest milestone "
                f"({soonest!r}); lead time only pulls a swap "
                "earlier")
        if status not in _STATUSES:
            raise ValueError(
                f"swap status must be one of {_STATUSES}: "
                f"got {status!r}")
        expected_status = _status_for(
            hours["hours_to_dark"], hours["hours_to_rssi_loss_db"])
        if status != expected_status:
            raise ValueError(
                f"status {status!r} disagrees with the "
                "horizons: expected "
                f"{expected_status!r}")
        object.__setattr__(self, "beacon_id", beacon_id)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "swap_by_hours", swap_by)
        for label, value in hours.items():
            object.__setattr__(self, label, value)

    def due_at(self, now: datetime | None = None) -> datetime | None:
        """The clock time the swap is due, or None when never.

        ``now`` must be a ``datetime`` (v0.133.0): a string used
        to crash with TypeError, and a swap absurdly far out
        overflowed ``timedelta`` — both raise ``ValueError``.
        A never-due swap returns None without reading ``now``.
        """
        if math.isinf(self.swap_by_hours):
            return None
        if now is None:
            now = datetime.now()
        if not isinstance(now, datetime):
            raise ValueError(
                f"now must be a datetime: got {now!r}")
        try:
            return now + timedelta(hours=self.swap_by_hours)
        except OverflowError:
            raise ValueError(
                "swap_by_hours is too far out for a clock time: "
                f"got {self.swap_by_hours!r}") from None

    def to_dict(self) -> dict:
        """JSON-friendly form; a never-due swap is null."""
        def _hours(value: float) -> float | None:
            return None if math.isinf(value) else value

        return {
            "beacon": self.beacon_id,
            "swap_by_hours": _hours(self.swap_by_hours),
            "reason": self.reason,
            "hours_to_dark": _hours(self.hours_to_dark),
            "hours_to_rssi_loss_db": _hours(self.hours_to_rssi_loss_db),
            "hours_to_extra_noise_db": (
                _hours(self.hours_to_extra_noise_db)),
            "status": self.status,
        }


@dataclass(frozen=True)
class ReplacementSchedule:
    """A whole ward's battery swaps, soonest first.

    ``entries`` are sorted by ``swap_by_hours`` ascending (a beacon
    that never needs a swap sorts last), and
    ``ward_deadline_hours`` is when the ward drops below three lit
    beacons and can no longer triangulate at all — the hard
    deadline the swaps must beat, ``math.inf`` when that never
    happens.

    Validated at construction (v0.133.0): the entries must be a
    non-empty list/tuple of ``SwapEntry`` with unique ids,
    soonest swap first as documented, and the ward deadline must
    be the one the entries' own dark horizons imply — a
    duplicated beacon, an unsorted work order or a made-up
    deadline used to print as the ward's real schedule.
    Re-audited in v0.168.0 — whole input first, the deadline
    normalises to float (see ``__post_init__``). Re-audited
    again in v0.176.0 — the entries container normalises to
    a plain tuple of its carried entries (see
    ``__post_init__``).
    """

    entries: tuple[SwapEntry, ...]
    ward_deadline_hours: float

    def __post_init__(self):
        # Re-audited in v0.168.0, following the
        # BeaconForecast/DeploymentPlan audit (v0.167.0):
        # every field's type and finiteness is checked before
        # the entry count, duplicate ids, the soonest-swap
        # order or the deadline's sign, so the error names
        # the field that is actually bad (no entries beside a
        # nan deadline names the deadline; a duplicated
        # beacon beside a string deadline names the deadline;
        # an unsorted schedule beside a huge-int deadline
        # names the deadline, as a ValueError rather than
        # OverflowError), and the deadline normalises to
        # float instead of an int riding in where
        # replacement_schedule emits a float.
        # Re-audited again in v0.176.0, following the
        # BeaconForecast/DeploymentPlan re-audit (v0.175.0):
        # the entries container did not normalise, and a
        # list/tuple subclass can lie about its entries — one
        # carrying valid entries whose __iter__/__len__
        # report none was rejected as empty, and one carrying
        # none (or an unsorted work order) whose __iter__
        # yields a valid schedule was checked and stored on
        # the yielded entries, not the carried ones. The
        # carried entries are now read as a plain tuple
        # first, the count, duplicate, soonest-swap and
        # deadline checks run on them (the ids are plain str
        # since SwapEntry's own re-audit above), the deadline
        # already normalises through _hours_float, and the
        # plain tuple is stored.
        entries = _plain_entries(self.entries)
        for entry in entries:
            if not isinstance(entry, SwapEntry):
                raise ValueError(f"not a SwapEntry: {entry!r}")
        deadline = _hours_float(
            self.ward_deadline_hours, "ward_deadline_hours")
        # Then the count, duplicates, order and sign, on the
        # plain carried entries.
        if not entries:
            raise ValueError(
                "replacement schedule needs at least one entry: "
                f"got {entries!r}")
        seen = set()
        for entry in entries:
            beacon_id = _plain_str(entry.beacon_id)
            if beacon_id in seen:
                raise ValueError(
                    "replacement schedule has duplicate entries "
                    f"for beacon {beacon_id!r}")
            seen.add(beacon_id)
        swap_hours = [e.swap_by_hours for e in entries]
        if swap_hours != sorted(swap_hours):
            raise ValueError(
                "replacement schedule entries must be soonest "
                f"swap first: got swap_by_hours {swap_hours}")
        if deadline < 0:
            raise ValueError(
                "ward_deadline_hours must be hours from now, 0 "
                "or more, or inf for never: got "
                f"{self.ward_deadline_hours!r}")
        expected = _ward_deadline_hours(
            [e.hours_to_dark for e in entries])
        if deadline != expected:
            raise ValueError(
                "ward_deadline_hours "
                f"({self.ward_deadline_hours!r}) disagrees with "
                "the entries' hours_to_dark: expected "
                f"{expected!r}")
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "ward_deadline_hours", deadline)

    def to_dict(self) -> dict:
        """JSON-friendly form; a never-reached deadline is null."""
        return {
            "entries": [entry.to_dict() for entry in self.entries],
            "ward_deadline_hours": (
                None if math.isinf(self.ward_deadline_hours)
                else self.ward_deadline_hours),
        }


def _ward_deadline_hours(dark_hours) -> float:
    """When the ward drops below enough lit beacons to
    triangulate, from the dark horizons alone — the same
    arithmetic as ``DeploymentPlan.hours_until_fewer_than``,
    so a schedule can check its deadline against its entries."""
    ordered = sorted(dark_hours)
    lit = sum(1 for hours in ordered if hours > 0.0)
    if lit < MIN_BEACONS_TO_TRIANGULATE:
        return 0.0
    return ordered[len(ordered) - MIN_BEACONS_TO_TRIANGULATE]


def replacement_schedule(
        plan: DeploymentPlan, lead_time_hours: float = 0.0,
) -> ReplacementSchedule:
    """Turn a deployment plan into a battery-swap work order.

    Each beacon's swap is due at its soonest forecast milestone —
    dark, 3 dB of RSSI loss, or 2 dB of extra noise — pulled
    earlier by ``lead_time_hours`` and floored at zero, so a
    beacon already past a milestone is due now. A negative lead
    time is rejected: a schedule cannot push a swap later than
    the beacon's own forecast.

    The whole input is validated before any entry is built
    (v0.133.0): ``plan`` must be a ``DeploymentPlan`` (its own
    construction now validates the forecasts whole, so a nan
    horizon can no longer schedule a swap due now for going
    dark) and ``lead_time_hours`` a finite, non-negative number
    — a bool used to pull every swap an hour earlier and a
    string crashed with TypeError.
    """
    if not isinstance(plan, DeploymentPlan):
        raise ValueError(f"not a DeploymentPlan: {plan!r}")
    _check_finite_number(lead_time_hours, "lead_time_hours")
    if lead_time_hours < 0:
        raise ValueError(
            "lead_time_hours must not be negative: got "
            f"{lead_time_hours}")

    entries = []
    for forecast in plan.forecasts:
        soonest_hours = min(forecast.hours_to_dark,
                            forecast.hours_to_rssi_loss_db,
                            forecast.hours_to_extra_noise_db)
        reason = _reason_for(forecast.hours_to_dark,
                             forecast.hours_to_rssi_loss_db,
                             forecast.hours_to_extra_noise_db)
        if math.isinf(soonest_hours):
            swap_by = math.inf
        else:
            swap_by = max(0.0, soonest_hours - lead_time_hours)
        entries.append(SwapEntry(
            beacon_id=forecast.beacon_id,
            swap_by_hours=swap_by,
            reason=reason,
            hours_to_dark=forecast.hours_to_dark,
            hours_to_rssi_loss_db=forecast.hours_to_rssi_loss_db,
            hours_to_extra_noise_db=forecast.hours_to_extra_noise_db,
            status=forecast.status,
        ))
    entries.sort(key=lambda entry: entry.swap_by_hours)
    return ReplacementSchedule(
        entries=tuple(entries),
        ward_deadline_hours=plan.hours_until_fewer_than(
            MIN_BEACONS_TO_TRIANGULATE),
    )
