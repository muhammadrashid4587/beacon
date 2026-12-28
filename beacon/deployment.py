"""Deployment planner: when does each beacon go dark?

A ward full of battery beacons needs a replacement schedule, not a
surprise. ``BatteryModel`` already says how one beacon declines —
linear drain, RSSI loss growing with the square of the charge used,
extra noise growing linearly with it, dark below the cutoff — so
the time to each of those milestones is just algebra on the model,
not a simulation: the level falls linearly, so the hours until any
target level are ``(level_now - level_target) / drain_rate``.

``forecast_beacon`` predicts one beacon's milestones from its model
and its current charge (a measured level, or the model's ``initial``
when the beacon is fresh): hours until it goes dark, hours until
its RSSI loss crosses a threshold (3 dB by default — the point
where the beacon starts pulling estimates noticeably), and hours
until its extra noise crosses a threshold (2 dB by default). A
milestone the beacon never reaches — no drain at all, or dark
before the loss gets that bad — is ``math.inf``, not a made-up
number. ``plan_deployment`` forecasts a whole ward at once,
sorted soonest-dark first, and says when the ward drops below
enough beacons to triangulate.

Pure standard library, no dependencies.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .battery import BatteryModel
from .rssi import _check_finite_number, _finite_float, _plain_str

_STATUSES = ("ok", "degrading", "dark")

# RSSI loss at which a beacon starts pulling estimates noticeably.
# The drift alarm trips at 5 dB; 3 dB is the point worth planning
# around, while the beacon can still be trusted a little longer.
DEFAULT_LOSS_THRESHOLD_DB = 3.0

# Extra RSSI noise at which a beacon's readings are about as noisy
# as the simulator's own base noise (2 dB) — past this, the beacon
# is as much noise as signal.
DEFAULT_NOISE_THRESHOLD_DB = 2.0

# Beacons needed to triangulate. A ward with fewer lit beacons than
# this cannot locate at all, so the plan reports when that happens.
MIN_BEACONS_TO_TRIANGULATE = 3


def _check_beacon_id(beacon_id) -> None:
    # Emptiness read on the plain text (v0.175.0): a str
    # subclass can lie about its truthiness, so an empty id
    # whose __bool__ returns True used to pass and a falsy
    # non-empty id was rejected.
    if isinstance(beacon_id, str):
        beacon_id = _plain_str(beacon_id)
    if not isinstance(beacon_id, str) or not beacon_id:
        raise ValueError(
            f"beacon id must be a non-empty string: {beacon_id!r}")


def _plain_forecasts(forecasts) -> tuple:
    """A forecasts list/tuple's carried entries, as a plain tuple.

    Slicing through the builtin ``__getitem__`` (v0.175.0, as
    tracking's ``_plain_container`` in v0.173.0) bypasses a
    subclass's ``__iter__``/``__len__`` overrides, so what is
    checked is what is stored, and a caller's list is copied
    rather than aliased.
    """
    if isinstance(forecasts, tuple):
        return tuple.__getitem__(forecasts, slice(None))
    if isinstance(forecasts, list):
        return tuple(list.__getitem__(forecasts, slice(None)))
    raise ValueError(
        "deployment plan needs at least one forecast: "
        f"got {forecasts!r}")


def _hours_float(value, label: str) -> float:
    """One horizon's type, returned as a float (inf allowed).

    A bool is not an hour count, a string is not coerced, nan
    is not a horizon (it sorted and compared as neither sooner
    nor later, so a nan-dark beacon produced a swap due now for
    going dark), and an int too large to convert (``10**400``)
    is a ValueError rather than the OverflowError
    ``math.isnan`` raised on it (v0.167.0). The sign is the
    caller's second pass, so a whole input's types can be
    checked before any horizon's negativity.

    The conversion bypasses subclass overrides (re-audited in
    v0.174.0, as ``_finite_float`` was in v0.172.0): a float
    subclass carrying -5 whose ``__float__`` returns 5.0 used
    to pass the sign check and store 5.0, and an int subclass
    could likewise report a different horizon than the one it
    carries. ``float.__float__`` / ``int.__int__`` read the
    carried value, so what is checked is what is stored.
    """
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)):
        raise ValueError(
            f"{label} must be hours from now, 0 or more, or inf "
            f"for never: got {value!r}")
    try:
        hours = (float.__float__(value)
                 if isinstance(value, float)
                 else float(int.__int__(value)))
    except OverflowError:  # an int too large to convert
        hours = math.nan
    if math.isnan(hours):
        raise ValueError(
            f"{label} must be hours from now, 0 or more, or inf "
            f"for never: got {value!r}")
    return hours


def _check_hours(value, label: str) -> float:
    """One forecast horizon: hours from now, or inf for never.

    ``_hours_float`` plus the sign: a milestone in the past is
    0, not negative. Returns the horizon as a float.
    """
    hours = _hours_float(value, label)
    if hours < 0:
        raise ValueError(
            f"{label} must be hours from now, 0 or more, or inf "
            f"for never: got {value!r}")
    return hours


def _status_for(hours_to_dark: float,
                hours_to_rssi_loss_db: float) -> str:
    """The status the horizons imply, as ``forecast_beacon``
    derives it: dark at the cutoff, degrading once the loss
    threshold is crossed, ok before either."""
    if hours_to_dark == 0.0:
        return "dark"
    if hours_to_rssi_loss_db == 0.0:
        return "degrading"
    return "ok"


@dataclass(frozen=True)
class BeaconForecast:
    """When one beacon goes dark, and when it starts lying first.

    ``hours_to_dark`` is the time until the beacon's level hits its
    model's cutoff; ``hours_to_rssi_loss_db`` the time until its
    RSSI loss reaches ``loss_threshold_db``; ``hours_to_extra_noise_db``
    the time until its extra noise reaches ``noise_threshold_db``.
    Any of them is ``math.inf`` when the beacon never gets there —
    a beacon that does not drain never goes dark, and a beacon that
    goes dark first never reaches a loss its cutoff level cannot
    produce. ``status`` is ``dark`` when the beacon is already below
    its cutoff, ``degrading`` when its RSSI loss is already past the
    threshold, and ``ok`` otherwise.

    Validated at construction (v0.133.0, the deployment/schedule
    input audit): a nan loss threshold used to ride in a forecast
    at nan hours, a bool level read as a full cell, and a
    hand-built forecast could claim ``ok`` at 0 hours to dark —
    and the replacement schedule, the ward map and the live-track
    flags then all planned from a forecast no battery model
    could have produced. The status must agree with the
    horizons: ``dark`` is exactly 0 hours to dark, ``degrading``
    is exactly 0 hours to the loss threshold without being dark,
    and a beacon that does not drain reaches each milestone now
    or never.

    Re-audited in v0.167.0 — whole input first, numbers
    normalise to float (see ``__post_init__``). Re-audited
    again in v0.175.0 — every field normalises to its plain
    builtin type (see ``__post_init__``).
    """

    beacon_id: str
    level: float
    drain_rate_per_hour: float
    hours_to_dark: float
    hours_to_rssi_loss_db: float
    hours_to_extra_noise_db: float
    loss_threshold_db: float = DEFAULT_LOSS_THRESHOLD_DB
    noise_threshold_db: float = DEFAULT_NOISE_THRESHOLD_DB
    status: str = "ok"

    def __post_init__(self):
        # Re-audited in v0.167.0, following the
        # FloorLayoutVerdict/LayoutValidation audit
        # (v0.166.0): every field's type and finiteness is
        # checked before the id's emptiness, the level's
        # range, any sign, the no-drain/milestone relations
        # or the status membership, so the error names the
        # field that is actually bad (a level above 1 beside
        # a string drain names the drain; negative hours
        # beside a nan threshold name the threshold; a
        # milestone after the dark beside a non-string
        # status names the status), a horizon too large to
        # convert (10**400) is a ValueError rather than the
        # OverflowError math.isnan raised, and the numbers
        # normalise to float instead of ints riding in where
        # forecast_beacon emits floats.
        # Re-audited again in v0.175.0, following the
        # ForecastFlag/RewalkConfirmation re-audit (v0.174.0):
        # the text fields did not normalise, and subclasses
        # can lie about the checks — an empty beacon_id whose
        # __bool__ returns True constructed, a bogus status
        # whose __eq__ returns True passed membership (only
        # the horizon-agreement check caught it, naming the
        # wrong fault), and a falsy non-empty id was
        # rejected. Emptiness, membership and the status
        # agreement are now read on the plain str each field
        # carries, the numbers already normalise through
        # _finite_float/_hours_float, and the plain values
        # are what is stored.
        if not isinstance(self.beacon_id, str):
            raise ValueError(
                "beacon id must be a non-empty string: "
                f"{self.beacon_id!r}")
        beacon_id = _plain_str(self.beacon_id)
        level = _finite_float(self.level, "level")
        drain = _finite_float(
            self.drain_rate_per_hour, "drain_rate_per_hour")
        hours = {}
        for label, value in (
                ("hours_to_dark", self.hours_to_dark),
                ("hours_to_rssi_loss_db",
                 self.hours_to_rssi_loss_db),
                ("hours_to_extra_noise_db",
                 self.hours_to_extra_noise_db)):
            hours[label] = _hours_float(value, label)
        thresholds = {}
        for label, value in (
                ("loss_threshold_db", self.loss_threshold_db),
                ("noise_threshold_db", self.noise_threshold_db)):
            thresholds[label] = _finite_float(value, label)
        if not isinstance(self.status, str):
            raise ValueError(
                f"forecast status must be one of {_STATUSES}: "
                f"got {self.status!r}")
        status = _plain_str(self.status)
        # Then the emptiness, ranges, signs and relations,
        # on plain values.
        _check_beacon_id(beacon_id)
        if not 0.0 <= level <= 1.0:
            raise ValueError(
                f"level must be in [0, 1]: got {self.level}")
        if drain < 0:
            raise ValueError(
                "drain_rate_per_hour must not be negative: got "
                f"{self.drain_rate_per_hour}")
        for label, value in hours.items():
            if value < 0:
                raise ValueError(
                    f"{label} must be hours from now, 0 or "
                    f"more, or inf for never: got "
                    f"{getattr(self, label)!r}")
            if drain == 0.0 and value not in (0.0, math.inf):
                raise ValueError(
                    f"{label} must be 0 or inf for a beacon that "
                    f"does not drain: got {value!r}")
        for label, value in thresholds.items():
            if value < 0:
                raise ValueError(
                    f"{label} must not be negative: got "
                    f"{getattr(self, label)}")
        # A finite loss/noise milestone is reached no later than
        # the dark: past the cutoff the beacon is quiet, so a
        # threshold it has not crossed by then is never crossed
        # (inf), not crossed after going dark.
        for label in ("hours_to_rssi_loss_db",
                      "hours_to_extra_noise_db"):
            value = hours[label]
            if (math.isfinite(value)
                    and value > hours["hours_to_dark"]):
                raise ValueError(
                    f"{label} ({value}) cannot fall after "
                    f"hours_to_dark ({hours['hours_to_dark']})")
        if status not in _STATUSES:
            raise ValueError(
                f"forecast status must be one of {_STATUSES}: "
                f"got {status!r}")
        expected = _status_for(hours["hours_to_dark"],
                               hours["hours_to_rssi_loss_db"])
        if status != expected:
            raise ValueError(
                f"status {status!r} disagrees with the "
                f"horizons (hours_to_dark={self.hours_to_dark!r}, "
                "hours_to_rssi_loss_db="
                f"{self.hours_to_rssi_loss_db!r}): expected "
                f"{expected!r}")
        object.__setattr__(self, "beacon_id", beacon_id)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "level", level)
        object.__setattr__(self, "drain_rate_per_hour", drain)
        for label, value in hours.items():
            object.__setattr__(self, label, value)
        for label, value in thresholds.items():
            object.__setattr__(self, label, value)

    def to_dict(self) -> dict:
        """JSON-friendly form; never-reached horizons are null."""
        def _hours(value: float) -> float | None:
            return None if math.isinf(value) else value

        return {
            "beacon": self.beacon_id,
            "level": self.level,
            "drain_rate_per_hour": self.drain_rate_per_hour,
            "hours_to_dark": _hours(self.hours_to_dark),
            "hours_to_rssi_loss_db": _hours(self.hours_to_rssi_loss_db),
            "hours_to_extra_noise_db": _hours(self.hours_to_extra_noise_db),
            "loss_threshold_db": self.loss_threshold_db,
            "noise_threshold_db": self.noise_threshold_db,
            "status": self.status,
        }


@dataclass(frozen=True)
class DeploymentPlan:
    """A whole ward's battery forecast, soonest-dark first.

    ``forecasts`` are sorted by ``hours_to_dark`` ascending (a
    beacon that never goes dark sorts last), and
    ``earliest_dark_hours`` is the soonest any beacon goes dark —
    ``math.inf`` when none of them ever does.

    Validated at construction (v0.133.0): the forecasts must be
    a non-empty list/tuple of ``BeaconForecast`` with unique ids,
    soonest-dark first as documented, and ``earliest_dark_hours``
    must be the soonest forecast's own horizon — a duplicated
    beacon, an unsorted plan or a made-up earliest used to flow
    into the schedule's ward deadline and the map legend as if
    a ward had produced them. Re-audited in v0.167.0 — whole
    input first, earliest normalises to float (see
    ``__post_init__``). Re-audited again in v0.175.0 — the
    forecasts container normalises to a plain tuple of its
    carried entries (see ``__post_init__``).
    """

    forecasts: tuple[BeaconForecast, ...]
    earliest_dark_hours: float

    def __post_init__(self):
        # Re-audited in v0.167.0, following the
        # FloorLayoutVerdict/LayoutValidation audit
        # (v0.166.0): every field's type and finiteness is
        # checked before the forecast count, duplicate ids,
        # the soonest-dark order or the earliest's sign, so
        # the error names the field that is actually bad (no
        # forecasts beside a nan earliest names the earliest;
        # a duplicated beacon beside a string earliest names
        # the earliest; an unsorted plan beside a huge-int
        # earliest names the earliest, as a ValueError rather
        # than OverflowError), and the earliest normalises to
        # float instead of an int riding in where
        # plan_deployment emits a float.
        # Re-audited again in v0.175.0, following the
        # ForecastFlag/RewalkConfirmation re-audit (v0.174.0):
        # the forecasts container did not normalise, and a
        # list/tuple subclass can lie about its entries — one
        # carrying valid forecasts whose __iter__/__len__
        # report none was rejected as empty, and one carrying
        # none (or an unsorted ward) whose __iter__ yields a
        # valid ward was checked and stored on the yielded
        # entries, not the carried ones. The carried entries
        # are now read as a plain tuple first, the count,
        # duplicate and soonest-dark checks run on them (the
        # ids are plain str since BeaconForecast's own
        # re-audit above), the earliest already normalises
        # through _hours_float, and the plain tuple is stored.
        forecasts = _plain_forecasts(self.forecasts)
        for forecast in forecasts:
            if not isinstance(forecast, BeaconForecast):
                raise ValueError(
                    f"not a BeaconForecast: {forecast!r}")
        earliest = _hours_float(
            self.earliest_dark_hours, "earliest_dark_hours")
        # Then the count, duplicates, order and sign, on the
        # plain carried entries.
        if not forecasts:
            raise ValueError(
                "deployment plan needs at least one forecast: "
                f"got {forecasts!r}")
        seen = set()
        for forecast in forecasts:
            beacon_id = _plain_str(forecast.beacon_id)
            if beacon_id in seen:
                raise ValueError(
                    "deployment plan has duplicate forecasts for "
                    f"beacon {beacon_id!r}")
            seen.add(beacon_id)
        dark_hours = [f.hours_to_dark for f in forecasts]
        if dark_hours != sorted(dark_hours):
            raise ValueError(
                "deployment plan forecasts must be soonest-dark "
                f"first: got hours_to_dark {dark_hours}")
        if earliest < 0:
            raise ValueError(
                "earliest_dark_hours must be hours from now, 0 "
                f"or more, or inf for never: got "
                f"{self.earliest_dark_hours!r}")
        if earliest != dark_hours[0]:
            raise ValueError(
                "earliest_dark_hours "
                f"({self.earliest_dark_hours!r}) must be the "
                "soonest forecast's hours_to_dark "
                f"({dark_hours[0]!r})")
        object.__setattr__(self, "forecasts", forecasts)
        object.__setattr__(
            self, "earliest_dark_hours", earliest)

    def hours_until_fewer_than(self, n_beacons: int) -> float:
        """Hours until fewer than ``n_beacons`` are still lit.

        The ward loses its nth beacon when the (len - n + 1)-th
        soonest beacon goes dark: with four beacons, fewer than
        three remain once the second beacon goes dark. Returns
        ``math.inf`` when that never happens — not enough beacons
        drain — and 0.0 when the ward is already below the count.
        """
        if (not isinstance(n_beacons, int)
                or isinstance(n_beacons, bool) or n_beacons < 1):
            raise ValueError(
                "n_beacons must be an int of at least 1: got "
                f"{n_beacons!r}")
        dark_hours = sorted(f.hours_to_dark for f in self.forecasts)
        already_dark = sum(1 for h in dark_hours if h == 0.0)
        lit = len(dark_hours) - already_dark
        if lit < n_beacons:
            return 0.0
        # The (len - n + 1)-th darkening drops the lit count to n - 1.
        index = len(dark_hours) - n_beacons
        return dark_hours[index]

    def to_dict(self) -> dict:
        """JSON-friendly form; never-reached horizons are null."""
        return {
            "forecasts": [f.to_dict() for f in self.forecasts],
            "earliest_dark_hours": (
                None if math.isinf(self.earliest_dark_hours)
                else self.earliest_dark_hours),
            "hours_until_fewer_than_three": (
                None
                if math.isinf(
                    self.hours_until_fewer_than(
                        MIN_BEACONS_TO_TRIANGULATE))
                else self.hours_until_fewer_than(
                    MIN_BEACONS_TO_TRIANGULATE)),
        }


def _hours_until_level(model: BatteryModel, level_now: float,
                       target_level: float) -> float:
    """Hours until the level falls to ``target_level``.

    Zero when already there or past it; infinite when the beacon
    does not drain at all.
    """
    if target_level >= level_now:
        return 0.0
    if model.drain_rate_per_hour == 0.0:
        return math.inf
    return (level_now - target_level) / model.drain_rate_per_hour


def _check_level(level, model: BatteryModel, beacon_id) -> None:
    """One measured charge against its model, or None for fresh.

    Shared by ``forecast_beacon`` and ``plan_deployment``'s
    whole-ward pass, so a plan validates every level against
    its own model before forecasting any beacon.
    """
    if level is None:
        return
    _check_finite_number(level, f"level for beacon {beacon_id!r}")
    if not 0.0 <= level <= 1.0:
        raise ValueError(f"level must be in [0, 1]: got {level}")
    if level > model.initial:
        raise ValueError(
            f"level {level} is above the model's initial "
            f"{model.initial}")


def forecast_beacon(
        beacon_id: str, model: BatteryModel, level: float | None = None,
        loss_threshold_db: float = DEFAULT_LOSS_THRESHOLD_DB,
        noise_threshold_db: float = DEFAULT_NOISE_THRESHOLD_DB,
) -> BeaconForecast:
    """Predict one beacon's dark and degradation milestones.

    ``level`` is the beacon's current charge (0 to 1); it defaults
    to the model's ``initial``, for a fresh beacon. A level above
    the model's initial is rejected — a beacon cannot hold more
    charge than it started with — and so are negative thresholds.

    The whole input is validated before any horizon is computed
    (v0.133.0): a nan loss threshold used to forecast nan hours
    to it, an inf noise threshold forecast never, a bool level
    read as a full cell and a bool threshold as 1 dB, a string
    level crashed with TypeError, an empty or non-string id
    forecast a beacon no ward has, and a non-``BatteryModel``
    crashed with AttributeError. Invalid input now raises
    ``ValueError`` and no forecast is produced.
    """
    _check_beacon_id(beacon_id)
    if not isinstance(model, BatteryModel):
        raise ValueError(f"not a BatteryModel: {model!r}")
    _check_level(level, model, beacon_id)
    if level is None:
        level = model.initial
    for label, threshold in (
            ("loss_threshold_db", loss_threshold_db),
            ("noise_threshold_db", noise_threshold_db)):
        _check_finite_number(threshold, label)
        if threshold < 0:
            raise ValueError(
                f"{label} must not be negative: got {threshold}")

    hours_to_dark = _hours_until_level(model, level, model.cutoff)

    # RSSI loss grows with the square of the charge used, so the
    # level at which the loss reaches the threshold is
    # 1 - sqrt(threshold / max_loss). But the beacon goes dark at
    # its cutoff first: if even the loss at the cutoff is below
    # the threshold, the beacon never reads that weak — it just
    # goes quiet.
    if model.rssi_loss_db(level) >= loss_threshold_db:
        # Already past it: 0 exactly, not the float residue of
        # solving for the level that crosses it.
        hours_to_loss = 0.0
    elif model.max_rssi_loss_db == 0.0:
        hours_to_loss = math.inf
    elif model.rssi_loss_db(model.cutoff) < loss_threshold_db:
        hours_to_loss = math.inf
    else:
        level_at_loss = 1.0 - math.sqrt(
            loss_threshold_db / model.max_rssi_loss_db)
        hours_to_loss = _hours_until_level(model, level, level_at_loss)

    # Extra noise grows linearly with the charge used, so the level
    # at which it reaches the threshold is 1 - threshold / max.
    # The same cutoff rule applies: dark first means never.
    if model.extra_noise_db(level) >= noise_threshold_db:
        hours_to_noise = 0.0
    elif model.max_extra_noise_db == 0.0:
        hours_to_noise = math.inf
    elif model.extra_noise_db(model.cutoff) < noise_threshold_db:
        hours_to_noise = math.inf
    else:
        level_at_noise = 1.0 - (
            noise_threshold_db / model.max_extra_noise_db)
        hours_to_noise = _hours_until_level(model, level, level_at_noise)

    if model.is_dark(level):
        status = "dark"
    elif model.rssi_loss_db(level) >= loss_threshold_db:
        status = "degrading"
    else:
        status = "ok"

    return BeaconForecast(
        beacon_id=beacon_id,
        level=level,
        drain_rate_per_hour=model.drain_rate_per_hour,
        hours_to_dark=hours_to_dark,
        hours_to_rssi_loss_db=hours_to_loss,
        hours_to_extra_noise_db=hours_to_noise,
        loss_threshold_db=loss_threshold_db,
        noise_threshold_db=noise_threshold_db,
        status=status,
    )


def plan_deployment(
        models: dict[str, BatteryModel],
        levels: dict[str, float] | None = None,
        loss_threshold_db: float = DEFAULT_LOSS_THRESHOLD_DB,
        noise_threshold_db: float = DEFAULT_NOISE_THRESHOLD_DB,
) -> DeploymentPlan:
    """Forecast a whole ward's beacons, soonest-dark first.

    ``models`` maps beacon id to its ``BatteryModel``; ``levels``
    optionally overrides each beacon's current charge (a measured
    level, rather than the model's fresh-cell initial). Unknown
    ids in ``levels`` are rejected rather than silently ignored.

    The whole ward is validated before any beacon is forecast
    (v0.133.0): ``models`` must be a non-empty mapping of
    non-empty string ids to ``BatteryModel`` (an empty ward used
    to plan as never dark, a list or None crashed, an int id
    forecast a beacon no ward has), ``levels`` a mapping of
    known ids to measured charges — an explicit None is not a
    measurement; leave the beacon out for a fresh cell — and
    the thresholds finite and not negative. One bad level
    rejects the whole plan; no partial plan is produced.
    """
    if not isinstance(models, Mapping) or not models:
        raise ValueError(
            "deployment plan needs a non-empty mapping of beacon "
            f"id to BatteryModel: got {models!r}")
    for beacon_id, model in models.items():
        _check_beacon_id(beacon_id)
        if not isinstance(model, BatteryModel):
            raise ValueError(
                f"model for beacon {beacon_id!r} is not a "
                f"BatteryModel: {model!r}")
    if levels is None:
        levels = {}
    if not isinstance(levels, Mapping):
        raise ValueError(
            "levels must be a mapping of beacon id to measured "
            f"charge: got {levels!r}")
    unknown = [beacon_id for beacon_id in levels
               if beacon_id not in models]
    if unknown:
        raise ValueError(
            "levels given for unknown beacons: "
            + ", ".join(repr(beacon_id) for beacon_id in unknown))
    for beacon_id, level in levels.items():
        if level is None:
            raise ValueError(
                f"level for beacon {beacon_id!r} must be a "
                "measured charge; leave the beacon out of "
                "levels for a fresh cell")
        _check_level(level, models[beacon_id], beacon_id)
    for label, threshold in (
            ("loss_threshold_db", loss_threshold_db),
            ("noise_threshold_db", noise_threshold_db)):
        _check_finite_number(threshold, label)
        if threshold < 0:
            raise ValueError(
                f"{label} must not be negative: got {threshold}")
    forecasts = tuple(sorted(
        (forecast_beacon(beacon_id, model,
                         level=levels.get(beacon_id),
                         loss_threshold_db=loss_threshold_db,
                         noise_threshold_db=noise_threshold_db)
         for beacon_id, model in models.items()),
        key=lambda f: f.hours_to_dark))
    earliest = (forecasts[0].hours_to_dark if forecasts
                else math.inf)
    return DeploymentPlan(forecasts=forecasts, earliest_dark_hours=earliest)
