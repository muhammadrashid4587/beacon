"""Live track export: save a recorded track for a ward dashboard.

A live track is only useful while the dashboard is watching it.
A ward that wants the track afterwards — to replay a shift, to
audit where a device went, to feed a dashboard that was not
running at the time — needs the track as a file. This module
exports a recorded track (the ``LivePosition`` values a
``LiveTracker`` emitted, one per step, ``None`` where a step was
too thin to locate) as JSON or CSV, one row per located position:

    timestamp, x, y, floor, confidence ellipse (semi-major,
    semi-minor, angle), beacons used, beacons excluded, coverage,
    battery, planner forecast flags and alerts, drift alarms and
    alerts, the device the track belongs to, and any re-walk
    confirmations the track carries

The coverage on every row is the track's overall located share
(located steps / all steps), so a dashboard can read it off any
row; the file header carries the same figure plus the step counts,
so a track starved by dead beacons shows up as low coverage
rather than silently short. Steps that produced no position are
not rows — there is no position to write — but they are counted
in the coverage, so the file never pretends a starved track was
complete. The forecast flags are the planner's per-beacon
forecast as it stood at that step — the soonest milestone with
its hours remaining — with the plain-language alerts for the
beacons due inside the forecast window, so an exported track is
self-describing about upcoming battery milestones instead of
needing the plan alongside it; a track recorded without a plan
exports empty flags and alerts, so a track without a planner is
unaffected. The drift alarms are the beacons the drift monitor
was alarming on at that step — each with its rolling mean RSSI
residual in dB and how many readings are in its window — with
the plain-language alert per alarming beacon, so an exported
track is self-describing about a beacon going bad mid-shift
too; a track recorded without a monitor exports empty alarms
and alerts. The drift classifications are every beacon's
classification from that monitor at that step — the verdict
(healthy, battery-sag, moved, noisy, uncertain) with the
numbers it rests on — so the export also says what the monitor
thinks is wrong with each beacon, not just which ones are
alarming; a track recorded without a monitor exports empty
classifications. The alarms say only what the monitor establishes —
the monitor's reference is the track's own estimate with its
worst beacon left out, not ground truth, so the alarm names the
beacon that disagrees with the consensus of the others — and the
export carries them as recorded, without claiming a ground-truth
attribution; the same holds for the classifications, which are a
hint from the same consensus-referenced monitor, not a diagnosis.
The re-walk confirmations are what the track so far said, at
each step, about the prior ``battery-sag`` verdicts it was
re-walking (see ``LiveTracker(..., rewalk_of=...)``) — outcome,
reason and the re-walk numbers including its report span — so a
verdict and its re-walk travel in one file; a track that is not
a re-walk exports empty confirmations.

Both formats round-trip: ``load_track_json`` / ``load_track_csv``
read back exactly the rows ``track_rows`` produced, so an export
can be verified by loading it again. JSON floats round-trip
exactly in Python; CSV numbers are written with ``repr`` and
parsed back as floats, so they do too. The beacons used are
semicolon-joined in CSV (``"A;B;C"``) and the excluded beacons
are a JSON string in the CSV field, since an exclusion carries a
free-text reason.

Pure standard library, no dependencies.

A recorded track can also be exported smoothed: the live filter
is causal, so the exported positions lag behind turns and keep
some jitter, and for a recorded walk the future is already
known. ``smooth_track_rows`` re-runs each device's located
positions through the Kalman filter and the Rauch-Tung-Striebel
backward recursion (the same smoothing ``PositioningEngine.
smooth_walk`` performs on a walk), revising each past position
with the observations that came after it, and the smoothed rows
export exactly like the raw ones — same file shape, same
columns, same loaders — so a dashboard can take either file.
The smoothed file's header says it is smoothed, and which
method was used. Only the (x, y) is revised: the timestamp, the
floor, the confidence ellipse, the beacons used and excluded,
the battery, the forecasts and the drift state are the recorded
step's own, carried unchanged — the ellipse is the live
estimate's, not the smoothed position's, so it still reads as
wide as the live geometry was. The smoothed rows also carry
their own ellipse — ``smoothed_ellipse_semi_major_m``,
``smoothed_ellipse_semi_minor_m`` and
``smoothed_ellipse_angle_deg`` — the 95% ellipse from the
smoother's own posterior covariance at that step (see
:func:`beacon.uncertainty.ellipse_from_covariance`), so the
overlay and the replay can draw how much the smoothing trusts
each revised position instead of reusing the live ellipse at
the new point: the smoother has seen the observations that
came after, so its ellipse is tighter than the live one. A
device's series is smoothed separately from every other
device's, so one tag's walk never pulls another tag's
positions, and a series that changes floor is split at the
change — the live filter resets on a floor change, so the
smoother does too — instead of smoothing across two planes.
The moving-average method is available as an opt-out
(``method="moving_average"``), the same filter the engine
offers; it has no covariance, so its smoothed rows carry no
smoothed ellipse — and on a track that is already live-filtered
it adds lag and measures worse than the raw track, so the
Rauch-Tung-Striebel method is the default. A smoothed ellipse
is None where the smoother's covariance was degenerate at
that step, so no ellipse is drawn rather than a made-up one.
"""

import csv
import json
import math
import os

from .drift import DriftAlarm, DriftClassification, RewalkConfirmation
from .filter import (MEASURED_MEASUREMENT_NOISE_M, KalmanFilter,
                     MovingAverageFilter)
from .rssi import _check_finite_number
from .tracking import ExcludedBeacon, ForecastFlag, LivePosition
from .uncertainty import (PositionUncertainty, ellipse_from_covariance,
                          ellipse_rms_sigma)

FORMAT = "beacon-live-track"
FORMAT_VERSION = 1

# CSV column order — fixed, so a dashboard can rely on it.
# ``battery`` was added in v0.25.0; ``forecasts`` and
# ``forecast_alerts`` in v0.32.0; ``drift_alarms`` and
# ``drift_alerts`` in v0.35.0; ``drift_classifications`` in
# v0.36.0; ``device`` in v0.43.0; ``rewalk_confirmations`` in
# v0.107.0, appended after ``device`` so every earlier header is
# a prefix of this one. Files written before v0.107.0 (eighteen
# columns, no confirmations) still load — see
# ``load_track_csv`` — with the confirmations defaulting to
# empty, files before v0.43.0 (seventeen columns, no device)
# load with the device defaulting to None too, and
# files before v0.36.0 (sixteen columns, no drift
# classifications) still load the same way, with the
# classifications defaulting to empty, and files before
# v0.35.0 (fourteen columns, no drift alarms) still load the
# same way.
CSV_FIELDS = (
    "t",
    "x",
    "y",
    "floor",
    "floor_confidence",
    "ellipse_semi_major_m",
    "ellipse_semi_minor_m",
    "ellipse_angle_deg",
    "beacons_used",
    "beacons_excluded",
    "coverage",
    "battery",
    "forecasts",
    "forecast_alerts",
    "drift_alarms",
    "drift_alerts",
    "drift_classifications",
    "device",
    "rewalk_confirmations",
)

# The smoothed export's columns: the raw columns plus the
# smoothed ellipse per step (added in v0.53.0). Only the
# smoothed CSV writers use these — a raw export keeps the
# header it always had, so its bytes do not change — and
# ``load_track_csv`` accepts both headers. A smoothed file
# written before v0.53.0 has the raw header and loads with no
# smoothed ellipse, the same way a raw file does.
SMOOTHED_CSV_FIELDS = CSV_FIELDS + (
    "smoothed_ellipse_semi_major_m",
    "smoothed_ellipse_semi_minor_m",
    "smoothed_ellipse_angle_deg",
)

# --- Export / track-load input audit (v0.137.0) ------------------
# Following the replay audit (v0.136.0): the export and the track
# loaders were the surfaces still taking their input on trust.
# ``track_rows`` exported a nan position, a string ``positions``
# crashed with AttributeError and a string ``heard`` silently
# became one beacon per character; the loaders coerced whatever
# they were handed — a bool ``t`` loaded as 1.0, a string ``x``
# as a float, floor 0.5 as floor 0, nan positions, coverage 0
# on a located row, a header whose steps/coverage disagreed
# with its rows, duplicated beacons/alarms/flags, an orphan
# forecast alert and a partial ellipse all loaded without
# complaint, while a missing field crashed with KeyError and a
# non-dict row with TypeError; and several writers opened (and
# truncated) the output file before validating, so a rejected
# export destroyed the previous file. Every surface now
# validates the whole input first and raises ValueError — one
# bad position/row rejects the whole track, a rejected write
# leaves any existing output file untouched — while every
# legacy shape still loads: missing newer row keys/columns
# default empty, a null forecast horizon is inf, and the demo
# exports load byte-identical rows. Beacon ids may not carry
# ``;``, ``=`` or ``": "`` and alerts may not carry ``;``: the
# CSV joins those fields on exactly those separators, so such a
# value could never round-trip.

_MILESTONES = ("dark", "3 dB loss", "2 dB noise", "never")
_FORECAST_STATUSES = ("ok", "degrading", "dark")
_VERDICTS = ("healthy", "battery-sag", "moved", "noisy", "uncertain")
_REWALK_OUTCOMES = ("confirmed", "refuted", "inconclusive")
_SMOOTHING_METHODS = ("rts", "moving_average")

_ROW_CORE_FIELDS = (
    "t", "x", "y", "floor", "floor_confidence",
    "ellipse_semi_major_m", "ellipse_semi_minor_m",
    "ellipse_angle_deg", "beacons_used", "beacons_excluded",
    "coverage",
)
_ROW_OPTIONAL_FIELDS = (
    "battery", "forecasts", "forecast_alerts", "drift_alarms",
    "drift_alerts", "drift_classifications", "device",
    "rewalk_confirmations",
    "smoothed_ellipse_semi_major_m",
    "smoothed_ellipse_semi_minor_m",
    "smoothed_ellipse_angle_deg",
)


def _check_path(path, label: str) -> None:
    if not isinstance(path, (str, os.PathLike)) \
            or not os.fspath(path):
        raise ValueError(
            f"{label} must be a non-empty path: got {path!r}")


def _check_device(device, label: str = "device") -> None:
    if device is not None and (not isinstance(device, str)
                               or not device):
        raise ValueError(
            f"{label} must be a non-empty string or None: "
            f"got {device!r}")


def _check_id(value, label: str) -> str:
    if not isinstance(value, str) or not value \
            or value.strip() != value \
            or any(sep in value for sep in (";", "=", ": ")):
        raise ValueError(
            f"{label} must be a non-empty beacon id without "
            f"';', '=' or ': ': got {value!r}")
    return value


def _check_text(value, label: str,
                allow_semicolon: bool = False) -> str:
    # Alerts are semicolon-joined in the CSV, so a ';' in one
    # could never round-trip; reasons ride JSON-encoded there
    # and may carry one.
    if not isinstance(value, str) or not value \
            or (not allow_semicolon and ";" in value):
        suffix = "" if allow_semicolon else " without ';'"
        raise ValueError(
            f"{label} must be a non-empty string{suffix}: "
            f"got {value!r}")
    return value


def _check_int(value, label: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) \
            or value < minimum:
        raise ValueError(
            f"{label} must be an int of at least {minimum}: "
            f"got {value!r}")
    return value


def _check_range(value, label: str, low: float, high: float) -> None:
    _check_finite_number(value, label)
    if not low <= value <= high:
        raise ValueError(
            f"{label} must be in [{low}, {high}]: got {value!r}")


def _check_nonnegative(value, label: str) -> None:
    _check_finite_number(value, label)
    if value < 0:
        raise ValueError(
            f"{label} must not be negative: got {value!r}")


def _check_hours(value, label: str) -> float:
    """One forecast horizon in row/file form, as hours.

    Null is the file's never (inf); a float inf is the loaded
    row's form of the same. Anything else must be finite hours
    from now — nan used to load and then label every later
    surface ``in nanh``.
    """
    if value is None:
        return math.inf
    if not isinstance(value, (int, float)) \
            or isinstance(value, bool) \
            or math.isnan(value) or value < 0:
        raise ValueError(
            f"{label} must be hours from now, 0 or more, or "
            f"null/inf for never: got {value!r}")
    return float(value)


def _check_nullable_number(entry: dict, field: str, where: str,
                           kind: str = "finite") -> None:
    value = entry.get(field)
    if value is None:
        return
    label = f"{where} {field}"
    if kind == "nonnegative":
        _check_nonnegative(value, label)
    elif kind == "correlation":
        _check_range(value, label, -1.0, 1.0)
    elif kind == "count":
        _check_int(value, label)
    else:
        _check_finite_number(value, label)


def _check_report_span(entry: dict, where: str, prefix: str) -> None:
    """A battery-report count/sequence triple, when carried."""
    _check_nullable_number(entry, f"{prefix}count", where, "count")
    _check_nullable_number(entry, f"{prefix}first_seq", where,
                           "count")
    _check_nullable_number(entry, f"{prefix}last_seq", where,
                           "count")
    first = entry.get(f"{prefix}first_seq")
    last = entry.get(f"{prefix}last_seq")
    if first is not None and last is not None and last < first:
        raise ValueError(
            f"{where} {prefix}last_seq ({last!r}) is before "
            f"{prefix}first_seq ({first!r})")


def _check_entries(value, where: str, field: str) -> list:
    """One optional nested list: absent/null means none recorded."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{where} {field} must be a list: got {value!r}")
    return list(value)


def _check_entry_keys(entry, where: str, required: tuple,
                      optional: tuple = ()) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{where} is not a dict: {entry!r}")
    for field in required:
        if field not in entry:
            raise ValueError(f"{where} has no {field!r} field")
    unknown = sorted(set(entry) - set(required) - set(optional))
    if unknown:
        raise ValueError(
            f"{where} has unknown fields: {unknown!r}")


def _check_alerts(alerts, known_ids: set, where: str,
                  field: str) -> None:
    """Plain-language alerts: one per beacon, naming a known id.

    An alert naming no flag/alarm on the row used to load and
    then vanish silently on every surface that reads it.
    """
    seen = set()
    for alert in _check_entries(alerts, where, field):
        _check_text(alert, f"{where} {field} alert")
        beacon_id, sep, _rest = alert.partition(": ")
        if not sep or beacon_id not in known_ids:
            raise ValueError(
                f"{where} {field} alert {alert!r} names no "
                f"beacon recorded on the row")
        if beacon_id in seen:
            raise ValueError(
                f"{where} has duplicate {field} alerts for "
                f"beacon {beacon_id!r}")
        seen.add(beacon_id)


def _check_ellipse(row: dict, prefix: str, where: str,
                   required: bool = True) -> None:
    """One ellipse triple: all null (degenerate) or all present.

    A partial ellipse — one axis null, the angle present —
    loaded before and then crashed or drew nonsense downstream;
    the export only ever writes all three or none.
    """
    fields = (f"{prefix}semi_major_m", f"{prefix}semi_minor_m",
              f"{prefix}angle_deg")
    if not any(field in row for field in fields):
        if prefix or not required:
            # A raw row carries no smoothed ellipse keys, and a
            # hand-built row fed to the smoother may carry no
            # live ellipse either.
            return
        raise ValueError(f"{where} has no {fields[0]!r} field")
    for field in fields:
        if field not in row:
            raise ValueError(f"{where} has no {field!r} field")
    major, minor, angle = (row[field] for field in fields)
    if major is None and minor is None and angle is None:
        return
    if major is None or minor is None or angle is None:
        raise ValueError(
            f"{where} {prefix}ellipse fields are partial: "
            f"semi-major, semi-minor and angle are all present "
            f"or all null, "
            f"got {major!r}, {minor!r}, {angle!r}")
    for field, value in zip(fields[:2], (major, minor)):
        _check_finite_number(value, f"{where} {field}")
        if value <= 0:
            raise ValueError(
                f"{where} {field} must be positive: got {value!r}")
    if minor > major:
        raise ValueError(
            f"{where} {prefix}semi_minor_m ({minor!r}) cannot "
            f"exceed {prefix}semi_major_m ({major!r})")
    _check_finite_number(angle, f"{where} {fields[2]}")


def _check_forecasts(row: dict, where: str) -> None:
    flag_ids = set()
    for flag in _check_entries(row.get("forecasts"), where,
                               "forecasts"):
        _check_entry_keys(
            flag, f"{where} forecast flag",
            ("beacon", "milestone", "hours", "status"),
            ("hours_to_dark", "hours_to_rssi_loss_db",
             "hours_to_extra_noise_db"))
        beacon_id = _check_id(flag["beacon"],
                              f"{where} forecast beacon")
        if beacon_id in flag_ids:
            raise ValueError(
                f"{where} has duplicate forecast flags for "
                f"beacon {beacon_id!r}")
        flag_ids.add(beacon_id)
        if flag["milestone"] not in _MILESTONES:
            raise ValueError(
                f"{where} forecast milestone must be one of "
                f"{_MILESTONES}: got {flag['milestone']!r}")
        hours = _check_hours(flag["hours"],
                             f"{where} forecast hours")
        if (flag["milestone"] == "never") != math.isinf(hours):
            raise ValueError(
                f"{where} forecast for {beacon_id!r}: milestone "
                f"{flag['milestone']!r} disagrees with hours "
                f"{flag['hours']!r} (never is null/inf hours, a "
                f"real milestone is finite)")
        if flag["status"] not in _FORECAST_STATUSES:
            raise ValueError(
                f"{where} forecast status must be one of "
                f"{_FORECAST_STATUSES}: got {flag['status']!r}")
        for field in ("hours_to_dark", "hours_to_rssi_loss_db",
                      "hours_to_extra_noise_db"):
            if field in flag:
                _check_hours(flag[field], f"{where} forecast {field}")
    _check_alerts(row.get("forecast_alerts"), flag_ids, where,
                  "forecast_alerts")


def _check_drift(row: dict, where: str) -> None:
    alarm_ids = set()
    for alarm in _check_entries(row.get("drift_alarms"), where,
                                "drift_alarms"):
        _check_entry_keys(alarm, f"{where} drift alarm",
                          ("id", "mean_residual_db", "samples"))
        beacon_id = _check_id(alarm["id"], f"{where} drift alarm id")
        if beacon_id in alarm_ids:
            raise ValueError(
                f"{where} has duplicate drift alarms for beacon "
                f"{beacon_id!r}")
        alarm_ids.add(beacon_id)
        _check_finite_number(alarm["mean_residual_db"],
                             f"{where} drift alarm mean_residual_db")
        _check_int(alarm["samples"], f"{where} drift alarm samples",
                   minimum=1)
    _check_alerts(row.get("drift_alerts"), alarm_ids, where,
                  "drift_alerts")
    seen = set()
    for entry in _check_entries(row.get("drift_classifications"),
                                where, "drift_classifications"):
        entry_where = f"{where} drift classification"
        _check_entry_keys(
            entry, entry_where,
            ("id", "verdict", "mean_residual_db",
             "residual_std_db", "time_slope_db_per_step",
             "time_correlation", "revisit_pairs", "samples",
             "reason"),
            ("floor", "revisit_delta_db", "level_drop_db",
             "level_drop_se_db", "late_decline_db",
             "spread_growth_db", "early_revisit_delta_db",
             "mid_first_spread_growth_db",
             "first_third_spread_db", "acceleration_db_per_step",
             "long_history_readings", "window_span_m",
             "detrended_residual_std_db",
             "battery_telemetry_loss_db", "battery_report_count",
             "battery_report_first_seq", "battery_report_last_seq",
             "residual_distance_correlation",
             "peer_excess_spread_db"))
        beacon_id = _check_id(entry["id"], f"{entry_where} id")
        if beacon_id in seen:
            raise ValueError(
                f"{where} has duplicate drift classifications "
                f"for beacon {beacon_id!r}")
        seen.add(beacon_id)
        if entry["verdict"] not in _VERDICTS:
            raise ValueError(
                f"{entry_where} verdict must be one of "
                f"{_VERDICTS}: got {entry['verdict']!r}")
        if "floor" in entry:
            _check_int(entry["floor"], f"{entry_where} floor",
                       minimum=-10 ** 9)
        _check_finite_number(entry["mean_residual_db"],
                             f"{entry_where} mean_residual_db")
        _check_nonnegative(entry["residual_std_db"],
                           f"{entry_where} residual_std_db")
        _check_finite_number(entry["time_slope_db_per_step"],
                             f"{entry_where} time_slope_db_per_step")
        _check_range(entry["time_correlation"],
                     f"{entry_where} time_correlation", -1.0, 1.0)
        _check_int(entry["revisit_pairs"],
                   f"{entry_where} revisit_pairs")
        _check_int(entry["samples"], f"{entry_where} samples")
        _check_text(entry["reason"], f"{entry_where} reason",
                    allow_semicolon=True)
        for field, kind in (
                ("revisit_delta_db", "finite"),
                ("level_drop_db", "finite"),
                ("level_drop_se_db", "nonnegative"),
                ("late_decline_db", "finite"),
                ("spread_growth_db", "finite"),
                ("early_revisit_delta_db", "finite"),
                ("mid_first_spread_growth_db", "finite"),
                ("first_third_spread_db", "nonnegative"),
                ("acceleration_db_per_step", "finite"),
                ("long_history_readings", "count"),
                ("window_span_m", "nonnegative"),
                ("detrended_residual_std_db", "nonnegative"),
                ("battery_telemetry_loss_db", "finite"),
                ("residual_distance_correlation", "correlation"),
                ("peer_excess_spread_db", "finite")):
            _check_nullable_number(entry, field, entry_where, kind)
        _check_report_span(entry, entry_where, "battery_report_")


def _check_rewalk(row: dict, where: str) -> None:
    seen = set()
    for entry in _check_entries(row.get("rewalk_confirmations"),
                                where, "rewalk_confirmations"):
        entry_where = f"{where} re-walk confirmation"
        _check_entry_keys(
            entry, entry_where,
            ("id", "outcome", "reason", "first_verdict",
             "rewalk_verdict", "rewalk_mean_residual_db"),
            ("rewalk_battery_telemetry_loss_db",
             "rewalk_battery_report_count",
             "rewalk_battery_report_first_seq",
             "rewalk_battery_report_last_seq"))
        beacon_id = _check_id(entry["id"], f"{entry_where} id")
        if beacon_id in seen:
            raise ValueError(
                f"{where} has duplicate re-walk confirmations "
                f"for beacon {beacon_id!r}")
        seen.add(beacon_id)
        if entry["outcome"] not in _REWALK_OUTCOMES:
            raise ValueError(
                f"{entry_where} outcome must be one of "
                f"{_REWALK_OUTCOMES}: got {entry['outcome']!r}")
        _check_text(entry["reason"], f"{entry_where} reason",
                    allow_semicolon=True)
        for field in ("first_verdict", "rewalk_verdict"):
            if entry[field] not in _VERDICTS:
                raise ValueError(
                    f"{entry_where} {field} must be one of "
                    f"{_VERDICTS}: got {entry[field]!r}")
        _check_finite_number(entry["rewalk_mean_residual_db"],
                             f"{entry_where} "
                             f"rewalk_mean_residual_db")
        _check_nullable_number(
            entry, "rewalk_battery_telemetry_loss_db", entry_where)
        _check_report_span(entry, entry_where,
                           "rewalk_battery_report_")


def _check_rows(rows, label: str, allow_empty: bool = False,
                required_fields: tuple = _ROW_CORE_FIELDS
                ) -> list[dict]:
    """Track rows whole, before any export/load/smooth output.

    Every row is checked: finite t/x/y, an int floor, a floor
    confidence and coverage in range, one coverage and
    non-decreasing timestamps per device, whole ellipses, unique
    beacons used/excluded (never both), battery levels in
    [0, 1], and the forecast/drift/re-walk state each row
    carries. Absent optional keys are a track recorded without
    that state (or a file predating it) and stay legal.
    """
    if not isinstance(rows, (list, tuple)) \
            or (not rows and not allow_empty):
        raise ValueError(
            f"{label} must be a non-empty list of track rows: "
            f"got {rows!r}")
    coverage_by_device: dict = {}
    last_t_by_device: dict = {}
    for index, row in enumerate(rows):
        where = f"{label} row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{where} is not a dict: {row!r}")
        for field in required_fields:
            if field not in row:
                raise ValueError(f"{where} has no {field!r} field")
        unknown = sorted(set(row) - set(_ROW_CORE_FIELDS)
                         - set(_ROW_OPTIONAL_FIELDS))
        if unknown:
            raise ValueError(f"{where} has unknown fields: "
                             f"{unknown!r}")
        if "t" in row:
            _check_finite_number(row["t"], f"{where} t")
        _check_finite_number(row["x"], f"{where} x")
        _check_finite_number(row["y"], f"{where} y")
        _check_int(row["floor"], f"{where} floor", minimum=-10 ** 9)
        if "floor_confidence" in row:
            _check_range(row["floor_confidence"],
                         f"{where} floor_confidence", 0.0, 1.0)
        device = row.get("device")
        _check_device(device, f"{where} device")
        if "coverage" in row:
            _check_finite_number(row["coverage"],
                                 f"{where} coverage")
            if not 0.0 < row["coverage"] <= 1.0:
                raise ValueError(
                    f"{where} coverage must be in (0, 1]: a "
                    f"located row means some of the walk was "
                    f"located, got {row['coverage']!r}")
            if coverage_by_device.setdefault(
                    device, row["coverage"]) != row["coverage"]:
                raise ValueError(
                    f"{where} coverage ({row['coverage']!r}) "
                    f"differs from device {device!r}'s earlier "
                    f"rows ({coverage_by_device[device]!r}): one "
                    f"device has one located share")
        if "t" in row:
            if row["t"] < last_t_by_device.get(device, row["t"]):
                raise ValueError(
                    f"{where} t ({row['t']!r}) goes backwards for "
                    f"device {device!r} (previous "
                    f"{last_t_by_device[device]!r})")
            last_t_by_device[device] = row["t"]
        _check_ellipse(row, "ellipse_", where,
                       required="ellipse_semi_major_m"
                       in required_fields)
        _check_ellipse(row, "smoothed_ellipse_", where)
        used = row.get("beacons_used", [])
        if not isinstance(used, (list, tuple)):
            raise ValueError(
                f"{where} beacons_used must be a list: got {used!r}")
        used_ids = [_check_id(beacon_id,
                              f"{where} beacons_used entry")
                    for beacon_id in used]
        if len(set(used_ids)) != len(used_ids):
            raise ValueError(
                f"{where} beacons_used has duplicates: {used!r}")
        excluded_ids = set()
        for entry in _check_entries(row.get("beacons_excluded"),
                                    where, "beacons_excluded"):
            _check_entry_keys(entry, f"{where} excluded beacon",
                              ("id", "reason"))
            beacon_id = _check_id(entry["id"],
                                  f"{where} excluded beacon id")
            if beacon_id in excluded_ids:
                raise ValueError(
                    f"{where} has duplicate excluded beacons "
                    f"{beacon_id!r}")
            excluded_ids.add(beacon_id)
            _check_text(entry["reason"],
                        f"{where} excluded beacon reason",
                        allow_semicolon=True)
        overlap = sorted(set(used_ids) & excluded_ids)
        if overlap:
            raise ValueError(
                f"{where} beacons {overlap!r} are both used and "
                f"excluded")
        battery = row.get("battery")
        if battery is not None:
            if not isinstance(battery, dict):
                raise ValueError(
                    f"{where} battery must be a dict: "
                    f"got {battery!r}")
            for beacon_id, level in battery.items():
                _check_id(beacon_id, f"{where} battery beacon id")
                _check_range(level,
                             f"{where} battery level for "
                             f"{beacon_id!r}", 0.0, 1.0)
        _check_forecasts(row, where)
        _check_drift(row, where)
        _check_rewalk(row, where)
    return list(rows)


def _check_positions(positions, label: str = "positions") -> list:
    """A recorded track whole: LivePosition-or-None per step.

    The nested collections are type-checked here — a string
    ``heard`` used to export as one beacon per character, a
    string ``forecasts`` crashed inside ``to_dict`` — and the
    values themselves are checked on the built rows by
    :func:`_check_rows`, so the export and the loaders enforce
    exactly one row standard.
    """
    if not isinstance(positions, (list, tuple)) or not positions:
        raise ValueError(
            f"{label} must be a non-empty list of LivePosition "
            f"or None: got {positions!r}")
    for index, position in enumerate(positions):
        if position is None:
            continue
        where = f"{label}[{index}]"
        if not isinstance(position, LivePosition):
            raise ValueError(
                f"{where} is not a LivePosition or None: "
                f"{position!r}")
        if position.uncertainty is not None and not isinstance(
                position.uncertainty, PositionUncertainty):
            raise ValueError(
                f"{where} uncertainty is not a "
                f"PositionUncertainty or None: "
                f"{position.uncertainty!r}")
        for field, entry_type in (
                ("heard", str), ("excluded", ExcludedBeacon),
                ("forecasts", ForecastFlag),
                ("forecast_alerts", str), ("drift_alarms", DriftAlarm),
                ("drift_alerts", str),
                ("drift_classifications", DriftClassification),
                ("rewalk_confirmations", RewalkConfirmation)):
            value = getattr(position, field)
            if not isinstance(value, (list, tuple)) or not all(
                    isinstance(entry, entry_type) for entry in value):
                raise ValueError(
                    f"{where} {field} must be a list or tuple of "
                    f"{entry_type.__name__}: got {value!r}")
        battery = position.battery
        if not isinstance(battery, (list, tuple)) or not all(
                isinstance(pair, (list, tuple)) and len(pair) == 2
                for pair in battery):
            raise ValueError(
                f"{where} battery must be a list or tuple of "
                f"(beacon id, level) pairs: got {battery!r}")
        battery_ids = [pair[0] for pair in battery]
        if len(set(map(repr, battery_ids))) != len(battery_ids):
            raise ValueError(
                f"{where} battery has duplicate beacon ids: "
                f"{battery!r}")
    return list(positions)


def _check_smooth_knobs(method, window, measurement_noise_m) -> None:
    """The smoother's knobs, checked even when unused.

    A bad window with the RTS method, or a bad noise with the
    moving average, used to be silently ignored — and a bogus
    method on a track with nothing located exported a header
    naming it.
    """
    if method not in _SMOOTHING_METHODS:
        raise ValueError(
            f"unknown smoothing method: {method!r} (expected "
            f"'rts' or 'moving_average')")
    _check_int(window, "window", minimum=1)
    if measurement_noise_m is not None and (
            not isinstance(measurement_noise_m, (int, float))
            or isinstance(measurement_noise_m, bool)
            or not math.isfinite(measurement_noise_m)
            or measurement_noise_m <= 0):
        raise ValueError(
            "measurement_noise_m must be positive and finite: "
            f"got {measurement_noise_m!r}")


def _no_duplicate_keys(pairs):
    """A JSON object with no repeated key (json.load last-wins)."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def track_rows(positions: list[LivePosition | None],
               device: str | None = None) -> list[dict]:
    """One row per located position in a recorded track.

    ``positions`` is the track — one ``LivePosition`` (or None,
    for a step too thin to locate) per step, in order. Each row
    carries the timestamp, the (x, y) in metres, the floor and
    its confidence, the 95% confidence ellipse (None fields when
    the step's geometry was degenerate), the beacons the estimate
    was built from, the beacons excluded as dark with their
    reasons, the battery level reported for each beacon at that
    step (an empty dict when the readings carried no battery
    state), the planner's forecast flags for that step — one per
    beacon, the soonest milestone with its hours remaining (an
    empty list when the track was recorded without a plan) — and
    the plain-language alerts for the beacons due inside the
    forecast window, the drift alarms for that step — the beacons
    the drift monitor was alarming on, each with its rolling mean
    RSSI residual in dB and how many readings are in its window
    (an empty list when the track was recorded without a monitor)
    — and the plain-language alert per alarming beacon, the drift
    classifications for that step — every beacon's verdict from
    that monitor with the numbers it rests on (an empty list when
    the track was recorded without a monitor) — the re-walk
    confirmations for that step — what the track so far said
    about each prior verdict it re-walks (an empty list when it
    is not a re-walk) — and the track's overall coverage — the
    located share of the walk, the same on every row.

    ``device`` names the device the track belongs to — a patient
    tag, a nurse's badge — so rows from several devices can be
    combined into one multi-device track (see
    :func:`multi_track_rows`) and replayed together. It is None
    for a single unnamed device, so a one-device export is
    unaffected.

    Raises ValueError on an empty track: with no steps there is
    no coverage to report. A track with steps but nothing located
    returns no rows and coverage 0.0 — the starvation is visible
    in the header, not hidden by an error. The whole track is
    validated before any row is produced (v0.137.0): one bad
    position rejects the whole export.
    """
    positions = _check_positions(positions)
    _check_device(device)
    located = sum(1 for position in positions if position is not None)
    coverage = located / len(positions)
    rows = []
    for position in positions:
        if position is None:
            continue
        ellipse = position.uncertainty
        rows.append({
            "t": position.t,
            "x": position.x,
            "y": position.y,
            "floor": position.floor,
            "floor_confidence": position.floor_confidence,
            "ellipse_semi_major_m": (
                None if ellipse is None else ellipse.semi_major),
            "ellipse_semi_minor_m": (
                None if ellipse is None else ellipse.semi_minor),
            "ellipse_angle_deg": (
                None if ellipse is None else ellipse.angle_deg),
            "beacons_used": list(position.heard),
            "beacons_excluded": [b.to_dict() for b in position.excluded],
            "coverage": coverage,
            "battery": {beacon_id: level
                        for beacon_id, level in position.battery},
            "forecasts": [flag.to_dict() for flag in position.forecasts],
            "forecast_alerts": list(position.forecast_alerts),
            "drift_alarms": [alarm.to_dict()
                             for alarm in position.drift_alarms],
            "drift_alerts": list(position.drift_alerts),
            "drift_classifications": [c.to_dict() for c in
                                      position.drift_classifications],
            "device": device,
            "rewalk_confirmations": [
                c.to_dict() for c in position.rewalk_confirmations],
        })
    # The built rows meet the one row standard the loaders
    # enforce, so an export can always be loaded back.
    _check_rows(rows, "track", allow_empty=True)
    return rows


def multi_track_rows(
        tracks: dict[str, list[LivePosition | None]]) -> list[dict]:
    """One combined row list for several devices' tracks.

    ``tracks`` maps each device id to its recorded track — one
    ``LivePosition`` (or None) per step, in order, as
    :func:`track_rows` takes. The rows come back tagged with
    their device, in device order, so a ward dashboard can
    replay a whole shift — every tag at once — from one row
    list (see :func:`beacon.replay.render_track_replay`). Each
    device's rows keep that device's own coverage, so a tag
    starved by dead beacons still shows up as low coverage on
    its own rows rather than being averaged away. Every
    device's track is validated whole first (v0.137.0), so one
    bad device rejects the combined export.
    """
    if not isinstance(tracks, dict) or not tracks:
        raise ValueError(
            "tracks must be a non-empty dict of device id to "
            f"recorded track: got {tracks!r}")
    for device_id, positions in tracks.items():
        _check_device(device_id, "device id")
        if device_id is None:
            raise ValueError("device id must be a non-empty string")
        _check_positions(positions, f"tracks[{device_id!r}]")
    rows = []
    for device_id, positions in tracks.items():
        rows.extend(track_rows(positions, device=device_id))
    _check_rows(rows, "track", allow_empty=True)
    return rows


def multi_track_to_dict(
        tracks: dict[str, list[LivePosition | None]]) -> dict:
    """Serialise several devices' recorded tracks to one combined
    JSON-ready dict.

    ``tracks`` maps each device id to its recorded track, as
    :func:`multi_track_rows` takes. The header aggregates the
    devices — ``steps`` is the total steps across devices
    (including steps too thin to locate), ``located`` the total
    located rows, ``coverage`` the located share overall — while
    each row keeps its own device's coverage, so a starved tag
    still shows up as low coverage on its own rows. The dict
    loads back with :func:`track_from_dict` exactly like a
    single-device export, so the overlay and the replay render
    it the same way they render rows combined by hand.

    Raises ValueError when no device has a track: with no steps
    there is no coverage to report.
    """
    if not tracks:
        raise ValueError("cannot export an empty track")
    rows = multi_track_rows(tracks)
    steps = sum(len(positions) for positions in tracks.values())
    located = len(rows)
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "steps": steps,
        "located": located,
        "coverage": located / steps if steps else 0.0,
        "rows": rows,
    }


def _step_noise_m(row: dict) -> float | None:
    """One row's per-step smoother noise, in metres, from the
    step's own live confidence ellipse — the RMS sigma of the
    ellipse (see :func:`beacon.uncertainty.ellipse_rms_sigma`),
    so a step located by a weak geometry is smoothed on a
    larger noise than a step pinned down from all sides. None
    when the step carries no ellipse (degenerate geometry), so
    the filter falls back to the measured noise for that step.
    """
    major = row.get("ellipse_semi_major_m")
    minor = row.get("ellipse_semi_minor_m")
    angle = row.get("ellipse_angle_deg")
    if major is None or minor is None or angle is None:
        return None
    return ellipse_rms_sigma(
        PositionUncertainty(major, minor, angle))


def _smooth_series(
        positions: list[tuple[float, float]], method: str,
        window: int,
        measurement_noise_m: float | None = None,
        noises_m: list[float | None] | None = None
        ) -> list[tuple[float, float, PositionUncertainty | None]]:
    """One device's (x, y) series, smoothed in order, with the
    smoothed ellipse per step.

    ``"rts"`` feeds the series through a fresh Kalman filter
    and returns the Rauch-Tung-Striebel smoothed positions with
    the 95% ellipse from each step's smoothed posterior
    covariance — each past position revised with the
    observations that came after it, and its ellipse tightened
    by the same revision. A step whose smoothed covariance is
    degenerate carries None instead of a made-up ellipse.
    ``"moving_average"`` runs the moving-average filter over the
    series instead and carries no ellipse at any step, since a
    moving average has no covariance. The caller splits the
    series at floor changes, so a run never spans two planes.

    ``measurement_noise_m`` is the standard deviation, in
    metres, of the position estimates the smoother is fed — the
    filter's measurement-noise variance is its square. When it
    is None (the default) the noise is per step instead of one
    isotropic number for the whole walk: each step is fed with
    the RMS sigma of its own live confidence ellipse, from
    ``noises_m`` (one sigma per position, in order), so the
    filter trusts geometrically strong steps more than weak
    ones — a step with no ellipse in ``noises_m`` falls back to
    the measured ``MEASURED_MEASUREMENT_NOISE_M`` (2 m) for
    that step. A float selects one scalar noise for every step
    instead: 1.0 reproduces the pre-0.54.0 numbers exactly and
    2.0 the v0.54.0/v0.55.0 calibrated ones. The parameter is
    ignored by the moving-average method, which has no noise
    model. Raises ValueError on a scalar noise that is not
    positive and finite for the ``"rts"`` method -- inf/nan
    used to smooth every position to nan instead of failing.
    """
    if method == "rts":
        if (measurement_noise_m is not None
                and (not math.isfinite(measurement_noise_m)
                     or measurement_noise_m <= 0.0)):
            raise ValueError(
                "measurement_noise_m must be positive and finite")
        kalman = KalmanFilter(
            measurement_noise=(measurement_noise_m ** 2
                               if measurement_noise_m is not None
                               else MEASURED_MEASUREMENT_NOISE_M ** 2))
        if measurement_noise_m is None:
            steps = zip(positions,
                        noises_m if noises_m is not None
                        else [None] * len(positions))
            for position, noise_m in steps:
                if noise_m is None:
                    kalman.update(position)
                else:
                    kalman.update(position,
                                  measurement_noise=noise_m ** 2)
        else:
            for position in positions:
                kalman.update(position)
        smoothed = []
        for x, y, cov in kalman.smooth_with_covariance():
            try:
                ellipse = ellipse_from_covariance(cov)
            except ValueError:
                ellipse = None
            smoothed.append((x, y, ellipse))
        return smoothed
    # method == "moving_average": validated by smooth_track_rows.
    average = MovingAverageFilter(window=window)
    return [(x, y, None)
            for x, y in (average.update(position)
                         for position in positions)]


def smooth_track_rows(rows: list[dict], method: str = "rts",
                      window: int = 5,
                      measurement_noise_m: float | None = None
                      ) -> list[dict]:
    """The rows of a recorded track with their positions smoothed.

    ``rows`` is a row list as :func:`track_rows` produces — or as
    :func:`track_from_dict` / :func:`load_track_json` loads back —
    one row per located position, in order. Each row comes back
    with its (x, y) replaced by the smoothed position and
    everything else copied unchanged: the timestamp, the floor,
    the confidence ellipse, the beacons used and excluded, the
    battery, the forecasts, the drift state and the coverage are
    the recorded step's own. Each row also gains the smoothed
    ellipse — ``smoothed_ellipse_semi_major_m``,
    ``smoothed_ellipse_semi_minor_m`` and
    ``smoothed_ellipse_angle_deg`` — the 95% ellipse from the
    smoother's own posterior covariance at that step, so the
    overlay and the replay can draw how much the smoothing
    trusts each revised position; the moving-average method
    carries None there, since it has no covariance, and a step
    whose smoothed covariance was degenerate carries None too.
    The input rows are not modified.

    ``method`` is ``"rts"`` (the default) or ``"moving_average"``:
    the Rauch-Tung-Striebel recursion over a fresh Kalman filter,
    or the moving average over the last ``window`` positions (the
    same opt-out the engine offers). On a track that is already
    live-filtered the moving average adds lag and measures worse,
    so it is the opt-out, not the default. ``measurement_noise_m``
    is the standard deviation, in metres, of the position
    estimates the smoother is fed — the filter's measurement-noise
    variance is its square. When it is None (the default) the
    noise is per step instead of one isotropic number for the
    whole walk: each step is smoothed on the RMS sigma of its
    own live confidence ellipse (see :func:`_step_noise_m`), so
    the filter trusts a step as much as that step's own beacon
    geometry earned — a step with no ellipse falls back to the
    measured ``MEASURED_MEASUREMENT_NOISE_M`` (2 m). Pass a
    float to use one scalar noise for every step instead: 1.0
    reproduces the pre-0.54.0 behaviour exactly, 2.0 the
    v0.54.0/v0.55.0 calibrated one. It is ignored by the
    moving-average method, which has no noise model. Rows from
    several devices are smoothed per device — each device's series
    separately, in that device's own order — so one tag's walk
    never pulls another tag's positions, and the rows come back
    in their original order. A device's series that changes floor
    is split at the change and each run smoothed on its own, the
    way the live filter resets on a floor change.

    Raises ValueError on an empty row list — with no located
    steps there is nothing to smooth — on an unknown method, on
    a window below 1, or on a ``measurement_noise_m`` that is
    not positive and finite. The knobs are checked even when
    the chosen method does not use them, and every row is
    validated whole before any position is smoothed
    (v0.137.0), so a nan row no longer smooths to nan.
    """
    _check_smooth_knobs(method, window, measurement_noise_m)
    # The smoother reads x/y/floor/device and the live
    # ellipse; a hand-built minimal row carrying only those
    # stays legal, and every other field present is validated
    # to the same standard as a full export row.
    rows = _check_rows(rows, "track",
                       required_fields=("x", "y", "floor"))
    smoothed = [dict(row) for row in rows]
    # Row indices per device, in order — None is the unnamed
    # single device, so a one-device track is unaffected.
    by_device: dict[str | None, list[int]] = {}
    for index, row in enumerate(rows):
        by_device.setdefault(row.get("device"), []).append(index)
    for indices in by_device.values():
        # Contiguous runs of one floor, smoothed separately.
        start = 0
        while start < len(indices):
            end = start + 1
            while (end < len(indices)
                   and rows[indices[end]]["floor"]
                   == rows[indices[start]]["floor"]):
                end += 1
            run = indices[start:end]
            positions = [(rows[i]["x"], rows[i]["y"]) for i in run]
            noises = ([_step_noise_m(rows[i]) for i in run]
                      if measurement_noise_m is None else None)
            for i, (x, y, ellipse) in zip(
                    run, _smooth_series(positions, method, window,
                                        measurement_noise_m, noises)):
                smoothed[i]["x"] = x
                smoothed[i]["y"] = y
                smoothed[i]["smoothed_ellipse_semi_major_m"] = (
                    None if ellipse is None else ellipse.semi_major)
                smoothed[i]["smoothed_ellipse_semi_minor_m"] = (
                    None if ellipse is None else ellipse.semi_minor)
                smoothed[i]["smoothed_ellipse_angle_deg"] = (
                    None if ellipse is None else ellipse.angle_deg)
            start = end
    return smoothed


def smoothed_track_to_dict(
        positions: list[LivePosition | None],
        device: str | None = None,
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> dict:
    """Serialise a recorded track to plain JSON-ready data, with
    the positions smoothed (see :func:`smooth_track_rows`).

    The same shape as :func:`track_to_dict` — same format and
    version, same steps, located and coverage, since smoothing
    revises positions without adding or dropping rows — with a
    ``smoothed`` flag and the ``smoothing_method`` in the header,
    so the file says it is smoothed instead of looking like a
    raw export, and with the smoothed ellipse on each row (see
    :func:`smooth_track_rows`). A track with steps but nothing
    located has no rows to smooth, so it exports empty, like the
    raw export. ``measurement_noise_m`` is the smoother's
    measurement-noise standard deviation in metres (see
    :func:`smooth_track_rows`). The knobs are validated even
    when nothing was located (v0.137.0), so a bogus method
    never reaches the header.
    """
    _check_smooth_knobs(method, window, measurement_noise_m)
    data = track_to_dict(positions, device=device)
    if data["rows"]:
        data["rows"] = smooth_track_rows(data["rows"], method=method,
                                         window=window,
                                         measurement_noise_m=
                                         measurement_noise_m)
    data["smoothed"] = True
    data["smoothing_method"] = method
    return data


def smoothed_multi_track_to_dict(
        tracks: dict[str, list[LivePosition | None]],
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> dict:
    """Serialise several devices' recorded tracks to one combined
    JSON-ready dict, with every device's positions smoothed.

    The same shape as :func:`multi_track_to_dict` — the header
    aggregates the devices the same way — with a ``smoothed``
    flag and the ``smoothing_method`` in the header. Each
    device's rows are smoothed separately (see
    :func:`smooth_track_rows`), so one tag's walk never pulls
    another tag's positions. The dict loads back with
    :func:`track_from_dict` exactly like a raw combined export,
    since the smoothed rows carry the same fields plus the
    smoothed ellipse. ``measurement_noise_m`` is the smoother's
    measurement-noise standard deviation in metres (see
    :func:`smooth_track_rows`). The knobs are validated even
    when nothing was located (v0.137.0).
    """
    _check_smooth_knobs(method, window, measurement_noise_m)
    if not tracks:
        raise ValueError("cannot export an empty track")
    data = multi_track_to_dict(tracks)
    if data["rows"]:
        data["rows"] = smooth_track_rows(data["rows"], method=method,
                                         window=window,
                                         measurement_noise_m=
                                         measurement_noise_m)
    data["smoothed"] = True
    data["smoothing_method"] = method
    return data


def track_to_dict(positions: list[LivePosition | None],
                  device: str | None = None) -> dict:
    """Serialise a recorded track to plain JSON-ready data."""
    rows = track_rows(positions, device=device)
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "steps": len(positions),
        "located": len(rows),
        "coverage": rows[0]["coverage"] if rows else 0.0,
        "rows": rows,
    }


def _forecast_hours(value) -> float:
    """One forecast horizon back from its JSON form: null means
    the beacon never reaches that milestone."""
    return math.inf if value is None else float(value)


def _forecasts_from_dict(raw) -> list[dict]:
    """The row's forecast flags back from their JSON form.

    Missing (a file written before v0.32.0) means the track was
    recorded without a plan, so the flags default to empty rather
    than failing a file that predates them.
    """
    if raw is None:
        return []
    return [
        {
            "beacon": str(flag["beacon"]),
            "milestone": str(flag["milestone"]),
            "hours": _forecast_hours(flag.get("hours")),
            "status": str(flag["status"]),
            "hours_to_dark": _forecast_hours(
                flag.get("hours_to_dark")),
            "hours_to_rssi_loss_db": _forecast_hours(
                flag.get("hours_to_rssi_loss_db")),
            "hours_to_extra_noise_db": _forecast_hours(
                flag.get("hours_to_extra_noise_db")),
        }
        for flag in raw
    ]


def _drift_alarms_from_dict(raw) -> list[dict]:
    """The row's drift alarms back from their JSON form.

    Missing (a file written before v0.35.0) means the track was
    recorded without a drift monitor, so the alarms default to
    empty rather than failing a file that predates them.
    """
    if raw is None:
        return []
    return [
        {
            "id": str(alarm["id"]),
            "mean_residual_db": float(alarm["mean_residual_db"]),
            "samples": int(alarm["samples"]),
        }
        for alarm in raw
    ]


def _drift_classifications_from_dict(raw) -> list[dict]:
    """The row's drift classifications back from their JSON form.

    Missing (a file written before v0.36.0) means the track was
    recorded without a drift monitor, so the classifications
    default to empty rather than failing a file that predates
    them. ``revisit_delta_db`` is null when the device never
    revisited a spot, so no delta was measured, and
    ``level_drop_db`` is null when the history was too short to
    split into quarters — a file written before v0.63.0 carries
    no level drop at all, so it defaults to null there too — and
    ``level_drop_se_db`` is null with it — a file written before
    v0.75.0 carries no drop standard error at all, so it defaults
    to null there too — and
    ``late_decline_db`` is null when the history was too short
    to split into thirds — a file written before v0.70.0 carries
    no late decline at all, so it defaults to null there too —
    and ``spread_growth_db`` is null when the history was too
    short to estimate a spread per third — a file written
    before v0.72.0 carries no spread growth at all, so it
    defaults to null there too — and ``early_revisit_delta_db``
    is null when fewer than five pairs matched in the first
    two-thirds of the history — a file written before v0.73.0
    carries no early revisit delta at all, so it defaults to
    null there too — and ``mid_first_spread_growth_db`` is null
    when the history was too short to estimate a spread per
    third — a file written before v0.74.0 carries no mid-first
    spread growth at all, so it defaults to null there too — and
    ``first_third_spread_db`` is null when the history was too
    short to estimate a spread per third — a file written before
    v0.76.0 carries no first-third spread at all, so it defaults
    to null there too — and ``acceleration_db_per_step`` is null
    when the history was too short to slope either half — a file
    written before v0.77.0 carries no acceleration at all, so it
    defaults to null there too — and ``long_history_readings`` is
    the number of readings the floor's long history holds — a file
    written before v0.78.0 carries no history length at all, so it
    defaults to null there too — and ``window_span_m`` is how much
    ground the window covers, in metres — a file written before
    v0.79.0 carries no window span at all, so it defaults to null
    there too — and ``detrended_residual_std_db`` is the window's
    residual spread after removing its position pattern — a file
    written before v0.85.0 carries no detrended spread at all,
    so it defaults to null there too — and
    ``battery_telemetry_loss_db`` is the RSSI loss increase the
    reported battery decline predicts — a file written before
    v0.100.0 carries no telemetry evidence at all, so it
    defaults to null there too — and ``battery_report_count``
    / ``battery_report_first_seq`` / ``battery_report_last_seq``
    say how many reports that prediction rests on and which
    steps they arrived at — a file written before v0.106.0
    carries no report sequences, so they default to null —
    and ``residual_distance_correlation`` is the long
    history's residual correlated with distance from the
    calibrated position — a file written before v0.112.0
    carries no distance evidence at all, so it defaults to
    null there too — and ``peer_excess_spread_db`` is the
    detrended spread's quadrature excess over the peer
    beacons' median detrended spread — a file written
    before v0.114.0 carries no peer evidence at all, so it
    defaults to null there too.
    """
    if raw is None:
        return []
    return [
        {
            "id": str(c["id"]),
            # Files written before per-floor windows carry no floor;
            # those classifications predate the per-floor window, so
            # they default to floor 0.
            "floor": int(c.get("floor", 0)),
            "verdict": str(c["verdict"]),
            "mean_residual_db": float(c["mean_residual_db"]),
            "residual_std_db": float(c["residual_std_db"]),
            "time_slope_db_per_step": float(
                c["time_slope_db_per_step"]),
            "time_correlation": float(c["time_correlation"]),
            "revisit_delta_db": (
                None if c.get("revisit_delta_db") is None
                else float(c["revisit_delta_db"])),
            "revisit_pairs": int(c["revisit_pairs"]),
            "samples": int(c["samples"]),
            "reason": str(c["reason"]),
            "level_drop_db": (
                None if c.get("level_drop_db") is None
                else float(c["level_drop_db"])),
            "level_drop_se_db": (
                None if c.get("level_drop_se_db") is None
                else float(c["level_drop_se_db"])),
            "late_decline_db": (
                None if c.get("late_decline_db") is None
                else float(c["late_decline_db"])),
            "spread_growth_db": (
                None if c.get("spread_growth_db") is None
                else float(c["spread_growth_db"])),
            "early_revisit_delta_db": (
                None if c.get("early_revisit_delta_db") is None
                else float(c["early_revisit_delta_db"])),
            "mid_first_spread_growth_db": (
                None if c.get("mid_first_spread_growth_db") is None
                else float(c["mid_first_spread_growth_db"])),
            "first_third_spread_db": (
                None if c.get("first_third_spread_db") is None
                else float(c["first_third_spread_db"])),
            "acceleration_db_per_step": (
                None if c.get("acceleration_db_per_step") is None
                else float(c["acceleration_db_per_step"])),
            "long_history_readings": (
                None if c.get("long_history_readings") is None
                else int(c["long_history_readings"])),
            "window_span_m": (
                None if c.get("window_span_m") is None
                else float(c["window_span_m"])),
            "detrended_residual_std_db": (
                None if c.get("detrended_residual_std_db") is None
                else float(c["detrended_residual_std_db"])),
            "battery_telemetry_loss_db": (
                None if c.get("battery_telemetry_loss_db") is None
                else float(c["battery_telemetry_loss_db"])),
            "battery_report_count": (
                None if c.get("battery_report_count") is None
                else int(c["battery_report_count"])),
            "battery_report_first_seq": (
                None if c.get("battery_report_first_seq") is None
                else int(c["battery_report_first_seq"])),
            "battery_report_last_seq": (
                None if c.get("battery_report_last_seq") is None
                else int(c["battery_report_last_seq"])),
            "residual_distance_correlation": (
                None if c.get(
                    "residual_distance_correlation") is None
                else float(
                    c["residual_distance_correlation"])),
            "peer_excess_spread_db": (
                None if c.get("peer_excess_spread_db") is None
                else float(c["peer_excess_spread_db"])),
        }
        for c in raw
    ]


def _rewalk_confirmations_from_dict(raw) -> list[dict]:
    """The row's re-walk confirmations back from JSON form.

    Missing (a file written before v0.107.0) means the track
    carried no confirmations, so they default to empty rather
    than failing a file that predates them. The report-span
    fields are null when the re-walk classification predates
    v0.106.0's sequence stamps.
    """
    if raw is None:
        return []
    return [
        {
            "id": str(c["id"]),
            "outcome": str(c["outcome"]),
            "reason": str(c["reason"]),
            "first_verdict": str(c["first_verdict"]),
            "rewalk_verdict": str(c["rewalk_verdict"]),
            "rewalk_mean_residual_db": float(
                c["rewalk_mean_residual_db"]),
            "rewalk_battery_telemetry_loss_db": (
                None if c.get("rewalk_battery_telemetry_loss_db")
                is None
                else float(c["rewalk_battery_telemetry_loss_db"])),
            "rewalk_battery_report_count": (
                None if c.get("rewalk_battery_report_count")
                is None
                else int(c["rewalk_battery_report_count"])),
            "rewalk_battery_report_first_seq": (
                None if c.get("rewalk_battery_report_first_seq")
                is None
                else int(c["rewalk_battery_report_first_seq"])),
            "rewalk_battery_report_last_seq": (
                None if c.get("rewalk_battery_report_last_seq")
                is None
                else int(c["rewalk_battery_report_last_seq"])),
        }
        for c in raw
    ]


def _smoothed_ellipse_from_dict(row: dict) -> dict:
    """The row's smoothed ellipse back from its JSON form.

    A raw export has no smoothed ellipse fields at all, so the
    row loads without them — exactly as :func:`track_rows`
    produced it — while a smoothed export (see
    :func:`smooth_track_rows`) carries the three fields, None
    where the smoother had no ellipse for that step, and loads
    them back. The keys are only present when the file had
    them, so a raw file and a smoothed file stay
    distinguishable after loading.
    """
    if "smoothed_ellipse_semi_major_m" not in row:
        return {}
    return {
        "smoothed_ellipse_semi_major_m": (
            None if row["smoothed_ellipse_semi_major_m"] is None
            else float(row["smoothed_ellipse_semi_major_m"])),
        "smoothed_ellipse_semi_minor_m": (
            None if row["smoothed_ellipse_semi_minor_m"] is None
            else float(row["smoothed_ellipse_semi_minor_m"])),
        "smoothed_ellipse_angle_deg": (
            None if row["smoothed_ellipse_angle_deg"] is None
            else float(row["smoothed_ellipse_angle_deg"])),
    }


def track_from_dict(data: dict) -> list[dict]:
    """Rebuild the rows from ``track_to_dict`` output. Lossless.

    Returns the row dicts, in order. Rejects data that is not a
    beacon live-track file, and versions it does not understand,
    instead of loading garbage. The whole file is validated
    before any row is rebuilt (v0.137.0): the header's
    steps/located/coverage must agree with the rows it carries,
    and every row must meet the one row standard the export
    writes — a bool or string number, a nan position, coverage
    0 on a located row, duplicated beacons or an orphan alert
    rejects the whole file instead of loading coerced. Legacy
    rows missing newer keys still load with those fields empty.
    """
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("not a beacon live-track file")
    unknown = sorted(set(data) - {"format", "version", "steps",
                                  "located", "coverage", "rows",
                                  "smoothed", "smoothing_method"})
    if unknown:
        raise ValueError(
            f"live-track file has unknown fields: {unknown!r}")
    if not isinstance(data.get("version"), int) \
            or isinstance(data.get("version"), bool) \
            or data.get("version") != FORMAT_VERSION:
        raise ValueError(
            f"unsupported live-track format version: "
            f"{data.get('version')!r} (expected {FORMAT_VERSION})")
    if "smoothed" in data and data["smoothed"] is not True:
        raise ValueError(
            f"live-track smoothed must be true when present: "
            f"got {data['smoothed']!r}")
    if "smoothing_method" in data and (
            data.get("smoothed") is not True
            or data["smoothing_method"] not in _SMOOTHING_METHODS):
        raise ValueError(
            f"live-track smoothing_method must name a smoothing "
            f"method on a smoothed file: "
            f"got {data['smoothing_method']!r}")
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("live-track file needs a 'rows' list")
    for field in ("steps", "located", "coverage"):
        if field not in data:
            raise ValueError(f"live-track file has no {field!r} "
                             f"header field")
    steps = _check_int(data["steps"], "live-track steps",
                       minimum=1)
    located = _check_int(data["located"], "live-track located")
    if located != len(rows):
        raise ValueError(
            f"live-track located ({located!r}) disagrees with "
            f"its {len(rows)} rows")
    if located > steps:
        raise ValueError(
            f"live-track located ({located!r}) exceeds its "
            f"steps ({steps!r})")
    _check_range(data["coverage"], "live-track coverage", 0.0, 1.0)
    if data["coverage"] != located / steps:
        raise ValueError(
            f"live-track coverage ({data['coverage']!r}) "
            f"disagrees with located/steps "
            f"({located}/{steps} = {located / steps!r})")
    _check_rows(rows, "track", allow_empty=True)
    return [_loaded_row(row) for row in rows]


def _loaded_row(row: dict) -> dict:
    """One validated row in loaded form: defaults filled, null
    forecast horizons back to inf, numbers as floats. Shared by
    the JSON and CSV loaders so both return identical rows."""
    loaded_row = {
        "t": float(row["t"]),
        "x": float(row["x"]),
        "y": float(row["y"]),
        "floor": int(row["floor"]),
        "floor_confidence": float(row["floor_confidence"]),
        "ellipse_semi_major_m": (
            None if row["ellipse_semi_major_m"] is None
            else float(row["ellipse_semi_major_m"])),
        "ellipse_semi_minor_m": (
            None if row["ellipse_semi_minor_m"] is None
            else float(row["ellipse_semi_minor_m"])),
        "ellipse_angle_deg": (
            None if row["ellipse_angle_deg"] is None
            else float(row["ellipse_angle_deg"])),
        "beacons_used": list(row["beacons_used"]),
        "beacons_excluded": [
            {"id": b["id"], "reason": b["reason"]}
            for b in row["beacons_excluded"]
        ],
        "coverage": float(row["coverage"]),
        "battery": {
            beacon_id: float(level)
            for beacon_id, level
            in (row.get("battery") or {}).items()
        },
        "forecasts": _forecasts_from_dict(row.get("forecasts")),
        "forecast_alerts": list(row.get("forecast_alerts")
                                or []),
        "drift_alarms": _drift_alarms_from_dict(
            row.get("drift_alarms")),
        "drift_alerts": list(row.get("drift_alerts") or []),
        "drift_classifications":
            _drift_classifications_from_dict(
                row.get("drift_classifications")),
        "device": row.get("device"),
        "rewalk_confirmations":
            _rewalk_confirmations_from_dict(
                row.get("rewalk_confirmations")),
    }
    # The smoothed ellipse, only when the file carried it —
    # a raw export loads without the keys, exactly as
    # track_rows produced it.
    loaded_row.update(_smoothed_ellipse_from_dict(row))
    return loaded_row


def _write_track_json(data: dict, path: str) -> None:
    """Write one validated export dict, atomically re validation.

    The payload is fully serialised before the file is opened
    (v0.137.0), so a rejected export leaves any existing file
    untouched instead of truncating it first.
    """
    _check_path(path, "export path")
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _write_track_csv(rows: list[dict], path: str,
                     smoothed: bool = False) -> None:
    """Write validated rows as CSV, atomically re validation:
    every cell is rendered before the file is opened."""
    _check_path(path, "export path")
    fields = SMOOTHED_CSV_FIELDS if smoothed else CSV_FIELDS
    rendered = [_row_to_csv(row, smoothed=smoothed) for row in rows]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rendered)


def export_track_json(positions: list[LivePosition | None],
                      path: str,
                      device: str | None = None) -> None:
    """Write a recorded track to ``path`` as JSON.

    ``device`` names the device the track belongs to, so the
    file's rows carry it (see :func:`track_rows`)."""
    _check_path(path, "export path")
    _write_track_json(track_to_dict(positions, device=device), path)


def export_multi_track_json(
        tracks: dict[str, list[LivePosition | None]], path: str) -> None:
    """Write several devices' recorded tracks to ``path`` as one
    combined JSON file, with the header from
    :func:`multi_track_to_dict`. The file loads back with
    :func:`load_track_json`, so a combined export can be
    verified by loading it again — and the overlay and the
    replay read it exactly like the per-device exports it was
    combined from, because the rows are the same
    :func:`multi_track_rows` rows they group by device."""
    _check_path(path, "export path")
    _write_track_json(multi_track_to_dict(tracks), path)


def export_smoothed_track_json(
        positions: list[LivePosition | None], path: str,
        device: str | None = None,
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> None:
    """Write a recorded track to ``path`` as JSON, with the
    positions smoothed (see :func:`smoothed_track_to_dict`) —
    the smoothed export alongside the raw one, so a dashboard
    can replay the steadier path instead of the jittery live
    one. ``device`` names the device the track belongs to, so
    the file's rows carry it. The file loads back with
    :func:`load_track_json`, since the smoothed rows carry the
    raw fields plus the smoothed ellipse. ``measurement_noise_m``
    is the smoother's measurement-noise standard deviation in
    metres (see :func:`smooth_track_rows`)."""
    _check_path(path, "export path")
    _write_track_json(
        smoothed_track_to_dict(positions, device=device,
                               method=method, window=window,
                               measurement_noise_m=
                               measurement_noise_m), path)


def export_smoothed_multi_track_json(
        tracks: dict[str, list[LivePosition | None]], path: str,
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> None:
    """Write several devices' recorded tracks to ``path`` as one
    combined JSON file, with every device's positions smoothed
    (see :func:`smoothed_multi_track_to_dict`) — the smoothed
    export alongside the raw combined one, so a dashboard can
    replay the whole shift's steadier paths from one file. The
    file loads back with :func:`load_track_json` to the same
    rows the raw combined export carries, with the (x, y)
    revised per device and the smoothed ellipse on each row.
    ``measurement_noise_m`` is the smoother's measurement-noise
    standard deviation in metres (see :func:`smooth_track_rows`)."""
    _check_path(path, "export path")
    _write_track_json(
        smoothed_multi_track_to_dict(tracks, method=method,
                                     window=window,
                                     measurement_noise_m=
                                     measurement_noise_m), path)


def export_smoothed_track_csv(
        positions: list[LivePosition | None], path: str,
        device: str | None = None,
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> None:
    """Write a recorded track to ``path`` as CSV, with the
    positions smoothed — the same rows as
    :func:`export_smoothed_track_json`, in the smoothed CSV
    column order (see ``SMOOTHED_CSV_FIELDS``: the raw columns
    plus the smoothed ellipse per step), so a dashboard can
    take either format. ``device`` names the device the track
    belongs to. The file loads back with
    :func:`load_track_csv`. ``measurement_noise_m`` is the
    smoother's measurement-noise standard deviation in metres
    (see :func:`smooth_track_rows`)."""
    _check_path(path, "export path")
    data = smoothed_track_to_dict(positions, device=device,
                                  method=method, window=window,
                                  measurement_noise_m=measurement_noise_m)
    _write_track_csv(data["rows"], path, smoothed=True)


def export_smoothed_multi_track_csv(
        tracks: dict[str, list[LivePosition | None]], path: str,
        method: str = "rts", window: int = 5,
        measurement_noise_m: float | None = None
        ) -> None:
    """Write several devices' recorded tracks to ``path`` as one
    combined CSV file, with every device's positions smoothed —
    the same rows as
    :func:`export_smoothed_multi_track_json`, in the smoothed
    CSV column order, so a dashboard can take either format and
    replay the whole shift's steadier paths from it. The file
    loads back with :func:`load_track_csv`.
    ``measurement_noise_m`` is the smoother's measurement-noise
    standard deviation in metres (see :func:`smooth_track_rows`)."""
    _check_path(path, "export path")
    data = smoothed_multi_track_to_dict(tracks, method=method,
                                        window=window,
                                        measurement_noise_m=
                                        measurement_noise_m)
    _write_track_csv(data["rows"], path, smoothed=True)


def load_track_json(path: str) -> list[dict]:
    """Read back the rows from a file written by
    ``export_track_json``. The whole file is validated before
    any row is returned (v0.137.0); a path that is not a
    non-empty string or path-like is a ValueError, and a
    repeated JSON key rejects instead of last-wins."""
    _check_path(path, "track path")
    with open(path, encoding="utf-8") as handle:
        return track_from_dict(
            json.load(handle, object_pairs_hook=_no_duplicate_keys))


def _row_to_csv(row: dict, smoothed: bool = False) -> dict:
    """One row dict as flat CSV strings, for writing.

    The smoothed ellipse fields are read with ``.get`` and
    only written when ``smoothed`` is true: a raw row has no
    smoothed ellipse, so the raw writers keep the header they
    always had, and the smoothed writers use the wider header
    (see ``SMOOTHED_CSV_FIELDS``).
    """
    fields = {
        "t": repr(row["t"]),
        "x": repr(row["x"]),
        "y": repr(row["y"]),
        "floor": str(row["floor"]),
        "floor_confidence": repr(row["floor_confidence"]),
        "ellipse_semi_major_m": (
            "" if row["ellipse_semi_major_m"] is None
            else repr(row["ellipse_semi_major_m"])),
        "ellipse_semi_minor_m": (
            "" if row["ellipse_semi_minor_m"] is None
            else repr(row["ellipse_semi_minor_m"])),
        "ellipse_angle_deg": (
            "" if row["ellipse_angle_deg"] is None
            else repr(row["ellipse_angle_deg"])),
        "beacons_used": ";".join(row["beacons_used"]),
        "beacons_excluded": json.dumps(row["beacons_excluded"]),
        "coverage": repr(row["coverage"]),
        "battery": ";".join(
            f"{beacon_id}={level!r}"
            for beacon_id, level in sorted(row["battery"].items())),
        "forecasts": json.dumps(row["forecasts"]),
        "forecast_alerts": ";".join(row["forecast_alerts"]),
        "drift_alarms": json.dumps(row["drift_alarms"]),
        "drift_alerts": ";".join(row["drift_alerts"]),
        "drift_classifications": json.dumps(
            row["drift_classifications"]),
        "device": ("" if row.get("device") is None
                   else str(row["device"])),
        "rewalk_confirmations": json.dumps(
            row.get("rewalk_confirmations") or []),
    }
    if smoothed:
        # The smoothed ellipse, written only for the smoothed
        # writers' wider header — a raw row has no smoothed
        # ellipse, so a raw file never carries these columns.
        fields["smoothed_ellipse_semi_major_m"] = (
            "" if row.get("smoothed_ellipse_semi_major_m") is None
            else repr(row["smoothed_ellipse_semi_major_m"]))
        fields["smoothed_ellipse_semi_minor_m"] = (
            "" if row.get("smoothed_ellipse_semi_minor_m") is None
            else repr(row["smoothed_ellipse_semi_minor_m"]))
        fields["smoothed_ellipse_angle_deg"] = (
            "" if row.get("smoothed_ellipse_angle_deg") is None
            else repr(row["smoothed_ellipse_angle_deg"]))
    return fields


def _json_from_csv(raw, label: str):
    """One JSON-encoded CSV column, parsed but not coerced.

    Empty when the column is empty — or when the file predates
    the column entirely, so old exports still load. The parsed
    value is validated as-is by :func:`_check_rows` (v0.137.0):
    an int beacon id in the JSON no longer loads as its string.
    """
    if not raw:
        return []
    try:
        return json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except ValueError as error:
        raise ValueError(
            f"live-track CSV {label} column is not valid JSON: "
            f"{error}") from error


def _alerts_from_csv(raw_alerts) -> list[str]:
    """Parse a semicolon-joined alerts column back to a list.
    Empty when the column is empty — or when the file predates
    the column entirely."""
    if not raw_alerts:
        return []
    return raw_alerts.split(";")


def _csv_float(raw: str, label: str) -> float:
    """One numeric CSV cell, exactly as ``repr`` wrote it.

    ``float`` alone also accepts ``"1_0"`` and surrounding
    whitespace, neither of which an export writes; nan/inf
    parse here and are rejected by the row check.
    """
    if not isinstance(raw, str) or not raw \
            or raw.strip() != raw or "_" in raw:
        raise ValueError(
            f"live-track CSV {label} must be a number: got {raw!r}")
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            f"live-track CSV {label} must be a number: "
            f"got {raw!r}") from None


def _csv_int(raw: str, label: str) -> int:
    if not isinstance(raw, str) or not raw \
            or raw.strip() != raw or "_" in raw:
        raise ValueError(
            f"live-track CSV {label} must be an int: got {raw!r}")
    try:
        return int(raw)
    except ValueError:
        raise ValueError(
            f"live-track CSV {label} must be an int: "
            f"got {raw!r}") from None


def _battery_from_csv(raw_battery: str) -> dict:
    """Parse the CSV battery column (``"A=0.87;B=0.91"``) back to
    a dict. Empty when the column is empty — or when the file
    predates the battery column entirely, so old exports still
    load. A pair without ``=`` or a duplicated beacon rejects
    (v0.137.0) instead of overwriting its twin."""
    if not raw_battery:
        return {}
    levels = {}
    for pair in raw_battery.split(";"):
        beacon_id, sep, level = pair.partition("=")
        if not sep or not beacon_id:
            raise ValueError(
                f"live-track CSV battery entry must be "
                f"'beacon=level': got {pair!r}")
        if beacon_id in levels:
            raise ValueError(
                f"live-track CSV battery has duplicate entries "
                f"for beacon {beacon_id!r}")
        levels[beacon_id] = _csv_float(level, "battery level")
    return levels


def _row_from_csv(raw: dict, has_smoothed_ellipse: bool = False
                  ) -> dict:
    """One CSV record as a candidate row dict, for validation.

    ``has_smoothed_ellipse`` is true only when the file's
    header carried the smoothed ellipse columns (see
    ``SMOOTHED_CSV_FIELDS``): then the row loads with them,
    None where the cell was empty, and a raw file — or a
    smoothed file written before v0.53.0 — loads without the
    keys, exactly as :func:`track_rows` produced it. Nested
    JSON columns stay in file form here; :func:`load_track_csv`
    validates the candidate rows whole, then converts them
    with :func:`_loaded_row`, the same conversion the JSON
    loader uses.
    """
    row = {
        "t": _csv_float(raw["t"], "t"),
        "x": _csv_float(raw["x"], "x"),
        "y": _csv_float(raw["y"], "y"),
        "floor": _csv_int(raw["floor"], "floor"),
        "floor_confidence": _csv_float(raw["floor_confidence"],
                                       "floor_confidence"),
        "ellipse_semi_major_m": (
            None if raw["ellipse_semi_major_m"] == ""
            else _csv_float(raw["ellipse_semi_major_m"],
                            "ellipse_semi_major_m")),
        "ellipse_semi_minor_m": (
            None if raw["ellipse_semi_minor_m"] == ""
            else _csv_float(raw["ellipse_semi_minor_m"],
                            "ellipse_semi_minor_m")),
        "ellipse_angle_deg": (
            None if raw["ellipse_angle_deg"] == ""
            else _csv_float(raw["ellipse_angle_deg"],
                            "ellipse_angle_deg")),
        "beacons_used": (
            [] if raw["beacons_used"] == ""
            else raw["beacons_used"].split(";")),
        "beacons_excluded": _json_from_csv(
            raw["beacons_excluded"], "beacons_excluded")
        if raw["beacons_excluded"] else _missing_excluded(),
        "coverage": _csv_float(raw["coverage"], "coverage"),
        "battery": _battery_from_csv(raw.get("battery") or ""),
        "forecasts": _json_from_csv(raw.get("forecasts"),
                                    "forecasts"),
        "forecast_alerts": _alerts_from_csv(
            raw.get("forecast_alerts")),
        "drift_alarms": _json_from_csv(raw.get("drift_alarms"),
                                       "drift_alarms"),
        "drift_alerts": _alerts_from_csv(raw.get("drift_alerts")),
        "drift_classifications": _json_from_csv(
            raw.get("drift_classifications"),
            "drift_classifications"),
        "device": raw.get("device") or None,
        "rewalk_confirmations": _json_from_csv(
            raw.get("rewalk_confirmations"),
            "rewalk_confirmations"),
    }
    if has_smoothed_ellipse:
        for field in ("smoothed_ellipse_semi_major_m",
                      "smoothed_ellipse_semi_minor_m",
                      "smoothed_ellipse_angle_deg"):
            row[field] = (None if raw.get(field) in (None, "")
                          else _csv_float(raw[field], field))
    return row


def _missing_excluded():
    raise ValueError(
        "live-track CSV beacons_excluded column must carry a "
        "JSON list, possibly empty: got ''")

def export_track_csv(positions: list[LivePosition | None],
                     path: str,
                     device: str | None = None) -> None:
    """Write a recorded track to ``path`` as CSV, one row per
    located position, with the fixed column order in
    ``CSV_FIELDS``. ``device`` names the device the track
    belongs to, so the file's rows carry it (see
    :func:`track_rows`). A rejected export leaves any existing
    file untouched (v0.137.0)."""
    _check_path(path, "export path")
    _write_track_csv(track_rows(positions, device=device), path)


def export_multi_track_csv(
        tracks: dict[str, list[LivePosition | None]], path: str) -> None:
    """Write several devices' recorded tracks to ``path`` as one
    combined CSV file, one row per located position, with the
    fixed column order in ``CSV_FIELDS`` and the device in the
    last column. The file loads back with
    :func:`load_track_csv` to the same rows the JSON export
    carries, so a dashboard can take either format and replay
    the whole shift from it. A rejected export leaves any
    existing file untouched (v0.137.0)."""
    _check_path(path, "export path")
    if not tracks:
        raise ValueError("cannot export an empty track")
    _write_track_csv(multi_track_rows(tracks), path)


def load_track_csv(path: str) -> list[dict]:
    """Read back the rows from a file written by
    ``export_track_csv``.

    Files written before v0.107.0 have no re-walk-confirmations
    column — their eighteen-column header is accepted too, and
    those rows load with empty confirmations, so old exports
    keep working; files written before v0.43.0 have no device
    column either — their seventeen-column header is accepted
    too, and those rows load with the device defaulting to
    None; files written before v0.36.0 have no
    drift-classifications column — their sixteen-column header
    is accepted too, and those rows load with empty drift
    classifications, so old exports keep working; files written
    before v0.35.0 have no drift-alarms columns either, and
    files written before v0.32.0 have no forecasts columns
    either, and files written before v0.25.0 have no battery
    column either, and load with empty drift alarms, forecasts
    and battery the same way. A smoothed CSV (see
    ``SMOOTHED_CSV_FIELDS``) carries the three smoothed ellipse
    columns after the re-walk-confirmations column, and loads
    with them; a smoothed CSV written before v0.107.0 carries
    them after the device column instead and loads with empty
    confirmations, and one written before v0.53.0 has the raw
    header and loads with no smoothed ellipse, the same way a
    raw file does.
    The whole file is validated before any row is returned
    (v0.137.0): a short or over-long record, a nan cell, a
    duplicated beacon or an orphan alert rejects the file
    instead of loading coerced.
    """
    _check_path(path, "track path")
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        smoothed_headers = (
            list(SMOOTHED_CSV_FIELDS),
            # A smoothed export written before v0.107.0: the
            # smoothed ellipse columns follow the device column,
            # with no re-walk-confirmations column between.
            list(CSV_FIELDS[:-1]
                 + SMOOTHED_CSV_FIELDS[len(CSV_FIELDS):]),
        )
        # The accepted raw headers, newest first: current,
        # pre-confirmations (v0.107.0), pre-device (v0.43.0),
        # pre-classifications (v0.36.0), pre-drift (v0.35.0),
        # pre-forecast (v0.32.0) and pre-battery (v0.25.0).
        raw_headers = [list(CSV_FIELDS[:count])
                       for count in (len(CSV_FIELDS), 18, 17, 16,
                                     14, 12, 11)]
        if fieldnames in smoothed_headers:
            has_smoothed_ellipse = True
        elif fieldnames in raw_headers:
            has_smoothed_ellipse = False
        else:
            raise ValueError(
                "not a beacon live-track CSV: unexpected columns "
                f"{fieldnames!r}")
        candidates = []
        for index, raw in enumerate(reader):
            if None in raw or any(raw[field] is None
                                  for field in fieldnames):
                raise ValueError(
                    f"live-track CSV row {index} does not have "
                    f"{len(fieldnames)} fields: {raw!r}")
            candidates.append(_row_from_csv(
                raw, has_smoothed_ellipse=has_smoothed_ellipse))
    _check_rows(candidates, "track", allow_empty=True)
    return [_loaded_row(row) for row in candidates]
