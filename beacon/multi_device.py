"""Multi-device tracking: track several devices at once on one beacon layout.

A ward has more than one tracked device — a patient tag, a nurse's
badge, a pump on a trolley — and one ``LiveTracker`` tracks one
device: its Kalman filter state, its floor vote, and its dark-beacon
bookkeeping all belong to that device's track. Feeding two devices
through one tracker would smear them into a single position
somewhere between them. ``MultiDeviceTracker`` keeps one
``LiveTracker`` per device id, each with its own
``PositioningEngine`` (so each device gets its own filter and
floor state) over the same shared beacon layout, and routes each
reading to the right track:

- Feed a reading with the device it came from — ``feed(device_id,
  rssi, t)`` — and it returns that device's live position, exactly
  as ``LiveTracker.feed`` would: the smoothed (x, y), the floor,
  and the 95% confidence ellipse for that step's geometry.
- Devices are created lazily, on their first reading, so a
  deployment never has to declare its tags up front — a new tag
  showing up mid-shift just starts tracking.
- Each device's clock is its own: timestamps only have to be
  non-decreasing *per device*, so readings from different devices
  can interleave in any order, and one device going quiet never
  stalls another's track — the quiet device's last position just
  stays where it was.
- ``last_position(device_id)`` is the most recent live position
  for one device, ``positions()`` is every device's last position
  at once, for a dashboard snapshot. ``reset(device_id)`` forgets
  one device's track (a tag handed to a new patient), and
  ``remove(device_id)`` drops the device entirely.

The stream format is JSON lines, one reading per line — the same
shape a BLE scanner would emit, with the device attached:

    {"device": "tag-1", "t": 0.0, "rssi": {"A": -62.1, "B": -71.4,
                                           "C": -68.0, "D": -59.8}}

Run it as a module: ``python -m beacon.multi_device`` reads those
lines from stdin and prints one JSON line per reading with the
device and its live position attached (``position`` is null on a
reading too thin to locate). ``--demo`` runs two simulated walks
through the tracker instead, so the mode can be tried with no
scanner at all. With a deployment plan attached (``--forecast``),
every device's live position also carries the planner's forecast
flags — one per beacon, the soonest milestone with its hours
remaining — counted down from each device's own first reading,
so a tag that shows up mid-shift warns on its own clock. With a
drift monitor attached (``--drift``), every device's live position
also carries the beacons currently alarming on drift — each
device monitored separately, so one tag's healthy readings never
dilute another tag's alarm and resetting one tag never clears
another's window.
"""

import argparse
import json
import math
import os
import sys

from .beacon import Beacon
from .deployment import DeploymentPlan
from .drift import DriftAlarm, DriftClassification, DriftMonitor
from .engine import PositioningEngine
from .export import (_check_path, _check_rows, _no_duplicate_keys,
                     export_multi_track_csv, export_multi_track_json,
                     export_smoothed_multi_track_csv,
                     export_smoothed_multi_track_json, load_track_csv,
                     track_from_dict)
from .rssi import _check_finite_number
from .simulate import rectangular_walk, simulate_walk
from .tracking import (DEFAULT_DARK_AFTER_S, DEFAULT_FORECAST_WINDOW_HOURS,
                       DEFAULT_READMIT_AFTER, DEFAULT_SIGMA_RSSI_DB,
                       DEFAULT_STALE_AFTER_S, ExcludedBeacon, LivePosition,
                       LiveTracker, _check_feed_inputs,
                       _deployment_plan,
                       _reject_duplicate_output_paths,
                       _reject_flags_off_surface,
                       evaluate_multi_device_track,
                       evaluate_smoothed_multi_device_track,
                       format_multi_device_report,
                       format_output, parse_line)
from .uncertainty import PositionUncertainty

# The default ward walk, walked in reverse, so the demo's second
# device follows a different path from the first.
DEMO_DEVICES = ("tag-1", "tag-2")


# --- MultiDeviceTracker / run_demo input audit (v0.139.0) ------
# Following the multi-device load audit (v0.138.0): the tracker
# constructor and the demo were the surfaces still taking their
# input on trust, and because each device's engine/tracker is
# built lazily on its first reading, most bad input constructed
# fine and only failed — or silently poisoned a track — on the
# first feed. A string ``beacons`` (``"ABCD"`` has length 4), a
# non-Beacon entry and a duplicated id (one beacon voting twice
# in every device's solve) all constructed; a bool tunable read
# as 1 (``stale_after=True`` is a 1-second stale window, a bool
# ``readmit_after`` is 1), a fractional ``readmit_after`` rode
# along, a string tunable crashed with TypeError, a bogus
# ``filter`` and a nan/out-of-range ``floor_switch_confidence``
# raised only when the first device arrived, and a string
# ``plan``/``drift_monitor`` crashed with AttributeError on the
# first feed — as did a plan forecasting beacons the layout
# does not have (flags for a phantom beacon on every position)
# or missing ones (a beacon silently never flagged), and a
# drift monitor built from a different layout (verdicts against
# geometry the ward does not have). ``run_demo`` had the same
# holes plus its own: a bool stale window ran, a string
# ``drift_beacon`` (``"A:12"``) crashed with TypeError indexing
# it, a three-tuple crashed unpacking after the walks were
# simulated, a bool offset ran as +1 dB, ``return_truths="yes"``
# returned truths, and ``output_stream=None`` printed the demo
# to stdout instead of failing. Both surfaces now validate the
# whole input first and raise ValueError — the constructor
# eagerly, before any device exists, and the demo before any
# walk is simulated or any line printed, so a rejected demo
# writes nothing — while every shape the CLI and the library
# legitimately pass still runs: a tuple layout, int tunables,
# ``filter="moving_average"``, a plan/monitor for exactly the
# layout's beacons, and a list ``drift_beacon`` pair.


def _check_positive_finite(value, label: str) -> None:
    _check_finite_number(value, label)
    if value <= 0:
        raise ValueError(
            f"{label} must be positive and finite: got {value!r}")


def _check_tracker_inputs(beacons, stale_after, dark_after,
                          readmit_after, sigma_rssi_db, filter,
                          floor_switch_confidence, plan,
                          forecast_window_hours,
                          drift_monitor) -> list[Beacon]:
    """The tracker configuration whole, before any device exists.

    Returns the layout as a fresh list, so mutating the caller's
    list afterwards cannot rewrite a running tracker's ward.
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
    if plan is not None:
        if not isinstance(plan, DeploymentPlan):
            raise ValueError(f"not a DeploymentPlan: {plan!r}")
        forecast_ids = {f.beacon_id for f in plan.forecasts}
        if forecast_ids != seen:
            missing = sorted(seen - forecast_ids)
            unknown = sorted(forecast_ids - seen)
            raise ValueError(
                "plan must forecast exactly the layout's beacons: "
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
        if drift_monitor._beacons != {b.id: b for b in beacons}:
            raise ValueError(
                "drift_monitor must be built from the same "
                "beacons as the tracker: got "
                f"{sorted(drift_monitor._beacons)} for layout "
                f"{sorted(seen)}")
    return list(beacons)


class MultiDeviceTracker:
    """Track several devices at once on one beacon layout.

    ``beacons`` is the shared layout every device localises
    against. Each device gets its own ``PositioningEngine`` and
    ``LiveTracker`` — created lazily on its first reading — so a
    device's Kalman filter, floor vote, and dark-beacon state are
    never shared with another device. ``stale_after``,
    ``dark_after``, ``readmit_after`` and ``sigma_rssi_db`` are
    passed through to each device's tracker unchanged (see
    ``LiveTracker`` for what they mean). ``filter`` and
    ``floor_switch_confidence`` are passed through to each
    device's engine. ``plan`` is an optional ``DeploymentPlan``,
    passed through to each device's tracker, so every device's
    live position carries the planner's forecast flags — one per
    beacon, the soonest milestone with its hours remaining — with
    the plan taken as made at each device's own first reading, so
    a tag that shows up mid-shift counts the horizons down from
    when it started, not from when the first tag did.
    ``drift_monitor`` is an optional ``DriftMonitor`` (built from
    the same beacons as the engine): when one is given, each
    device's tracker gets its own fresh monitor with the same
    tuning — ``DriftMonitor.fresh()`` — so every device's live
    position carries the beacons currently alarming on its own
    track, with a plain-language alert per alarming beacon, and
    every beacon's drift classification from its own monitor —
    so one tag's verdict never comes from another tag's
    readings. One monitor per device, not one shared across
    them: a shared window would mix two devices' readings, so
    one tag's healthy readings would dilute another tag's alarm,
    and resetting one device would clear the monitor for every
    device. The alarms are the same consistency check as on a
    single-device track —
    each beacon checked against the position the consensus of
    the beacons produced, with the most disagreeing beacon left
    out — so a beacon reading too quiet alarms on the right
    beacon, and the remaining honest limit is the verdict: the
    consensus reference is a raw three-beacon fit, so a steady
    offset's residuals spread wider than against the filtered
    live estimate and the classifier may call it noisy instead
    of uncertain. The tracker records every device's track
    as it runs — one position (or None, for a reading too thin
    to locate) per reading — and ``export_track_json`` /
    ``export_track_csv`` write all of them as one combined file,
    the per-device exports with their rows concatenated and each
    row carrying its device, so a ward dashboard can replay the
    whole shift from one file; the rows are the same
    ``multi_track_rows`` rows the overlay and the replay group
    by device, so the file cannot disagree with them.

    The configuration is validated whole at construction
    (v0.139.0) and raises ValueError eagerly — a layout that is
    not a list/tuple of at least three ``Beacon`` with unique
    ids, a bool/string/non-finite tunable, a fractional
    ``readmit_after``, an unknown ``filter``, a
    ``floor_switch_confidence`` outside (0, 1], a ``plan`` that
    is not a ``DeploymentPlan`` forecasting exactly the
    layout's beacons, or a ``drift_monitor`` not built from
    exactly those beacons — instead of constructing fine and
    failing on the first device's first reading, which is when
    each device's engine and tracker are built.
    """

    def __init__(self, beacons: list[Beacon],
                 stale_after: float = DEFAULT_STALE_AFTER_S,
                 dark_after: float = DEFAULT_DARK_AFTER_S,
                 readmit_after: int = DEFAULT_READMIT_AFTER,
                 sigma_rssi_db: float = DEFAULT_SIGMA_RSSI_DB,
                 filter: str = "kalman",
                 floor_switch_confidence: float = 0.6,
                 plan: DeploymentPlan | None = None,
                 forecast_window_hours: float
                 = DEFAULT_FORECAST_WINDOW_HOURS,
                 drift_monitor: DriftMonitor | None = None):
        # The whole configuration, eagerly (v0.128.0 for the
        # finite tunables, v0.139.0 for the rest): each device's
        # engine/tracker is built lazily on its first reading,
        # so anything not checked here used to construct fine
        # and fail — or silently poison a track — on the first
        # feed instead of at the mistake.
        self.beacons = _check_tracker_inputs(
            beacons, stale_after, dark_after, readmit_after,
            sigma_rssi_db, filter, floor_switch_confidence, plan,
            forecast_window_hours, drift_monitor)
        self._stale_after = stale_after
        self._dark_after = dark_after
        self._readmit_after = readmit_after
        self._sigma_rssi_db = sigma_rssi_db
        self._filter = filter
        self._floor_switch_confidence = floor_switch_confidence
        self._plan = plan
        self._forecast_window_hours = forecast_window_hours
        self._drift_monitor = drift_monitor
        # Device id -> its own tracker (and engine, inside it).
        self._trackers: dict[str, LiveTracker] = {}
        # Device id -> its recorded track: one LivePosition (or
        # None, for a reading too thin to locate) per reading fed
        # for that device, in feed order — the track the combined
        # export writes. A device keeps its recorded track until
        # it is reset or removed.
        self._tracks: dict[str, list[LivePosition | None]] = {}

    @property
    def devices(self) -> tuple[str, ...]:
        """The device ids seen so far, in first-seen order."""
        return tuple(self._trackers)

    def tracker(self, device_id: str) -> LiveTracker | None:
        """The tracker for one device, or None before its first
        reading."""
        return self._trackers.get(device_id)

    def _tracker_for(self, device_id: str) -> LiveTracker:
        """The tracker for one device, creating it on first use."""
        tracker = self._trackers.get(device_id)
        if tracker is None:
            tracker = LiveTracker(
                PositioningEngine(
                    self.beacons, filter=self._filter,
                    floor_switch_confidence=self._floor_switch_confidence),
                stale_after=self._stale_after,
                dark_after=self._dark_after,
                readmit_after=self._readmit_after,
                sigma_rssi_db=self._sigma_rssi_db,
                plan=self._plan,
                forecast_window_hours=self._forecast_window_hours,
                drift_monitor=(None if self._drift_monitor is None
                               else self._drift_monitor.fresh()))
            self._trackers[device_id] = tracker
        return tracker

    def feed(self, device_id: str, rssi: dict[str, float],
             t: float) -> LivePosition | None:
        """Feed one reading for one device and return its live
        position.

        ``device_id`` names the device the reading came from — a
        non-empty string; a reading for a device never seen before
        starts that device's track. ``rssi`` maps beacon id to RSSI
        in dBm (a partial scan is fine), ``t`` is the reading's
        timestamp in seconds, non-decreasing per device. Unknown
        beacon ids are ignored rather than failing the stream.

        Returns the device's live position, or None when fewer
        than three fresh beacons remain for that device — the same
        rule ``LiveTracker.feed`` applies, per device.

        The reading is validated before the device is created
        or its track touched (v0.129.0): before the audit a
        first reading with a nan ``t`` silently created the
        device, recorded a null step, and set its plan clock
        to nan. A rejected reading raises ValueError, creates
        no device, and appends no step.
        """
        if not isinstance(device_id, str) or not device_id:
            raise ValueError("device_id must be a non-empty string")
        _check_feed_inputs(rssi, t, None,
                           {beacon.id for beacon in self.beacons})
        position = self._tracker_for(device_id).feed(rssi, t)
        # Recorded even when None: a step too thin to locate is
        # still a step, and the export counts it in the device's
        # coverage instead of pretending the track was complete.
        self._tracks.setdefault(device_id, []).append(position)
        return position

    def last_position(self, device_id: str) -> LivePosition | None:
        """The most recent live position for one device, or None
        before its first locatable reading (or for a device never
        seen)."""
        tracker = self._trackers.get(device_id)
        return None if tracker is None else tracker.last_position

    def positions(self) -> dict[str, LivePosition]:
        """Every device's most recent live position, keyed by
        device id — the dashboard snapshot. A device with no
        locatable reading yet is left out rather than reported
        with a made-up position."""
        return {device_id: tracker.last_position
                for device_id, tracker in self._trackers.items()
                if tracker.last_position is not None}

    def tracks(self) -> dict[str, list[LivePosition | None]]:
        """Every device's recorded track — one ``LivePosition``
        (or None, for a reading too thin to locate) per reading,
        in feed order — keyed by device id, in first-seen order.
        A device whose track was reset has no entry until its
        next reading. The lists are copies, so a caller cannot
        rewrite the track the tracker is still recording."""
        return {device_id: list(positions)
                for device_id, positions in self._tracks.items()}

    def export_track_json(self, path: str) -> None:
        """Write every device's recorded track to ``path`` as one
        combined JSON file — the per-device exports with their
        rows concatenated, each row carrying its device, so a
        dashboard can replay the whole shift from one file. The
        rows are the same :func:`beacon.export.multi_track_rows`
        rows the overlay and the replay group by device, so the
        exported file cannot disagree with them about which rows
        belong to which device. Raises ValueError when no device
        has a track yet."""
        export_multi_track_json(self._tracks, path)

    def export_track_csv(self, path: str) -> None:
        """Write every device's recorded track to ``path`` as one
        combined CSV file — the same rows as
        :meth:`export_track_json`, in the fixed CSV column order,
        so a dashboard can take either format and replay the
        whole shift from it. Raises ValueError when no device
        has a track yet."""
        export_multi_track_csv(self._tracks, path)

    def export_smoothed_track_json(self, path: str,
                                   method: str = "rts",
                                   window: int = 5,
                                   measurement_noise_m: float | None =
                                   None
                                   ) -> None:
        """Write every device's recorded track to ``path`` as one
        combined JSON file, with every device's positions
        smoothed — the smoothed export alongside the raw one, so
        a dashboard can replay the whole shift's steadier paths
        from one file. Each device's rows are smoothed
        separately, so one tag's walk never pulls another tag's
        positions. ``measurement_noise_m`` is the smoother's
        measurement-noise standard deviation in metres (see
        :func:`beacon.export.smooth_track_rows`). Raises
        ValueError when no device has a track yet."""
        export_smoothed_multi_track_json(self._tracks, path,
                                         method=method, window=window,
                                         measurement_noise_m=
                                         measurement_noise_m)

    def export_smoothed_track_csv(self, path: str,
                                  method: str = "rts",
                                  window: int = 5,
                                  measurement_noise_m: float | None =
                                  None
                                  ) -> None:
        """Write every device's recorded track to ``path`` as one
        combined CSV file, with every device's positions smoothed
        — the same rows as
        :meth:`export_smoothed_track_json`, in the fixed CSV
        column order, so a dashboard can take either format.
        ``measurement_noise_m`` is the smoother's
        measurement-noise standard deviation in metres (see
        :func:`beacon.export.smooth_track_rows`). Raises
        ValueError when no device has a track yet."""
        export_smoothed_multi_track_csv(self._tracks, path,
                                        method=method, window=window,
                                        measurement_noise_m=
                                        measurement_noise_m)

    def drift_alarms(self, device_id: str) -> tuple[DriftAlarm, ...]:
        """The beacons currently alarming on one device's drift
        monitor, in beacon order. Empty before the device's first
        located reading, or when the tracker has no monitor."""
        tracker = self._trackers.get(device_id)
        return () if tracker is None else tracker.drift_alarms

    def drift_alerts(self, device_id: str) -> tuple[str, ...]:
        """The plain-language warnings for the beacons currently
        alarming on one device's drift monitor. Empty when
        nothing alarms, or when the tracker has no monitor."""
        tracker = self._trackers.get(device_id)
        return () if tracker is None else tracker.drift_alerts

    def drift_classifications(
            self, device_id: str) -> tuple[DriftClassification, ...]:
        """Every beacon's drift classification from one device's
        monitor, in beacon order — the verdict with the evidence
        behind it. Empty when the tracker has no monitor. The
        verdicts are a hint, not a diagnosis: with the track's
        own estimate as the reference, a beacon reading too loud
        can read as moved and a healthy beacon can inherit a
        verdict from a neighbour dragging the estimate."""
        tracker = self._trackers.get(device_id)
        return () if tracker is None else tracker.drift_classifications()

    def reset(self, device_id: str | None = None) -> None:
        """Forget one device's track (``reset("tag-1")`` — a tag
        handed to a new patient starts fresh), or every device's
        track when no id is given. The recorded track goes with
        the live state, so a reset device exports nothing until
        its next reading."""
        if device_id is None:
            for tracker in self._trackers.values():
                tracker.reset()
            self._tracks.clear()
            return
        tracker = self._trackers.get(device_id)
        if tracker is not None:
            tracker.reset()
            self._tracks.pop(device_id, None)

    def remove(self, device_id: str) -> bool:
        """Drop a device entirely, so it stops appearing in
        ``devices`` and ``positions``. Returns True when the
        device was being tracked, False when it was never seen.
        Its recorded track goes with it, so it stops appearing
        in the combined export too."""
        self._tracks.pop(device_id, None)
        return self._trackers.pop(device_id, None) is not None


def parse_device_line(line: str) -> tuple[str, float, dict[str, float]]:
    """Parse one multi-device stream line: ``{"device": ...,
    "t": ..., "rssi": {...}}``.

    Returns ``(device_id, t, rssi)``. Raises ValueError on a line
    that is not JSON, or that lacks a non-empty string ``device``,
    a numeric ``t``, or a ``rssi`` object. A non-string line and
    a repeated JSON key are ValueErrors too (v0.138.0): the
    repeated ``device`` used to load last-wins, routing the
    reading to whichever tag the second key named. Extra keys
    stay ignored, as on the single-device stream.
    """
    if not isinstance(line, str):
        raise ValueError(
            f"stream line must be a string: got {line!r}")
    try:
        record = json.loads(line,
                            object_pairs_hook=_no_duplicate_keys)
    except ValueError as exc:
        raise ValueError(f"not a JSON line: {line.strip()!r}") from exc
    if not isinstance(record, dict):
        raise ValueError(
            f"stream line must be a JSON object: {line.strip()!r}")
    device_id = record.get("device")
    if not isinstance(device_id, str) or not device_id:
        raise ValueError(
            f"stream line needs a non-empty string 'device': "
            f"{line.strip()!r}")
    t, rssi = parse_line(line)
    return device_id, t, rssi


def format_device_output(device_id: str, t: float,
                         position: LivePosition | None,
                         heard: tuple[str, ...],
                         excluded: tuple[ExcludedBeacon, ...] = (),
                         forecasts: tuple = (),
                         forecast_alerts: tuple[str, ...] = (),
                         drift_alarms: tuple[DriftAlarm, ...] = (),
                         drift_alerts: tuple[str, ...] = ()) -> dict:
    """One output line per input line: the device, its live
    position, or null when the reading was too thin to locate,
    with the fresh beacons listed either way. When the tracker
    has a deployment plan, a null line still carries the forecast
    flags and alerts, so a dashboard sees a beacon about to go
    dark even on a step that could not be located; a located
    position carries them in its own dict. The same holds for
    the drift monitor: a null line still carries the beacons
    currently alarming on that device's monitor, so a dashboard
    sees a beacon going bad even on a step that could not be
    located."""
    output = format_output(t, position, heard, excluded,
                           forecasts, forecast_alerts,
                           drift_alarms, drift_alerts)
    output["device"] = device_id
    return output


def default_beacons() -> list[Beacon]:
    """Four beacons, one in each corner of the default 20 x 12 m ward."""
    return [
        Beacon("A", 0.0, 0.0),
        Beacon("B", 20.0, 0.0),
        Beacon("C", 20.0, 12.0),
        Beacon("D", 0.0, 12.0),
    ]


def run_demo(stale_after: float, dark_after: float,
             readmit_after: int, sigma_rssi_db: float,
             output_stream,
             plan: DeploymentPlan | None = None,
             forecast_window_hours: float
             = DEFAULT_FORECAST_WINDOW_HOURS,
             drift_monitor: DriftMonitor | None = None,
             drift_beacon: tuple[str, float] | None = None,
             return_truths: bool = False
             ) -> MultiDeviceTracker | tuple[
                 MultiDeviceTracker,
                 dict[str, list[tuple[float, float]]]]:
    """Feed two simulated ward walks through the tracker at 1 Hz —
    one forward, one in reverse — and print one JSON line per
    reading. With ``plan`` given, each device's live position
    also carries the plan's forecast flags per beacon, with an
    alert for every beacon whose soonest milestone falls inside
    ``forecast_window_hours``. With ``drift_monitor`` given, each
    device's live position also carries the beacons currently
    alarming on its own monitor; ``drift_beacon`` is a ``(id, dB)``
    pair that offsets one beacon's RSSI by that many dB on
    tag-1's walk only, so the demo shows one device alarming
    while the other stays quiet. Returns the tracker, so the
    caller can inspect the finished tracks. With
    ``return_truths`` given, returns ``(tracker, truths)`` —
    the ground truth per device, one ``(x, y)`` per step, in
    feed order — so the caller can score the demo tracks with
    ``evaluate_multi_device_track``. A non-finite drift offset,
    or a drift beacon the ward does not have, is a ValueError
    (v0.128.0) instead of a poisoned or silently healthy walk.
    The whole input is validated before any walk is simulated
    or any line printed (v0.139.0) — the tracker tunables, plan
    and drift monitor to the constructor's standard, a
    ``drift_beacon`` that is not an (id, finite offset) pair
    naming a ward beacon, a non-bool ``return_truths``, and an
    ``output_stream`` with no ``write`` (``None`` used to print
    the demo to stdout) all raise ValueError and write nothing.
    """
    if not callable(getattr(output_stream, "write", None)):
        raise ValueError(
            f"output_stream must be a writable stream: "
            f"got {output_stream!r}")
    if not isinstance(return_truths, bool):
        raise ValueError(
            f"return_truths must be a bool: got {return_truths!r}")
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
    _check_tracker_inputs(beacons, stale_after, dark_after,
                          readmit_after, sigma_rssi_db, "kalman",
                          0.6, plan, forecast_window_hours,
                          drift_monitor)
    forward = simulate_walk(rectangular_walk(20.0, 12.0, 10), beacons,
                            noise_db=2.0, seed=7)
    reverse = simulate_walk(
        list(reversed(rectangular_walk(20.0, 12.0, 10))), beacons,
        noise_db=2.0, seed=11)
    if drift_beacon is not None:
        beacon_id, offset_db = drift_beacon
        for step in forward:
            if beacon_id in step["rssi"]:
                step["rssi"][beacon_id] += offset_db
    tracker = MultiDeviceTracker(beacons, stale_after=stale_after,
                                 dark_after=dark_after,
                                 readmit_after=readmit_after,
                                 sigma_rssi_db=sigma_rssi_db,
                                 plan=plan,
                                 forecast_window_hours
                                 =forecast_window_hours,
                                 drift_monitor=drift_monitor)
    for i, (step_a, step_b) in enumerate(zip(forward, reverse)):
        for device_id, step in (("tag-1", step_a), ("tag-2", step_b)):
            t = float(i)
            position = tracker.feed(device_id, step["rssi"], t)
            device_tracker = tracker.tracker(device_id)
            print(json.dumps(format_device_output(
                device_id, t, position, device_tracker.heard,
                device_tracker.excluded, device_tracker.forecasts,
                device_tracker.forecast_alerts,
                device_tracker.drift_alarms,
                device_tracker.drift_alerts)), file=output_stream)
    if return_truths:
        truths = {
            "tag-1": [step["true"] for step in forward],
            "tag-2": [step["true"] for step in reverse],
        }
        return tracker, truths
    return tracker


# --- Multi-device load input audit (v0.138.0) -------------------
# Following the export/track-load audit (v0.137.0): the loaders
# in this module were the surfaces still taking their input on
# trust. ``load_ground_truth`` coerced whatever it was handed —
# a bool ``t`` loaded as 1.0, a string ``x`` as a float, a bool
# floor as floor 1, nan/inf coordinates (Python's JSON parser
# accepts the literals) as truth a walk is scored against, an
# unknown point key dropped, a repeated JSON key last-wins, and
# timestamps running backwards — while a non-string path
# crashed with TypeError/OSError. ``load_smoothed_track_file``
# crashed with AttributeError on a JSON list and took a
# repeated header key last-wins. And ``tracks_from_export_rows``
# trusted hand-built rows and truths the loaders would never
# have produced: a nan row position rebuilt into the track, a
# string ``beacons_used`` became one beacon per character, a
# partial ellipse rebuilt with None axes, a missing field
# crashed with KeyError, mixed named/unnamed rows silently
# dropped the named ones, and a row coverage disagreeing with
# the truth's step count was ignored. Every surface now
# validates the whole input first and raises ValueError — one
# bad point or row rejects the whole load, and the caller's
# rows/truths are never mutated — while every shape the
# loaders legitimately produce still loads: a truth point
# without ``floor`` (or with it null) is unfloored, unnamed
# single-device rows score against the truth's one device, and
# a smoothed JSON header without a method is the legacy
# ``"rts"``.


def _check_truths(data, label: str) -> dict[str, list[dict]]:
    """Ground truth whole, normalised, before any scoring.

    ``data`` maps each device id to its true positions, one
    ``{"t", "x", "y"}`` point per step in step order, ``floor``
    on every point or none. Returns a fresh dict of fresh point
    dicts (``t``/``x``/``y`` as floats, ``floor`` an int or
    None), so a rejected truth leaves the caller's input
    untouched and an accepted one cannot be rewritten through
    the returned points.
    """
    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"{label} must be a non-empty object mapping device "
            f"ids to their true positions: got {data!r}")
    truths: dict[str, list[dict]] = {}
    for device_id, points in data.items():
        if not isinstance(device_id, str) or not device_id:
            raise ValueError(
                f"{label} needs non-empty string device ids, "
                f"not {device_id!r}")
        if not isinstance(points, (list, tuple)) or not points:
            raise ValueError(
                f"{label} for {device_id!r} must be a non-empty "
                f"list of points: got {points!r}")
        parsed: list[dict] = []
        for index, point in enumerate(points):
            where = f"{label} point {index} for {device_id!r}"
            if not isinstance(point, dict):
                raise ValueError(
                    f"{where} must be an object with t, x and y, "
                    f"not {point!r}")
            unknown = sorted(set(point)
                             - {"t", "x", "y", "floor"})
            if unknown:
                raise ValueError(
                    f"{where} has unknown fields: {unknown!r}")
            for field in ("t", "x", "y"):
                if field not in point:
                    raise ValueError(
                        f"{where} needs numeric t, x and y: "
                        f"{point!r}")
                _check_finite_number(point[field],
                                     f"{where} {field}")
            floor = point.get("floor")
            if floor is not None and (
                    not isinstance(floor, int)
                    or isinstance(floor, bool)):
                raise ValueError(
                    f"{where} needs an integer floor: {point!r}")
            parsed.append({"t": float(point["t"]),
                           "x": float(point["x"]),
                           "y": float(point["y"]),
                           "floor": floor})
        floors = [point["floor"] is not None for point in parsed]
        if any(floors) and not all(floors):
            raise ValueError(
                f"{label} for {device_id!r} must be all (x, y) "
                f"or all (x, y, floor), not mixed")
        for previous, point in zip(parsed, parsed[1:]):
            if point["t"] == previous["t"]:
                raise ValueError(
                    f"{label} for {device_id!r} has two points "
                    f"at t={point['t']} — one point per step")
            if point["t"] < previous["t"]:
                raise ValueError(
                    f"{label} for {device_id!r} goes backwards "
                    f"in time: t={point['t']} after "
                    f"t={previous['t']}")
        truths[device_id] = parsed
    return truths


def load_ground_truth(path: str) -> dict[str, list[dict]]:
    """Read a ground-truth JSON file for scoring a track export.

    The file maps each device id to its true positions, one
    point per step of the walk, in step order::

        {"tag-1": [{"t": 0.0, "x": 1.0, "y": 2.0},
                   {"t": 1.0, "x": 1.5, "y": 2.5, "floor": 0}],
         "tag-2": [...]}

    ``t`` is the step's timestamp on the same clock as the track
    file's rows, so a row is matched to its truth by timestamp,
    not by position in the file — a step too thin to locate has
    a truth point and no row, and the alignment survives it.
    ``floor`` is optional, but a device's points must all carry
    it or none of them: the scorer refuses a truth that mixes
    (x, y) and (x, y, floor). Each point comes back as a dict
    with ``t``, ``x``, ``y`` and ``floor`` (None when the point
    carries none). Raises ValueError on a file that is not that
    shape — not an object, an empty device list, a point that is
    not an object or lacks ``t``, ``x`` or ``y``, a non-numeric
    coordinate, a device mixing floored and unfloored points, or
    two points at the same timestamp — instead of scoring a
    misread file. The whole file is validated before any truth
    is returned (v0.138.0): a bool or string number, a nan/inf
    coordinate, a bool or fractional floor, an unknown point
    field, a repeated JSON key, or timestamps running backwards
    reject the whole file instead of loading coerced, and a
    path that is not a non-empty string or path-like is a
    ValueError.
    """
    _check_path(path, "ground-truth path")
    with open(path, encoding="utf-8") as handle:
        try:
            data = json.load(
                handle, object_pairs_hook=_no_duplicate_keys)
        except ValueError as exc:
            raise ValueError(
                f"ground truth in {path!r} is not valid JSON: "
                f"{exc}") from exc
    return _check_truths(data, f"ground truth in {path!r}")


def _position_from_row(row: dict) -> LivePosition:
    """One exported row back as a ``LivePosition``.

    Carries the row's timestamp, (x, y), floor, ellipse,
    beacons used and excluded, and battery — the position the
    row records, rebuilt so it scores like the live position
    it came from.
    """
    return LivePosition(
        t=float(row["t"]), x=float(row["x"]), y=float(row["y"]),
        floor=int(row["floor"]),
        floor_confidence=float(row["floor_confidence"]),
        uncertainty=(
            None if row["ellipse_semi_major_m"] is None
            else PositionUncertainty(
                float(row["ellipse_semi_major_m"]),
                float(row["ellipse_semi_minor_m"]),
                float(row["ellipse_angle_deg"]))),
        heard=tuple(row["beacons_used"]),
        excluded=tuple(ExcludedBeacon(b["id"], b["reason"])
                       for b in row["beacons_excluded"]),
        battery=tuple(sorted(
            (beacon_id, float(level))
            for beacon_id, level
            in (row.get("battery") or {}).items())))


def tracks_from_export_rows(
        rows: list[dict],
        truths: dict[str, list[dict]]
        ) -> tuple[dict[str, list[LivePosition | None]],
                   dict[str, list[tuple[float, float]
                                 | tuple[float, float, int]]]]:
    """Rebuild per-device tracks from exported rows, aligned to truth.

    ``rows`` are the row dicts ``load_track_json`` /
    ``load_track_csv`` return — the rows of a track export, raw
    or smoothed — and ``truths`` is the ground truth
    :func:`load_ground_truth` returns. Returns ``(tracks,
    scorer_truths)``: ``tracks`` maps each device id to its
    recorded track — one ``LivePosition`` (or None, for a step
    too thin to locate) per truth step, in truth order — and
    ``scorer_truths`` is the same truth in the scorer's shape,
    one ``(x, y)`` (or ``(x, y, floor)``) per step, so the pair
    feeds :func:`beacon.tracking.evaluate_multi_device_track`
    directly.

    Rows are matched to truth steps by timestamp: a truth step
    with no row is a step the tracker never located, so it stays
    None and counts against the coverage, exactly as the live
    track would. A row whose timestamp has no truth step, two
    rows for one device at the same timestamp, a device with
    rows but no truth, or rows with no device when the truth
    names more than one device, raise ValueError — the file and
    the truth disagree about the walk, and scoring them together
    would invent the alignment. Rows with no device score
    against the truth's single device, so a single-device export
    loads without a device column. The rebuilt positions carry
    the row's timestamp, (x, y), floor, ellipse, beacons used
    and excluded, and battery; the forecast flags and drift
    state are not rebuilt, since the report scores positions,
    not the monitor.

    Both inputs are validated whole before any track is
    rebuilt (v0.138.0): the rows must meet the one row standard
    the export writes and the loaders enforce (see
    ``beacon.export``), and the truths the standard
    :func:`load_ground_truth` enforces, so hand-built rows or
    truths cannot smuggle in a nan position, a coerced bool
    timestamp, or a string ``beacons_used`` the loaders would
    have rejected. Rows mixing named and unnamed devices, and
    a device whose row coverage disagrees with its rows over
    the truth's steps, raise ValueError too — the mixed rows
    used to drop the named ones silently, and the coverage
    disagreement means the file and the truth count different
    walks. Neither input is mutated, accepted or rejected.
    """
    checked_rows = _check_rows(rows, "track rows",
                               allow_empty=True)
    checked_truths = _check_truths(truths, "ground truth")
    row_devices: dict[str | None, list[dict]] = {}
    for row in checked_rows:
        row_devices.setdefault(row.get("device"), []).append(row)
    if None in row_devices and len(row_devices) > 1:
        raise ValueError(
            "track rows mix rows with a device and rows without "
            "one: which device the unnamed rows belong to cannot "
            "be guessed")
    if None in row_devices:
        if len(checked_truths) != 1:
            raise ValueError(
                "track rows carry no device, so the ground truth "
                "must name exactly one device, not "
                f"{sorted(checked_truths)}")
        only_device = next(iter(checked_truths))
        row_devices[only_device] = row_devices.pop(None)
    truths = checked_truths
    unknown = sorted(set(row_devices) - set(truths))
    if unknown:
        raise ValueError(
            f"track has rows for {unknown} but the ground truth "
            f"names {sorted(truths)}")
    tracks: dict[str, list[LivePosition | None]] = {}
    scorer_truths: dict[str, list[tuple[float, float]
                               | tuple[float, float, int]]] = {}
    for device_id, points in truths.items():
        if device_id not in row_devices:
            raise ValueError(
                f"ground truth names {device_id!r} but the track "
                f"has no rows for it")
        by_t: dict[float, dict] = {}
        for row in row_devices.get(device_id, []):
            if row["t"] in by_t:
                raise ValueError(
                    f"track has two rows for {device_id!r} at "
                    f"t={row['t']}")
            by_t[row["t"]] = row
        truth_ts = {point["t"] for point in points}
        extra = sorted(t for t in by_t if t not in truth_ts)
        if extra:
            raise ValueError(
                f"track has rows for {device_id!r} at t={extra} with "
                f"no ground-truth step")
        coverage = row_devices[device_id][0]["coverage"]
        if coverage != len(by_t) / len(points):
            raise ValueError(
                f"track rows for {device_id!r} carry coverage "
                f"{coverage!r}, but {len(by_t)} located rows "
                f"over {len(points)} ground-truth steps is "
                f"{len(by_t) / len(points)!r}: the file and the "
                f"truth count different walks")
        positions: list[LivePosition | None] = []
        for point in points:
            row = by_t.get(point["t"])
            positions.append(None if row is None
                             else _position_from_row(row))
        tracks[device_id] = positions
        scorer_truths[device_id] = [
            (point["x"], point["y"])
            if point["floor"] is None
            else (point["x"], point["y"], point["floor"])
            for point in points]
    return tracks, scorer_truths


def load_smoothed_track_file(path: str) -> tuple[list[dict], str]:
    """Load a smoothed track export, by extension, with its method.

    ``.json`` reads an ``export_smoothed_track_json`` /
    ``export_smoothed_multi_track_json`` file, ``.csv`` the CSV
    form; anything else raises ValueError instead of guessing.
    A JSON file whose header does not say ``smoothed`` is
    refused — scoring a raw export as a smoothed one would
    report the live filter's numbers under the smoother's name,
    so the file is checked rather than trusted. A CSV export
    carries no smoothing marker in its columns, so it loads
    unchecked and the method comes back as the default ``"rts"``
    — the file is assumed to be the smoothed export the caller
    asked for. Returns ``(rows, smoothing_method)``. The whole
    file is validated before any row is returned (v0.138.0):
    a path that is not a non-empty string or path-like, a JSON
    document that is not an object, a repeated JSON key, or a
    ``smoothed`` header that is not exactly true reject the
    whole file — the non-object used to crash with
    AttributeError and the repeated key loaded last-wins —
    while a smoothed header without a method stays the legacy
    ``"rts"`` and a bogus method is rejected by the same
    whole-file check the raw loader runs.
    """
    _check_path(path, "smoothed track path")
    suffix = os.path.splitext(os.fspath(path))[1].lower()
    if suffix == ".json":
        with open(path, encoding="utf-8") as handle:
            try:
                data = json.load(
                    handle,
                    object_pairs_hook=_no_duplicate_keys)
            except ValueError as exc:
                raise ValueError(
                    f"smoothed track in {path!r} is not valid "
                    f"JSON: {exc}") from exc
        if not isinstance(data, dict) \
                or data.get("smoothed") is not True:
            raise ValueError(
                f"{path!r} is not a smoothed track export: export "
                f"one with --export-smoothed-json and score that")
        rows = track_from_dict(data)
        method = data.get("smoothing_method", "rts")
        return rows, method
    if suffix == ".csv":
        return load_track_csv(path), "rts"
    raise ValueError(
        f"cannot score a smoothed track from {path!r}: expected a "
        f".json or .csv live-track export")


def main(argv=None, input_stream=None, output_stream=None) -> int:
    """Stream entry point: read JSON-line readings from stdin, print
    one JSON line per reading with the device and its live position
    attached.

    ``--demo`` runs two simulated walks instead of reading stdin.
    ``--stale-after`` (seconds), ``--dark-after`` (seconds),
    ``--readmit-after`` (readings) and ``--sigma-rssi`` (dB) tune
    each device's tracker. ``--forecast`` attaches the deployment
    plan to every device's tracker, so each live position carries
    the planner's forecast flags per beacon, with an alert for
    every beacon whose soonest milestone falls inside
    ``--forecast-window-hours``; ``--drain-rate`` and
    ``--battery-levels`` build that plan for the default ward.
    ``--drift`` attaches a drift monitor to every device's tracker
    (one fresh monitor per device, same tuning), so each live
    position carries the beacons currently alarming on drift, with
    an alert per alarming beacon; ``--drift-beacon`` (demo only)
    offsets one beacon's RSSI on tag-1's walk so the demo shows
    one device alarming while the other stays quiet.
    ``--export-json`` / ``--export-csv`` save every device's
    recorded track as one combined file at the end of the run
    (demo or stream), so a ward dashboard can replay the whole
    shift from it — with no devices tracked the flags are
    quietly skipped, like an empty stream.
    ``--export-smoothed-json`` / ``--export-smoothed-csv`` save
    the same combined file with every device's positions
    smoothed (Rauch-Tung-Striebel, per device), alongside the
    raw export, so a dashboard can replay the steadier paths.
    ``--smoothing-noise-m`` sets one scalar measurement-noise
    stddev in metres for the smoother behind the smoothed
    exports and the smoothed demo reports (omit it for the
    per-step geometry noise; 1.0 reproduces the pre-0.54.0
    numbers, 2.0 the v0.54.0/v0.55.0 calibrated ones).
    ``--evaluate`` (demo only) scores the two demo walks
    against their ground truth and prints the multi-device
    track accuracy report — one line per device plus the
    overall line over every device's located steps pooled
    together, in the same fields as the single-device demo
    summary — and ``--evaluate-json PATH`` writes the same
    report as JSON. ``--evaluate-smoothed`` scores the same
    walks again after smoothing each device's track
    (Rauch-Tung-Striebel, the same smoothing the smoothed
    export and the overlay/replay's smoothed trails use) and
    prints that report under a "Smoothed track" heading, and
    ``--evaluate-smoothed-json PATH`` writes it as JSON with a
    ``smoothed`` flag and the smoothing method — so the
    improvement the map shows is the improvement the report
    measures, from the same scoring. A stream has no ground
    truth to score against, so all four flags need ``--demo``.
    ``--evaluate-smoothed-file PATH`` scores a smoothed track
    file instead of the demo — a ``--export-smoothed-json`` /
    ``--export-smoothed-csv`` file, JSON or CSV — against the
    ground truth in ``--ground-truth`` and prints the same
    per-device + overall report, and
    ``--evaluate-smoothed-file-json PATH`` writes that report
    as JSON as well, so a smoothed export recorded on a real
    walk can be scored without re-running the demo.
    ``input_stream`` / ``output_stream`` exist so tests can drive
    the stream without touching sys.stdin / sys.stdout.

    Flag audit (v0.128.0, following ``beacon.cli`` v0.127.0):
    every flag must belong to the selected surface — the demo
    knob (``--drift-beacon``) needs ``--demo --drift``, the
    forecast inputs need ``--forecast``,
    ``--smoothing-noise-m`` needs a smoothed export or the
    smoothed demo report, and ``--evaluate-smoothed-file``
    runs no tracker at all, so the tracker tunables,
    ``--forecast``/``--drift`` and their inputs are rejected
    there instead of silently ignored — and a non-finite
    value for any numeric flag is an error (exit 2), where
    ``nan``/``inf`` used to pass the ``<= 0`` checks. Two
    output flags naming one path (or an output naming an
    input file), and an unwritable output path, are errors
    instead of a silent overwrite or a traceback.
    """
    parser = argparse.ArgumentParser(
        description="Multi-device BLE indoor-positioning tracker: "
        "read RSSI readings as JSON lines and print a live position "
        "per reading, per device.")
    parser.add_argument("--demo", action="store_true",
                        help="run two simulated walks instead of "
                        "reading stdin")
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
                        "and the --evaluate-smoothed reports (omit it "
                        "for the per-step geometry noise; 1.0 "
                        "reproduces the pre-0.54.0 numbers, 2.0 the "
                        "v0.54.0/v0.55.0 calibrated ones)")
    parser.add_argument("--forecast", action="store_true",
                        help="attach the deployment plan to every "
                        "device's tracker, so each live position "
                        "carries the planner's forecast flags per "
                        "beacon")
    parser.add_argument("--drift", action="store_true",
                        help="attach a drift monitor to every "
                        "device's tracker (one fresh monitor per "
                        "device), so each live position carries the "
                        "beacons currently alarming on drift")
    parser.add_argument("--drift-beacon", default=None, metavar="SPEC",
                        help="demo only: offset one beacon's RSSI by "
                        "this many dB on tag-1's walk, e.g. A:12 — "
                        "so the demo shows one device alarming "
                        "while the other stays quiet "
                        "(needs --drift)")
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
                        help="save every device's recorded track as one "
                        "combined JSON file to PATH at the end of the "
                        "run (demo or stream)")
    parser.add_argument("--export-csv", default=None, metavar="PATH",
                        help="save every device's recorded track as one "
                        "combined CSV file to PATH at the end of the "
                        "run (demo or stream)")
    parser.add_argument("--export-smoothed-json", default=None,
                        metavar="PATH",
                        help="save every device's recorded track as one "
                        "combined JSON file to PATH at the end of the "
                        "run, with every device's positions smoothed "
                        "(Rauch-Tung-Striebel, per device) — the "
                        "smoothed export alongside the raw one")
    parser.add_argument("--export-smoothed-csv", default=None,
                        metavar="PATH",
                        help="save every device's recorded track as one "
                        "combined CSV file to PATH at the end of the "
                        "run, with every device's positions smoothed "
                        "(Rauch-Tung-Striebel, per device)")
    parser.add_argument("--evaluate", action="store_true",
                        help="demo only: score the two demo walks "
                        "against their ground truth and print the "
                        "multi-device track accuracy report — one "
                        "line per device plus the overall line")
    parser.add_argument("--evaluate-json", default=None, metavar="PATH",
                        help="demo only: write the multi-device track "
                        "accuracy report as JSON to PATH")
    parser.add_argument("--evaluate-smoothed", action="store_true",
                        help="demo only: score the two demo walks again "
                        "after smoothing each device's track "
                        "(Rauch-Tung-Striebel) and print that report "
                        "under a 'Smoothed track' heading — the same "
                        "scoring as --evaluate, over the smoothed "
                        "positions the overlay and the replay draw")
    parser.add_argument("--evaluate-smoothed-json", default=None,
                        metavar="PATH",
                        help="demo only: write the smoothed-track "
                        "accuracy report as JSON to PATH, with a "
                        "smoothed flag and the smoothing method")
    parser.add_argument("--evaluate-smoothed-file", default=None,
                        metavar="PATH",
                        help="score a smoothed track export (JSON or "
                        "CSV, as --export-smoothed-json / "
                        "--export-smoothed-csv write it) against the "
                        "ground truth in --ground-truth and print the "
                        "same per-device + overall report as "
                        "--evaluate-smoothed — so a smoothed export "
                        "recorded on a real walk can be scored "
                        "without re-running the demo")
    parser.add_argument("--evaluate-smoothed-file-json", default=None,
                        metavar="PATH",
                        help="with --evaluate-smoothed-file: write the "
                        "smoothed-track-file report as JSON to PATH "
                        "as well, with a smoothed flag and the "
                        "smoothing method")
    parser.add_argument("--ground-truth", default=None, metavar="PATH",
                        help="with --evaluate-smoothed-file: the "
                        "ground truth to score against, a JSON file "
                        "mapping each device id to its true "
                        "positions, one {\"t\", \"x\", \"y\"} point per "
                        "step (\"floor\" too on multi-floor walks)")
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
    if (not math.isfinite(args.forecast_window_hours)
            or args.forecast_window_hours <= 0):
        parser.error(
            "--forecast-window-hours must be positive and finite")
    if not math.isfinite(args.drain_rate) or args.drain_rate < 0:
        parser.error(
            "--drain-rate must be finite and non-negative")
    want_file_report = args.evaluate_smoothed_file is not None
    tracker_surface = ("--demo or a stream, not "
                       "--evaluate-smoothed-file")
    forecast_needs = tracker_surface if want_file_report \
        else "--forecast"
    _reject_flags_off_surface(parser, (
        ("--stale-after", args.stale_after != DEFAULT_STALE_AFTER_S,
         not want_file_report, tracker_surface),
        ("--dark-after", args.dark_after != DEFAULT_DARK_AFTER_S,
         not want_file_report, tracker_surface),
        ("--readmit-after",
         args.readmit_after != DEFAULT_READMIT_AFTER,
         not want_file_report, tracker_surface),
        ("--sigma-rssi", args.sigma_rssi != DEFAULT_SIGMA_RSSI_DB,
         not want_file_report, tracker_surface),
        ("--forecast", args.forecast,
         not want_file_report, tracker_surface),
        ("--drift", args.drift,
         not want_file_report, tracker_surface),
        ("--drift-beacon", args.drift_beacon is not None,
         args.demo and args.drift, "--demo --drift"),
        ("--forecast-window-hours",
         args.forecast_window_hours != DEFAULT_FORECAST_WINDOW_HOURS,
         args.forecast and not want_file_report, forecast_needs),
        ("--drain-rate", args.drain_rate != 0.05,
         args.forecast and not want_file_report, forecast_needs),
        ("--battery-levels", args.battery_levels is not None,
         args.forecast and not want_file_report, forecast_needs),
        ("--smoothing-noise-m", args.smoothing_noise_m is not None,
         not want_file_report
         and (args.export_smoothed_json is not None
              or args.export_smoothed_csv is not None
              or args.evaluate_smoothed
              or args.evaluate_smoothed_json is not None),
         "--export-smoothed-json, --export-smoothed-csv, "
         "--evaluate-smoothed or --evaluate-smoothed-json"),
    ))
    _reject_duplicate_output_paths(parser, (
        ("--export-json", args.export_json),
        ("--export-csv", args.export_csv),
        ("--export-smoothed-json", args.export_smoothed_json),
        ("--export-smoothed-csv", args.export_smoothed_csv),
        ("--evaluate-json", args.evaluate_json),
        ("--evaluate-smoothed-json", args.evaluate_smoothed_json),
        ("--evaluate-smoothed-file-json",
         args.evaluate_smoothed_file_json),
    ), inputs=(
        ("--evaluate-smoothed-file", args.evaluate_smoothed_file),
        ("--ground-truth", args.ground_truth),
    ))
    if want_file_report and (args.evaluate
                             or args.evaluate_json is not None
                             or args.evaluate_smoothed
                             or args.evaluate_smoothed_json
                             is not None):
        parser.error("--evaluate, --evaluate-json, "
                     "--evaluate-smoothed and "
                     "--evaluate-smoothed-json score the demo, "
                     "not a track file; drop them with "
                     "--evaluate-smoothed-file")
    if args.evaluate and not args.demo:
        parser.error("--evaluate needs --demo: a stream has no "
                     "ground truth to score against")
    if args.evaluate_json is not None and not args.demo:
        parser.error("--evaluate-json needs --demo: a stream has "
                     "no ground truth to score against")
    if args.evaluate_smoothed and not args.demo:
        parser.error("--evaluate-smoothed needs --demo: a stream "
                     "has no ground truth to score against")
    if args.evaluate_smoothed_json is not None and not args.demo:
        parser.error("--evaluate-smoothed-json needs --demo: a "
                     "stream has no ground truth to score against")
    if (args.evaluate_smoothed_file_json is not None
            and args.evaluate_smoothed_file is None):
        parser.error("--evaluate-smoothed-file-json needs "
                     "--evaluate-smoothed-file: the report's track "
                     "file")
    if want_file_report and args.ground_truth is None:
        parser.error("--evaluate-smoothed-file needs --ground-truth: "
                     "a track file has positions but no truth to "
                     "score against")
    if args.ground_truth is not None and not want_file_report:
        parser.error("--ground-truth needs --evaluate-smoothed-file: "
                     "it scores a track file, not the demo or a "
                     "stream")
    if want_file_report and args.demo:
        parser.error("--evaluate-smoothed-file scores a track file, "
                     "not the demo: drop --demo")
    if want_file_report and (args.export_json is not None
                             or args.export_csv is not None
                             or args.export_smoothed_json is not None
                             or args.export_smoothed_csv is not None):
        parser.error("--evaluate-smoothed-file scores a track file "
                     "and runs no track of its own, so there is "
                     "nothing to export")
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

    if want_file_report:
        # A track file scores on its own: no stream, no demo, no
        # tracker — the file's rows are the track, and the ground
        # truth file is the walk. A missing or misshapen file, a
        # raw export passed as a smoothed one, or a file and a
        # truth that disagree about the walk all fail with the
        # reason on stderr instead of a traceback.
        sink = output_stream if output_stream is not None else sys.stdout
        try:
            rows, method = load_smoothed_track_file(
                args.evaluate_smoothed_file)
            truths = load_ground_truth(args.ground_truth)
            tracks, scorer_truths = tracks_from_export_rows(
                rows, truths)
            report = evaluate_multi_device_track(tracks,
                                                 scorer_truths)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.evaluate_smoothed_file_json is not None:
            report_dict = report.to_dict()
            report_dict["smoothed"] = True
            report_dict["smoothing_method"] = method
            try:
                with open(args.evaluate_smoothed_file_json, "w",
                          encoding="utf-8") as handle:
                    json.dump(report_dict, handle, indent=2)
                    handle.write("\n")
            except OSError as exc:
                print(str(exc), file=sys.stderr)
                return 2
        print(f"Smoothed track file ({args.evaluate_smoothed_file}, "
              f"{method}):", file=sink)
        print(format_multi_device_report(report), file=sink)
        return 0

    tracker = MultiDeviceTracker(default_beacons(),
                                 stale_after=args.stale_after,
                                 dark_after=args.dark_after,
                                 readmit_after=args.readmit_after,
                                 sigma_rssi_db=args.sigma_rssi,
                                 plan=plan,
                                 forecast_window_hours
                                 =args.forecast_window_hours,
                                 drift_monitor=drift_monitor)
    sink = output_stream if output_stream is not None else sys.stdout
    if args.demo:
        want_report = (args.evaluate or args.evaluate_json is not None
                       or args.evaluate_smoothed
                       or args.evaluate_smoothed_json is not None)
        if want_report:
            tracker, truths = run_demo(
                args.stale_after, args.dark_after,
                args.readmit_after, args.sigma_rssi, sink,
                plan=plan,
                forecast_window_hours=args.forecast_window_hours,
                drift_monitor=drift_monitor,
                drift_beacon=drift_beacon,
                return_truths=True)
            if args.evaluate or args.evaluate_json is not None:
                report = evaluate_multi_device_track(tracker.tracks(),
                                                     truths)
                if args.evaluate:
                    print(file=sink)
                    print(format_multi_device_report(report), file=sink)
                if args.evaluate_json is not None:
                    try:
                        with open(args.evaluate_json, "w",
                                  encoding="utf-8") as handle:
                            json.dump(report.to_dict(), handle,
                                      indent=2)
                            handle.write("\n")
                    except OSError as exc:
                        print(str(exc), file=sys.stderr)
                        return 2
            if (args.evaluate_smoothed
                    or args.evaluate_smoothed_json is not None):
                smoothed_report = evaluate_smoothed_multi_device_track(
                    tracker.tracks(), truths,
                    measurement_noise_m=args.smoothing_noise_m)
                if args.evaluate_smoothed:
                    print(file=sink)
                    print("Smoothed track (Rauch-Tung-Striebel):",
                          file=sink)
                    print(format_multi_device_report(smoothed_report),
                          file=sink)
                if args.evaluate_smoothed_json is not None:
                    smoothed_dict = smoothed_report.to_dict()
                    smoothed_dict["smoothed"] = True
                    smoothed_dict["smoothing_method"] = "rts"
                    try:
                        with open(args.evaluate_smoothed_json, "w",
                                  encoding="utf-8") as handle:
                            json.dump(smoothed_dict, handle,
                                      indent=2)
                            handle.write("\n")
                    except OSError as exc:
                        print(str(exc), file=sys.stderr)
                        return 2
        else:
            tracker = run_demo(args.stale_after, args.dark_after,
                               args.readmit_after, args.sigma_rssi, sink,
                               plan=plan,
                               forecast_window_hours
                               =args.forecast_window_hours,
                               drift_monitor=drift_monitor,
                               drift_beacon=drift_beacon)
    else:
        source = input_stream if input_stream is not None else sys.stdin
        for line in source:
            if not line.strip():
                continue
            try:
                device_id, t, rssi = parse_device_line(line)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            position = tracker.feed(device_id, rssi, t)
            device_tracker = tracker.tracker(device_id)
            print(json.dumps(format_device_output(
                device_id, t, position, device_tracker.heard,
                device_tracker.excluded, device_tracker.forecasts,
                device_tracker.forecast_alerts,
                device_tracker.drift_alarms,
                device_tracker.drift_alerts)), file=sink)
    # A run that tracked nothing has no combined file to write,
    # so the flags are quietly skipped rather than failing a run
    # that streamed nothing.
    if tracker.devices:
        try:
            if args.export_json is not None:
                tracker.export_track_json(args.export_json)
            if args.export_csv is not None:
                tracker.export_track_csv(args.export_csv)
            if args.export_smoothed_json is not None:
                tracker.export_smoothed_track_json(
                    args.export_smoothed_json,
                    measurement_noise_m=args.smoothing_noise_m)
            if args.export_smoothed_csv is not None:
                tracker.export_smoothed_track_csv(
                    args.export_smoothed_csv,
                    measurement_noise_m=args.smoothing_noise_m)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
