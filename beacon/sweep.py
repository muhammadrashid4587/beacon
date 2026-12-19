"""100-seed drift-classification sweeps over multi-loop walks.

The drift classifier's verdicts are only meaningful as tallies over
many noisy walks: one seed's verdict is noise, a hundred seeds is
evidence. This module is the harness those tallies come from — the
same six scenarios and the same LiveTracker path the README's
sweep tables report, extended to any loop count, so a longer walk
can be measured the same way a two- or three-loop walk was.

Scenarios (beacon D, 2 dB RSSI noise by default -- ``noise_db``
on ``build_steps`` / ``run_walk`` / ``run_drift_sweep``, the CLI's
``--noise`` -- 120 s steps):

- ``slow-sag``: D drains at 0.3 per hour — the genuine slow sag.
  Note it does not survive a long walk: the level hits the 0.05
  cutoff after ~95 steps, so on four or five loops D goes dark
  part-way through, and the verdict is then about a sag that
  ended in a dead beacon, not a sag that kept draining.
- ``slow-sag-0.12``: the same sag at 0.12 per hour, slow enough
  that D is still heard at the end of five loops (level 0.20) —
  the probe that separates "longer walk" from "beacon went
  dark". Not one of the canonical six; run it when the 0.3/hr
  cells need that separation.
- ``quiet``: D reads 8 dB quiet from step 40 — a step change
  mid-walk, the fake sag the classifier must not call a sag.
- ``steady-offset``: D reads 8 dB quiet from the first step —
  a steady level, not a decline.
- ``moved-7m``: D simulated 7 m from its calibrated corner.
- ``noisy``: 5 dB of extra Gaussian noise on D's readings.
- ``healthy``: nothing wrong with any beacon.

With ``telemetry`` given, each walk also feeds reported battery
levels for every beacon through ``BatteryTelemetry`` (noise,
whole-percent quantisation, dropouts) — the classifier reads the
reports, never the true charge. The true trajectories are the
scenario's own: a sagging D drains at its scenario rate from a
full cell; every other beacon, and D in the fake scenarios,
starts part-drained (0.85-0.90) and drains at a normal coin-cell
rate (0.0001 per hour), so its predicted RSSI loss increase over
the walk is near zero. The RSSI steps are the canonical ones
either way, so a telemetry sweep and a plain sweep differ only
in the evidence the classifier is given.

Each walk runs through ``LiveTracker`` with a ``DriftMonitor``,
exactly as the live track does, so the verdicts are the ones a
ward would actually see — including the consensus-reference
restarts, which are what truncate a slow sag's evidence. The
restart count is read by wrapping the monitor's long-history
reset, the same diagnostic hook the earlier ad-hoc scripts used;
it is a measurement instrument, not part of the classifier.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, field

from .battery import BatteryModel, BatteryTelemetry
from .beacon import Beacon
from .drift import DriftMonitor
from .engine import PositioningEngine
from .rssi import _finite_float
from .simulate import rectangular_walk, simulate_walk
from .tracking import LiveTracker

WARD_WIDTH_M = 20.0
WARD_HEIGHT_M = 12.0
STEPS_PER_SIDE = 10
NOISE_DB = 2.0
STEP_SECONDS = 120.0
SAG_DRAIN_PER_HOUR = 0.3
SURVIVING_SAG_DRAIN_PER_HOUR = 0.12
QUIET_STEP = 40
QUIET_DB = 8.0
OFFSET_DB = 8.0
MOVED_D = (5.0, 7.0)
EXTRA_NOISE_DB = 5.0
TARGET_BEACON = "D"
#: A healthy beacon's drain — about a year on a coin cell.
NORMAL_DRAIN_PER_HOUR = 0.0001
#: Where a non-sagging beacon's charge starts in telemetry runs.
TELEMETRY_INITIAL = {"A": 0.90, "B": 0.88, "C": 0.92, "D": 0.85}

#: The scenarios the README's sweep tables report.
CANONICAL_SCENARIOS = (
    "slow-sag",
    "quiet",
    "steady-offset",
    "moved-7m",
    "noisy",
    "healthy",
)

#: Every scenario the harness knows, canonical or probe.
ALL_SCENARIOS = CANONICAL_SCENARIOS + ("slow-sag-0.12",)

VERDICTS = ("healthy", "battery-sag", "moved", "noisy", "uncertain")


def default_beacons() -> list[Beacon]:
    """Four beacons, one in each corner of the ward."""
    return [
        Beacon("A", 0.0, 0.0),
        Beacon("B", WARD_WIDTH_M, 0.0),
        Beacon("C", WARD_WIDTH_M, WARD_HEIGHT_M),
        Beacon("D", 0.0, WARD_HEIGHT_M),
    ]


def walk_path(loops: int) -> list[tuple[float, float]]:
    """The rectangular loop, walked ``loops`` times in a row."""
    if loops < 1:
        raise ValueError(f"loops must be at least 1: got {loops}")
    loop = rectangular_walk(WARD_WIDTH_M, WARD_HEIGHT_M, STEPS_PER_SIDE)
    path: list[tuple[float, float]] = []
    for _ in range(loops):
        path.extend(loop)
    return path


def _check_noise_db(noise_db: float) -> None:
    """Reject a noise sigma no walk can be simulated at.

    Zero is a real (noiseless) walk; a negative sigma is not --
    ``random.gauss`` silently mirrors it -- and inf/nan poison
    every residual, which the classifier then read as healthy.
    """
    if not math.isfinite(noise_db) or noise_db < 0:
        raise ValueError("noise_db must be finite and non-negative")


def build_steps(seed: int, loops: int, scenario: str,
                noise_db: float = NOISE_DB) -> list[dict]:
    """Simulate one walk for ``scenario``.

    Returns the steps ``LiveTracker`` consumes. ``scenario`` must
    be one of :data:`ALL_SCENARIOS`. ``noise_db`` is the simulated
    RSSI noise (default 2.0 dB, the canonical sweep noise); the
    drift monitor still expects its calibrated 2 dB, so a sweep
    at another noise measures a ward noisier (or quieter) than
    the classifier was calibrated for. Before v0.124.0 the CLI's
    ``--noise`` never reached this harness, so every sweep ran
    at 2 dB whatever was asked for.
    """
    _check_noise_db(noise_db)
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario!r}")
    beacons = default_beacons()
    sim_beacons = beacons
    batteries = None
    if scenario == "slow-sag":
        batteries = {TARGET_BEACON: BatteryModel(
            drain_rate_per_hour=SAG_DRAIN_PER_HOUR)}
    elif scenario == "slow-sag-0.12":
        batteries = {TARGET_BEACON: BatteryModel(
            drain_rate_per_hour=SURVIVING_SAG_DRAIN_PER_HOUR)}
    elif scenario == "moved-7m":
        sim_beacons = [
            Beacon(b.id, MOVED_D[0], MOVED_D[1])
            if b.id == TARGET_BEACON else b
            for b in beacons
        ]
    steps = simulate_walk(walk_path(loops), sim_beacons,
                          noise_db=noise_db, seed=seed,
                          batteries=batteries,
                          step_seconds=STEP_SECONDS)
    if scenario == "quiet":
        for step in steps[QUIET_STEP:]:
            step["rssi"][TARGET_BEACON] -= QUIET_DB
    elif scenario == "steady-offset":
        for step in steps:
            step["rssi"][TARGET_BEACON] -= OFFSET_DB
    elif scenario == "noisy":
        rng = random.Random(seed + 1000)
        for step in steps:
            step["rssi"][TARGET_BEACON] += rng.gauss(0.0, EXTRA_NOISE_DB)
    return steps


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class WalkResult:
    """One walk through the live tracker: verdicts, alarms, restarts.

    Validated at construction (v0.160.0), following the
    ``MultiDeviceTrackReport`` (v0.159.0) audit: an int seed,
    at least one loop, a known scenario, a verdict for exactly
    the ward's four beacons (so ``verdict_d`` cannot KeyError)
    with each verdict a known one, an alarming set naming only
    those beacons, and a restart count of at least 0. The whole
    input's types are checked before any membership or range,
    so the error names the field that is actually bad, and
    ``verdicts`` is copied and ``alarming`` normalised to a
    frozenset, so later mutation of the caller's containers
    does not rewrite the result. Beyond that the figures are
    not cross-gated: an alarming beacon whose verdict is
    healthy, and any seed a walk could be seeded with, still
    construct as before.
    """

    seed: int
    loops: int
    scenario: str
    verdicts: dict[str, str]
    alarming: frozenset[str]
    restarts: int

    def __post_init__(self) -> None:
        # Whole input first: every field's type before any
        # membership or range, so a string restarts beside an
        # unknown scenario names the restarts.
        for field in ("seed", "loops", "restarts"):
            value = getattr(self, field)
            if not _is_int(value):
                raise ValueError(
                    f"walk result {field} must be an int: "
                    f"got {value!r}")
        if not isinstance(self.scenario, str):
            raise ValueError(
                "walk result scenario must be a known scenario: "
                f"got {self.scenario!r}")
        if not isinstance(self.verdicts, dict):
            raise ValueError(
                "walk result verdicts must be a dict of beacon "
                f"id to verdict: got {self.verdicts!r}")
        for beacon_id, verdict in self.verdicts.items():
            if not isinstance(beacon_id, str) or not beacon_id:
                raise ValueError(
                    "walk result verdicts keys must be non-empty "
                    f"string beacon ids: got {beacon_id!r}")
            if not isinstance(verdict, str):
                raise ValueError(
                    f"walk result verdicts[{beacon_id!r}] must "
                    f"be a known verdict: got {verdict!r}")
        if not isinstance(self.alarming, (set, frozenset)):
            raise ValueError(
                "walk result alarming must be a frozenset of "
                f"beacon ids: got {self.alarming!r}")
        for beacon_id in self.alarming:
            if not isinstance(beacon_id, str) or not beacon_id:
                raise ValueError(
                    "walk result alarming must hold non-empty "
                    f"string beacon ids: got {beacon_id!r}")
        # Then membership, ranges and the ward's beacon set.
        if self.loops < 1:
            raise ValueError(
                "walk result loops must be at least 1: "
                f"got {self.loops!r}")
        if self.scenario not in ALL_SCENARIOS:
            raise ValueError(
                "walk result scenario must be a known scenario: "
                f"got {self.scenario!r}")
        beacon_ids = {beacon.id for beacon in default_beacons()}
        if set(self.verdicts) != beacon_ids:
            raise ValueError(
                "walk result verdicts must hold exactly the "
                f"beacons {sorted(beacon_ids)}: "
                f"got {sorted(self.verdicts)}")
        for beacon_id, verdict in self.verdicts.items():
            if verdict not in VERDICTS:
                raise ValueError(
                    f"walk result verdicts[{beacon_id!r}] must "
                    f"be a known verdict: got {verdict!r}")
        if not set(self.alarming) <= beacon_ids:
            raise ValueError(
                "walk result alarming names beacons outside "
                f"the ward: got {sorted(self.alarming)}")
        if self.restarts < 0:
            raise ValueError(
                "walk result restarts must not be negative: "
                f"got {self.restarts!r}")
        self.verdicts = dict(self.verdicts)
        self.alarming = frozenset(self.alarming)

    @property
    def verdict_d(self) -> str:
        """The target beacon's verdict on this walk."""
        return self.verdicts[TARGET_BEACON]


def build_telemetry(seed: int, loops: int, scenario: str,
                    telemetry: BatteryTelemetry
                    ) -> list[dict[str, float] | None]:
    """Reported battery levels per step for ``scenario``.

    One dict (or None, when every report dropped) per step,
    aligned with ``build_steps``. The reporting rng is seeded
    from the walk seed, so a telemetry sweep is reproducible
    and independent of the RSSI noise draws. A beacon at or
    below its cutoff reports nothing — a dark beacon does not
    advertise.
    """
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario!r}")
    models = {}
    for beacon_id, initial in TELEMETRY_INITIAL.items():
        if beacon_id == TARGET_BEACON and scenario == "slow-sag":
            models[beacon_id] = BatteryModel(
                drain_rate_per_hour=SAG_DRAIN_PER_HOUR)
        elif (beacon_id == TARGET_BEACON
              and scenario == "slow-sag-0.12"):
            models[beacon_id] = BatteryModel(
                drain_rate_per_hour=SURVIVING_SAG_DRAIN_PER_HOUR)
        else:
            models[beacon_id] = BatteryModel(
                initial=initial,
                drain_rate_per_hour=NORMAL_DRAIN_PER_HOUR)
    rng = random.Random(seed + 2000)
    reports: list[dict[str, float] | None] = []
    for i in range(loops * len(walk_path(1))):
        step_reports: dict[str, float] = {}
        for beacon_id, model in models.items():
            level = model.level_at(i * STEP_SECONDS)
            if model.is_dark(level):
                continue
            reported = telemetry.report(level, rng)
            if reported is not None:
                step_reports[beacon_id] = reported
        reports.append(step_reports or None)
    return reports


def run_walk(seed: int, loops: int, scenario: str,
             telemetry: BatteryTelemetry | None = None,
             noise_db: float = NOISE_DB) -> WalkResult:
    """Run one walk through the live tracker and classify it."""
    steps = build_steps(seed, loops, scenario, noise_db=noise_db)
    reports = (build_telemetry(seed, loops, scenario, telemetry)
               if telemetry is not None else [None] * len(steps))
    beacons = default_beacons()
    monitor = DriftMonitor(beacons)
    tracker = LiveTracker(PositioningEngine(beacons),
                          drift_monitor=monitor)
    restarts = [0]
    orig_reset = monitor.reset_long_history

    def counted_reset(floor: int) -> None:
        restarts[0] += 1
        return orig_reset(floor)

    monitor.reset_long_history = counted_reset
    for i, step in enumerate(steps):
        tracker.feed(step["rssi"], float(i), battery=reports[i])
    return WalkResult(
        seed=seed,
        loops=loops,
        scenario=scenario,
        verdicts={c.id: c.verdict
                  for c in tracker.drift_classifications()},
        alarming=frozenset(a.id for a in tracker.drift_alarms),
        restarts=restarts[0],
    )


@dataclass
class SweepCell:
    """One scenario on one loop count: the tallies over its seeds.

    Validated at construction (v0.160.0): a known scenario, at
    least one loop, a non-empty tuple of int seeds (so
    ``to_dict`` can name the range), verdict tallies keyed by
    known verdicts and fake-sag tallies keyed by the beacons
    other than the target — each count between 0 and the seed
    count, the verdict tally summing to the seed count, and
    ``alarms_d`` likewise within it — and a finite, non-negative
    restart median normalised to float. The whole input's types
    and finiteness are checked before any membership, range or
    tally relation. The default empty tallies still construct
    (a cell not yet filled), as does a zero count entry and
    seeds in any order; the tally dicts are copied and a list
    of seeds normalised to a tuple.
    """

    scenario: str
    loops: int
    seeds: tuple[int, ...]
    verdicts_d: dict[str, int] = field(default_factory=dict)
    alarms_d: int = 0
    fake_sags: dict[str, int] = field(default_factory=dict)
    restarts_median: float = 0.0

    def __post_init__(self) -> None:
        # Whole input first: every field's type and finiteness
        # before any membership, range or tally relation, so a
        # nan restart median beside an unknown scenario names
        # the median.
        if not isinstance(self.scenario, str):
            raise ValueError(
                "sweep cell scenario must be a known scenario: "
                f"got {self.scenario!r}")
        for field in ("loops", "alarms_d"):
            value = getattr(self, field)
            if not _is_int(value):
                raise ValueError(
                    f"sweep cell {field} must be an int: "
                    f"got {value!r}")
        if not isinstance(self.seeds, (list, tuple)):
            raise ValueError(
                "sweep cell seeds must be a non-empty tuple of "
                f"int seeds: got {self.seeds!r}")
        for seed in self.seeds:
            if not _is_int(seed):
                raise ValueError(
                    "sweep cell seeds must hold int seeds: "
                    f"got {seed!r}")
        for field in ("verdicts_d", "fake_sags"):
            tally = getattr(self, field)
            if not isinstance(tally, dict):
                raise ValueError(
                    f"sweep cell {field} must be a dict of "
                    f"counts: got {tally!r}")
            for key, count in tally.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(
                        f"sweep cell {field} keys must be "
                        f"non-empty strings: got {key!r}")
                if not _is_int(count):
                    raise ValueError(
                        f"sweep cell {field}[{key!r}] must be "
                        f"an int count: got {count!r}")
        restarts_median = _finite_float(
            self.restarts_median, "sweep cell restarts_median")
        # Then membership, ranges and the tally relations.
        if self.scenario not in ALL_SCENARIOS:
            raise ValueError(
                "sweep cell scenario must be a known scenario: "
                f"got {self.scenario!r}")
        if self.loops < 1:
            raise ValueError(
                "sweep cell loops must be at least 1: "
                f"got {self.loops!r}")
        if not self.seeds:
            raise ValueError(
                "sweep cell seeds must be a non-empty tuple of "
                f"int seeds: got {self.seeds!r}")
        n_seeds = len(self.seeds)
        for verdict in self.verdicts_d:
            if verdict not in VERDICTS:
                raise ValueError(
                    "sweep cell verdicts_d keys must be known "
                    f"verdicts: got {verdict!r}")
        other_ids = ({beacon.id for beacon in default_beacons()}
                     - {TARGET_BEACON})
        for beacon_id in self.fake_sags:
            if beacon_id not in other_ids:
                raise ValueError(
                    "sweep cell fake_sags keys must be beacons "
                    f"other than {TARGET_BEACON!r}: "
                    f"got {beacon_id!r}")
        for field in ("verdicts_d", "fake_sags"):
            for key, count in getattr(self, field).items():
                if not 0 <= count <= n_seeds:
                    raise ValueError(
                        f"sweep cell {field}[{key!r}] ({count!r}) "
                        f"lies outside 0..{n_seeds} seeds")
        # A filled cell's verdict tally accounts for every
        # seed; the default empty tally is a cell not yet
        # filled and still constructs.
        if self.verdicts_d and sum(
                self.verdicts_d.values()) != n_seeds:
            raise ValueError(
                "sweep cell verdicts_d counts "
                f"({sum(self.verdicts_d.values())!r}) do not "
                f"sum to the {n_seeds} seeds")
        if not 0 <= self.alarms_d <= n_seeds:
            raise ValueError(
                f"sweep cell alarms_d ({self.alarms_d!r}) lies "
                f"outside 0..{n_seeds} seeds")
        if restarts_median < 0.0:
            raise ValueError(
                "sweep cell restarts_median must not be "
                f"negative: got {self.restarts_median!r}")
        self.seeds = tuple(self.seeds)
        self.verdicts_d = dict(self.verdicts_d)
        self.fake_sags = dict(self.fake_sags)
        self.restarts_median = restarts_median

    def to_dict(self) -> dict:
        """JSON-friendly form of this cell."""
        return {
            "scenario": self.scenario,
            "loops": self.loops,
            "seeds": f"{self.seeds[0]}-{self.seeds[-1]}"
            if self.seeds else "",
            "n_seeds": len(self.seeds),
            "verdicts_d": dict(self.verdicts_d),
            "alarms_d": self.alarms_d,
            "fake_sags": dict(self.fake_sags),
            "restarts_median": self.restarts_median,
        }


@dataclass
class SweepResult:
    """Every cell of a sweep: scenarios x loop counts x seed range.

    ``noise_db`` is the simulated RSSI noise the cells were run
    at, so a quoted tally carries its assumption.

    Validated at construction (v0.160.0): ``cells`` a list of
    ``SweepCell``\\ s and ``noise_db`` a finite, non-negative
    number normalised to float, the whole input's types checked
    before the noise range. An empty cell list still constructs
    — ``run_drift_sweep`` builds the result and appends each
    cell as it finishes — as do duplicate (scenario, loops)
    cells, which a sweep asked for twice produces; ``cells``
    is copied, so later mutation of the caller's list does not
    rewrite the result.
    """

    cells: list[SweepCell] = field(default_factory=list)
    noise_db: float = NOISE_DB

    def __post_init__(self) -> None:
        # Whole input first: the cells' types and the noise's
        # finiteness before the noise range, so a non-cell
        # beside a negative noise names the cell.
        if not isinstance(self.cells, (list, tuple)):
            raise ValueError(
                "sweep result cells must be a list of "
                f"SweepCell: got {self.cells!r}")
        for cell in self.cells:
            if not isinstance(cell, SweepCell):
                raise ValueError(
                    "sweep result cells must hold SweepCell "
                    f"values: got {cell!r}")
        noise_db = _finite_float(self.noise_db,
                                 "sweep result noise_db")
        if noise_db < 0.0:
            raise ValueError(
                "sweep result noise_db must not be negative: "
                f"got {self.noise_db!r}")
        self.cells = list(self.cells)
        self.noise_db = noise_db

    def cell(self, scenario: str, loops: int) -> SweepCell:
        """The cell for one scenario on one loop count."""
        for cell in self.cells:
            if cell.scenario == scenario and cell.loops == loops:
                return cell
        raise KeyError(f"no cell for {scenario!r} on {loops} loops")

    def to_dict(self) -> dict:
        """JSON-friendly form of the whole sweep."""
        return {"noise_db": self.noise_db,
                "cells": [cell.to_dict() for cell in self.cells]}


def run_drift_sweep(loops_list: list[int], seeds: range,
                    scenarios: tuple[str, ...] = CANONICAL_SCENARIOS,
                    telemetry: BatteryTelemetry | None = None,
                    noise_db: float = NOISE_DB
                    ) -> SweepResult:
    """Run every scenario on every loop count over ``seeds``.

    Returns one :class:`SweepCell` per (scenario, loop count): the
    target beacon's verdict tally, how many seeds ended alarming
    on it, how many seeds each *other* beacon read ``battery-sag``
    on (the fake-sag cost — those beacons are healthy in every
    scenario), and the median restart count.
    """
    _check_noise_db(noise_db)
    for scenario in scenarios:
        if scenario not in ALL_SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario!r}")
    for loops in loops_list:
        if loops < 1:
            raise ValueError(f"loops must be at least 1: got {loops}")
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("no seeds in range")
    result = SweepResult(noise_db=noise_db)
    for scenario in scenarios:
        for loops in loops_list:
            verdicts: dict[str, int] = {}
            alarms = 0
            fake_sags: dict[str, int] = {}
            restart_counts: list[int] = []
            for seed in seed_list:
                walk = run_walk(seed, loops, scenario, telemetry=telemetry,
                                noise_db=noise_db)
                verdicts[walk.verdict_d] = \
                    verdicts.get(walk.verdict_d, 0) + 1
                if TARGET_BEACON in walk.alarming:
                    alarms += 1
                for beacon_id, verdict in walk.verdicts.items():
                    if beacon_id != TARGET_BEACON \
                            and verdict == "battery-sag":
                        fake_sags[beacon_id] = \
                            fake_sags.get(beacon_id, 0) + 1
                restart_counts.append(walk.restarts)
            result.cells.append(SweepCell(
                scenario=scenario,
                loops=loops,
                seeds=tuple(seed_list),
                verdicts_d=verdicts,
                alarms_d=alarms,
                fake_sags=fake_sags,
                restarts_median=float(statistics.median(restart_counts)),
            ))
    return result


def format_sweep_table(result: SweepResult) -> str:
    """One line per cell: the verdict tally a README table reads."""
    lines = [
        f"noise {result.noise_db:g} dB",
        f"{'scenario':<14} {'loops':>5}  {'D verdicts':<42} "
        f"{'D alarm':>7}  {'fake sag':<12} {'restarts':>8}",
    ]
    for cell in result.cells:
        tally = ", ".join(
            f"{verdict} {count}"
            for verdict, count in sorted(
                cell.verdicts_d.items(), key=lambda kv: -kv[1]))
        fake = ", ".join(
            f"{beacon_id} {count}"
            for beacon_id, count in sorted(cell.fake_sags.items()))
        lines.append(
            f"{cell.scenario:<14} {cell.loops:>5}  {tally:<42} "
            f"{cell.alarms_d:>7}  {fake or '-':<12} "
            f"{cell.restarts_median:>8.1f}")
    return "\n".join(lines)


def write_sweep_json(result: SweepResult, path: str) -> None:
    """Write the sweep's tallies as JSON for the README's tables."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
        handle.write("\n")


__all__ = [
    "ALL_SCENARIOS",
    "CANONICAL_SCENARIOS",
    "EXTRA_NOISE_DB",
    "NOISE_DB",
    "OFFSET_DB",
    "QUIET_DB",
    "QUIET_STEP",
    "SAG_DRAIN_PER_HOUR",
    "STEP_SECONDS",
    "SURVIVING_SAG_DRAIN_PER_HOUR",
    "SweepCell",
    "SweepResult",
    "TARGET_BEACON",
    "VERDICTS",
    "WalkResult",
    "build_steps",
    "build_telemetry",
    "default_beacons",
    "format_sweep_table",
    "run_drift_sweep",
    "run_walk",
    "walk_path",
    "write_sweep_json",
]
