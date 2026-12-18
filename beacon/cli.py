"""CLI: run a simulated walk and print estimated vs true positions.

Default scenario: a 20 x 12 m hospital ward with four beacons, one in
each corner, and a device walking a rectangular loop inside it.

Usage:
    python -m beacon.cli [--steps 40] [--noise 2.0] [--seed 7]
    python -m beacon.cli --map-overlay track.json [--map-output map.svg]
        [--map-heatmap] [--noise 2.0]
    python -m beacon.cli --map-overlay track.json --map-replay
        [--map-output replay.svg] [--replay-step-seconds 0.5]
    python -m beacon.cli --map-overlay track.json --map-planner
        [--map-output map.svg] [--battery-levels A=0.9,B=0.6]
        [--drain-rate 0.05]
    python -m beacon.cli --map-overlay track.json --map-drift
        [--map-output map.svg]
    python -m beacon.cli --map-overlay track.json
        --map-smoothed track-smoothed.json [--map-output map.svg]
    python -m beacon.cli --drift-classify [--seed 7] [--noise 2.0]
        [--battery-degrade D] [--move-beacon D:5,-5]
        [--multifloor] [--loops 3]
    python -m beacon.cli --drift-sweep [--noise 2.0]
        [--sweep-loops 1,2,3] [--sweep-seeds 1-100]
    python -m beacon.cli --deployment-plan
        [--battery-levels A=0.9,B=0.6] [--drain-rate 0.05]
    python -m beacon.cli --replacement-schedule
        [--battery-levels A=0.9,B=0.6] [--drain-rate 0.05]
        [--swap-lead-hours 2]
    python -m beacon.cli --placement [--placement-beacons 4]
        [--objective mean|worst] [--refine]
        [--room-width 20] [--room-height 12] [--noise 2.0]
    python -m beacon.cli --fingerprint [--fingerprint-k 3]
        [--noise 2.0] [--seed 7] [--steps 10]
    python -m beacon.cli --validate-layout [--noise 2.0]
"""

import argparse
import math
import statistics
import sys
from datetime import datetime

from .battery import BatteryModel, BatteryTelemetry
from .beacon import Beacon
from .deployment import (DEFAULT_LOSS_THRESHOLD_DB,
                         DEFAULT_NOISE_THRESHOLD_DB, DeploymentPlan,
                         plan_deployment)
from .drift import DEFAULT_HISTORY, DEFAULT_WINDOW, DriftMonitor
from .engine import PositioningEngine
from .fingerprint import build_fingerprint_map, grid_points
from .map_overlay import load_track_for_overlay, render_map_overlay
from .placement import advise_placement
from .replay import render_track_replay
from .schedule import replacement_schedule
from .simulate import (rectangular_walk, simulate_multifloor_walk,
                       simulate_walk, two_floor_walk)
from .sweep import (ALL_SCENARIOS, CANONICAL_SCENARIOS,
                    format_sweep_table, run_drift_sweep, write_sweep_json)
from .tracking import (LivePosition, evaluate_smoothed_live_track,
                       format_report_line)
from .validation import validate_floor_layouts

WARD_WIDTH_M = 20.0
WARD_HEIGHT_M = 12.0

# The drift-classification demo drains at this rate (120 s steps, two
# loops): slow enough that the beacon survives both loops, fast
# enough that the decline is visible — level 1.0 down to 0.20.
DRIFT_BATTERY_DRAIN_PER_HOUR = 0.3
DRIFT_STEP_SECONDS = 120.0
# The multi-floor drift demo walks twice as many steps (the
# two-floor ward, twice), so its steps are 60 s to keep the same
# total simulated time — and the same drain endpoint — as the
# single-floor demo.
DRIFT_MULTIFLOOR_STEP_SECONDS = 60.0


def default_beacons() -> list[Beacon]:
    """Four beacons, one in each corner of the ward."""
    return [
        Beacon("A", 0.0, 0.0),
        Beacon("B", WARD_WIDTH_M, 0.0),
        Beacon("C", WARD_WIDTH_M, WARD_HEIGHT_M),
        Beacon("D", 0.0, WARD_HEIGHT_M),
    ]


def default_multifloor_beacons() -> list[Beacon]:
    """Eight beacons, one in each corner of each of two floors."""
    return [
        Beacon("A", 0.0, 0.0, floor=0),
        Beacon("B", WARD_WIDTH_M, 0.0, floor=0),
        Beacon("C", WARD_WIDTH_M, WARD_HEIGHT_M, floor=0),
        Beacon("D", 0.0, WARD_HEIGHT_M, floor=0),
        Beacon("E", 0.0, 0.0, floor=1),
        Beacon("F", WARD_WIDTH_M, 0.0, floor=1),
        Beacon("G", WARD_WIDTH_M, WARD_HEIGHT_M, floor=1),
        Beacon("H", 0.0, WARD_HEIGHT_M, floor=1),
    ]


def _reject_unused_noise(args: argparse.Namespace,
                         mode: str) -> bool:
    """True (after printing why) when --noise cannot affect mode.

    The deployment forecast and the swap schedule are the
    battery model's algebra -- no simulated readings, no
    ellipse -- and the map overlay's per-point ellipses come
    from the export, so on those surfaces a non-default
    ``--noise`` used to be silently ignored: ``0``, ``1``,
    ``4``, ``-1``, ``inf`` and ``nan`` all printed the
    identical output, exit 0 (v0.125.0 audit, closing the
    surfaces v0.121.0-v0.124.0 left). Rejecting it is the
    honest option -- there is no sigma to wire it to -- the
    same flag gating the CLI already applies to e.g.
    ``--fingerprint-k`` without ``--fingerprint``. The default
    2.0 (typed or not) stays accepted: it asks for nothing
    the surface does not already assume.
    """
    if args.noise == 2.0:
        return False
    print(f"--noise does not affect {mode}; drop it"
          + (" or add --map-heatmap"
             if mode == "--map-overlay" else ""),
          file=sys.stderr)
    return True


# The walk-shaping globals and their defaults. A surface that
# cannot use one of them rejects a non-default value (below);
# the default, typed or not, asks for nothing the surface does
# not already assume.
_GLOBAL_FLAG_DEFAULTS = {
    "--steps": ("steps", 10),
    "--seed": ("seed", 7),
    "--filter": ("filter", "kalman"),
    "--smoothing-noise-m": ("smoothing_noise_m", None),
}
_ALL_GLOBALS = tuple(_GLOBAL_FLAG_DEFAULTS)
_FILTER_GLOBALS = ("--filter", "--smoothing-noise-m")


def _reject_unused_globals(args: argparse.Namespace, mode: str,
                           unused: tuple[str, ...]) -> bool:
    """True (after printing why) when a global cannot affect mode.

    The v0.126.0 audit, following the ``--noise`` pattern of
    v0.125.0: ``--steps``, ``--seed``, ``--filter`` and
    ``--smoothing-noise-m`` are walk-shaping globals, but most
    surfaces simulate no walk (placement, the forecast, the
    schedule, layout validation, the map overlay, the drift
    sweep with its own seed range), and the fingerprint and
    drift-classify walks run no position filter and no
    smoother. On those surfaces a non-default value used to be
    silently ignored -- ``--placement --steps 3`` and
    ``--fingerprint --filter moving_average`` printed the
    identical output, exit 0. There is nothing to wire the
    knob to, so it is rejected instead, one line per offending
    flag. (A bad ``--smoothing-noise-m`` already errors
    globally, before dispatch, on every surface.)
    """
    rejected = False
    for flag in unused:
        attr, default = _GLOBAL_FLAG_DEFAULTS[flag]
        if getattr(args, attr) != default:
            print(f"{flag} does not affect {mode}; drop it",
                  file=sys.stderr)
            rejected = True
    return rejected


def _parse_move_beacon(spec: str) -> tuple[str, float, float]:
    """Parse a --move-beacon ID:DX,DY spec, or raise ValueError.

    The displacement must be finite: ``inf``/``nan`` used to
    parse, poison every reading from the moved beacon, and
    print verdicts over nan residuals, exit 0 (v0.127.0).
    """
    beacon_id, displacement = spec.split(":", 1)
    dx_text, dy_text = displacement.split(",", 1)
    dx, dy = float(dx_text), float(dy_text)
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ValueError("--move-beacon displacement must be finite")
    return beacon_id, dx, dy


def run_drift_classify(args: argparse.Namespace) -> int:
    """Walk the loop twice and classify each beacon's drift.

    The second loop is the point: the monitor matches each recent
    reading against the same spot a loop earlier, so a beacon that
    reads weaker at the same place over time is a draining battery,
    while a beacon whose residual is stable at the same spot but
    wrong by a position-dependent amount has moved. ``--battery-
    degrade`` drains one beacon and ``--move-beacon`` displaces one,
    so the classifier can be shown a real sag and a real move.
    ``--multifloor`` walks the two-floor ward twice instead — each
    floor's loop twice, so revisits exist per floor — and classifies
    all eight beacons; the monitor is floor-aware, so a beacon heard
    through the slab does not read as drift. ``--loops`` walks the
    loop that many times instead of twice: a third loop is what
    catches a slow battery sag on a multi-floor walk, where two
    loops leave the decline buried in the noise on three of five
    seeds — the extra loop fills the long window with drained
    readings until its mean crosses the sag gate on its own — and
    it is what catches the moved beacon on the fifth seed too,
    where the long window's spread settles above the moved gate
    that the short window's estimate just misses. One
    loop has no revisits, so the classifier falls back to the
    trend over the longer history and cannot rule a move out.
    ``--noise`` is the simulated RSSI noise (default 2.0 dB; the
    monitor still expects its calibrated 2 dB, so a noisier walk
    reads noisy, as a ward noisier than calibration should).
    This path always honoured it, but a bad sigma was mishandled
    before v0.124.0: ``-1`` silently mirrored to 1 dB and
    ``inf``/``nan`` printed all-healthy verdicts over nan
    residuals, exit 0. Zero stays legal -- a noiseless walk.
    """
    if _reject_unused_globals(args, "--drift-classify",
                              _FILTER_GLOBALS):
        return 2
    if not math.isfinite(args.noise) or args.noise < 0:
        print("--noise must be finite and non-negative",
              file=sys.stderr)
        return 2
    if args.steps < 1:
        print("--steps must be at least 1", file=sys.stderr)
        return 2
    loops = args.loops if args.loops is not None else 2
    if loops < 1:
        print("--loops must be at least 1", file=sys.stderr)
        return 2
    beacons = (default_multifloor_beacons() if args.multifloor
               else default_beacons())
    known_ids = {b.id for b in beacons}
    sim_beacons = list(beacons)
    batteries = None
    step_seconds = 1.0
    if args.battery_degrade is not None:
        if args.battery_degrade not in known_ids:
            print(f"unknown beacon: {args.battery_degrade!r}",
                  file=sys.stderr)
            return 2
        batteries = {args.battery_degrade: BatteryModel(
            drain_rate_per_hour=DRIFT_BATTERY_DRAIN_PER_HOUR)}
        step_seconds = (DRIFT_MULTIFLOOR_STEP_SECONDS if args.multifloor
                        else DRIFT_STEP_SECONDS)
    if args.move_beacon is not None:
        try:
            beacon_id, dx, dy = _parse_move_beacon(args.move_beacon)
        except ValueError:
            print("--move-beacon takes ID:DX,DY with finite "
                  "DX,DY, e.g. D:5,-5", file=sys.stderr)
            return 2
        if beacon_id not in known_ids:
            print(f"unknown beacon: {beacon_id!r}", file=sys.stderr)
            return 2
        sim_beacons = [
            Beacon(b.id, b.x + dx, b.y + dy, floor=b.floor)
            if b.id == beacon_id else b
            for b in beacons]

    if args.multifloor:
        walk = two_floor_walk(WARD_WIDTH_M, WARD_HEIGHT_M, args.steps)
        steps = simulate_multifloor_walk(
            walk * loops, sim_beacons,
            noise_db=args.noise, seed=args.seed,
            batteries=batteries, step_seconds=step_seconds)
    else:
        loop = rectangular_walk(WARD_WIDTH_M, WARD_HEIGHT_M, args.steps)
        steps = simulate_walk(loop * loops, sim_beacons,
                              noise_db=args.noise, seed=args.seed,
                              batteries=batteries, step_seconds=step_seconds)
    # The classification window must span a full cycle of the walk,
    # per floor: on a multi-floor walk each beacon keeps one window
    # per floor, and the verdict reads the beacon's own floor — so
    # the window is 4 sides x steps per side x 2 loops of readings
    # on that floor, and it holds both loops of the doubled walk.
    # The single-floor demo keeps the default 20-reading window.
    window = 8 * args.steps if args.multifloor else DEFAULT_WINDOW
    try:
        # Size the history to the walk being classified: the
        # library's 500-reading default used to crash this path
        # (traceback, exit 1) for a --long-window past 500 or a
        # multi-floor --steps past 62, whose per-floor window
        # alone exceeds it. A long window below the window is
        # still an error, now exit 2 with the flag named.
        monitor = DriftMonitor(
            beacons, window=window, long_window=args.long_window,
            history=max(DEFAULT_HISTORY, window,
                        args.long_window or 0))
    except ValueError as exc:
        print(str(exc).replace("long_window", "--long-window"),
              file=sys.stderr)
        return 2
    for step in steps:
        monitor.feed(step)

    print(f"drift classification: noise {args.noise:g} dB, "
          f"seed {args.seed}, {loops} loop(s)")
    print(f"{'beacon':>6} {'verdict':>11} {'mean dB':>8} {'std dB':>7} "
          f"{'revisit dB':>10} {'pairs':>5}")
    for result in monitor.classifications():
        revisit = (f"{result.revisit_delta_db:+.2f}"
                   if result.revisit_delta_db is not None else "—")
        print(f"{result.id:>6} {result.verdict:>11} "
              f"{result.mean_residual_db:+8.2f} "
              f"{result.residual_std_db:7.2f} "
              f"{revisit:>10} {result.revisit_pairs:5d}")
        print(f"       {result.reason}")
    return 0


def _parse_sweep_loops(spec: str) -> list[int]:
    """Parse a --sweep-loops "1,2,3" spec, or raise ValueError."""
    loops = []
    for part in spec.split(","):
        value = int(part.strip())
        if value < 1:
            raise ValueError("--sweep-loops takes loop counts of 1+")
        loops.append(value)
    if not loops:
        raise ValueError("--sweep-loops takes at least one loop count")
    return sorted(set(loops))


def _parse_seed_range(spec: str) -> range:
    """Parse a --sweep-seeds "1-100" spec, or raise ValueError."""
    start_text, end_text = spec.split("-", 1)
    start, end = int(start_text), int(end_text)
    if start < 1 or end < start:
        raise ValueError("--sweep-seeds takes START-END with 1 <= START "
                         "<= END")
    return range(start, end + 1)


def _parse_sweep_scenarios(spec: str) -> tuple[str, ...]:
    """Parse a --sweep-scenarios "slow-sag,quiet" spec."""
    names = tuple(part.strip() for part in spec.split(",") if part.strip())
    if not names:
        raise ValueError("--sweep-scenarios takes at least one scenario")
    unknown = sorted(set(names) - set(ALL_SCENARIOS))
    if unknown:
        raise ValueError(f"unknown scenario: {unknown[0]!r} "
                         f"(known: {', '.join(ALL_SCENARIOS)})")
    return names


def run_drift_sweep_cli(args: argparse.Namespace) -> int:
    """Run the drift-classification sweeps and print the table.

    Every scenario in ``--sweep-scenarios`` on every loop count in
    ``--sweep-loops`` over the seeds in ``--sweep-seeds`` — the
    tallies the README's sweep tables report, so a longer walk is
    measured the same way a two- or three-loop walk was, instead
    of argued about. ``--sweep-json`` also writes the tallies as
    JSON for the README's tables. ``--noise`` is the simulated
    RSSI noise (default 2.0 dB, the canonical sweep noise; the
    monitor still expects 2 dB): before v0.124.0 this path
    silently ignored it -- the same gap v0.121.0-v0.123.0 closed
    for placement, validate-layout and the map heatmap -- so
    ``--noise 0``, ``1``, ``4``, ``inf`` and ``nan`` all printed
    the identical 2 dB table, exit 0.
    """
    if _reject_unused_globals(args, "--drift-sweep", _ALL_GLOBALS):
        return 2
    try:
        loops = _parse_sweep_loops(args.sweep_loops)
        seeds = _parse_seed_range(args.sweep_seeds)
        scenarios = _parse_sweep_scenarios(args.sweep_scenarios)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        result = run_drift_sweep(
            loops, seeds, scenarios,
            telemetry=BatteryTelemetry() if args.sweep_telemetry
            else None,
            noise_db=args.noise)
    except ValueError as exc:
        print(str(exc).replace("noise_db", "--noise"),
              file=sys.stderr)
        return 2
    if args.sweep_json is not None:
        try:
            write_sweep_json(result, args.sweep_json)
        except OSError as exc:
            print(f"cannot write --sweep-json: {exc}",
                  file=sys.stderr)
            return 2
    print(format_sweep_table(result))
    if args.sweep_json is not None:
        print(f"\nwrote {args.sweep_json}")
    return 0


def _parse_battery_levels(spec: str) -> dict[str, float]:
    """Parse a --battery-levels ID=LEVEL,... spec, or raise ValueError.

    A beacon listed twice is an error, not a silent overwrite
    of the first level by the second (``A=0.5,A=0.9`` planned
    from 0.9 and said nothing, before v0.127.0).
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


def run_deployment_plan(args: argparse.Namespace) -> int:
    """Forecast when each default beacon goes dark.

    Every beacon drains at ``--drain-rate`` per hour from its
    ``--battery-levels`` charge (1.0, fresh, unless listed), and the
    table prints the hours until each one goes dark, until its RSSI
    loss crosses 3 dB, and until its extra noise crosses 2 dB —
    plus when the ward drops below three lit beacons and can no
    longer triangulate at all. ``--noise`` cannot affect a
    forecast with no simulated readings in it, so a
    non-default value is rejected instead of ignored.
    """
    if _reject_unused_globals(args, "--deployment-plan", _ALL_GLOBALS):
        return 2
    if _reject_unused_noise(args, "--deployment-plan"):
        return 2
    try:
        plan = _deployment_plan(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    def _hours(value: float) -> str:
        return "never" if math.isinf(value) else f"{value:.1f}"

    def _hours_label(value: float) -> str:
        return "never" if math.isinf(value) else f"{value:.1f} hours"

    print(f"{'beacon':>6} {'level':>5} {'dark in':>8} "
          f"{'3 dB loss in':>12} {'2 dB noise in':>13} {'status':>9}")
    for forecast in plan.forecasts:
        print(f"{forecast.beacon_id:>6} {forecast.level:5.2f} "
              f"{_hours(forecast.hours_to_dark):>8} "
              f"{_hours(forecast.hours_to_rssi_loss_db):>12} "
              f"{_hours(forecast.hours_to_extra_noise_db):>13} "
              f"{forecast.status:>9}")
    print(f"earliest dark: {_hours_label(plan.earliest_dark_hours)}")
    below_three = plan.hours_until_fewer_than(3)
    print(f"below 3 lit beacons: {_hours_label(below_three)}")
    return 0


def run_replacement_schedule(args: argparse.Namespace) -> int:
    """Print the battery-swap work order for the default ward.

    Each beacon is due a new cell by its soonest forecast
    milestone — dark, 3 dB of RSSI loss, or 2 dB of extra noise —
    pulled earlier by ``--swap-lead-hours`` so the cells can be
    ordered ahead of the failure. The swap-by time is printed as
    hours from now and as a clock time, soonest first, with the
    ward's hard deadline — when it drops below three lit beacons
    — at the bottom. ``--noise`` cannot affect it (see
    ``run_deployment_plan``), so a non-default value is
    rejected instead of ignored.
    """
    if _reject_unused_globals(args, "--replacement-schedule",
                              _ALL_GLOBALS):
        return 2
    if _reject_unused_noise(args, "--replacement-schedule"):
        return 2
    try:
        plan = _deployment_plan(args)
        schedule = replacement_schedule(
            plan, lead_time_hours=args.swap_lead_hours)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    now = datetime.now()
    print(f"{'beacon':>6} {'swap by':>30} {'reason':>9} {'status':>9}")
    for entry in schedule.entries:
        due = entry.due_at(now)
        if due is None:
            when = "never"
        elif entry.swap_by_hours == 0.0:
            when = "now"
        else:
            when = (f"in {entry.swap_by_hours:.1f}h "
                    f"({due:%Y-%m-%d %H:%M})")
        print(f"{entry.beacon_id:>6} {when:>30} {entry.reason:>9} "
              f"{entry.status:>9}")
    deadline = schedule.ward_deadline_hours
    print("ward drops below 3 lit beacons: "
          f"{'never' if math.isinf(deadline) else f'in {deadline:.1f} hours'}")
    return 0


def run_placement(args: argparse.Namespace) -> int:
    """Print advised beacon spots for a room (default ward).

    ``--objective`` picks what the greedy pass optimises (the
    mean 95% ellipse semi-major axis, or the worst test point's
    axis) and ``--refine`` then relocates placed beacons one at
    a time while a move improves that objective — the v0.117.0
    knobs, previously library-only. The score line always
    reports both measures, so refining the mean cannot hide
    what it does to the worst point (3.70 m mean, 15.41 m worst
    on the default ward) and worst + refine shows its trade
    too (8.82 m worst at a 4.88 m mean). ``--room-width`` and
    ``--room-height`` size the room (the 20 x 12 m ward by
    default); each defaults independently, so a 10 m-wide room
    keeps the ward's 12 m height unless told otherwise. Room
    size is the dominant term: four beacons advise to a 2.29 m
    mean / 4.80 m worst in a 10 x 8 m room but 6.74 m / 37.06 m
    in a 30 x 20 m hall, where four beacons simply do not cover
    the corners — the printed worst point says so instead of
    the mean hiding it. ``--noise`` is the assumed RSSI noise
    (default 2.0 dB, the library default): before v0.121.0 the
    placement path silently ignored it, so ``--noise 4`` printed
    the 2 dB scores. The ellipse scales linearly with the noise
    and the advised spots do not move — measured on the default
    ward, four beacons, mean greedy: 2.15 m mean / 5.58 m worst
    at 1 dB, 4.30 / 11.16 at 2 dB, 8.60 / 22.33 at 4 dB, same
    four spots throughout (worst + refine likewise: 2.44 / 4.41
    at 1 dB, 9.76 / 17.63 at 4 dB). So the knob changes what a
    layout promises, not where the beacons go, and the header
    prints the noise so a quoted score carries its assumption.
    A noise that is not positive and finite is rejected: at
    zero the ellipse is undefined everywhere, which the library
    used to misreport as a degenerate layout.
    """
    if _reject_unused_globals(args, "--placement", _ALL_GLOBALS):
        return 2
    width = WARD_WIDTH_M if args.room_width is None else args.room_width
    height = (WARD_HEIGHT_M if args.room_height is None
              else args.room_height)
    try:
        advice = advise_placement(
            width, height, args.placement_beacons,
            sigma_rssi_db=args.noise,
            objective=args.objective or "mean",
            refine=args.refine)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"placement: {len(advice.beacons)} beacons, "
          f"{advice.width:g} x {advice.height:g} m room, "
          f"objective={advice.objective}, "
          f"refined={'yes' if advice.refined else 'no'}, "
          f"noise {advice.sigma_rssi_db:g} dB")
    print(f"{'beacon':>6} {'x m':>6} {'y m':>6}")
    for beacon in advice.beacons:
        print(f"{beacon.id:>6} {beacon.x:6.1f} {beacon.y:6.1f}")
    score = advice.score
    worst_at = (f" at ({score.worst_point[0]:.1f}, "
                f"{score.worst_point[1]:.1f})"
                if score.worst_point is not None else "")
    print(f"mean 95% semi-major: {score.mean_semi_major:.2f} m")
    print(f"worst 95% semi-major: {score.worst_semi_major:.2f} m"
          f"{worst_at}")
    print(f"test points: {score.n_points} "
          f"({score.degenerate_points} degenerate)")
    return 0


def run_fingerprint(args: argparse.Namespace) -> int:
    """Survey the default ward and locate a walk by fingerprint.

    ``--fingerprint-k`` is the k of the k-NN lookup (default 3,
    the library default): k=1 snaps to the single best-matching
    survey cell, larger k interpolates between neighbouring
    cells, and k past the useful range drags the estimate
    toward the ward centre. Measured on the default ward
    (60 cells on a 2 m grid, survey and walk both at 2 dB
    noise, seeds 1, 2, 3, 7, 11): mean error 2.61 m at k=1,
    2.13 m at k=3, 2.03 m at k=4, 2.01 m at k=5 and 2.08 m
    at k=8, so the default sits near the optimum and the
    knob mainly exposes how much snapping (k=1) costs. The
    walk is seeded ``seed + 1000`` so its noise is
    independent of the survey's: reusing one seed for both
    flatters every k (k=3 reads 1.88 m instead of 2.13 m)
    because the walk then replays the survey's noise. A k
    larger than the map is capped at the cell count, as in
    the library, and the header prints the effective k.
    """
    if _reject_unused_globals(args, "--fingerprint",
                              _FILTER_GLOBALS):
        return 2
    k = 3 if args.fingerprint_k is None else args.fingerprint_k
    if k < 1:
        print("k must be at least 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.noise) or args.noise < 0:
        print("--noise must be finite and non-negative",
              file=sys.stderr)
        return 2
    if args.steps < 1:
        print("--steps must be at least 1", file=sys.stderr)
        return 2
    beacons = default_beacons()
    cells = grid_points(WARD_WIDTH_M, WARD_HEIGHT_M, spacing=2.0)
    survey = simulate_walk(cells, beacons, noise_db=args.noise,
                           seed=args.seed)
    radio_map = build_fingerprint_map(beacons, survey)
    path = rectangular_walk(WARD_WIDTH_M, WARD_HEIGHT_M, args.steps)
    steps = simulate_walk(path, beacons, noise_db=args.noise,
                          seed=args.seed + 1000)
    errors = []
    for step in steps:
        est = radio_map.locate(step["rssi"], k=k)
        true = step["true"]
        errors.append(math.hypot(est[0] - true[0],
                                 est[1] - true[1]))
    capped = (f" (capped from {k})" if k > len(radio_map) else "")
    print(f"fingerprint: k={min(k, len(radio_map))}{capped}, "
          f"{len(radio_map)} survey cells (2 m grid), "
          f"{len(steps)} walk steps, "
          f"noise {args.noise:g} dB, seed {args.seed}")
    print(f"mean error: {statistics.mean(errors):.2f} m")
    print(f"median error: {statistics.median(errors):.2f} m")
    print(f"worst error: {max(errors):.2f} m")
    return 0


def run_validate_layout(args: argparse.Namespace) -> int:
    """Validate the default layout floor by floor.

    ``--noise`` is the assumed RSSI noise (default 2.0 dB, the
    library default): before v0.122.0 this path silently ignored
    it — the same gap v0.121.0 closed for ``--placement`` — so
    every noise, ``inf`` and ``nan`` included, printed the 2 dB
    verdict and exited 0. The ellipse scales linearly with the
    noise, so the verdict itself flips: the default four corners
    read mean 3.15 m / worst 4.16 m and ``ok`` at 1 dB, 6.30 /
    8.32 and ``ok`` at 2 dB, still ``ok`` at 2.4 dB (7.56 /
    9.99), then ``thin`` at 2.5 dB (7.87 / 10.41, over the 10 m
    limit) and 12.59 / 16.65 at 4 dB, exiting 1. The header
    prints the noise so a quoted verdict carries its assumption.
    A noise that is not positive and finite is an error (exit
    2), not a verdict: the library used to misreport it as
    ``cannot_triangulate``, blaming collinear beacons.
    """
    if _reject_unused_globals(args, "--validate-layout", _ALL_GLOBALS):
        return 2
    try:
        validation = validate_floor_layouts(
            default_beacons(), WARD_WIDTH_M, WARD_HEIGHT_M,
            sigma_rssi_db=args.noise)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"layout validation: noise "
          f"{validation.sigma_rssi_db:g} dB")
    for verdict in validation.verdicts:
        if verdict.score is None:
            print(f"floor {verdict.floor}: "
                  f"{verdict.status} "
                  f"({verdict.n_beacons} beacons)")
        else:
            print(f"floor {verdict.floor}: {verdict.status} "
                  f"({verdict.n_beacons} beacons, mean 95% error "
                  f"{verdict.score.mean_semi_major:.2f} m, worst "
                  f"{verdict.score.worst_semi_major:.2f} m)")
        for warning in verdict.warnings:
            print(f"  warning: {warning}")
    return 0 if validation.ok else 1


def _validate_mode_flags(parser: argparse.ArgumentParser,
                         args: argparse.Namespace) -> None:
    """Reject mode combinations and flags no selected mode can use.

    The v0.127.0 audit, following the ``--noise`` (v0.125.0) and
    global-flag (v0.126.0) pattern onto the mode-specific flags.
    Dispatch used to be a precedence chain, so a second mode flag
    was silently dropped (``--placement --deployment-plan``
    printed the placement, ``--validate-layout --map-overlay``
    the verdict) and a mode-specific flag on the wrong surface
    was silently ignored wherever the chain reached a mode
    before its gate -- or where it had no gate at all:
    ``--long-window``, the ``--map-*`` family, ``--battery-
    levels``/``--drain-rate`` and ``--swap-lead-hours`` ran the
    default walk untouched, ``--battery-levels`` on a plain
    ``--map-overlay`` (no ``--map-planner``) and
    ``--replay-step-seconds`` on the static overlay rendered
    the identical SVG, and ``--drift-sweep --battery-degrade D``
    swept without the degrade. Now exactly one mode may be
    selected, and every mode-specific flag must belong to it
    (the planner inputs to a planner surface, the replay step
    to the replay). A flag typed at its default value
    (``--drain-rate 0.05``, ``--swap-lead-hours 0``,
    ``--replay-step-seconds 1``, ``--placement-beacons 4``, the
    sweep defaults) asks for nothing and stays accepted, as
    with the globals; a flag whose presence is the request
    (``--objective mean``, ``--battery-levels A=1.0``) is
    rejected off its surface, as ``--fingerprint-k`` always was.
    """
    modes = [flag for flag, selected in (
        ("--fingerprint", args.fingerprint),
        ("--placement", args.placement),
        ("--deployment-plan", args.deployment_plan),
        ("--replacement-schedule", args.replacement_schedule),
        ("--drift-classify", args.drift_classify),
        ("--drift-sweep", args.drift_sweep),
        ("--validate-layout", args.validate_layout),
        ("--map-overlay", args.map_overlay is not None),
    ) if selected]
    if len(modes) > 1:
        parser.error(f"{' and '.join(modes)} are separate "
                     "modes; pick one")
    mode = modes[0] if modes else None

    planner = (mode in ("--deployment-plan",
                        "--replacement-schedule")
               or (mode == "--map-overlay" and args.map_planner))
    # (flag, present, usable here, what it needs)
    checks = (
        ("--fingerprint-k", args.fingerprint_k is not None,
         mode == "--fingerprint", "--fingerprint"),
        ("--objective", args.objective is not None,
         mode == "--placement", "--placement"),
        ("--refine", args.refine,
         mode == "--placement", "--placement"),
        ("--placement-beacons", args.placement_beacons != 4,
         mode == "--placement", "--placement"),
        ("--room-width", args.room_width is not None,
         mode == "--placement", "--placement"),
        ("--room-height", args.room_height is not None,
         mode == "--placement", "--placement"),
        ("--multifloor", args.multifloor,
         mode == "--drift-classify", "--drift-classify"),
        ("--battery-degrade", args.battery_degrade is not None,
         mode == "--drift-classify", "--drift-classify"),
        ("--move-beacon", args.move_beacon is not None,
         mode == "--drift-classify", "--drift-classify"),
        ("--loops", args.loops is not None,
         mode == "--drift-classify", "--drift-classify"),
        ("--long-window", args.long_window is not None,
         mode == "--drift-classify", "--drift-classify"),
        ("--sweep-loops", args.sweep_loops != "1,2,3,4,5",
         mode == "--drift-sweep", "--drift-sweep"),
        ("--sweep-seeds", args.sweep_seeds != "1-100",
         mode == "--drift-sweep", "--drift-sweep"),
        ("--sweep-scenarios",
         args.sweep_scenarios != ",".join(CANONICAL_SCENARIOS),
         mode == "--drift-sweep", "--drift-sweep"),
        ("--sweep-telemetry", args.sweep_telemetry,
         mode == "--drift-sweep", "--drift-sweep"),
        ("--sweep-json", args.sweep_json is not None,
         mode == "--drift-sweep", "--drift-sweep"),
        ("--map-output", args.map_output is not None,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-floor", args.map_floor is not None,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-heatmap", args.map_heatmap,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-planner", args.map_planner,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-drift", args.map_drift,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-forecast", args.map_forecast,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-replay", args.map_replay,
         mode == "--map-overlay", "--map-overlay"),
        ("--map-smoothed", args.map_smoothed is not None,
         mode == "--map-overlay", "--map-overlay"),
        ("--replay-step-seconds", args.replay_step_seconds != 1.0,
         mode == "--map-overlay" and args.map_replay,
         "--map-overlay --map-replay"),
        ("--battery-levels", args.battery_levels is not None,
         planner, "--deployment-plan, --replacement-schedule "
         "or --map-overlay --map-planner"),
        ("--drain-rate", args.drain_rate != 0.05,
         planner, "--deployment-plan, --replacement-schedule "
         "or --map-overlay --map-planner"),
        ("--swap-lead-hours", args.swap_lead_hours != 0.0,
         mode == "--replacement-schedule",
         "--replacement-schedule"),
    )
    problems = [f"{flag} needs {needs}"
                for flag, present, usable, needs in checks
                if present and not usable]
    if problems:
        parser.error("; ".join(problems))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Simulate a BLE indoor-positioning walk.")
    parser.add_argument("--steps", type=int, default=10,
                        help="steps per side of the rectangular "
                        "walk (at least 1; walk paths only -- "
                        "rejected where it cannot affect the "
                        "output, e.g. --placement)")
    parser.add_argument("--noise", type=float, default=2.0,
                        help="RSSI noise stddev in dB (simulated "
                        "on the walk paths, assumed on the "
                        "ellipse paths; rejected where it "
                        "cannot affect the output, e.g. "
                        "--deployment-plan or --map-overlay "
                        "without --map-heatmap)")
    parser.add_argument("--seed", type=int, default=7,
                        help="random seed for the walk paths "
                        "(rejected where it cannot affect the "
                        "output, e.g. --placement; --drift-sweep "
                        "takes --sweep-seeds instead)")
    parser.add_argument("--filter", choices=("kalman", "moving_average"),
                        default="kalman",
                        help="position filter for the default "
                        "walk (default: kalman; moving_average is "
                        "the pre-0.5.0 default; rejected on "
                        "surfaces that run no filter)")
    parser.add_argument("--smoothing-noise-m", type=float,
                        default=None,
                        help="one scalar measurement-noise stddev in "
                        "metres for the smoother behind the "
                        "smoothed-track summary (omit it for the "
                        "per-step geometry noise; 1.0 reproduces the "
                        "pre-0.54.0 numbers, 2.0 the v0.54.0/v0.55.0 "
                        "calibrated ones; rejected on surfaces "
                        "with no smoothed summary)")
    parser.add_argument("--map-overlay", default=None, metavar="PATH",
                        help="render a ward-map SVG overlay from an "
                        "exported live track (.json or .csv) instead "
                        "of simulating a walk")
    parser.add_argument("--map-output", default=None, metavar="PATH",
                        help="write the map overlay SVG here "
                        "(default: print it to stdout)")
    parser.add_argument("--map-floor", type=int, default=None,
                        help="floor to plot on the overlay (default: "
                        "the track's most common floor)")
    parser.add_argument("--map-heatmap", action="store_true",
                        help="shade the overlay (or the replay) with "
                        "a per-cell coverage heatmap (positioning "
                        "quality from the beacon layout); --noise "
                        "sets the assumed RSSI noise the cells are "
                        "scored at (default: 2.0 dB)")
    parser.add_argument("--map-planner", action="store_true",
                        help="make the overlay planner-aware: annotate "
                        "each beacon with its forecast horizon from "
                        "the deployment plan and shade the cells by "
                        "when their coverage first degrades — needs "
                        "--map-overlay, conflicts with --map-heatmap "
                        "and --map-replay; the plan uses "
                        "--battery-levels and --drain-rate")
    parser.add_argument("--map-drift", action="store_true",
                        help="mark the beacons alarming at the end of "
                        "the track on the overlay, or at each frame's "
                        "row on the replay: a "
                        "red ! badge and the rolling mean residual "
                        "with the drift classification verdict — "
                        "needs --map-overlay")
    parser.add_argument("--map-forecast", action="store_true",
                        help="on the replay, mark the beacons whose "
                        "planner forecast is due on each frame's row "
                        "with an amber F badge, and check the "
                        "forecast against the drift that actually "
                        "followed — needs --map-overlay --map-replay")
    parser.add_argument("--map-replay", action="store_true",
                        help="render the track as an animated replay "
                        "SVG (SMIL, no JavaScript) instead of the "
                        "static overlay")
    parser.add_argument("--map-smoothed", default=None, metavar="PATH",
                        help="render the smoothed track from a smoothed "
                        "export (.json or .csv) as a dashed series "
                        "alongside the raw track on the overlay or "
                        "the replay — needs --map-overlay; the rows "
                        "come from the smoothed export file, so the "
                        "overlay and the replay draw exactly what "
                        "the export says")
    parser.add_argument("--replay-step-seconds", type=float, default=1.0,
                        help="replay time per step in seconds "
                        "(default: 1.0)")
    parser.add_argument("--validate-layout", action="store_true",
                        help="validate the default beacon layout "
                        "floor by floor (can every floor "
                        "triangulate?) instead of simulating a walk; "
                        "--noise sets the assumed RSSI noise the "
                        "verdict is quoted at (default: 2.0 dB; "
                        "the default layout is ok at 2 dB and thin "
                        "at 2.5 dB); exits 1 when a floor is thin "
                        "or cannot triangulate, 2 on a bad --noise")
    parser.add_argument("--drift-classify", action="store_true",
                        help="walk the loop twice and classify each "
                        "beacon's drift instead of simulating a "
                        "walk — battery-sag, moved, noisy, "
                        "uncertain or healthy (the second loop is "
                        "what separates a sag from a move: the same "
                        "spot, read again later); --noise sets "
                        "the simulated RSSI noise (default: "
                        "2.0 dB; 0 is a noiseless walk, a bad "
                        "sigma exits 2)")
    parser.add_argument("--multifloor", action="store_true",
                        help="with --drift-classify, walk the "
                        "two-floor ward twice (each floor's loop "
                        "twice, so revisits exist per floor; "
                        "--loops N walks it N times) "
                        "instead of the single-floor loop, and "
                        "classify all eight beacons — the drift "
                        "monitor is floor-aware, so a beacon heard "
                        "through the slab does not read as drift")
    parser.add_argument("--battery-degrade", default=None, metavar="ID",
                        help="with --drift-classify, drain this "
                        "beacon's battery during the walk (0.3 per "
                        "hour, 120 s steps) so the classifier has a "
                        "real sag to find")
    parser.add_argument("--loops", type=int, default=None,
                        metavar="N",
                        help="with --drift-classify, walk the loop N "
                        "times instead of twice — a third loop is "
                        "what catches a slow battery sag on a "
                        "multi-floor walk, where two loops leave the "
                        "decline buried in the noise on three of "
                        "five seeds (default: 2)")
    parser.add_argument("--drift-sweep", action="store_true",
                        help="run the drift-classification sweeps "
                        "instead of simulating a walk — every "
                        "scenario in --sweep-scenarios on every loop "
                        "count in --sweep-loops over the seeds in "
                        "--sweep-seeds, and print the verdict "
                        "tallies the README's sweep tables report; "
                        "--noise sets the simulated RSSI noise "
                        "(default: 2.0 dB, the canonical sweep "
                        "noise)")
    parser.add_argument("--sweep-loops", default="1,2,3,4,5",
                        metavar="N,...",
                        help="with --drift-sweep, the loop counts to "
                        "sweep over, e.g. 4,5 (default: 1,2,3,4,5)")
    parser.add_argument("--sweep-seeds", default="1-100",
                        metavar="START-END",
                        help="with --drift-sweep, the seed range to "
                        "sweep over, e.g. 101-200 for the "
                        "out-of-sample run (default: 1-100)")
    parser.add_argument("--sweep-scenarios",
                        default=",".join(CANONICAL_SCENARIOS),
                        metavar="NAME,...",
                        help="with --drift-sweep, the scenarios to "
                        "sweep: slow-sag, quiet, steady-offset, "
                        "moved-7m, noisy, healthy, plus the "
                        "slow-sag-0.12 probe (default: the six "
                        "canonical scenarios)")
    parser.add_argument("--sweep-telemetry", action="store_true",
                        help="with --drift-sweep, feed reported "
                        "battery levels (noisy, whole-percent) "
                        "for every beacon, so the classifier "
                        "reads telemetry as well as RSSI")
    parser.add_argument("--sweep-json", default=None, metavar="PATH",
                        help="with --drift-sweep, also write the "
                        "tallies as JSON to PATH for the README's "
                        "tables")
    parser.add_argument("--long-window", type=int, default=None,
                        metavar="N",
                        help="with --drift-classify, readings per "
                        "floor the classifier's long-history sag "
                        "check consults — the slow-drift evidence "
                        "the short window's mean cannot see "
                        "(default: the full history)")
    parser.add_argument("--move-beacon", default=None,
                        metavar="ID:DX,DY",
                        help="with --drift-classify, simulate this "
                        "beacon displaced by (DX, DY) metres from "
                        "its calibrated position, e.g. D:5,-5, so "
                        "the classifier has a real move to find")
    parser.add_argument("--deployment-plan", action="store_true",
                        help="forecast when each default beacon goes "
                        "dark from the battery model instead of "
                        "simulating a walk — hours until dark, "
                        "until 3 dB of RSSI loss, and until 2 dB of "
                        "extra noise, plus when the ward drops "
                        "below three lit beacons; --noise does "
                        "not affect the forecast and a "
                        "non-default value is rejected")
    parser.add_argument("--replacement-schedule", action="store_true",
                        help="print the battery-swap work order for "
                        "the default ward instead of simulating a "
                        "walk — each beacon's swap-by time, soonest "
                        "first, with the forecast milestone that "
                        "drives it; uses --battery-levels, "
                        "--drain-rate and --swap-lead-hours; "
                        "--noise does not affect the schedule "
                        "and a non-default value is rejected")
    parser.add_argument("--swap-lead-hours", type=float, default=0.0,
                        help="with --replacement-schedule, pull every "
                        "swap earlier by this many hours so the "
                        "cells are ordered ahead of the failure "
                        "(default: 0)")
    parser.add_argument("--placement", action="store_true",
                        help="advise where to mount beacons in "
                        "a room (the default ward, or "
                        "--room-width/--room-height) instead of "
                        "simulating "
                        "a walk — greedy by --objective, with "
                        "single-beacon relocation refinement "
                        "under --refine; --noise sets the "
                        "assumed RSSI noise the scores are "
                        "quoted at (default: 2.0 dB; scores "
                        "scale linearly with it, the advised "
                        "spots do not move)")
    parser.add_argument("--placement-beacons", type=int, default=4,
                        metavar="N",
                        help="with --placement, how many beacons "
                        "to place (default: 4, at least 3)")
    parser.add_argument("--objective", choices=("mean", "worst"),
                        default=None,
                        help="with --placement, optimise the mean "
                        "95%% ellipse semi-major axis or the "
                        "worst test point's axis (default: mean; "
                        "worst alone still validates thin on "
                        "four beacons, worst with --refine does "
                        "not)")
    parser.add_argument("--room-width", type=float, default=None,
                        metavar="M",
                        help="with --placement, the room width in "
                        "metres (default: 20, the default ward; "
                        "must be positive and finite)")
    parser.add_argument("--room-height", type=float, default=None,
                        metavar="M",
                        help="with --placement, the room height "
                        "in metres (default: 12, the default "
                        "ward; must be positive and finite)")
    parser.add_argument("--refine", action="store_true",
                        help="with --placement, follow the greedy "
                        "pass with single-beacon relocations "
                        "while a move improves --objective")
    parser.add_argument("--fingerprint", action="store_true",
                        help="survey the default ward on a 2 m "
                        "grid and locate a simulated walk by "
                        "radio-map fingerprinting instead of "
                        "trilateration — uses --noise for both "
                        "the survey and the walk, --seed for "
                        "the survey (the walk is seeded "
                        "seed + 1000 so its noise is "
                        "independent) and --steps per side")
    parser.add_argument("--fingerprint-k", type=int, default=None,
                        metavar="K",
                        help="with --fingerprint, how many "
                        "nearest survey cells the k-NN lookup "
                        "averages (default: 3, the library "
                        "default; 1 snaps to the best cell, "
                        "larger values interpolate and then "
                        "drag toward the ward centre)")
    parser.add_argument("--battery-levels", default=None,
                        metavar="ID=LEVEL,...",
                        help="with --deployment-plan, "
                        "--replacement-schedule or --map-planner, "
                        "each beacon's current charge as a fraction "
                        "of full, e.g. A=0.9,D=0.2 (default: 1.0, "
                        "fresh, for every beacon)")
    parser.add_argument("--drain-rate", type=float, default=0.05,
                        help="with --deployment-plan, "
                        "--replacement-schedule or --map-planner, "
                        "the fraction of a full charge every beacon "
                        "burns per hour (default: 0.05)")
    args = parser.parse_args(argv)

    if (args.smoothing_noise_m is not None
            and (not math.isfinite(args.smoothing_noise_m)
                 or args.smoothing_noise_m <= 0)):
        parser.error(
            "--smoothing-noise-m must be positive and finite")

    _validate_mode_flags(parser, args)

    if args.fingerprint:
        return run_fingerprint(args)

    if args.placement:
        return run_placement(args)

    if args.deployment_plan:
        return run_deployment_plan(args)

    if args.replacement_schedule:
        return run_replacement_schedule(args)

    if args.drift_classify:
        return run_drift_classify(args)

    if args.drift_sweep:
        return run_drift_sweep_cli(args)

    if args.validate_layout:
        return run_validate_layout(args)

    if args.map_overlay is not None:
        if args.map_planner and args.map_replay:
            print("--map-planner works with the static overlay, not "
                  "with --map-replay", file=sys.stderr)
            return 2
        if args.map_forecast and not args.map_replay:
            print("--map-forecast works with --map-replay, not the "
                  "static overlay (the overlay carries the forecast "
                  "with --map-planner)", file=sys.stderr)
            return 2
        if args.map_planner and args.map_heatmap:
            print("--map-planner and --map-heatmap shade the same "
                  "cells in different colours; pick one",
                  file=sys.stderr)
            return 2
        if _reject_unused_globals(args, "--map-overlay", _ALL_GLOBALS):
            return 2
        plan = None
        if args.map_planner:
            try:
                plan = _deployment_plan(args)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
        try:
            rows = load_track_for_overlay(args.map_overlay)
            smoothed_rows = (
                load_track_for_overlay(args.map_smoothed)
                if args.map_smoothed is not None else None)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        # --noise is the heatmap's assumed RSSI noise (default
        # 2.0 dB, the library default): before v0.123.0 this path
        # silently ignored it — the same gap v0.121.0 closed for
        # --placement and v0.122.0 for --validate-layout — so
        # --noise 1 and --noise 4 rendered the identical 2 dB
        # heatmap (mean 6.26 m, worst 7.78 m) and nan exited 0.
        # The cells scale linearly with the noise (3.13 / 3.89 m
        # at 1 dB, 12.53 / 15.56 m at 4 dB, worst cell (9, 1) m
        # throughout) and the legend prints it, so a quoted
        # heatmap carries its assumption. Without --map-heatmap
        # the noise is unused — the per-point ellipses come from
        # the export — so a bad noise only errors with the
        # heatmap on, where coverage_heatmap rejects it up front
        # instead of shading a ward of degenerate cells. Without
        # the heatmap a non-default --noise is rejected outright
        # (v0.125.0): it used to render the identical SVG at
        # every sigma, nan included, exit 0.
        if not args.map_heatmap and _reject_unused_noise(
                args, "--map-overlay"):
            return 2
        try:
            if args.map_replay:
                svg = render_track_replay(
                    rows, default_beacons(),
                    width_m=WARD_WIDTH_M, height_m=WARD_HEIGHT_M,
                    floor=args.map_floor, heatmap=args.map_heatmap,
                    sigma_rssi_db=args.noise,
                    seconds_per_step=args.replay_step_seconds,
                    drift=args.map_drift, forecast=args.map_forecast,
                    smoothed_rows=smoothed_rows)
            else:
                svg = render_map_overlay(rows, default_beacons(),
                                         width_m=WARD_WIDTH_M,
                                         height_m=WARD_HEIGHT_M,
                                         floor=args.map_floor,
                                         heatmap=args.map_heatmap,
                                         sigma_rssi_db=args.noise,
                                         plan=plan,
                                         planner=args.map_planner,
                                         drift=args.map_drift,
                                         smoothed_rows=smoothed_rows)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.map_output is not None:
            try:
                with open(args.map_output, "w",
                          encoding="utf-8") as handle:
                    handle.write(svg)
            except OSError as exc:
                print(f"cannot write --map-output: {exc}",
                      file=sys.stderr)
                return 2
        else:
            sys.stdout.write(svg)
        return 0

    # The default walk always honoured --noise for the readings
    # but mishandled the rest before v0.125.0: a bad sigma
    # mirrored (-1) or crashed with a traceback after the table
    # header (inf/nan, exit 1), and the per-step ellipses behind
    # the smoothed summary were always scored at the library's
    # 2 dB default, whatever walk was simulated -- so at
    # --noise 4 the smoother trusted each step as if the ward
    # were half as noisy as it was. Zero stays legal (a
    # noiseless walk); its ellipse is undefined, so those steps
    # carry none and the smoother falls back to its measured
    # scalar, exactly as a degenerate step already did.
    # Measured (seed 7, 40 steps): wiring the sigma moves the
    # smoothed mean error 0.60 -> 0.53 m at 0.5 dB, leaves 1 dB
    # at 0.83 m and the 2 dB default untouched at 1.29 m, and
    # cuts 4 dB from 2.88 to 2.66 m (worst 6.91 -> 5.63 m);
    # the noiseless walk reads 0.52 m against 0.51 m before.
    if not math.isfinite(args.noise) or args.noise < 0:
        print("--noise must be finite and non-negative",
              file=sys.stderr)
        return 2
    if args.steps < 1:
        print("--steps must be at least 1", file=sys.stderr)
        return 2
    path = rectangular_walk(WARD_WIDTH_M, WARD_HEIGHT_M, args.steps)
    steps = simulate_walk(path, default_beacons(), noise_db=args.noise,
                          seed=args.seed)
    engine = PositioningEngine(default_beacons(), filter=args.filter)

    print(f"{'step':>4} {'true':>14} {'estimated':>14} {'error m':>7}")
    errors = []
    estimates = []
    uncertainties = []
    for i, step in enumerate(steps):
        true = step["true"]
        est = engine.estimate(step["rssi"])
        estimates.append(est)
        # The ellipse describes this step's raw geometry, from the
        # same beacons the engine localised on — the filtered
        # position above carries none, so the smoother behind the
        # summary would fall back to one scalar noise for the
        # whole walk. A step whose geometry is degenerate still
        # has a valid filtered position, it just has no ellipse.
        if args.noise == 0:
            uncertainty = None
        else:
            try:
                _, _, uncertainty = engine.estimate_with_uncertainty(
                    step["rssi"], sigma_rssi_db=args.noise)
            except ValueError:
                uncertainty = None
        uncertainties.append(uncertainty)
        err = math.hypot(est[0] - true[0], est[1] - true[1])
        errors.append(err)
        print(f"{i:>4} ({true[0]:5.1f},{true[1]:5.1f}) "
              f"({est[0]:5.1f},{est[1]:5.1f}) {err:7.2f}")

    errors.sort()
    p95 = errors[int(0.95 * (len(errors) - 1))]
    print(f"\nsteps: {len(errors)}  mean error: {statistics.mean(errors):.2f} m  "
          f"p95: {p95:.2f} m  max: {errors[-1]:.2f} m")
    # The same walk scored after smoothing, so the summary shows
    # what the smoothed track the overlay and the replay draw is
    # worth against the raw numbers above — the shared scorer and
    # formatter, so this line cannot disagree with the
    # multi-device smoothed report. The walk is single-floor by
    # construction, so every position is on floor 0; each position
    # carries its step's raw-geometry ellipse, so the smoother
    # weights each step by its own geometry instead of one
    # scalar noise for the whole walk.
    positions = [
        LivePosition(t=float(i), x=est[0], y=est[1], floor=0,
                     floor_confidence=1.0, uncertainty=uncertainty,
                     heard=tuple(sorted(step["rssi"])))
        for i, (est, uncertainty, step) in enumerate(
            zip(estimates, uncertainties, steps))
    ]
    smoothed_report = evaluate_smoothed_live_track(
        positions, [step["true"] for step in steps],
        measurement_noise_m=args.smoothing_noise_m)
    print("\nSmoothed track (Rauch-Tung-Striebel):")
    print(format_report_line("smoothed", smoothed_report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
