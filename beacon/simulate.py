"""Simulator: generate noisy RSSI readings from a true path.

No BLE hardware is needed. Given beacons and a true path (a list of
(x, y) positions in metres), the simulator computes the true distance
to each beacon at every step, converts it to RSSI with the path-loss
model, and adds Gaussian noise (``noise_db`` standard deviation) to
model multipath and measurement error. Pass a ``seed`` for a
reproducible run.

Every input is validated whole before any step is generated
(v0.132.0, the health/simulator input audit): a nan path point
poisoned every reading at that step with nan RSSI, an inf point
read -inf, a bool point or noise sigma silently meant 1, a string
crashed mid-walk, a nan/negative path-loss exponent inverted or
poisoned the model, a nan ``step_seconds`` was ignored until a
battery made it nan charge, batteries keyed by an unknown beacon
id were silently dropped (that beacon never degraded), a
fractional floor simulated a device between floors, a negative
floor height/attenuation mirrored or amplified through the slab,
and ``rectangular_walk`` at a nan/inf width or margin produced a
nan path (a margin past half the room walked a crossed loop
outside it). Invalid input now raises ``ValueError`` before any
step exists, so a rejected walk can be corrected and re-run; a
path point at a beacon's own position reads at the model's
minimum distance instead of crashing.
"""

import math
import random
from collections.abc import Mapping

from .battery import BatteryModel
from .beacon import Beacon
from .fingerprint import _check_beacons, _check_floor, _check_point
from .rssi import MIN_DISTANCE_M, _check_finite_number, \
    distance_to_rssi


def _check_noise_db(noise_db: float) -> None:
    """Reject a noise sigma no walk can be simulated at.

    Zero is a real (noiseless) walk; a negative sigma is not --
    ``random.gauss`` would silently mirror it -- and inf/nan
    would poison every reading with nan instead of failing. A
    bool sigma meant 1 dB and a string crashed in ``isfinite``
    before v0.132.0.
    """
    if (not isinstance(noise_db, (int, float))
            or isinstance(noise_db, bool)
            or not math.isfinite(noise_db) or noise_db < 0):
        raise ValueError(
            "noise_db must be finite and non-negative: "
            f"got {noise_db!r}")


def _check_positive(value, label: str) -> None:
    _check_finite_number(value, label)
    if value <= 0:
        raise ValueError(f"{label} must be positive: got {value!r}")


def _check_seed(seed) -> None:
    """A seed is an int or None: a bool seeded as 1, and a
    float/string seed was accepted by ``random.Random`` despite
    the int contract, so two callers passing ``7`` and ``"7"``
    got different walks while both believed they had seeded 7."""
    if seed is not None and (not isinstance(seed, int)
                             or isinstance(seed, bool)):
        raise ValueError(
            f"seed must be an int or None: got {seed!r}")


def _check_batteries(batteries, known_ids) -> None:
    """Battery models whole: one model for every beacon, or a
    mapping of models by known beacon id. An unknown id used to
    be silently dropped — the beacon the caller meant to degrade
    never did — and a non-model value crashed mid-walk with
    AttributeError, after earlier steps had been generated. An
    empty mapping is kept: no beacon has a model, so none
    degrades, exactly as the subset rule says."""
    if batteries is None or isinstance(batteries, BatteryModel):
        return
    if not isinstance(batteries, Mapping):
        raise ValueError(
            "batteries must be a BatteryModel or a mapping of "
            f"beacon id to BatteryModel: got {batteries!r}")
    known = set(known_ids)
    for beacon_id, model in batteries.items():
        if beacon_id not in known:
            raise ValueError(
                f"unknown beacon id in batteries: {beacon_id!r}")
        if not isinstance(model, BatteryModel):
            raise ValueError(
                f"battery model for beacon {beacon_id!r} must be "
                f"a BatteryModel: got {model!r}")


def _check_path(path, dimension: int):
    """A true path whole, before any step is generated.

    ``path`` must be a non-empty list/tuple of points — ``(x, y)``
    single-floor, ``(x, y, floor)`` multi-floor with an int
    floor — each coordinate a finite number. An empty path used
    to return an empty walk, which downstream scoring then read
    as zero steps or crashed on.
    """
    if not isinstance(path, (list, tuple)) or not path:
        raise ValueError(
            f"path must be a non-empty list of points: got {path!r}")
    checked = []
    for index, point in enumerate(path):
        label = f"path point {index}"
        if (not isinstance(point, (list, tuple))
                or len(point) != dimension):
            shape = "(x, y)" if dimension == 2 else "(x, y, floor)"
            raise ValueError(
                f"{label} must be a {shape} point: got {point!r}")
        checked_point = _check_point(point[:2], label)
        if dimension == 3:
            checked_point = checked_point + (
                _check_floor(point[2], f"{label} floor"),)
        checked.append(checked_point)
    return checked


def _check_simulation_inputs(path, beacons, noise_db,
                             path_loss_exponent, seed, batteries,
                             step_seconds, dimension: int):
    """Every simulator input, validated before any step exists.

    Returns ``(path, beacons)`` normalised. ``simulate_walk``
    additionally requires the beacons to sit on one floor (any
    one floor — the path is read as walked on it): beacons
    spanning floors used to be heard as if all on the path's
    floor, no slab attenuation, which is the multi-floor
    simulator's job to model.
    """
    beacons = _check_beacons(beacons)
    if dimension == 2:
        floors = {b.floor for b in beacons}
        if len(floors) != 1:
            raise ValueError(
                "simulate_walk needs beacons on a single floor; "
                f"got floors {sorted(floors)} — use "
                "simulate_multifloor_walk for a multi-floor ward")
    checked_path = _check_path(path, dimension)
    _check_noise_db(noise_db)
    _check_positive(path_loss_exponent, "path_loss_exponent")
    _check_positive(step_seconds, "step_seconds")
    _check_seed(seed)
    _check_batteries(batteries, [b.id for b in beacons])
    return checked_path, beacons


def _battery_for(batteries: BatteryModel | dict[str, BatteryModel] | None,
                 beacon_id: str) -> BatteryModel | None:
    """The battery model for one beacon, or None.

    ``batteries`` is one model for every beacon, or a dict of
    models by beacon id — a beacon with no entry runs on a fresh
    cell and never degrades.
    """
    if batteries is None:
        return None
    if isinstance(batteries, BatteryModel):
        return batteries
    return batteries.get(beacon_id)


def simulate_walk(path: list[tuple[float, float]], beacons: list[Beacon],
                  noise_db: float = 2.0,
                  path_loss_exponent: float = 2.0,
                  seed: int | None = None,
                  batteries: BatteryModel | dict[str, BatteryModel] | None = None,
                  step_seconds: float = 1.0) -> list[dict]:
    """Simulate RSSI observations along ``path``.

    Returns one dict per step: ``{"true": (x, y), "rssi": {id: rssi}}``.
    With ``batteries`` given, each step also carries ``"battery":
    {id: level}`` — the charge left on each beacon at that step —
    and a beacon's RSSI degrades as its battery drains: weaker
    (up to ``max_rssi_loss_db`` down) and noisier, and once its
    level reaches the model's cutoff it goes dark and is left out
    of that step's readings entirely. ``step_seconds`` is how
    much simulated time passes per step (1 s by default), which
    is what the drain runs against — a walk of 40 steps at the
    default is 40 seconds of battery, so a fast drain rate is
    needed to see a beacon die on one walk. Raises ValueError
    for any input no walk can be simulated from — a non-finite
    or wrong-typed path point, noise sigma, exponent, seed,
    battery model or step duration, duplicate/unknown beacon
    ids, an empty path or beacon list, or beacons spanning
    floors — validated whole before any step is generated
    (v0.132.0).
    """
    path, beacons = _check_simulation_inputs(
        path, beacons, noise_db, path_loss_exponent, seed,
        batteries, step_seconds, dimension=2)
    rng = random.Random(seed)
    steps = []
    for i, (x, y) in enumerate(path):
        t = i * step_seconds
        observations: dict[str, float] = {}
        levels: dict[str, float] = {}
        for beacon in beacons:
            model = _battery_for(batteries, beacon.id)
            level = None if model is None else model.level_at(t)
            if level is not None:
                levels[beacon.id] = level
            d = max(math.hypot(x - beacon.x, y - beacon.y),
                    MIN_DISTANCE_M)
            rssi = distance_to_rssi(d, beacon.rssi_at_1m, path_loss_exponent)
            if model is None:
                if noise_db:
                    rssi += rng.gauss(0.0, noise_db)
            else:
                degraded = model.apply(rssi, level, rng,
                                       base_noise_db=noise_db)
                if degraded is None:
                    continue
                rssi = degraded
            observations[beacon.id] = rssi
        step: dict = {"true": (x, y), "rssi": observations}
        if levels:
            step["battery"] = levels
        steps.append(step)
    return steps


def simulate_multifloor_walk(path: list[tuple[float, float, int]],
                             beacons: list[Beacon],
                             noise_db: float = 2.0,
                             path_loss_exponent: float = 2.0,
                             floor_height_m: float = 3.0,
                             floor_attenuation_db: float = 15.0,
                             seed: int | None = None,
                             batteries: BatteryModel | dict[str, BatteryModel] | None = None,
                             step_seconds: float = 1.0) -> list[dict]:
    """Simulate RSSI observations along a multi-floor ``path``.

    ``path`` is a list of ``(x, y, floor)`` points. The distance to a
    beacon is the 3D distance — the vertical gap is ``floor_height_m``
    per floor of separation — and a beacon on a different floor from
    the device loses a further ``floor_attenuation_db`` (the slab
    between floors absorbs signal, so a beacon heard through a floor
    looks much farther away than its 3D distance alone would say).
    That attenuation is what makes floor detection possible: without
    it, a beacon directly below the device would be heard as loudly
    as one a few metres away on the same floor.

    Returns one dict per step: ``{"true": (x, y, floor),
    "rssi": {id: rssi}}``. With ``batteries`` given, each step
    also carries ``"battery": {id: level}`` and a beacon's RSSI
    degrades as its battery drains — weaker and noisier, and
    silent once its level reaches the model's cutoff — exactly
    as in ``simulate_walk``. ``step_seconds`` is how much
    simulated time passes per step (1 s by default). Raises
    ValueError for any input no walk can be simulated from,
    validated whole before any step is generated (v0.132.0):
    as ``simulate_walk``, plus a fractional/bool floor, a
    non-positive ``floor_height_m`` (a negative height mirrored
    silently) and a negative ``floor_attenuation_db`` (which
    amplified through the slab instead of attenuating).
    """
    path, beacons = _check_simulation_inputs(
        path, beacons, noise_db, path_loss_exponent, seed,
        batteries, step_seconds, dimension=3)
    _check_positive(floor_height_m, "floor_height_m")
    _check_finite_number(floor_attenuation_db, "floor_attenuation_db")
    if floor_attenuation_db < 0:
        raise ValueError(
            "floor_attenuation_db must be non-negative: "
            f"got {floor_attenuation_db!r}")
    rng = random.Random(seed)
    steps = []
    for i, (x, y, floor) in enumerate(path):
        t = i * step_seconds
        observations: dict[str, float] = {}
        levels: dict[str, float] = {}
        for beacon in beacons:
            model = _battery_for(batteries, beacon.id)
            level = None if model is None else model.level_at(t)
            if level is not None:
                levels[beacon.id] = level
            dz = floor_height_m * abs(floor - beacon.floor)
            d = max(math.hypot(x - beacon.x, y - beacon.y, dz),
                    MIN_DISTANCE_M)
            rssi = distance_to_rssi(d, beacon.rssi_at_1m,
                                    path_loss_exponent)
            if beacon.floor != floor:
                rssi -= floor_attenuation_db
            if model is None:
                if noise_db:
                    rssi += rng.gauss(0.0, noise_db)
            else:
                degraded = model.apply(rssi, level, rng,
                                       base_noise_db=noise_db)
                if degraded is None:
                    continue
                rssi = degraded
            observations[beacon.id] = rssi
        step: dict = {"true": (x, y, floor), "rssi": observations}
        if levels:
            step["battery"] = levels
        steps.append(step)
    return steps


def two_floor_walk(width: float, height: float, steps_per_side: int,
                   margin: float = 2.0) -> list[tuple[float, float, int]]:
    """A rectangular loop on floor 0, then the same loop on floor 1.

    The device walks the ward, changes floor (the stairwell step is
    the jump between the two loops — the path does not model the
    stairs themselves), and walks the same loop upstairs. Useful for
    testing floor detection and within-floor accuracy in one run.
    Raises ValueError for ``steps_per_side`` below 1, as
    ``rectangular_walk`` does, and for the same non-finite or
    wrong-typed room/margin inputs (v0.132.0).
    """
    loop = rectangular_walk(width, height, steps_per_side, margin)
    return [(x, y, 0) for x, y in loop] + [(x, y, 1) for x, y in loop]


def rectangular_walk(width: float, height: float, steps_per_side: int,
                     margin: float = 2.0) -> list[tuple[float, float]]:
    """A rectangular loop inside a room, inset ``margin`` from the walls.

    Returns the path as a list of (x, y) points, starting at the
    bottom-left corner and walking clockwise. Raises ValueError
    for ``steps_per_side`` below 1: before v0.126.0 that silently
    returned an empty path, which the CLI's default walk then
    crashed on (IndexError scoring zero steps) and
    ``--drift-classify`` read as all-uncertain verdicts over an
    empty walk, exit 0.

    Every argument is validated whole (v0.132.0): a nan/inf
    width, height or margin produced a nan path, a negative
    width or margin walked a loop outside the room, a margin
    past half the smaller side walked a crossed loop, and a
    bool ``steps_per_side`` silently meant 1 (a float/string
    crashed with TypeError).
    """
    _check_positive(width, "width")
    _check_positive(height, "height")
    if (not isinstance(steps_per_side, int)
            or isinstance(steps_per_side, bool)
            or steps_per_side < 1):
        raise ValueError(
            "steps_per_side must be at least 1: "
            f"got {steps_per_side!r}")
    _check_finite_number(margin, "margin")
    if margin < 0 or 2 * margin >= min(width, height):
        raise ValueError(
            "margin must be non-negative and leave room for a "
            f"loop inside the room: got {margin!r}")
    corners = [
        (margin, margin),
        (width - margin, margin),
        (width - margin, height - margin),
        (margin, height - margin),
        (margin, margin),
    ]
    path: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
        for i in range(steps_per_side):
            t = i / steps_per_side
            path.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return path
