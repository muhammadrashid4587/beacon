"""Multi-floor positioning: which floor is the device on?

A building has one set of beacons per floor, all sharing the same
(x, y) plane. Before localising within a floor, the engine has to
decide which floor the device is on — and it has to do it from RSSI
alone, since a phone's barometer is not part of this engine.

Floor detection is a vote. Each heard beacon votes for its own
floor, weighted by closeness: the weight is ``1 / distance``, where
the distance is the path-loss estimate from the observed RSSI.
Beacons on the device's own floor are heard loud (short apparent
distance, heavy vote); beacons on an adjacent floor are heard
through the slab, so their apparent distance is inflated by the
floor attenuation and they vote weakly. The floor with the highest
total weight wins, and the confidence is the winner's share of the
total weight — 1.0 when every heard beacon is on one floor, near
0.5 when two floors are heard equally loudly and the vote is a
coin toss.

The vote is per-observation, so a single noisy step can disagree
with its neighbours. The engine therefore only *switches* floors
when the winning floor's confidence clears a threshold (0.6 by
default); a low-confidence vote leaves the current floor in place.
That hysteresis is what stops the reported floor flickering when
the device stands near a stairwell and hears both floors at similar
strength.

Honest edge cases, handled rather than papered over:

- Beacons heard from an adjacent floor: they vote, but weakly,
  because the slab attenuation inflates their apparent distance.
- A floor with no beacons heard: it scores zero and cannot win,
  so the vote only ever picks a floor that was actually heard.
- Fewer than three beacons heard on the winning floor:
  trilateration needs three, so the engine falls back to all heard
  beacons (their (x, y) geometry is still valid; the cross-floor
  distances are inflated, so the estimate degrades gracefully
  instead of raising).
- A floor change resets the smoothing filter: the device has moved
  to a different plane, so the filter's velocity state from the old
  floor would drag the new floor's estimates backwards.
"""

import math
from dataclasses import dataclass

from .beacon import Beacon
from .rssi import _check_rssi, _finite_float, rssi_to_distance

# The winning floor must clear this confidence before the engine
# switches to it; below it, a disagreeing vote is treated as noise
# and the current floor is kept.
DEFAULT_FLOOR_SWITCH_CONFIDENCE = 0.6


# --- Position / FloorEstimate constructor audit (v0.153.0) -------
# BatteryTelemetry was audited in v0.152.0, but the two result
# types this module hands every caller validated nothing: a nan
# or string coordinate, a bool floor (silently floor 1), and a
# floor_confidence of 2 or nan all constructed a Position no
# estimate could have produced, and a FloorEstimate could name
# a floor its own scores never heard, claim a confidence of 7
# or nan, carry empty scores, or alias the caller's dict so
# mutating it afterwards rewrote the frozen estimate. Both
# constructors now validate the whole input first — every field
# a finite number / int floor before any range or consistency
# check, so the error names the field that is actually bad —
# and raise ValueError. A FloorEstimate must also agree with
# itself: the floor is a highest scorer in its scores and the
# confidence is that floor's share of the total (computed
# scaled, so huge or tiny scores give their share instead of
# overflowing the sum). The scores are copied, so the estimate
# cannot be rewritten through the caller's dict.


def _check_floor(value, label: str = "floor") -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"{label} must be an int: got {value!r}")
    return value


@dataclass(frozen=True)
class FloorEstimate:
    """The result of one floor vote: the floor, its confidence, and
    every floor's score (the summed beacon weights).

    Validated at construction (v0.153.0): ``floor`` an int,
    ``confidence`` a finite number in (0, 1], ``scores`` a
    non-empty dict of int floors to finite, non-negative
    scores — and the three must agree: the floor is a highest
    scorer and the confidence is its share of the total score.
    The scores are copied, so later mutation of the caller's
    dict does not rewrite the estimate.
    """

    floor: int
    confidence: float
    scores: dict[int, float]

    def __post_init__(self) -> None:
        floor = _check_floor(self.floor)
        confidence = _finite_float(self.confidence, "confidence")
        if not isinstance(self.scores, dict) or not self.scores:
            raise ValueError(
                "scores must be a non-empty dict of floor to "
                f"score: got {self.scores!r}")
        scores = {}
        for score_floor, score in self.scores.items():
            _check_floor(score_floor, "scores key")
            scores[score_floor] = _finite_float(
                score, f"scores[{score_floor!r}]")
        if not 0.0 < confidence <= 1.0:
            raise ValueError(
                f"confidence must be in (0, 1]: "
                f"got {self.confidence!r}")
        for score_floor, score in scores.items():
            if score < 0.0:
                raise ValueError(
                    f"scores[{score_floor!r}] must not be "
                    f"negative: got {score!r}")
        if floor not in scores:
            raise ValueError(
                f"floor {floor!r} is not in scores "
                f"{sorted(scores)!r}: a vote only picks a "
                "floor that was heard")
        best = max(scores.values())
        if scores[floor] < best:
            raise ValueError(
                f"floor {floor!r} scores {scores[floor]!r}, "
                f"below the highest score {best!r}: the "
                "winning floor is a highest scorer")
        if best <= 0.0:
            raise ValueError(
                "scores must have a positive highest score: "
                f"got {self.scores!r}")
        # The winner's share, scaled by the best score so a
        # sum of huge scores does not overflow to inf (share
        # nan) and a sum of tiny ones does not underflow.
        share = ((scores[floor] / best)
                 / sum(score / best for score in scores.values()))
        if not math.isclose(confidence, share,
                            rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"confidence {self.confidence!r} is not floor "
                f"{floor!r}'s share of the scores ({share!r})")
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "scores", scores)


@dataclass(frozen=True)
class Position:
    """A localised device: (x, y) in metres on ``floor``, with the
    confidence of the floor vote that put it there.

    Validated at construction (v0.153.0): ``x`` and ``y`` finite
    numbers, ``floor`` an int, and ``floor_confidence`` a finite
    number in [0, 1] — 0 is the hysteresis case, a kept floor
    no heard beacon voted for.
    """

    x: float
    y: float
    floor: int
    floor_confidence: float

    def __post_init__(self) -> None:
        x = _finite_float(self.x, "x")
        y = _finite_float(self.y, "y")
        _check_floor(self.floor)
        confidence = _finite_float(
            self.floor_confidence, "floor_confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"floor_confidence must be in [0, 1]: "
                f"got {self.floor_confidence!r}")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "floor_confidence", confidence)


def _beacon_map(beacons) -> dict[str, Beacon]:
    if isinstance(beacons, dict):
        return beacons
    return {b.id: b for b in beacons}


def estimate_floor(observations: dict[str, float],
                   beacons) -> FloorEstimate:
    """Vote on which floor the device is on, from one observation set.

    ``observations`` maps beacon id to RSSI in dBm; ``beacons`` is the
    engine's beacon dict (or a list of Beacons). Each heard beacon
    votes for its floor with weight ``1 / distance`` from the
    path-loss model, so near beacons count more than far ones and
    cross-floor beacons — heard through the slab, so apparently far
    — count less. Returns the winning floor, its share of the total
    weight as confidence, and every floor's score.

    Raises ValueError on an unknown beacon id, an empty
    observation set, or a reading that is not a finite number
    (v0.130.0: a nan RSSI used to vote with a nan weight and
    return a nan confidence, an inf RSSI voted at the maximum
    weight as if the beacon were at arm's length, and a bool
    voted as 1 dBm; a string or a non-mapping crashed with
    TypeError/AttributeError instead of raising ValueError).
    The whole set is validated before any vote is counted.
    """
    beacon_map = _beacon_map(beacons)
    _check_rssi(observations, beacon_map, label="observations",
                reject_unknown=True)
    if not observations:
        raise ValueError("floor estimation needs at least one observation")
    scores: dict[int, float] = {}
    for beacon_id, rssi in observations.items():
        beacon = beacon_map[beacon_id]
        distance = rssi_to_distance(rssi, beacon.rssi_at_1m,
                                    beacon.path_loss_exponent)
        weight = 1.0 / max(distance, 1.0)
        scores[beacon.floor] = scores.get(beacon.floor, 0.0) + weight
    total = sum(scores.values())
    floor = max(scores, key=lambda f: scores[f])
    return FloorEstimate(floor=floor,
                         confidence=scores[floor] / total,
                         scores=dict(scores))
