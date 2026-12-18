"""Survey export/import: share a walked survey as a portable file.

A survey is the raw material everything else in this package is
built from: the beacons (positions plus their fitted calibration
constants) and the walked steps (known positions plus the RSSI
observed from each beacon at each stop). The fingerprint radio map
is built from those steps, so a survey file carries all three —
beacons, steps, and the built map — and importing it restores the
exact same survey, map included, with nothing re-surveyed.

The format is plain JSON, so a survey can be emailed, checked into
version control next to a ward's floor plan, or loaded on another
machine and used straight away:

    from beacon import Survey
    from beacon.simulate import simulate_walk, grid_points

    cells = grid_points(20.0, 12.0, spacing=2.0)
    steps = simulate_walk(cells, beacons, noise_db=2.0, seed=7)
    survey = Survey.build(beacons, steps)   # builds the radio map
    survey.save("ward-a-survey.json")

    loaded = Survey.load("ward-a-survey.json")
    x, y = loaded.fingerprint_map().locate({"A": -62.1, "B": -71.4})

The round trip is lossless: beacons keep their calibrated
``rssi_at_1m`` and path-loss exponent, steps keep their exact
positions and RSSI values, and the radio map keeps its per-cell
sums and sample counts (not just the averaged fingerprints), so
samples added after an import are averaged with the original
weights. JSON floats round-trip exactly in Python, so the
restored survey locates identically to the original.

Construction and import validate the whole survey before any of
it is kept (v0.131.0): a nan beacon coordinate, step position or
RSSI, a duplicate beacon, a step hearing an unknown beacon, a
mixed single-/multi-floor walk, a radio map whose beacons or
floors do not match the survey's, and unknown keys in the file
all used to load or build silently and poison (or quietly lose
part of) the survey; they now raise ValueError.

Pure standard library, no dependencies.
"""

import dataclasses
import json

from .beacon import Beacon
from .calibration import calibrate_survey
from .fingerprint import (FingerprintMap, MultiFloorFingerprintMap,
                          _check_beacons, _check_exact_keys,
                          _check_steps,
                          build_fingerprint_map,
                          build_multifloor_fingerprint_map)

FORMAT = "beacon-survey"
FORMAT_VERSION = 1


@dataclasses.dataclass
class Survey:
    """A walked survey: beacons, steps, and the built radio map.

    ``beacons`` is the list of surveyed beacons (with their
    calibration constants); ``steps`` is a list of
    ``{"true": (x, y) [, floor], "rssi": {id: rssi}}`` dicts —
    exactly the shape ``simulate_walk`` returns. ``radio_map`` is
    the fingerprint map built from those steps, or ``None`` when
    the survey was imported without one — ``fingerprint_map()``
    rebuilds it on demand in that case.

    Validated whole at construction (v0.131.0), whichever door
    the survey came through — ``build``, ``from_dict`` or direct
    construction: beacons unique, steps one consistent shape
    hearing only known beacons at finite positions, a stored
    radio map of the matching kind whose beacon ids (per floor)
    are exactly the survey's, and multi-floor steps only on
    floors that have beacons. The steps are copied, so mutating
    the caller's dicts afterwards does not rewrite the survey.
    A map-only survey (no steps) and a steps-only survey (no
    map) are both still valid.
    """

    beacons: list[Beacon]
    steps: list[dict]
    radio_map: FingerprintMap | MultiFloorFingerprintMap | None = None

    def __post_init__(self):
        self.beacons = _check_beacons(self.beacons)
        dimension, checked = _check_steps(
            self.steps, [b.id for b in self.beacons])
        self.steps = [{"true": true, "rssi": rssi}
                      for true, rssi in checked]
        beacon_floors = {b.floor for b in self.beacons}
        if checked and dimension == 3:
            for true, _rssi in checked:
                if true[2] not in beacon_floors:
                    raise ValueError(
                        f"survey step on floor {true[2]}, which "
                        f"has no beacons")
        if self.radio_map is None:
            return
        if isinstance(self.radio_map, MultiFloorFingerprintMap):
            if checked and dimension != 3:
                raise ValueError(
                    "multi-floor radio map with single-floor steps")
            expected = {}
            for beacon in self.beacons:
                expected.setdefault(beacon.floor, set()).add(beacon.id)
            actual = {floor: set(radio_map.beacon_ids)
                      for floor, radio_map
                      in self.radio_map.maps.items()}
            if actual != expected:
                raise ValueError(
                    "radio map floors/beacons do not match the "
                    f"survey beacons: map {actual}, survey {expected}")
        elif isinstance(self.radio_map, FingerprintMap):
            if checked and dimension != 2:
                raise ValueError(
                    "single-floor radio map with multi-floor steps")
            if set(self.radio_map.beacon_ids) != {
                    b.id for b in self.beacons}:
                raise ValueError(
                    "radio map beacons do not match the survey "
                    f"beacons: map {self.radio_map.beacon_ids}, "
                    f"survey {[b.id for b in self.beacons]}")
        else:
            raise ValueError(
                f"radio_map is not a fingerprint map: "
                f"{self.radio_map!r}")

    @classmethod
    def build(cls, beacons: list[Beacon], steps: list[dict]) -> "Survey":
        """Build a survey from beacons and steps, map included.

        Single-floor steps (``"true"`` is ``(x, y)``) build a
        ``FingerprintMap``; multi-floor steps (``(x, y, floor)``)
        build a ``MultiFloorFingerprintMap``. The whole survey
        is validated before the map is built (v0.131.0): a mixed
        walk used to build 3-tuple cells or crash unpacking,
        depending on which shape came first.
        """
        survey = cls(beacons, steps)
        survey.radio_map = survey.fingerprint_map()
        return survey

    def fingerprint_map(self) -> FingerprintMap | MultiFloorFingerprintMap:
        """The survey's radio map, built from the steps if needed.

        Returns the stored map when the survey has one; otherwise
        builds it from the beacons and steps. Raises ValueError
        on an empty survey (no steps to build a map from).
        """
        if self.radio_map is not None:
            return self.radio_map
        if not self.steps:
            raise ValueError(
                "cannot build a fingerprint map from an empty survey")
        if len(self.steps[0]["true"]) == 3:
            return build_multifloor_fingerprint_map(self.beacons,
                                                     self.steps)
        return build_fingerprint_map(self.beacons, self.steps)

    def calibrated_beacons(self) -> list[Beacon]:
        """The beacons with path-loss constants fitted to the survey.

        Single-floor surveys only: calibration fits RSSI against
        2D distance, and a multi-floor survey's cross-floor readings
        (heard through the slab) would corrupt the fit.
        """
        if self.steps and len(self.steps[0]["true"]) == 3:
            raise ValueError(
                "calibration needs a single-floor survey; "
                "multi-floor steps carry a floor in each position")
        return calibrate_survey(self.beacons, self.steps)

    def to_dict(self) -> dict:
        """Serialise the survey to plain JSON-ready data.

        Re-validates first (v0.131.0): the dataclass is mutable,
        and a survey edited into a nan coordinate or an unknown
        beacon after construction used to serialise that garbage
        (``json`` writes bare ``NaN``) instead of failing here.
        """
        survey = Survey(self.beacons, self.steps, self.radio_map)
        radio_map = None
        if survey.radio_map is not None:
            if isinstance(survey.radio_map, MultiFloorFingerprintMap):
                radio_map = {"kind": "multi-floor",
                             "map": survey.radio_map.to_dict()}
            else:
                radio_map = {"kind": "single",
                             "map": survey.radio_map.to_dict()}
        return {
            "format": FORMAT,
            "version": FORMAT_VERSION,
            "beacons": [
                {"id": b.id, "x": b.x, "y": b.y,
                 "rssi_at_1m": b.rssi_at_1m,
                 "path_loss_exponent": b.path_loss_exponent,
                 "floor": b.floor}
                for b in survey.beacons
            ],
            "steps": [
                {"true": list(step["true"]),
                 "rssi": dict(step["rssi"])}
                for step in survey.steps
            ],
            "radio_map": radio_map,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Survey":
        """Rebuild a survey from ``to_dict`` output. Lossless.

        Validated whole (v0.131.0): a bool version loaded as
        version 1, string/nan beacon fields and step readings
        loaded verbatim, duplicate beacons shared an id, unknown
        keys at every level were silently dropped (and lost on
        re-save), and a radio map for different beacons than the
        survey's loaded without a word. ``steps`` and
        ``radio_map`` may still be omitted (map-only and
        steps-only surveys), and a beacon's calibration fields
        keep their defaults when omitted.
        """
        _check_exact_keys(
            data, ("format", "version", "beacons"),
            optional=("steps", "radio_map"), label="survey dict")
        if data["format"] != FORMAT:
            raise ValueError("not a beacon survey file")
        version = data["version"]
        if (not isinstance(version, int) or isinstance(version, bool)
                or version != FORMAT_VERSION):
            raise ValueError(
                f"unsupported survey format version: "
                f"{version!r} (expected {FORMAT_VERSION})")
        raw_beacons = data["beacons"]
        if not isinstance(raw_beacons, (list, tuple)):
            raise ValueError(
                f"survey beacons must be a list: {raw_beacons!r}")
        beacons = []
        for index, entry in enumerate(raw_beacons):
            _check_exact_keys(
                entry, ("id", "x", "y"),
                optional=("rssi_at_1m", "path_loss_exponent", "floor"),
                label=f"survey beacon {index}")
            beacons.append(Beacon(
                entry["id"], entry["x"], entry["y"],
                rssi_at_1m=entry.get("rssi_at_1m", -59.0),
                path_loss_exponent=entry.get("path_loss_exponent", 2.0),
                floor=entry.get("floor", 0)))
        steps = data.get("steps", [])
        radio_map = None
        raw_map = data.get("radio_map")
        if raw_map is not None:
            _check_exact_keys(raw_map, ("kind", "map"),
                              label="survey radio_map")
            if raw_map["kind"] == "multi-floor":
                radio_map = MultiFloorFingerprintMap.from_dict(
                    raw_map["map"])
            elif raw_map["kind"] == "single":
                radio_map = FingerprintMap.from_dict(raw_map["map"])
            else:
                raise ValueError(
                    f"unknown radio map kind: {raw_map['kind']!r}")
        return cls(beacons, steps, radio_map)

    def save(self, path: str) -> None:
        """Write the survey to ``path`` as JSON."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2,
                      allow_nan=False)
            handle.write("\n")

    @classmethod
    def load(cls, path: str) -> "Survey":
        """Read a survey back from a file written by ``save``."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
