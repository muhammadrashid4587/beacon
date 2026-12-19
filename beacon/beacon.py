"""Fixed BLE beacons with known positions.

A beacon is a fixed transmitter mounted at a known (x, y) position in
the building, in metres. ``rssi_at_1m`` is the received signal strength
a device would observe 1 metre away from this beacon, in dBm. It is a
calibration constant: measure it once per beacon model in the real
space, or use the default (-59 dBm, a typical BLE value) for the
simulator.

``floor`` is the floor the beacon is mounted on (0 is the ground
floor). Beacons on different floors share the same (x, y) plane in
the building's coordinate system; the engine uses ``floor`` to work
out which floor a device is on before localising within it.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Beacon:
    """A fixed BLE beacon at a known position.

    Validated at construction (v0.131.0, the survey/map-building
    audit): a nan position or calibration constant used to be
    accepted here and then poisoned every map, calibration fit
    and survey file built from the beacon, a bool floor silently
    meant floor 1, and a string coordinate crashed far from the
    mistake. The id must be a non-empty string, the position and
    ``rssi_at_1m`` finite numbers, the path-loss exponent a
    finite positive number, and ``floor`` an int. Re-audited in
    v0.165.0 — whole input first, numbers normalise to float
    (see ``__post_init__``).
    """

    id: str
    x: float
    y: float
    rssi_at_1m: float = -59.0
    path_loss_exponent: float = 2.0
    floor: int = 0

    def __post_init__(self):
        # Re-audited in v0.165.0, following the
        # LayoutScore/PlacementAdvice audit (v0.164.0): every
        # field's type and finiteness is checked before the
        # id's emptiness or the exponent's positivity, so the
        # error names the field that is actually bad (an empty
        # id beside a nan x names the x; a negative exponent
        # beside a string floor names the floor), a value too
        # large to convert (10**400) is a ValueError rather
        # than the OverflowError math.isfinite raised, and the
        # numbers normalise to float instead of ints riding in
        # where the survey/map loaders emit floats.
        if not isinstance(self.id, str):
            raise ValueError(
                f"beacon id must be a non-empty string: {self.id!r}")
        numbers = {}
        for label, value in (("x", self.x), ("y", self.y),
                             ("rssi_at_1m", self.rssi_at_1m),
                             ("path_loss_exponent",
                              self.path_loss_exponent)):
            if (not isinstance(value, (int, float))
                    or isinstance(value, bool)):
                raise ValueError(
                    f"beacon {self.id!r} {label} must be a finite "
                    f"number: got {value!r}")
            try:
                finite = math.isfinite(value)
            except OverflowError:  # an int too large to convert
                finite = False
            if not finite:
                raise ValueError(
                    f"beacon {self.id!r} {label} must be a finite "
                    f"number: got {value!r}")
            numbers[label] = float(value)
        if not isinstance(self.floor, int) or isinstance(
                self.floor, bool):
            raise ValueError(
                f"beacon {self.id!r} floor must be an int: "
                f"got {self.floor!r}")
        # Then the id's emptiness and the exponent's sign.
        if not self.id:
            raise ValueError(
                f"beacon id must be a non-empty string: {self.id!r}")
        if numbers["path_loss_exponent"] <= 0.0:
            raise ValueError(
                f"beacon {self.id!r} path_loss_exponent must be "
                f"positive: got {self.path_loss_exponent!r}")
        for label, value in numbers.items():
            object.__setattr__(self, label, value)

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)
