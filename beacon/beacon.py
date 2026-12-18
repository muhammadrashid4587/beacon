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
    finite positive number, and ``floor`` an int.
    """

    id: str
    x: float
    y: float
    rssi_at_1m: float = -59.0
    path_loss_exponent: float = 2.0
    floor: int = 0

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(
                f"beacon id must be a non-empty string: {self.id!r}")
        for label, value in (("x", self.x), ("y", self.y),
                             ("rssi_at_1m", self.rssi_at_1m),
                             ("path_loss_exponent",
                              self.path_loss_exponent)):
            if (not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)):
                raise ValueError(
                    f"beacon {self.id!r} {label} must be a finite "
                    f"number: got {value!r}")
        if self.path_loss_exponent <= 0:
            raise ValueError(
                f"beacon {self.id!r} path_loss_exponent must be "
                f"positive: got {self.path_loss_exponent!r}")
        if not isinstance(self.floor, int) or isinstance(
                self.floor, bool):
            raise ValueError(
                f"beacon {self.id!r} floor must be an int: "
                f"got {self.floor!r}")

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)
