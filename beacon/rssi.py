"""Log-distance path-loss model: RSSI <-> distance.

Model (the standard indoor log-distance model):

    RSSI(d) = rssi_at_1m - 10 * n * log10(d)

where ``n`` is the path-loss exponent (2.0 is free space; indoor
spaces with walls and people are usually 2.0-4.0) and ``rssi_at_1m``
is the beacon's calibrated RSSI at 1 metre. The inverse converts an
observed RSSI back into an estimated distance.

The model is only as good as its calibration: ``n`` and
``rssi_at_1m`` must be fitted to the real space. The simulator uses
n = 2.0 and rssi_at_1m = -59 dBm as defaults.
"""

import math
from collections.abc import Mapping

MIN_DISTANCE_M = 0.1


def distance_to_rssi(distance_m: float, rssi_at_1m: float = -59.0,
                     path_loss_exponent: float = 2.0) -> float:
    """Expected RSSI (dBm) observed at ``distance_m`` from a beacon."""
    if distance_m <= 0:
        raise ValueError("distance must be positive")
    d = max(distance_m, MIN_DISTANCE_M)
    return rssi_at_1m - 10.0 * path_loss_exponent * math.log10(d)


def rssi_to_distance(rssi_dbm: float, rssi_at_1m: float = -59.0,
                     path_loss_exponent: float = 2.0) -> float:
    """Estimated distance (m) from an observed RSSI (dBm)."""
    if path_loss_exponent <= 0:
        raise ValueError("path_loss_exponent must be positive")
    return 10.0 ** ((rssi_at_1m - rssi_dbm) / (10.0 * path_loss_exponent))


def _check_finite_number(value, label: str) -> None:
    """One library input number, checked before any state moves.

    A bool is not a reading (``True`` used to feed as 1.0 dBm /
    t=1, and estimate as a 1 dBm observation), a string is not
    coerced, and a non-finite value is rejected here rather than
    downstream: ``nan`` compares False to everything, so it used
    to pass the backwards-timestamp check, sit in the merged
    readings, and poison every later estimate instead of failing
    the reading that carried it (v0.129.0, ``feed()``; v0.130.0,
    the one-shot ``estimate``/``locate`` family)."""
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)):
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")


def _check_rssi(rssi, known, *, label: str = "rssi",
                reject_unknown: bool = False) -> None:
    """Validate an RSSI mapping whole, against the known ids.

    The mapping itself must be a mapping (``feed(None, t)`` used
    to crash with AttributeError after the timestamp had already
    advanced the track; ``estimate(None)`` crashed with
    TypeError) and a known beacon's reading must be a finite
    number. Unknown ids follow the surface's convention: the
    streaming ``feed()`` methods ignore them, values and all,
    while the one-shot ``estimate``/``locate`` methods have
    always raised on them, so they pass ``reject_unknown`` and
    keep raising — now before any of the reading is used."""
    if not isinstance(rssi, Mapping):
        raise ValueError(
            f"{label} must be a mapping of beacon id to RSSI: "
            f"got {rssi!r}")
    for beacon_id, value in rssi.items():
        if beacon_id not in known:
            if reject_unknown:
                raise ValueError(
                    f"unknown beacon id: {beacon_id!r}")
            continue
        _check_finite_number(
            value, f"rssi for beacon {beacon_id!r}")
