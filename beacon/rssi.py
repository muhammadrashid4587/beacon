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


# --- distance_to_rssi / rssi_to_distance input audit (v0.150.0) --
# trilaterate was audited in v0.149.0, but the model feeding it
# still took its inputs on trust: a bool distance/RSSI/exponent
# read as 1, a string/None crashed with TypeError, nan/inf
# inputs returned nan/inf/0.0, an int too large to convert
# crashed rssi_to_distance with OverflowError, and
# distance_to_rssi accepted a zero or negative exponent (a flat
# or inverted model) that rssi_to_distance and Beacon both
# reject. Extreme finite inputs also overflowed the naive
# arithmetic: distance 1 m with a huge exponent returned nan
# (inf * log10(1)), a huge RSSI gap over a huge exponent
# returned nan (inf / inf) though the distance is ~1.58 m, and
# a genuinely unrepresentable result raised OverflowError or
# returned inf. All three inputs are now validated whole first
# and raise ValueError, the exponent must be positive in both
# directions, and the arithmetic runs scaled by powers of two
# so representable extremes give their value while
# unrepresentable ones raise ValueError.


def _finite_float(value, label: str) -> float:
    """One finite number, returned as a plain float. A bool is
    not a number here, and an int too large to convert is
    rejected rather than crashing with OverflowError.

    The conversion bypasses subclass overrides (re-audited in
    v0.172.0): a float subclass whose ``__float__`` returns nan
    used to pass the finiteness check on its real value and
    then store the nan ``float(value)`` handed back, and an
    int subclass could likewise report a different number
    than the one it carries. ``float.__float__`` /
    ``int.__int__`` read the carried value, so what is checked
    is what is stored."""
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)):
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    try:
        plain = (float.__float__(value)
                 if isinstance(value, float)
                 else float(int.__int__(value)))
    except OverflowError:  # an int too large to convert
        plain = math.inf
    if not math.isfinite(plain):
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    return plain


def _plain_str(value: str) -> str:
    """A string field's carried text, as a plain ``str``.

    Bypasses subclass overrides (v0.172.0): a ``str`` subclass
    can lie about its truthiness, so an empty id whose
    ``__bool__`` returns True used to construct, and one whose
    ``__bool__`` returns False was rejected though non-empty.
    Slicing through ``str.__getitem__`` hands back the actual
    characters as a plain ``str``, so emptiness, equality and
    hashing all read the text that is really there."""
    return str.__getitem__(value, slice(None))


def _check_model_inputs(first, first_label, rssi_at_1m,
                        path_loss_exponent):
    """All three inputs whole, before any arithmetic: finite
    numbers first (so a bad calibration constant is named even
    beside a non-positive distance), then the exponent's sign,
    which both directions require positive."""
    first = _finite_float(first, first_label)
    rssi_at_1m = _finite_float(rssi_at_1m, "rssi_at_1m")
    path_loss_exponent = _finite_float(
        path_loss_exponent, "path_loss_exponent")
    if path_loss_exponent <= 0.0:
        raise ValueError(
            f"path_loss_exponent must be positive: "
            f"got {path_loss_exponent!r}")
    return first, rssi_at_1m, path_loss_exponent


def distance_to_rssi(distance_m: float, rssi_at_1m: float = -59.0,
                     path_loss_exponent: float = 2.0) -> float:
    """Expected RSSI (dBm) observed at ``distance_m`` from a beacon.

    All three inputs are validated whole first (v0.150.0):
    finite numbers (no bool/string/nan/inf/huge int), a positive
    distance and a positive exponent, else ``ValueError``.
    Distances below ``MIN_DISTANCE_M`` clamp to it, as before.
    The subtraction runs scaled, so a huge exponent at 1 m
    still returns ``rssi_at_1m`` and a representable extreme
    returns its value; an unrepresentable one raises
    ``ValueError`` instead of returning inf/nan.
    """
    distance_m, rssi_at_1m, path_loss_exponent = _check_model_inputs(
        distance_m, "distance_m", rssi_at_1m, path_loss_exponent)
    if distance_m <= 0.0:
        raise ValueError(
            f"distance must be positive: got {distance_m!r}")
    # 10*log10(d) first: it lies in [-10, 3083] for a clamped
    # finite distance, so only the product with the exponent
    # can overflow, and at d == 1 it is exactly 0 whatever the
    # exponent (the naive 10*n*log10(d) gave inf*0 = nan).
    slope = 10.0 * math.log10(max(distance_m, MIN_DISTANCE_M))
    if slope == 0.0:
        return rssi_at_1m
    # result = rssi_at_1m - slope * n, scaled by the larger
    # magnitude so a product past the float range can still
    # cancel against a huge rssi_at_1m.
    m_rssi, e_rssi = math.frexp(rssi_at_1m)
    m_slope, e_slope = math.frexp(slope)
    m_n, e_n = math.frexp(path_loss_exponent)
    m_term, e_term = m_slope * m_n, e_slope + e_n
    scale = max(e_rssi, e_term)
    scaled = (math.ldexp(m_rssi, e_rssi - scale)
              - math.ldexp(m_term, e_term - scale))
    try:
        result = math.ldexp(scaled, scale)
    except OverflowError:
        raise ValueError(
            "distance_to_rssi result is not representable: "
            f"distance_m={distance_m!r}, "
            f"rssi_at_1m={rssi_at_1m!r}, "
            f"path_loss_exponent={path_loss_exponent!r}") from None
    if not math.isfinite(result):
        raise ValueError(
            "distance_to_rssi result is not representable: "
            f"distance_m={distance_m!r}, "
            f"rssi_at_1m={rssi_at_1m!r}, "
            f"path_loss_exponent={path_loss_exponent!r}")
    return result


def rssi_to_distance(rssi_dbm: float, rssi_at_1m: float = -59.0,
                     path_loss_exponent: float = 2.0) -> float:
    """Estimated distance (m) from an observed RSSI (dBm).

    All three inputs are validated whole first (v0.150.0):
    finite numbers (no bool/string/nan/inf/huge int) and a
    positive exponent, else ``ValueError``. The exponent of
    ten runs scaled, so a huge RSSI gap over a huge exponent
    gives its representable distance instead of nan, and a
    distance past the float range raises ``ValueError``
    instead of ``OverflowError``; one below the smallest
    subnormal still underflows to 0.0.
    """
    rssi_dbm, rssi_at_1m, path_loss_exponent = _check_model_inputs(
        rssi_dbm, "rssi_dbm", rssi_at_1m, path_loss_exponent)
    # gap = rssi_at_1m - rssi_dbm, scaled: the naive difference
    # of opposite huge values overflows to inf even when the
    # exponent of ten it feeds is small.
    m_at, e_at = math.frexp(rssi_at_1m)
    m_rssi, e_rssi = math.frexp(rssi_dbm)
    scale = max(e_at, e_rssi)
    m_gap = (math.ldexp(m_at, e_at - scale)
             - math.ldexp(m_rssi, e_rssi - scale))
    if m_gap == 0.0:
        return 1.0
    m_n, e_n = math.frexp(path_loss_exponent)
    try:
        exponent = math.ldexp(m_gap / (10.0 * m_n), scale - e_n)
    except OverflowError:
        # The exponent of ten itself is past the float range:
        # positive means an unrepresentable distance, negative
        # one that underflows to zero.
        if m_gap > 0.0:
            raise ValueError(
                "rssi_to_distance result is not representable: "
                f"rssi_dbm={rssi_dbm!r}, "
                f"rssi_at_1m={rssi_at_1m!r}, "
                f"path_loss_exponent={path_loss_exponent!r}"
            ) from None
        return 0.0
    try:
        return 10.0 ** exponent
    except OverflowError:
        raise ValueError(
            "rssi_to_distance result is not representable: "
            f"rssi_dbm={rssi_dbm!r}, "
            f"rssi_at_1m={rssi_at_1m!r}, "
            f"path_loss_exponent={path_loss_exponent!r}") from None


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
            or isinstance(value, bool)):
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:  # an int too large to convert
        finite = False
    if not finite:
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
