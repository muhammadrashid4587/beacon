"""Battery degradation: a beacon's RSSI as its battery drains.

A BLE beacon does not die all at once. As its cell drains, its
transmit power sags — the signal gets weaker — and the readings
get noisier, until the cell can no longer power the radio at all
and the beacon goes dark. That slow decline poisons positioning
long before the beacon disappears: the engine trusts the
path-loss model, so a beacon reading weaker than its calibration
says looks farther away than it is, and the estimate is pulled
towards it.

``BatteryModel`` describes one beacon's decline:

- ``initial`` is the charge when the simulation starts, as a
  fraction of full (1.0 is a fresh cell).
- ``drain_rate_per_hour`` is the fraction of a full charge the
  beacon burns per hour — a beacon that lasts a year on a coin
  cell drains at about 0.0001 per hour; a beacon with a day left
  drains at about 0.04. The drain is linear in time, which is
  close enough for a coin cell over the short window a walk
  covers.
- ``cutoff`` is the level at or below which the beacon goes
  dark (0.05 by default — the radio browns out before the cell
  is truly empty).
- ``max_rssi_loss_db`` is how much weaker the beacon reads at
  an empty cell than at a full one (6 dB by default — the
  beacon looks about twice as far away). The loss grows with
  the square of the charge used, so a half-drained beacon loses
  only a quarter of it and the decline accelerates near the end,
  the way a lithium cell's voltage holds up and then falls off
  a cliff.
- ``max_extra_noise_db`` is how much extra RSSI noise (standard
  deviation) an empty cell adds on top of the simulator's base
  noise (3 dB by default — a dying radio is a noisy radio). The
  extra noise grows linearly with the charge used.

``BatteryTelemetry`` is what a beacon *reports* about that charge
— many BLE beacons broadcast a battery percentage (or a supply
voltage a gateway converts to one) in their advertisement. A
report is not the true level: it is estimated from a loaded cell
voltage, so it carries noise, it is quantised to whole percent,
and some advertisements are simply missed. The drift classifier
reads reports, never the true level, so the measurement has to
model the reporting error or it would credit the classifier with
ground truth no deployment has.

Pure standard library, no dependencies.
"""

import math
from dataclasses import dataclass
import random

from .rssi import _finite_float


@dataclass(frozen=True)
class BatteryModel:
    """How one beacon's battery drains, and what that does to RSSI.

    ``level_at(elapsed_s)`` is the remaining charge after that
    many seconds, ``rssi_loss_db(level)`` is how many dB weaker
    the beacon reads at that level, ``extra_noise_db(level)`` is
    the extra RSSI noise it adds, and ``is_dark(level)`` says
    whether the beacon has gone quiet. ``apply`` does all of it
    to one reading: it returns None when the beacon is dark, and
    the degraded RSSI otherwise.

    Re-audited in v0.170.0 — a huge-int field is a ValueError,
    not OverflowError, and the numbers normalise to float (see
    ``__post_init__``). Re-audited again in v0.178.0: every
    field already normalises to a plain ``float`` through
    ``_finite_float``, so a numeric subclass is read by its
    carried value.
    """

    initial: float = 1.0
    drain_rate_per_hour: float = 0.05
    cutoff: float = 0.05
    max_rssi_loss_db: float = 6.0
    max_extra_noise_db: float = 3.0

    def __post_init__(self) -> None:
        # Every field a finite number first (v0.132.0, the
        # health/simulator input audit): a bool initial/cutoff
        # silently meant a full/empty cell and a string field
        # crashed with TypeError in the comparisons below, while
        # the simulator took the model on trust.
        # Re-audited in v0.170.0, following the
        # FingerprintMap/MultiFloorFingerprintMap audit
        # (v0.169.0): the type/finiteness pass already ran whole
        # before any range, but it called math.isfinite directly,
        # so a field too large to convert (10**400) crashed with
        # OverflowError instead of raising ValueError, and the
        # numbers did not normalise, so a hand-built model
        # carried ints where the defaults (and every caller
        # passing floats) carry floats. _finite_float rejects
        # the huge int as a ValueError and returns a float.
        values = {}
        for label, value in (
                ("initial", self.initial),
                ("drain_rate_per_hour", self.drain_rate_per_hour),
                ("cutoff", self.cutoff),
                ("max_rssi_loss_db", self.max_rssi_loss_db),
                ("max_extra_noise_db", self.max_extra_noise_db)):
            values[label] = _finite_float(value, label)
        # Then the ranges and the cutoff/initial relation.
        if not 0.0 < values["initial"] <= 1.0:
            raise ValueError(
                f"initial must be in (0, 1]: got {self.initial!r}")
        if values["drain_rate_per_hour"] < 0:
            raise ValueError(
                "drain_rate_per_hour must be finite and not "
                f"negative: got {self.drain_rate_per_hour!r}")
        if not 0.0 <= values["cutoff"] < values["initial"]:
            raise ValueError(
                f"cutoff must be in [0, initial): got {self.cutoff!r}")
        if values["max_rssi_loss_db"] < 0:
            raise ValueError(
                "max_rssi_loss_db must be finite and not "
                f"negative: got {self.max_rssi_loss_db!r}")
        if values["max_extra_noise_db"] < 0:
            raise ValueError(
                "max_extra_noise_db must be finite and not "
                f"negative: got {self.max_extra_noise_db!r}")
        for label, value in values.items():
            object.__setattr__(self, label, value)

    def level_at(self, elapsed_s: float) -> float:
        """Remaining charge after ``elapsed_s`` seconds, 0 to 1.

        Linear drain, floored at zero — a dead cell stays dead,
        it does not go negative.
        """
        if elapsed_s < 0:
            raise ValueError(
                f"elapsed_s must not be negative: got {elapsed_s}")
        return max(0.0, self.initial
                   - self.drain_rate_per_hour * elapsed_s / 3600.0)

    def rssi_loss_db(self, level: float) -> float:
        """How many dB weaker the beacon reads at ``level``.

        Zero on a full cell, ``max_rssi_loss_db`` on an empty
        one, growing with the square of the charge used — the
        decline stays mild while the cell has charge left and
        accelerates near the end.
        """
        used = 1.0 - level
        return self.max_rssi_loss_db * used * used

    def extra_noise_db(self, level: float) -> float:
        """Extra RSSI noise (stddev, dB) at ``level``.

        Zero on a full cell, ``max_extra_noise_db`` on an empty
        one, growing linearly with the charge used.
        """
        return self.max_extra_noise_db * (1.0 - level)

    def is_dark(self, level: float) -> bool:
        """Has the beacon gone quiet at ``level``?"""
        return level <= self.cutoff

    def apply(self, rssi: float, level: float,
              rng: random.Random, base_noise_db: float = 0.0) -> float | None:
        """Degrade one RSSI reading for a beacon at ``level``.

        Returns None when the beacon is dark at this level — a
        dead beacon is not heard at all. Otherwise returns the
        reading with the battery loss applied and the extra
        noise added on top of ``base_noise_db`` (the simulator's
        own noise): one Gaussian draw with the combined
        standard deviation, so the noise stays a single draw
        rather than two stacked ones.
        """
        if self.is_dark(level):
            return None
        degraded = rssi - self.rssi_loss_db(level)
        noise = base_noise_db + self.extra_noise_db(level)
        if noise:
            degraded += rng.gauss(0.0, noise)
        return degraded


@dataclass(frozen=True)
class BatteryTelemetry:
    """How a beacon reports its charge: noisy, quantised, lossy.

    ``noise`` is the standard deviation of the reporting error as
    a fraction of full charge (0.02 — two percentage points — by
    default, a voltage-derived estimate under varying load).
    ``quantum`` is the reporting resolution (0.01, whole percent).
    ``dropout`` is the probability a given report is missed
    entirely. ``report(level, rng)`` returns the reported level
    in [0, 1], or None when the report is dropped. A constant
    reporting bias is deliberately not a parameter: it cancels
    in any start-versus-end comparison, which is the only way
    the classifier reads telemetry. A bias that *drifts* over
    the walk does not cancel, and no parameter here pretends
    otherwise — that failure is measured in the README notes,
    not modelled away.

    Re-audited in v0.171.0 — the numbers normalise to float
    (see ``__post_init__``). Re-audited again in v0.179.0:
    every field already normalises to a plain ``float``
    through ``_finite_float``, so a numeric subclass is read
    by its carried value.
    """

    noise: float = 0.02
    quantum: float = 0.01
    dropout: float = 0.0

    def __post_init__(self) -> None:
        # Every field a finite number first, whole, before any
        # range check (v0.152.0, the BatteryTelemetry constructor
        # audit; Beacon was audited in v0.131.0 and BatteryModel
        # in v0.132.0, but this constructor was missed): a nan
        # noise/quantum passed the comparisons below and crashed
        # report() converting nan to int, an inf quantum silently
        # reported 0.0 for every level, a bool noise/quantum read
        # as 1.0, a string crashed with TypeError, and an int too
        # large to convert crashed report() with OverflowError.
        # Re-audited in v0.171.0, following the
        # BatteryModel/ForecastCheck audit (v0.170.0): the
        # type/finiteness pass already ran whole before any
        # range, but the numbers did not normalise, so a
        # hand-built telemetry carried ints where the defaults
        # carry floats. Re-audited again in v0.179.0: those
        # floats are plain (``_finite_float`` reads the carried
        # value), so a numeric subclass cannot smuggle a
        # different noise/quantum/dropout past the ranges.
        noise = _finite_float(self.noise, "noise")
        quantum = _finite_float(self.quantum, "quantum")
        dropout = _finite_float(self.dropout, "dropout")
        if noise < 0:
            raise ValueError(
                f"noise must not be negative: got {self.noise!r}")
        if quantum <= 0:
            raise ValueError(
                f"quantum must be positive: got {self.quantum!r}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in [0, 1): got {self.dropout!r}")
        object.__setattr__(self, "noise", noise)
        object.__setattr__(self, "quantum", quantum)
        object.__setattr__(self, "dropout", dropout)

    def report(self, level: float,
               rng: random.Random) -> float | None:
        """The reported level for a true ``level``, or None.

        ``level`` is validated before the rng is touched
        (v0.152.0), so a rejected report consumes no randomness:
        a bool level used to report a full cell, and a string or
        None crashed with TypeError. The quantisation no longer
        overflows on extreme finite parameters either — a huge
        noise draw or a subnormal quantum used to crash with
        OverflowError converting an inf ratio to int; both now
        give the clamped report they represent.
        """
        level = _finite_float(level, "level")
        if not 0.0 <= level <= 1.0:
            raise ValueError(
                f"level must be in [0, 1]: got {level!r}")
        if self.dropout and rng.random() < self.dropout:
            return None
        reported = level
        if self.noise:
            # A finite but huge noise can overflow the draw to
            # +/-inf; its sign is all the clamp below needs.
            reported += rng.gauss(0.0, float(self.noise))
        if reported <= 0.0:
            # Quantising a non-positive level can only give a
            # non-positive multiple of the quantum, clamped to 0
            # (and -inf must not reach round()).
            return 0.0
        if math.isinf(reported):
            return 1.0
        quantum = float(self.quantum)
        ratio = reported / quantum
        if math.isinf(ratio):
            # The quantum is so far below the level that
            # quantisation moves it by less than the quantum
            # itself — below float resolution here — so the
            # level, clamped, is the report.
            return min(1.0, reported)
        if ratio > 2.0 ** 53:
            # Past 2**53 the ratio is already an integer float;
            # round() would build a huge int whose product with
            # the quantum overflows converting back, while the
            # float product is the quantised level.
            return min(1.0, max(0.0, ratio * quantum))
        reported = round(ratio) * quantum
        return min(1.0, max(0.0, reported))
