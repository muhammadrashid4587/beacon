"""Live calibration-drift alarm and drift classification.

``assess_beacon_health`` is a one-shot check over a finished survey:
walk the ward, then find out a beacon drifted. A ward that is already
running cannot afford to wait for the next re-walk — a beacon whose
transmit power changed, that was moved, or that something is
shielding poisons every estimate it feeds from the moment it goes
bad. This module watches the live stream instead: feed it each
observation as it arrives, together with the device's position (from
a reference tag, a known waypoint, or any ground truth the deployment
has), and it keeps a rolling window of RSSI residuals per beacon —
``observed - predicted`` under that beacon's calibrated constants —
and raises an alarm when a beacon's rolling mean residual crosses
the drift threshold, the same 5 dB default the survey check uses.

An alarm clears on its own when the rolling mean comes back inside
the threshold, so a beacon that recovers (a trolley moved away, a
door closed) stops alarming without anyone resetting the monitor.
A single bad reading never alarms: a beacon needs ``min_samples``
readings in its window before it can alarm, so noise spikes pass
unnoticed and only a sustained shift trips it.

Typical use: run the monitor alongside the engine, feeding it the
same observations plus a position. In a deployment the position
would come from a reference tag at a known spot; in tests the
simulator's true path plays that role:

    from beacon import DriftMonitor
    from beacon.simulate import rectangular_walk, simulate_walk

    monitor = DriftMonitor(beacons)
    for step in simulate_walk(rectangular_walk(20, 12, 10), beacons,
                              noise_db=2.0, seed=7):
        monitor.feed(step)
    monitor.alarms()   # [] while every beacon matches its calibration

An alarm says *that* a beacon drifted, not *why*. The cause matters
for what happens next — a dying battery means send someone with a
replacement cell, a moved beacon means re-survey its position, a
noisy beacon means check the radio — and the three leave different
signatures in the residuals, so ``classify`` names the cause:

- **battery-sag**: the beacon reads weaker over time at the *same*
  spot. ``BatteryModel`` loses RSSI with the square of the charge
  used and adds noise as the cell drains, so a sagging beacon's
  residual falls steadily while the device revisits the same
  positions. The test is the revisit delta: pair each recent
  reading with the closest earlier reading at (nearly) the same
  position, at least ``revisit_gap`` readings earlier, and ask
  whether the residual at that spot has fallen — a move cannot
  change what a beacon reads like at a fixed spot, a draining
  battery can. The beacon must also read weaker overall (mean
  residual below -1.5 dB); a sag only ever weakens. And the level
  must actually have fallen across the walk — the mean of the last
  quarter of the floor's long history at least 1.0 dB below the
  mean of the first quarter, at least 1.5 standard errors from
  zero. The revisit delta alone can be faked by a noise excursion
  in the tail of the walk: a steady offset whose last readings
  happen to run low reads as a decline at revisited spots even
  though its level never moved. A sag is a process, an offset is
  a level, and the drop is the test that tells them apart.
- **moved**: the residual is stable at the same spot (the revisit
  delta is near zero) but wrong by a position-dependent amount —
  the beacon reads louder near its new home and quieter far from
  it, so the window's residuals spread out (std above 2.5 dB)
  around a shifted mean (beyond 1.5 dB). "Stable" knows how noisy
  the pairs are: the delta must sit within 1.0 dB of zero, or
  within 1.5 standard errors of it, whichever is looser — and the
  standard error is the honest one, the larger of the scatter's
  own error and the count-based one, because on a dense single
  loop the five pairs share one earlier reading and their scatter
  reports about 0.8 dB while the mean actually varies by about
  2.3 dB across seeds (see _revisit_stable). A beacon moved
  *towards* the walked area reads louder on average, which is what
  the no-revisit fallback looks for; a beacon moved away reads like
  a steady offset and is honestly called ``uncertain`` there. The
  spread in a short window is a noisy estimate — a move whose
  spread lands just under the gate is not a sharper threshold
  away from being caught, it is more history away — so when the
  short window's spread misses the gate, the classifier consults
  the longer history too: the same spread and mean gates, the
  same stable-revisit requirement, over the long window's
  readings, where the spread estimate has settled. A spread just
  under the gate still counts when it is real excess over the
  noise (the 1.5-SE test) and the residuals carry a position
  pattern — a plane fit of the residual on (x, y) over the long
  history explaining at least 0.08 of the variance — because a
  move's spread is geometry, a pattern in position, while a
  steady offset's spread is pure noise. The same
  noise cuts the other way: a steady offset's short window can
  fluke *above* the gate — on the tripled two-floor walk its
  spread is 2.70 dB on seed 1 — so when a longer history exists
  the short-window call also needs it to agree that the spread is
  real: the long window's spread must clear the expected noise by
  at least 1.5 standard errors, the same convention as the sag
  gates. A moved beacon's spread survives the longer history; a
  noise fluke settles to the noise level and the verdict falls
  through to ``uncertain`` instead. The same guard applies to the
  no-revisit fallback: a steady positive offset's short window can
  fluke above the moved gate on a single pass too (2.58 dB on seed
  31, where its 40-reading history spreads only 2.23 dB), so the
  fallback call needs the longer history to agree as well.
- **noisy**: the residual spread is more than twice the expected
  RSSI noise (``noise_db``, 2 dB by default, so above 4 dB) with
  no coherent time trend — the beacon is still roughly calibrated
  on average, but its readings have gone unreliable. The spread
  is the detrended one: the residual after removing its position
  pattern (a quadratic fit on (x, y) over the window). Through
  the live track the consensus reference's own position error
  varies smoothly along the walk and writes a pattern into the
  excluded beacon's residual, so the raw spread reads past the
  gate on a steady offset; the detrended spread is the beacon's
  own white noise, and a genuinely noisy beacon's stays past the
  gate because its extra noise is white and no pattern fit
  removes it. A moved beacon's pattern is removed from this
  statistic too, but the moved verdict does not depend on it:
  the moved checks read the raw spread, and the long-history
  one runs before the noisy check.
- **uncertain**: the beacon is off calibration — its mean residual
  is beyond the alarm threshold, or more than three standard
  errors from zero (and at least 1.5 dB) — but no signature fits.
  A steady offset is the classic case: a beacon whose battery
  sagged and then stabilised looks exactly like a beacon that was
  miscalibrated, and no statistic in the window can tell them
  apart. The classifier says so instead of guessing. And the
  decline must be there late as well as on average: a sag's loss
  grows with the square of the charge used, so the last third of
  the walk reads much weaker than the middle third, while a noise
  excursion that dips early and flattens — or a cliff in one
  interval only — shows no late decline at all, even when it
  clears the revisit-delta and drop gates. That late-decline gate
  is magnitude-only (the last third at least 1.0 dB below the
  middle third): the late interval's noise is inflated by the
  dying battery's own extra noise, so a significance test there
  would punish the sag for its own symptom.
- **healthy**: nothing is off — the mean residual is inside noise
  and no signature fires.

The revisit test is what separates a sag from a move: within a
single pass, time and position are confounded (the device walks
from one side of the ward to the other as the battery drains), so
a declining residual could be either. Walk the loop twice and the
two come apart — the same spot, an hour later, reads weaker only
if the battery is draining. Without revisits the classifier falls
back to the trend over the longer history (a strong monotonic
decline, or a second half of the history much weaker than the
first), which catches a fast sag about half the time on a single
pass (50/100 seeds) but cannot rule a move out; the verdict's
reason says which evidence was used. The trend used to be read
from the 20-reading window as well, but a noise fluke in the
tail can clear the window's trend while the 40-reading history
stays flat, so the window's trend on its own is not evidence of
a process — the fallback reads the longer history alone now
(see the v0.71.0 notes at the end). The fallback
needs the level to have fallen across the walk too — the same
-1.0 dB, 1.5-standard-error drop gate as the revisit path —
since a steady offset's within-window slope can fluke below the
trend gate on a single pass while its level stays flat.

On a multi-floor walk the rolling window is per floor, not one
window per beacon: the classifier's evidence is the window, and a
single window spanning both floors mixes the beacon's own-floor
readings — where a move's position-dependent signature lives —
with cross-floor readings, where the slab compresses it, so the
verdict follows whichever floor the window happens to cover
instead of the beacon. Each beacon keeps one rolling window per
floor it was heard on, and ``classify`` — and the alarm — read the
window for the beacon's own floor by default, the floor the beacon
is mounted on, so the verdict always rests on the beacon's own
geometry. ``classify(id, floor=...)`` reads another floor's window
instead, for inspection, and the classification carries the floor
it was taken on. A beacon never heard on its own floor is
``uncertain`` — no readings to classify — not healthy.

The per-floor window has an honest cost for a slow drain: the
own-floor window averages a fresh loop with a drained one, so its
mean never reaches the sag gate, and the walk ends upstairs, so
the window never sees the most-drained readings at all. The fix
is a longer history, not a sharper threshold. Each beacon also
keeps one *long* window per floor — ``long_window`` readings by
default the full history — and the sag check consults it: a
strongly negative revisit delta over the long window, with the
beacon reading weaker overall across that history, is a sag even
when the short window's mean is above the gate. The long window
is consulted for the move too: the same moved gates read off the
longer history when the short window's spread misses them. And
the noisy check runs after both long-history checks, so a proven
decline or a proven move is named for itself first even when the
window spreads wide: a dying battery gets noisier as it drains
and a moved beacon's residuals spread with position, so the
spread is the fault's own noise in both cases. What keeps a
genuinely noisy beacon out of the sag route is its long mean
sitting near zero, not the ordering — and out of the move route,
its long spread sitting past the noisy gate, not the ordering. Fast
detection still rests on the short window: the alarm, the moved
and noisy verdicts, and the fast-sag fallback all read the short
window exactly as before.

Each beacon also keeps its raw RSSI levels — the observed dBm
at each reading, per floor — in a history no restart ever
clears. A residual is the observed level minus the level
predicted at the consensus position, so a reference change
writes a step into every residual that straddles it, which is
why the residual long history restarts: the step reads as a
decline. The cost is the pre-change evidence — a slow sag
whose reference flips mid-walk loses the decline it had
built up, and the guarded routes stay silent until the
post-change history grows past the window. The raw level is
never touched by the reference, so it needs no restart: a
revisit comparison on raw levels, later minus earlier at the
same spot, cancels the path pattern and carries the genuine
decline across the restart. Where the guard is active — a
restarted floor with a short post-restart history — the
classifier reads that raw revisit delta at the same bars as
the residual revisit (-1.0 dB, 1.5 standard errors, five
pairs) and the same mean gate, and calls the sag the
restart cut away. The short window does not block this route:
its evidence is the whole raw history and the post-restart
long-history mean, neither of which the window supplies, so
the route is consulted before the minimum-samples return — a
walk that ends three readings after the flip is still
callable, and no quiet step or steady offset fires on it
there either. The thirteen earlier attempts to recover
it from the residual side all failed — the discarded
segments' slopes, half-slopes, shape, and restart step
cannot separate a step from a ramp once the reference has
moved — and the raw side is what separates them: a step
has almost no revisits to compare on one loop, and on
three its post-restart level does not read weak, so the
mean gate keeps it out, while a genuine decline falls at
the same spot across loops. When neither the monitor's own
radius nor the wider 1.5 m read finds the decline, the same
gate is read a third way: the pairing positions are
recomputed from the *other* beacons' raw levels alone,
leaving the beacon under test out of its own position
estimate, at the monitor's own radius. The live track's
estimates err by metres and include the sagging beacon
itself, so they drift as it drains and keep true revisits
apart; the other beacons do not drain with it, so their
geometry still pairs the same spot across loops. Pairing
by the other beacons' levels without geometry fakes
everywhere, and recomputing with the target included
drifts with the drain — leaving the target out is what
separates them (see the README v0.93.0 notes). When that
read also finds no decline, the gate is read a fourth way
on the same leave-one-out positions run through the
constant-velocity Kalman filter and its Rauch-Tung-Striebel
smoother: the raw leave-one-out positions still err by
metres, and the smoother — which revises each position
with the readings after it, legitimate here because the
whole walk is already recorded — holds more true revisits
inside the radius. The measurement noise is the measured
2 m the smoothing path already uses, not the filter's 1 m
default: at the default the smoothed read fakes on the
pinned quiet step, at the measured noise it fires nowhere
it should not (see the README v0.94.0 notes). When that
read also finds no decline, the gate is read a fifth way
on the same smoothed leave-one-out positions with each
step's measurement noise taken from that step's own
leave-one-out geometry — the RMS sigma of its confidence
ellipse, the per-step noise the smoothing path already
defaults to — so a step the other beacons pin down is
trusted more than one they barely locate, and this read
additionally needs five *distinct* earlier readings among
its pairs: five pairs reusing one earlier reading are one
spot compared five times, not five revisits, and that is
exactly how the geometry weighting fakes on the pinned
quiet step without the distinct count (see the README
v0.95.0 notes). When that read also finds no decline, the
gate is read a sixth way on the scalar smoothed
leave-one-out positions with only the later readings in
the last third of the raw history pairing, at the same
bars, mean gate, and distinct count: a slow drain's loss
grows with the square of the charge used, so its decline
is steepest late and the whole-walk reads dilute it with
the early shallow pairs, while the last third — the same
third the late-decline gate reads — measures it where it
is largest (see the README v0.96.0 notes).

The raw route's mean gate is where the pair evidence runs out:
relaxing it from -1.5 dB to -1.0 dB recovers genuine sags, but
in that band step changes outnumber drains three to one and no
statistic on the pair deltas separates them (see the README
v0.98.0 and v0.99.0 notes). What separates them is evidence the
pairs do not carry — the beacon's own battery telemetry. When
the monitor is fed reported battery levels (``observe_battery``,
or ``battery=`` on the live tracker's feed), it converts the
reported decline into the RSSI loss that decline predicts under
the battery model — the loss grows with the square of the charge
used, so a level falling from 0.40 to 0.27 predicts only about
1.0 dB while the same fall from 1.00 to 0.87 predicts almost
none — and only when that predicted increase reaches 1.5 dB,
the mean gate's own magnitude, does the raw route read its mean
gate at -1.0 dB instead, and open past its restart guard at
all: on a longer walk the post-restart history outgrows the
window and the route used to close however strong the reported
decline was, which is where a slow drain on a long walk was
lost. A step change whose battery drains normally predicts
near-zero loss and opens neither. The pair bars do not move,
and without telemetry nothing changes at all: every pinned
tally stands. Even at -1.0 dB the mean gate is the binding
constraint on most remaining misses — a reference restart
absorbs part of the decline into the mean, so a genuine drain
can sit at -0.3 dB against the current reference while its
raw pairs fall past the bars — so in the band [-1.0, 0.0) dB,
weaker than the reference at all but not past the relaxed
gate, a read may fire when the fall it observes does not
exceed the loss the reports predict: the telemetry accounts
for at least the whole observed decline, which a step the
reports do not explain cannot say (see the README v0.102.0
notes).
Telemetry is read as a start-versus-end comparison (the mean of
the first five reports against the last five), so a constant
reporting bias cancels; a bias that drifts over the walk does
not, and is a measured limit, not a modelled one. What
separates that fake from a genuine drain is a second device
re-walking the ward later (``confirm_battery_sag``): a drain
keeps draining, so the re-walk's reports predict further loss
and its RSSI corroborates, while a step sits at its level and
its reports predict no further loss once the bias stops or
saturates — confirmed, refuted, or honestly inconclusive in
the band between (see the README v0.105.0 notes).

The window is measured in readings by default — the last 20 — so
on a denser walk it covers less ground: 23.2 m at the end of the
default walk, 7.6 m on a doubled loop, 3.8 m on a quadrupled one.
``window_unit="distance"`` sizes it in metres instead — the
readings covering the last ``window_distance_m`` metres of walked
path (24 m by default, the ground the 20-reading window covers) —
so the window covers the same ground however densely the walk is
sampled. The default stays readings: measured on the simulated
walks, a distance window does not repair the moved beacon on a
quadrupled loop (it reads ``moved`` on 35 of 100 seeds
in-sample, 40 out of sample, under every window — the verdict
rides the long-history route and the binding constraint is the
5-pair revisit delta, which no window unit touches) and it costs
slow-sag detection, because the wider window's mean is diluted
by fresher readings (the slow sag falls 82 to 74 on a doubled
loop and 99 to 89 on a quadrupled one, and the quadrupled-loop
alarm with it, 28 to 0). What repairs the move is the gate, not
the window (see the README v0.80.0 notes): the stability gate
knows how noisy five pairs are, so the quadrupled-loop move reads
``moved`` on 85 of 100 seeds in-sample (82 out of sample) under
either window unit — the verdicts are per-seed identical across
units, since the binding constraint was the delta gate, not the
window's spread. A time window is not offered: on
evenly-spaced walks it holds exactly the last 20 readings, so
its tallies are identical to readings, and it would need
timestamps the monitor does not receive. The classification
carries the ground its window covers as ``window_span_m``, so a
verdict says how much ward it rests on — see the README v0.79.0
notes for the full comparison.

Measured behaviour (simulator, 2 dB RSSI noise, two-loop ward
walk, seeds 1, 2, 3, 7, 11 — see the README for the full table):
a slowly draining beacon (0.3 per hour, 120 s steps) is called
battery-sag on 5/5 seeds, a beacon moved 7 m across the ward is
called moved on 5/5 — seed 11 through the longer history, where
its revisit delta settles to -1.00 dB over 41 pairs, inside the
same 1.0 dB gate by 0.004 dB, which is a knife-edge, not a
comfortable margin — a beacon with 5 dB of extra noise is called
noisy on 5/5, and a steady -6 dB offset is called uncertain on
5/5. The offset used to misread as a sag on seed 11, where the
noise itself drifts down over the walk (short-window revisit delta
-1.84 dB); the sag call now also requires the residual level to
have fallen across the walk — the last quarter of the history at
least 1.0 dB below the first, at least 1.5 standard errors from
zero — and the offset's level only falls 0.75 dB, so it stays
uncertain. That margin is thin too (0.25 dB on the magnitude gate,
and the drop's t is -1.46 against a -1.5 gate), and it is reported
as such: a noise excursion that happened to span the whole walk
would still fake a sag. More history was thought to settle it —
a third loop — but measured across seeds 1–100 it does not: the
steady offset reads ``battery-sag`` on 2 of the 100 seeds over
three loops, and a noisy beacon on 6, both from a short-window
decline the long history contradicts only weakly (see the README
v0.68.0 notes). The late-decline gate fixes most of that (see
the README v0.70.0 notes): the decline must also be there in
the late interval — the last third at least 1.0 dB below the
middle third — which a step or a cliff in one interval cannot
fake, so the offset reads ``battery-sag`` on 0 of 100 seeds over
three loops and the noisy beacon on 3, while the slow sag stays
at 98 and the two-loop tallies on seeds 1–100 do not move at
all. Two of the three
noisy seeds that still misread are late cliffs — their
excursion is a late cliff, which a quadratic sag's late
acceleration also produces — and they are repaired by the
early-delta gate (see the README v0.73.0 notes): a sag
declines from the start, so the beacon must read weaker at
revisited spots before the late interval too, and seeds 33
and 97 read stronger early (+0.06 and +0.23 dB over 41
pairs), so the short-window sag call is vetoed and they read
``noisy`` and ``healthy`` instead. The third (seed 12) is repaired by the
spread-growth gate (see the README v0.72.0 notes): its
excursion spans the whole walk, so it clears the delta, mean
and drop gates through the longer history — but its spread
shrinks across the walk (-0.12 dB from the first third to the
last), while a dying battery's spread grows, so the
long-history call is vetoed and it reads ``noisy`` instead.
The last one, out of sample (seed 124), is repaired by the
mid-first spread-growth gate (see the README v0.74.0 notes):
its excursion started early and kept falling, so the
early-delta gate passes it — but its middle third reads much
quieter than its first (-1.40 dB), while a dying battery gets
noisier as it drains, so the short-window call is vetoed and
it reads ``noisy`` instead. The gate is magnitude-only at
-1.0 dB: the weakest true slow sag shrinks only -0.58 dB,
so no true sag is vetoed on either sample, on two loops or
three.
One late cliff remains, unrepaired and unpinned in the
sweeps: on two loops, out of sample, seed 156's noisy beacon
still reads ``battery-sag`` — its mid-first growth is only
-0.09 dB, so the gate passes it, and no statistic on this
evidence separates it from a sag.
the same slow drain is called battery-sag on 2/5 seeds (1 and
11) through the long history — seeds 2, 3 and 7 lack the signal
in the revisit pairs (-0.87, -0.19 and -0.48 dB), so the
classifier stays honest and says healthy rather than inventing
a decline — and with a third loop, a longer history still, it
is called battery-sag on 5/5, and the moved beacon is called
moved on 5/5 too: seed 2's spread is 2.48 dB in the short
window, 0.02 dB under the gate, but 2.57 dB over the long
window's 120 readings, with a stable revisit delta of +0.38 dB
over 81 pairs. At two loops the moved beacon stays moved on
only 3/5 on the two-floor walk — seeds 1 and 2, spreads 2.47
and 2.50 dB — because the short window already holds the whole
per-floor history there, so no longer history exists to consult;
the fix is a third loop, not a sharper threshold. A move under
about 2 m sits at the detection floor at 2 dB noise: on the
canonical seeds it is called healthy or uncertain, but across
seeds 1–100 it reads moved on 27 on two loops and 35 on three
— its position pattern is about the size of the noise, so the
call is still a minority at that distance, which is a limit of
the data, not a bug in the classifier. And the third loop opened
the adjacent misread the other way: at the default 20-reading
window the steady offset reads ``moved`` on seed 1, its short
spread fluking to 2.70 dB, 0.20 dB over the gate, around a
-5.96 dB mean with a stable revisit delta. The moved call now
needs the longer history to agree that the spread is real — the
120-reading history's spread must clear the 2 dB noise by at
least 1.5 standard errors — and the offset's settles to 2.09 dB,
0.70 standard errors above noise, so it reads ``uncertain`` on
5/5 seeds while the moved beacon stays ``moved`` on 5/5 (its
long spread is 2.57 to 2.95 dB, 4.4 to 7.4 standard errors
above noise). A residual-vs-distance correlation was measured
and rejected as the discriminator: the moved beacon reads
louder almost everywhere, since it moved towards the ward
interior, so its correlation with distance is near zero (-0.05
over the long history on seed 1) — the pattern is a localised
dip near the old corner, not a monotone trend — and the
offset's is the same size, so no correlation gate separates
them. What does separate them is the residual's dependence on
position itself: a plane fit on (x, y) explains 0.054 to 0.244
of a 7 m move's residual variance on three loops, against at
most 0.068 for a steady offset, so the long-history moved
check accepts a spread below the 2.5 dB gate when the spread
is real excess over the noise and the plane fit explains at
least 0.08 — the v0.69.0 fix, which rescues the three
spread-gate misses (seeds 64/73/74, long spread 2.42 to 2.47
dB, plane fits 0.107 to 0.191) without moving any other
scenario's hundred-seed tally — the only other tally that
moves is the 1.4 m move's, which the same evidence catches
more often (18 to 27 on two loops, 24 to 35 on three). The margin on the fix is honest but thin:
the offset's long spread clears the noise test by only 0.10 dB
on seed 1, and on two loops seed 3's short spread sits 0.01 dB
under the moved gate with a long spread that would pass the
test, so a slightly unluckier noise draw could still misread
it.
"""

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from .beacon import Beacon
from .filter import MEASURED_MEASUREMENT_NOISE_M, KalmanFilter
from .health import DEFAULT_DRIFT_THRESHOLD_DB
from .rssi import (_check_finite_number, _check_rssi, _finite_float,
                   _plain_str,
                   distance_to_rssi, rssi_to_distance)
from .trilateration import trilaterate
from .uncertainty import ellipse_rms_sigma, estimate_uncertainty


def _check_battery(battery, known) -> None:
    """Validate reported battery levels, all of them, up front.

    Unknown ids are ignored, as in ``_check_rssi``; a known
    beacon's level must be a finite fraction in [0, 1]. Checking
    every level before any is recorded is what makes a rejected
    feed atomic: before v0.129.0 the levels were stored one by
    one, so ``{"A": 0.5, "B": 9}`` raised on B with A already
    recorded — and on the live tracker the bad level itself was
    stored before the monitor rejected it, then rode on every
    later position."""
    if not isinstance(battery, Mapping):
        raise ValueError(
            f"battery must be a mapping of beacon id to level: "
            f"got {battery!r}")
    for beacon_id, level in battery.items():
        if beacon_id not in known:
            continue
        _check_finite_number(
            level, f"battery level for beacon {beacon_id!r}")
        if not 0.0 <= level <= 1.0:
            raise ValueError(
                f"battery level must be in [0, 1]: got {level} "
                f"for beacon {beacon_id!r}")


DEFAULT_WINDOW = 20
DEFAULT_MIN_SAMPLES = 5

# What the rolling window is measured in — ``"readings"`` keeps the
# last ``window`` readings, ``"distance"`` keeps the readings
# covering the last ``window_distance_m`` metres of walked path.
# The default is readings: measured on the simulated walks (see the
# README v0.79.0 notes), a distance window does not repair the
# case that motivated it — the moved beacon on a quadrupled loop
# reads ``moved`` on 35 of 100 seeds in-sample (40 out of sample)
# under every window, because the verdict rides the long-history
# route and the binding constraint is the 5-pair revisit delta,
# which no window unit touches — and it costs slow-sag detection,
# because the wider window's mean is diluted by fresher readings
# (the mean leg falls 90 to 82 on a doubled loop, 100 to 90 on a
# quadrupled one, and the slow sag with it, 82 to 74 and 99 to
# 89). A time window was measured and rejected alongside it: on
# evenly-spaced walks it holds exactly the last 20 readings, so
# its tallies are identical to readings on every pinned walk, and
# it would need timestamps the monitor does not receive — the
# entries carry positions, not times — so it is not a unit the
# monitor offers at all.
WINDOW_UNITS = ("readings", "distance")
DEFAULT_WINDOW_UNIT = "readings"

# How much walked path the distance window covers, in metres — the
# ground the current 20-reading window covers on the default walk:
# the last 20 readings span 23.2 m there (the north side plus the
# west side), and 24 m is the ward's half-perimeter (48 m loop),
# so a 24 m window holds exactly the last 20 readings at the end
# of every default-density walk — the pinned tallies stand
# unchanged under it — and more readings only where the sampling
# is denser. A smaller window dilutes the sag mean less (12 m
# keeps the slow sag at 81/86 on a doubled loop and 99/98 on a
# quadrupled one) but covers less ground (the doubled-loop move
# reads 92/92 there, against 95/98 at 24 m), and a full-loop
# window collapses the sag entirely (48 m reads it on 22/29 on
# a doubled loop) — 24 m is the ground the window already covers,
# not a value fitted to the sweeps.
DEFAULT_WINDOW_DISTANCE_M = 24.0

# Expected RSSI noise (stddev, dB) — the deployment's nominal noise,
# matching the simulator's default. The noisy verdict fires when the
# window's residual spread is more than twice this.
DEFAULT_NOISE_DB = 2.0

# How many readings per beacon the classifier keeps for revisit
# matching — long enough to cover two loops of the default walk.
DEFAULT_HISTORY = 500

# The floor model the monitor uses for multi-floor positions —
# the same numbers the simulator uses: 3 m of vertical separation
# per floor and 15 dB of slab attenuation for a beacon heard
# through a floor. A beacon on another floor reads weaker by the
# slab and farther by the vertical gap, and the monitor's predicted
# RSSI accounts for both, so a healthy cross-floor reading does
# not look like drift.
DEFAULT_FLOOR_HEIGHT_M = 3.0
DEFAULT_FLOOR_ATTENUATION_DB = 15.0

# A revisit pair needs this many readings between the two visits,
# so two readings from the same pass never count as a revisit.
DEFAULT_REVISIT_GAP = 10

# Two readings count as the same spot when they are this close.
DEFAULT_REVISIT_RADIUS_M = 1.0

# The raw route's second radius: when the revisit delta at the
# monitor's own radius finds no decline, the same gate is read
# again at 1.5 m — a wider net for pairs the position error kept
# apart (the live track's estimates err by a median 3.55 m, so
# most cross-loop pairs never fall inside 1.0 m). Measured on
# the pinned sweeps (see the v0.92.0 notes): it recovers the
# slow sags the narrow radius misses and fires on no quiet step
# and no steady offset anywhere it was measured — while 2.0 m
# fakes on both, so the wider radius stops at 1.5 m. It is
# consulted only when the narrow radius does not fire, so a
# seed the narrow route already calls a sag keeps its verdict
# and its reason, and no new threshold is fitted: the bars and
# the mean gate are the sag's own.
RAW_REVISIT_WIDE_RADIUS_M = 1.5

# A beacon reads weaker overall than this before battery-sag is
# even considered — a sag only ever weakens, so a beacon reading
# louder on average cannot be sagging.
SAG_MEAN_MAX_DB = -1.5

# Battery telemetry: the one evidence source that separates a
# step from a drain in the raw route's mean-gate band (see the
# module docstring and the README v0.100.0 notes). The reported
# level's decline is converted to the RSSI loss increase it
# predicts under the battery model (loss = max loss times the
# square of the charge used); when that predicted increase
# reaches 1.5 dB — the mean gate's own magnitude, so telemetry
# alone predicts weakening past the gate the mean could not
# show — the raw route reads its mean gate at -1.0 dB, the
# magnitude the revisit-delta bar already uses. Below that, or
# with no telemetry at all, the gate stays at -1.5 dB exactly.
# The start and end levels are means of the first and last five
# reports (the monitor's minimum-samples convention), so
# reporting noise and whole-percent quantisation average down
# and a constant reporting bias cancels. The means stay
# uniform deliberately: weighting each edge toward its outer
# end recovers sparse-reporting confirmations but amplifies a
# drifting reporting bias by the same mechanism, creating new
# fake sags in the sparse confounder cells (measured and
# rejected, v0.108.0).
TELEMETRY_PREDICTED_LOSS_MIN_DB = 1.5
TELEMETRY_RELAXED_MEAN_MAX_DB = -1.0
# The consistent-fall band: when telemetry is strong and the
# long mean sits in [-1.0, 0.0) dB — weaker than the current
# reference at all (the sign gate), but not past the relaxed
# mean gate, because a reference restart absorbed part of the
# decline into the mean — a raw read may still fire, but only
# when the fall it observes does not exceed the loss increase
# the reported decline predicts. The pair delta is a diluted
# read of the whole decline (earlier readings are not all from
# the walk's start, later ones not all from its end), so a
# genuine drain's observed fall sits under its prediction,
# while a step the reports do not explain falls further than
# they predict. Dropping the mean gate outright was measured
# and rejected: a healthy or noisy beacon with a drifting
# reporting bias then fakes a sag on 8 and 5 of 30 walks, and
# a 2 dB step on 24 of 30 — the mean gate, even at the sign,
# is what keeps those out (see the README v0.102.0 notes).
TELEMETRY_CONSISTENT_MEAN_MAX_DB = 0.0
TELEMETRY_EDGE_REPORTS = 5
# Second-device re-walk confirmation (see confirm_battery_sag):
# a re-walk whose reported decline predicts under this much
# further loss, and which does not itself read battery-sag,
# refutes the first verdict — the reports stopped declining,
# which a continuing drain cannot do and a step under a
# drifting reporting bias must, once the bias stops or the
# reported level saturates. Flat reports predict near zero
# (measured -0.25 to 0.23 dB over the step re-walks) while
# even a one-loop genuine re-walk predicts about 1 dB, so
# 0.5 dB sits between the two with room on both sides; a
# prediction between here and the 1.5 dB gate is inconclusive,
# never a refutation.
REWALK_REFUTED_TELEMETRY_MAX_DB = 0.5
# The minimum span, in report sequence steps between the
# re-walk's first and last battery reports, for its telemetry
# leg to decide anything. The predicted loss compares the
# first and last five reports, so on a short span the two edge
# means sit close together and even a genuine drain predicts
# almost nothing: read per step on a live re-walk (v0.107.0),
# every genuine drain (seeds 1-30) read refuted at some early
# step before confirming, 17 of 30 still did at span 20 and
# 3 of 30 at span 25, and none at span 35 or beyond, while
# the step re-walks never confirmed at any span. Forty steps
# — one loop of the default walk, whose one-loop re-walk
# already decided nothing (v0.105.0) — keeps the guard clear
# of the measured edge. It only ever turns a decisive outcome
# inconclusive, never the reverse, so it cannot manufacture a
# confirmation or a refutation; and it reads the sequence
# stamps, so a re-walk classification written before v0.106.0
# (no stamps) keeps the unguarded rule, there being no span
# to judge. The span is steps, not time: it assumes the
# re-walk is sampled at a cadence comparable to the measured
# walks, the same assumption the edge-mean prediction itself
# already makes.
REWALK_MIN_REPORT_SPAN = 40
# Coverage, measured v0.109.0 (seeds 1-30, full confirmation
# outcome): stride-4 reporting preserves a late drain's
# two-loop confirmations (25 of 30, the dense tally; 14 at
# stride 8) but not an early drain's (charge 0.60: 14 dense,
# 0 at stride 8, corroboration-bound). A third loop recovers
# the early drain at strides 1, 2 and 8 (28 of 30) and
# refutes a stopped bias every time (30 of 30), and the
# saturating -0.65 bias never confirms at any coverage; but
# it also confirms a sparse reporter still drifting -0.45
# from 0.85 on 9 of 30 stride-8 walks (0 at two loops, 12
# dense at two), and adds nothing once the beacon is dark
# (charge 0.36: three-loop classification identical to the
# two-loop one). Guidance: stride 4 or denser, two loops,
# a third only on an inconclusive verdict from a beacon
# still being heard. See the README v0.109.0 notes.
# Geometry, measured v0.110.0 (seeds 1-30, two-loop dense
# re-walks): refutation survives every variant (29-30 of
# 30) because it rests on the reports, while confirmation
# swings with the corroboration leg's geometry — loop
# shifted away from D: genuine 14 to 23 confirmed, fake 12
# to 19; toward D: 3 and 4; path jitter harmless (16/10);
# 4 dB device noise confirms 1/1; D moved toward the ward
# confirms 0/0, moved away 28/30. Dropping the mean leg
# would cut the fakes but costs the canonical charge-0.36
# cell 25 to 15, so the rule stands; guidance is
# procedural (same loop, comparable device). See the
# README v0.110.0 notes.
# Mean-leg gate, measured v0.111.0 (two-loop dense
# re-walks, seeds 1-60, canonical/offset-away/jitter/
# moved-away/noise-4 variants): a re-walk that itself
# reads ``moved`` no longer corroborates through the mean
# leg — its deep mean is exactly what a displaced beacon
# produces, so it cannot tell a drain from a move. The
# gate only turns confirmations inconclusive, never the
# reverse, so zero new fakes by construction (the stopped
# and saturating-bias cells still confirm 0 of 30 in every
# variant, refutations unchanged); measured, it removes
# 35 of 138 drifting-bias confirmations across the five
# variants (canonical 21 to 17 of 60, moved-away 60 to
# 40) at a cost of 18 of 399 genuine (canonical 76 to 74
# of 120). The spread and revisit-delta gates measured
# alongside it were rejected: a dying battery is noisier
# than the fake (mean-leg residual std median 5.5-6.5 dB
# genuine against 4.8 fake, seeds 1-30), so a spread cap
# punishes the genuine cell harder, and the revisit delta
# is None on most genuine mean-leg walks (48 of 86, too
# few matched pairs in the short window), so requiring
# it costs 137 genuine confirmations to remove 99 fakes
# — and letting None pass leaves the canonical fake cell
# nearly standing (21 to 19). See the README v0.111.0
# notes.
# Distance gate, measured v0.112.0 (two-loop dense
# re-walks, seeds 1-60, canonical/offset-away/jitter/
# noise-4/moved-away/moved-toward variants): the mean leg
# also stops corroborating when the re-walk's long-history
# residual correlates with distance from the beacon's
# calibrated position at 0.6 or more — distance then
# explains at least a third of the residual variance,
# which is a displaced beacon's signature (weakest near
# its calibrated corner, recovering with distance), not a
# drain's (a loss in dB at every distance alike). The
# correlation is not zero on a genuine drain — the
# reference geometry writes a position pattern into every
# residual, so the genuine mean-leg walks median 0.36 —
# but the drifting-bias fakes median 0.60, and the gate
# removes 35 of their 103 confirmations across the
# variants (moved-away 40 to 14 of 60, canonical 17 to
# 16) at a cost of 5 of 389 genuine (canonical 74 to 73
# of 120), holding out of sample (seeds 31-60: 13 fakes
# removed, 3 genuine lost). Like the moved gate it only
# turns confirmations inconclusive, so zero new fakes by
# construction; the sag-verdict leg and refutation are
# untouched, and a classification carrying no correlation
# (written before v0.112.0, or too short a history to
# measure one) passes exactly as before. The window's
# correlation, the slope in dB per metre, the near-minus-
# far quartile difference and the plane R^2 were measured
# alongside and rejected: every one punishes the genuine
# cell harder at any threshold that removes as many
# fakes, because the short window is where the reference
# pattern is strongest. See the README v0.112.0 notes.
REWALK_DISTANCE_CORRELATION_MAX = 0.6
# Peer-excess spread gate, measured v0.114.0 (two-loop dense
# re-walks, seeds 1-60, canonical/offset-away/jitter/noise-4/
# moved-away variants): corroboration — either leg, the
# re-walk's own ``battery-sag`` verdict included — also needs
# the beacon's detrended residual spread to exceed the peer
# beacons' median detrended spread, in quadrature, by at
# least this much. A dying radio is a noisy radio: the drain
# adds its own noise on top of the walk's, while a step adds
# none, so the step's spread is only the geometry pattern the
# reference writes into every residual. The peers measure that
# walk's own floor — this device, this path, this day — so the
# excess cancels what an absolute spread floor cannot: on the
# 4 dB-noise variant the gate removes nothing and costs
# nothing, because the peer floor rises with the device. This
# is the spread evidence read in the opposite direction from
# the cap v0.111.0 rejected: not "too spread to trust" but
# "not spread enough to be dying". Measured, gating both legs
# at 3.0 dB removes 46 of 69 drifting-bias confirmations
# across the variants (canonical 16 to 6, moved-away 14 to 5;
# the sag-verdict leg alone 33 to 8) at a cost of 22 of 376
# genuine, holding out of sample (seeds 31-60: 26 fakes
# removed, 14 genuine lost). At 2.5 dB it removes 23 fakes
# for 6 genuine and at 3.5 dB 54 for 48 — 3.0 is where the
# trade bends, and it is also the battery model's maximum
# extra noise, the scale a dying radio's added spread lives
# on. Like the other gates it only turns confirmations
# inconclusive, never the reverse, so zero new fakes by
# construction; refutation is untouched, and a classification
# carrying no peer excess (written before v0.114.0, or no peer
# heard on the floor) passes exactly as before. See the
# README v0.114.0 notes.
REWALK_PEER_EXCESS_SPREAD_MIN_DB = 3.0
DEFAULT_BATTERY_MAX_RSSI_LOSS_DB = 6.0

# The revisit delta must be at least this negative, and at least
# this many standard errors from zero, to call a decline real.
SAG_DELTA_MAX_DB = -1.0
SAG_DELTA_MIN_T = -1.5

# Without revisits, a decline this steep (dB per reading) or this
# large between the window's halves counts as a sag. The half-delta
# gate is -1.0 dB, the same magnitude as the level-drop gate
# below — both are level differences between two halves of the
# history, not slopes — and the longer walks are what earned it:
# on a single loop the slow sag's whole fall is under 1 dB, so the
# old -1.5 dB gate passed only 7 of 100 seeds, while on a doubled
# loop the fall is ~2.7 dB and the same gate passes 68; relaxing
# the gate to -1.0 dB passes the trend leg on 92 of 100 (93 out
# of sample), and all three fallback legs together read 82 of
# 100 on the doubled loop (86 out of sample) and 2 on the single
# loop (4 out of sample), at the cost of one more steady-offset
# misread (seed 186, single loop, out of sample — seed 144
# already misread there) and two more noisy-beacon misreads
# (seeds 19 and 83, doubled loop, in sample). A -1.25 dB gate
# would gain less (75/76) for the same noisy cost and is a fitted
# midpoint with no meaning; -0.75 dB costs five offset misreads.
# The slope leg is unchanged: at -0.15 dB per reading it never
# fires on a slow sag over 80 readings (the whole fall is ~3.8
# dB, about -0.05 per reading), so the trend leg rests on the
# half-delta alone there.
SAG_SLOPE_MAX_DB_PER_STEP = -0.15
SAG_HALF_DELTA_MAX_DB = -1.0

# A sag is a process, not a level: the beacon's residual must
# actually fall across the walk — the mean of the last quarter of
# its history at least this far below the mean of the first
# quarter, and at least this many standard errors from zero. A
# steady offset reads weak from the first reading and stays flat,
# so it fails this gate even when a noise excursion in the tail
# fakes a revisit decline (single-floor steady -6 dB offset,
# seed 11: short-window revisit delta -1.84 dB, but the level only
# falls 0.75 dB from the first quarter to the last, 1.46 standard
# errors). The same magnitude-plus-significance convention as the
# revisit-delta gate, so this is a second piece of evidence, not
# a sharper threshold on the first.
SAG_DROP_MAX_DB = -1.0
SAG_DROP_MIN_T = -1.5

# A sag is a process that accelerates: the battery's loss grows
# with the square of the charge used, so the decline is steepest
# late — the last third of the walk reads much weaker than the
# middle third. A steady offset's or a noisy beacon's apparent
# decline is a step or a cliff in one interval only (a noise
# excursion in the tail, or a dip early in the walk that then
# flattens), so the late interval shows no decline at all. The
# gate is magnitude-only, deliberately: the late interval's
# standard error is inflated by the dying battery's own extra
# noise (up to 3 dB of extra std at low charge), so a
# significance test on that interval punishes the sag for its
# own symptom — measured, the 1.5-SE leg blocks one true slow
# sag on two loops (seed 94: late decline -1.01 dB at 1.09
# standard errors) and no additional misread, while the
# magnitude leg alone repairs the same misreads with no cost on
# any pinned tally (one true sag is still lost out of sample on
# two loops, seed 155 — see the README v0.70.0 notes). The drop
# gate still carries the significance test for the walk as a
# whole. Measured on three loops, seeds 1-100:
# the two steady-offset misreads' late declines are -0.02 and
# -0.46 dB, and four of the six noisy misreads' are +0.22 dB or
# weaker, so the -1.0 dB gate repairs them; a sag blocked here
# falls through to the long-history check below, whose own gates
# still fire for a real decline, so the cost of the gate is the
# verdict's route, not the verdict itself.
SAG_LATE_DECLINE_MAX_DB = -1.0

# A dying battery gets noisier as it drains — the extra noise
# grows linearly with the charge used — so a sag's residual
# spread grows across the walk, while a noise excursion's spread
# is constant and its measured growth is whatever the noise draws
# say. The long-history sag route's whole case is the long
# history, so a long-history statistic contradicting it vetoes
# the call: the spread must not shrink from the first third of
# the history to the last. The gate is magnitude-only at 0.0 —
# the natural boundary (a dying battery cannot get quieter),
# not a tuned threshold — and it only applies when the history
# is long enough to estimate a spread per third (60 readings,
# 20 per third, the same size as the short window); shorter
# histories carry no growth evidence and the gate stays silent.
# Measured on three loops, seeds 1-100: the whole-walk
# excursion (seed 12) shrinks -0.12 dB and is repaired, while
# the weakest true slow sag grows +0.03 dB (seed 92) — a
# knife-edge, not a comfortable margin, reported as such (see
# the README v0.72.0 notes). The gate deliberately does NOT
# guard the short-window route: that verdict rests on the short
# window, which the growth statistic does not speak to — the
# two-loop slow sags whose growth flukes negative (seed 92
# at -0.05 dB) all fire through the short route, so guarding it
# would cost real detections to repair nothing the long route
# does not already catch. A significance leg was measured and
# rejected alongside it: the growth's standard error is about
# 0.9 dB on three loops, so a 1.5-SE leg blocks neither
# misread (seed 12 at -0.13 standard errors, seed 124 at
# -1.10) while the magnitude leg repairs one of them.
SAG_SPREAD_GROWTH_MIN_READINGS = 60

# A sag is a process: the battery drains from the first reading, so
# the decline is there from the start, not only late — the residual
# at revisited spots falls between the first pass over the ward and
# the second, before the late interval even begins. A late cliff
# shows nothing until the last loop: the noise excursion that fakes
# the decline sits in the tail, so the early revisits read the same
# level twice. The short-window sag route is vetoed when the early
# revisit delta — the mean paired delta over the first two-thirds
# of the floor's long history, the part before the late interval —
# is positive: the beacon read stronger at revisited spots early
# in the walk, which a draining battery cannot do. The gate is a
# sign test at 0.0 — the natural boundary, not a tuned threshold —
# and it needs enough early pairs to trust the sign (at least 30):
# a full revisit round on the default walk is 40 pairs, and the
# sign of a true sag's early decline (-1.9 dB on average, standard
# error about 0.6 dB over 40 pairs) sits 3 standard errors from
# zero, while a subset of the round is both smaller and noisier —
# the first half of the round expects only about -1.3 dB, so a
# veto on 20 pairs would cost true sags on two loops (measured:
# seeds 80 and 81 in-sample, 157 out-of-sample, whose long route
# cannot rescue them there). With the 30-pair minimum the gate
# stays silent on two loops (14 early pairs) and for a beacon
# that went dark mid-walk (25), and vetoes no short-route true
# slow sag on three loops on either sample. A sag blocked here
# falls through to the long-history check below, whose own gates
# still fire for a real decline, so the cost of the gate is the
# verdict's route, not the verdict itself — the same design as
# the late-decline gate. Measured on three loops, seeds 1-100:
# the two remaining late cliffs read stronger early (+0.06 and
# +0.23 dB) and are repaired, while no short-route true slow
# sag's early delta is positive; the out-of-sample cliff (seed
# 124) declined early (-1.57 dB) and still reads battery-sag —
# a noise excursion that starts early and keeps falling is, on
# this evidence, a sag (see the README v0.73.0 notes). The
# first-round revisit delta as a blanket requirement was measured
# and rejected in v0.71.0: it costs true sags out of sample when
# it blocks both routes — this gate vetoes the short route only,
# with the long route still open underneath.
SAG_EARLY_DELTA_MIN_PAIRS = 30

# A dying battery gets noisier as it drains — the extra noise
# grows linearly with the charge used — so a sag's residual
# spread grows from the first third of the walk to the middle
# one, while a noise excursion's spread is constant and can
# shrink a long way: the excursion is a run of noise draws, so
# the middle third can read much quieter than the first. The
# short-window sag route is vetoed when the middle third's
# spread is more than 1.0 dB below the first third's. The gate
# is magnitude-only, deliberately, at the same 1.0 dB the late
# decline and the level drop use: a shrink past it is the
# opposite of a draining battery by more than any true sag
# shows, and a significance leg would punish the sag for the
# very noise growth it measures (the spread difference's
# standard error is about 0.9 dB on three loops). Measured on
# seeds 1-200, two and three loops: the last late cliff (seed
# 124, out of sample) shrinks -1.40 dB and is repaired, while
# the weakest true slow sag shrinks only -0.58 dB (two loops,
# seed 2; -0.47 dB on three loops, seed 105) — a knife-edge on
# both sides of the gate, reported as such (see the README
# v0.74.0 notes). The sign test at 0.0 was measured and
# rejected alongside it: it repairs the same cliff but costs
# true slow sags on two loops (17 seeds read battery-sag with
# a negative mid-first growth there, seeds 31 and 121 among
# them — the same two-loop cost that kept the spread-growth
# gate off the short route in v0.72.0 and the mid-first
# spread-growth veto out of v0.73.0), whose long route cannot
# rescue them there. The gate only applies when the history is
# long enough to estimate a spread per third (60 readings, 20
# per third, the same size as the spread-growth gate); a
# shorter history carries no mid-first evidence and the call
# stands on the other gates. A sag blocked here falls through
# to the long-history check below, whose own gates still fire
# for a real decline — including its own spread-growth gate,
# which already vetoes the cliff (its first-to-last growth is
# -1.00 dB) — so the cost of the gate is the verdict's route,
# not the verdict itself, the same design as the late-decline
# and early-delta gates.
SAG_MID_SPREAD_GROWTH_MAX_DB = -1.0

# A dying battery starts fresh — its first third spreads at the
# base noise — while a noisy beacon is noisy from the first
# reading, so its first third already spreads past twice the
# expected noise. The short-window sag route is vetoed when the
# first third of the floor's long history spreads past twice the
# expected noise — the same boundary the noisy verdict itself
# uses, not a tuned threshold: a beacon that was already noisier
# than the noisy gate at the start of the walk cannot be a
# battery that only got noisy as it drained. The gate only
# applies when the history is long enough to estimate a spread
# per third (60 readings, 20 per third, the same size as the
# spread-growth gates); a shorter history carries no first-third
# evidence and the call stands on the other gates. A sag blocked
# here falls through to the long-history check below, whose own
# gates still fire for a real decline — and the long mean gate is
# what keeps the cliff out there too, since its long mean sits
# near zero — so the cost of the gate is the verdict's route,
# not the verdict itself, the same design as the late-decline,
# early-delta and mid-first gates. Measured on seeds 1-200, two
# and three loops: the last late cliff (seed 156, out of sample,
# two loops) spreads 4.78 dB in its first third, while the
# widest true slow sag spreads only 3.32 dB there (two loops,
# seed 92; 3.19 dB on three loops, seed 105) — the gate sits
# between those two with margin on both sides (see the README
# v0.76.0 notes).
SAG_FIRST_SPREAD_NOISY_MULTIPLIER = 2.0

# A moved beacon's residuals spread out (geometry wrong in
# different directions) around a shifted mean.
MOVED_STD_MIN_DB = 2.5
MOVED_MEAN_MIN_DB = 1.5

# A revisit delta counts as "stable" — the beacon reads the same
# at the same spot — when it is within this many dB of zero, or
# within this many standard errors of zero, whichever is looser.
# The standard error is the honest one (see _revisit_stable): the
# larger of the scatter's own standard error and the count-based
# one, ``noise_db * sqrt(1/pairs + 1/distinct_earlier)`` — because
# the five pairs on a dense single loop share one earlier reading,
# so the scatter reports about 0.8 dB while the mean actually
# varies by about 2.3 dB across seeds, and the count-based error
# (2.19 dB on five pairs sharing one reading) is the real one.
# On a well-evidenced walk (41 pairs on two loops, SE about
# 0.44 dB) the 1.0 dB floor binds and nothing changes; on five
# pairs the gate knows the evidence is thin and allows about
# 3.3 dB. The 1.5-SE convention is the same one the sag gates
# use, so this is the moved gate learning the noise, not a
# retune — and the floor matters: without it the gate would
# tighten below 1.0 dB on the well-evidenced walks (two loops,
# 41 pairs, SE 0.44 dB) and lose the moves it already catches
# (seed 11's long delta sits at -1.00 dB there). Measured on the
# quadrupled loop, seeds 1-200 (see the README v0.80.0 notes):
# the move reads ``moved`` on 85 of 100 seeds in-sample (82 out
# of sample), up from 35 and 40 — and the 1.4 m move on 13 and
# 10, up from 4 and 4. The gate on the scatter's SE alone was
# measured and rejected: it rescues only 20 of the 125 seeds the
# 1.0 dB gate loses, because the scatter's SE is the understated
# one. The cost is measured too: a beacon noisier than nominal
# widens its own gate through the scatter's SE, so a weak decline
# can read as stable — two slow sags read ``moved`` on two loops
# out of sample (seeds 105 and 134, short deltas -1.39 and
# -1.34 dB at about 1.0 dB SE) and two noisy beacons on three
# loops (seeds 116 and 177), plus one noisy beacon on the
# quadrupled loop in-sample.
MOVED_DELTA_MAX_DB = 1.0
MOVED_DELTA_MIN_T = 1.5

# The short-window moved call needs the longer history to agree
# that the spread is real: the long window's spread must clear
# the expected noise by at least this many standard errors. A
# steady offset's residuals are pure noise, so its settled spread
# sits at the noise level; a moved beacon's residuals carry a
# position pattern on top of the noise, so its settled spread
# clears it. The standard error of a spread estimated from n
# readings under pure noise is noise_db / sqrt(2n) — 20 readings:
# ~0.3 dB, 120 readings: ~0.13 dB — so a 20-reading spread can
# fluke 0.20 dB over the moved gate (tripled two-floor walk,
# steady offset, seed 1: short spread 2.70 dB, long spread
# 2.09 dB) while the settled spread says noise. The same 1.5-SE
# convention as the sag gates.
MOVED_LONG_SPREAD_MIN_T = 1.5

# A moved beacon's residuals are a function of position — the
# beacon reads louder near its new home and quieter far from it —
# while a steady offset's are pure noise, so the residual's
# dependence on position is a second piece of evidence for a
# move, independent of how wide the spread is. The long-history
# moved check accepts a spread below the 2.5 dB gate when the
# spread is real excess over the noise (the 1.5-SE test above)
# *and* the position pattern is strong: a plane fit of the
# residual on (x, y) over the long history must explain at least
# this share of the residual variance. Measured on three loops,
# seeds 1-100: a 7 m move's plane fit explains 0.054 to 0.244 of
# the variance (the three spread-gate misses, seeds 64/73/74,
# sit at 0.107 to 0.191), while a steady offset's explains at
# most 0.068 — and the offset seeds whose spread sits in the
# rescue band clear only 0.044. The gate sits between those two
# with margin on both sides, and the mean and stable-revisit
# gates still apply, so a noisy beacon (mean near zero) cannot
# borrow this route either.
MOVED_PATTERN_R2_MIN = 0.08

# A beacon is "off calibration but unclassifiable" when its mean
# residual is this far from zero in standard errors (and at least
# this many dB) — the noise floor for calling something wrong
# without being able to name it.
UNCERTAIN_MIN_DB = 1.5
UNCERTAIN_MIN_T = 3.0

# The long-history sag test needs the beacon to read weaker overall
# across the long history, by at least this many standard errors
# below zero — the same "standard errors from zero" convention as
# the uncertain gate, so a noise fluke that fakes a revisit
# decline (single-floor healthy seed 11: long revisit delta
# -1.00 dB, but long mean only -0.15 dB) cannot borrow the long
# route and turn a healthy beacon into a sag.
SAG_LONG_MEAN_MIN_T = 1.5

VERDICTS = ("healthy", "battery-sag", "moved", "noisy", "uncertain")
REWALK_OUTCOMES = ("confirmed", "refuted", "inconclusive")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _stdev(values: list[float]) -> float:
    mean = _mean(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of ``ys`` on ``xs`` (0.0 if degenerate)."""
    if len(xs) < 2:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _correlation(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation of ``xs`` and ``ys`` (0.0 if degenerate)."""
    mx, my = _mean(xs), _mean(ys)
    den = math.sqrt(sum((x - mx) ** 2 for x in xs)
                    * sum((y - my) ** 2 for y in ys))
    if den == 0:
        return 0.0
    # Clamped: a perfectly correlated series can round to
    # 1.0000000000000002, outside the [-1, 1] a correlation
    # lives in (and the range DriftClassification enforces).
    return max(-1.0, min(1.0, sum(
        (x - mx) * (y - my) for x, y in zip(xs, ys)) / den))


def _level_drop(entries: list[tuple[int, float, float, int, float]]
                ) -> tuple[float | None, float | None]:
    """How far the residual level fell across ``entries``.

    The mean of the last quarter of the readings minus the mean of
    the first quarter, with the standard error of that difference —
    or ``(None, None)`` when there are too few readings to split
    into quarters (fewer than eight, so under two per quarter).
    A draining battery falls steadily, so the last quarter reads
    much weaker than the first; a steady offset reads the same
    weak level in both quarters, so the drop is near zero whatever
    the tail's noise does to the revisit delta.
    """
    if len(entries) < 8:
        return None, None
    first = [entry[4] for entry in entries[:len(entries) // 4]]
    last = [entry[4] for entry in entries[3 * len(entries) // 4:]]
    drop = _mean(last) - _mean(first)
    se = math.sqrt(_stdev(first) ** 2 / len(first)
                   + _stdev(last) ** 2 / len(last))
    return drop, se


def _late_decline(entries: list[tuple[int, float, float, int, float]]
                  ) -> tuple[float | None, float | None]:
    """How far the residual level fell in the late interval of the walk.

    The mean of the last third of the readings minus the mean of
    the middle third, with the standard error of that difference —
    or ``(None, None)`` when there are too few readings to split
    into thirds (fewer than twelve, so under four per third).
    A draining battery's loss grows with the square of the charge
    used, so its decline is steepest late — the last third reads
    much weaker than the middle one. A misread's decline is a step
    or a cliff in one interval only: a beacon whose readings dip
    early and then flatten (a steady offset whose noise happens to
    run low in the middle of the walk) shows no late decline at
    all, and neither does one whose tail excursion sits in the
    short window alone. The decline must be there late, not just
    on average across the walk.
    """
    if len(entries) < 12:
        return None, None
    third = len(entries) // 3
    mid = [entry[4] for entry in entries[third:2 * third]]
    last = [entry[4] for entry in entries[2 * third:]]
    decline = _mean(last) - _mean(mid)
    se = math.sqrt(_stdev(mid) ** 2 / len(mid)
                   + _stdev(last) ** 2 / len(last))
    return decline, se


def _spread_growth(entries: list[tuple[int, float, float, int, float]]
                   ) -> tuple[float | None, float | None]:
    """How far the residual spread grew across ``entries``.

    The standard deviation of the last third of the readings
    minus that of the first third, with the standard error of
    that difference — or ``(None, None)`` when there are too few
    readings to estimate a spread per third (fewer than
    ``SAG_SPREAD_GROWTH_MIN_READINGS``, 20 per third). A dying
    battery gets noisier as it drains — the extra noise grows
    linearly with the charge used — so its spread grows across
    the walk, from about 2 dB early to about 5 dB late; a noise
    excursion's spread is constant, so its growth is whatever the
    noise draws say, and can shrink. The standard error of a
    spread estimated from n readings under pure noise is about
    ``std / sqrt(2n)``, so the difference of two thirds carries
    the two in quadrature.
    """
    if len(entries) < SAG_SPREAD_GROWTH_MIN_READINGS:
        return None, None
    third = len(entries) // 3
    first = [entry[4] for entry in entries[:third]]
    last = [entry[4] for entry in entries[2 * third:]]
    growth = _stdev(last) - _stdev(first)
    se = math.sqrt(_stdev(first) ** 2 / (2 * len(first))
                   + _stdev(last) ** 2 / (2 * len(last)))
    return growth, se


def _mid_spread_growth(entries: list[tuple[int, float, float, int, float]]
                       ) -> tuple[float | None, float | None]:
    """How far the residual spread grew from the first to the middle
    third of ``entries``.

    The standard deviation of the middle third of the readings
    minus that of the first third, with the standard error of
    that difference — or ``(None, None)`` when there are too few
    readings to estimate a spread per third (fewer than
    ``SAG_SPREAD_GROWTH_MIN_READINGS``, 20 per third). A dying
    battery gets noisier as it drains, so its spread grows from
    the first third to the middle one; a noise excursion's spread
    is constant, so the middle third can read much quieter than
    the first when the excursion's noise draws run low there.
    The standard error rides along for inspection (and for
    tests) — the gate itself is magnitude-only at -1.0 dB, since
    a significance test on a spread difference would punish the
    sag for the very noise growth it measures.
    """
    if len(entries) < SAG_SPREAD_GROWTH_MIN_READINGS:
        return None, None
    third = len(entries) // 3
    first = [entry[4] for entry in entries[:third]]
    mid = [entry[4] for entry in entries[third:2 * third]]
    growth = _stdev(mid) - _stdev(first)
    se = math.sqrt(_stdev(first) ** 2 / (2 * len(first))
                   + _stdev(mid) ** 2 / (2 * len(mid)))
    return growth, se


def _first_spread(entries: list[tuple[int, float, float, int, float]]
                  ) -> tuple[float | None, float | None]:
    """The residual spread of the first third of ``entries``.

    The standard deviation of the first third of the readings,
    with its standard error — or ``(None, None)`` when there are
    too few readings to estimate a spread per third (fewer than
    ``SAG_SPREAD_GROWTH_MIN_READINGS``, 20 per third). A dying
    battery starts fresh — its first third spreads at the base
    noise, about 2 dB — while a noisy beacon is noisy from the
    first reading, so its first third already spreads past twice
    the expected noise. The standard error rides along for
    inspection (and for tests) — the gate itself is magnitude-only
    at twice the expected noise, the same boundary the noisy
    verdict uses, since a significance test on a spread would
    punish the very noise the gate measures.
    """
    if len(entries) < SAG_SPREAD_GROWTH_MIN_READINGS:
        return None, None
    third = len(entries) // 3
    first = [entry[4] for entry in entries[:third]]
    spread = _stdev(first)
    se = spread / math.sqrt(2 * len(first))
    return spread, se


def _window_span_m(entries: list[tuple[int, float, float, int, float]]
                   ) -> float:
    """How much ground a window's readings cover, in metres.

    The straight-line distance between consecutive readings summed
    along the window — the walked path from its oldest reading to
    its newest. A single reading spans 0 m. The measure is exact
    when the beacon is heard every step, as in the simulator; a
    beacon unheard for a stretch measures the gap straight, so
    the window can hold a little more ground than the distance it
    was sized for. It is the evidence that says what a verdict
    rests on in metres, not readings: a 20-reading window spans
    23.2 m at the end of the default walk but only 3.8 m at the
    end of a quadrupled one — the collapse the v0.78.0 notes
    measured — while a distance window spans its size by
    construction.
    """
    span = 0.0
    prev = None
    for entry in entries:
        if prev is not None:
            span += math.hypot(entry[1] - prev[1], entry[2] - prev[2])
        prev = entry
    return span


def _acceleration(entries: list[tuple[int, float, float, int, float]]
                  ) -> float | None:
    """How much the residual decline steepened across ``entries``.

    The least-squares slope of the second half of the readings
    minus that of the first half — or ``None`` when there are too
    few readings to slope either half (fewer than four, so under
    two per half). A draining battery's loss grows with the square
    of the charge used, so its decline steepens as the walk goes
    on — the second half falls faster than the first — while a
    steady offset's slope is pure noise in both halves, so its
    acceleration is centred on zero whatever its level does. The
    standard error of a half-slope on 20 readings at 2 dB noise is
    about 0.15 dB per reading, so the difference of two carries
    about 0.2 dB per reading of noise against a slow sag's whole
    acceleration of about 0.02 dB per reading — the statistic is
    carried for inspection, not gated on.
    """
    if len(entries) < 4:
        return None
    half = len(entries) // 2
    first = [entry[4] for entry in entries[:half]]
    second = [entry[4] for entry in entries[half:]]
    slope_first = _slope(list(range(len(first))), first)
    slope_second = _slope(list(range(len(second))), second)
    return slope_second - slope_first


def _revisit_stable(delta: float | None, delta_se: float | None,
                    pairs: int, distinct_earlier: int,
                    noise_db: float) -> bool:
    """Whether a revisit delta is consistent with no change at the
    same spot.

    The moved signature needs the residual stable at revisited
    spots — but "stable" means something different on five pairs
    than on forty-one, and the pairs are not always what they
    seem. A delta on five pairs carries about 1.3 dB of standard
    error if the pairs are independent — but on a dense single
    loop the five pairs share one earlier reading, so the real
    standard error is about 2.3 dB while the scatter of the five
    deltas reports about 0.8 dB: the shared reading moves all
    five deltas together, so their scatter never sees it. The
    honest standard error comes from the counts, not the scatter:
    the delta is a mean of ``pairs`` recent readings against
    ``distinct_earlier`` earlier ones, so its standard error is
    ``noise_db`` times ``sqrt(1/pairs + 1/distinct_earlier)`` —
    2.19 dB on five pairs sharing one earlier reading, 0.44 dB
    on forty-one independent pairs. This takes the larger of
    that and the scatter's own standard error, so a beacon
    noisier than nominal is judged on its own scatter too, and
    asks whether the delta sits within 1.0 dB of zero, or within
    1.5 standard errors of it, whichever is looser — the same
    1.5-SE convention as the sag gates — so the gate knows how
    noisy the pairs are instead of pretending every delta is
    equally well measured. The 1.0 dB floor keeps the
    well-evidenced walks exactly where they were: on forty-one
    pairs the honest error is 0.44 dB, so the floor binds and
    nothing changes there.
    """
    if delta is None or delta_se is None:
        return False
    if pairs < 1 or distinct_earlier < 1:
        return False
    honest_se = noise_db * math.sqrt(1.0 / pairs
                                     + 1.0 / distinct_earlier)
    se = max(delta_se, honest_se)
    return abs(delta) < max(MOVED_DELTA_MAX_DB,
                            MOVED_DELTA_MIN_T * se)


def _spread_above_noise(std: float, samples: int, noise_db: float,
                        min_t: float = MOVED_LONG_SPREAD_MIN_T) -> bool:
    """Whether a residual spread is real excess over the expected noise.

    The moved signature is spread *beyond noise*: a moved beacon's
    residuals vary with position on top of the noise, while a steady
    offset's are pure noise. A spread estimated from ``samples``
    readings has a standard error of about ``noise_db / sqrt(2 *
    samples)`` under pure noise, so this asks whether ``std`` clears
    the noise level by at least ``min_t`` of those standard errors —
    the same 1.5-SE convention as the sag gates. A short window's
    spread is a noisy estimate (20 readings: ~0.3 dB), so a steady
    offset's short window can fluke above the moved gate while its
    settled spread sits at the noise level; the long window's
    estimate is the one that settles.
    """
    if samples < 2:
        return False
    se = noise_db / math.sqrt(2 * samples)
    return std > noise_db + min_t * se


def _solve_linear(matrix: list[list[float]], rhs: list[float]
                  ) -> list[float] | None:
    """Solve a small dense linear system by Gaussian elimination
    with partial pivoting — or ``None`` when the matrix is
    singular (a degenerate fit the data cannot support). The
    least-squares fits below are six unknowns at most, so a
    hand-rolled solver keeps the module dependency-free."""
    n = len(rhs)
    rows = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(n):
            if r != col and rows[r][col] != 0.0:
                factor = rows[r][col] / rows[col][col]
                for c in range(col, n + 1):
                    rows[r][c] -= factor * rows[col][c]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def _detrended_std(entries: list[tuple[int, float, float, int, float]]
                   ) -> float:
    """The window's residual spread after removing its position
    pattern — the white spread, not the spread the geometry
    writes into the residuals.

    A beacon's residual can spread for two reasons: its readings
    are noisy (white, the ``noisy`` signature), or the residual
    itself varies smoothly with position. The live-track monitor
    is fed residuals against the track's own consensus reference,
    and that reference's position error varies smoothly along
    the walk — near a corner the three-beacon fit is loose, mid
    side it is tight — so the excluded beacon's residual carries
    a smooth position pattern on top of its own noise, and the
    raw spread reads past the noisy gate on a steady offset
    (median 5.21 dB on the default walk, against 1.88 dB fed true
    positions). A least-squares fit of the residual on position
    removes the smooth part: a quadratic in (x, y) over the
    window (six terms, so it needs at least twelve readings to
    leave six degrees of freedom), a plane over a shorter window
    (three terms, at least eight readings), and the raw spread
    under eight readings, where no fit means anything. The
    spread is the residual standard deviation with the fitted
    terms' degrees of freedom removed, so a white residual
    measures the same spread detrended as raw — the fit only
    removes pattern, not noise. A moved beacon's pattern is
    removed from this statistic too, but the moved verdict does
    not depend on it: the moved checks read the raw spread and
    the long-history moved check runs before the noisy gate, so
    a move that escapes the noisy gate still reads moved. The
    fit is centred on the window's mean position, so the normal
    equations stay well conditioned on a 20 m ward; a singular
    fit (a stationary device, or a walk along one line) falls
    back to the raw spread.
    """
    residuals = [entry[4] for entry in entries]
    n = len(residuals)
    if n < 2:
        return 0.0
    raw = _stdev(residuals)
    if n < 8:
        return raw
    xs = [entry[1] for entry in entries]
    ys = [entry[2] for entry in entries]
    mx, my = _mean(xs), _mean(ys)
    if n >= 12:
        features = [[1.0, x - mx, y - my, (x - mx) ** 2,
                     (x - mx) * (y - my), (y - my) ** 2]
                    for x, y in zip(xs, ys)]
    else:
        features = [[1.0, x - mx, y - my] for x, y in zip(xs, ys)]
    terms = len(features[0])
    normal = [[sum(f[i] * f[j] for f in features)
               for j in range(terms)] for i in range(terms)]
    rhs = [sum(f[i] * r for f, r in zip(features, residuals))
           for i in range(terms)]
    beta = _solve_linear(normal, rhs)
    if beta is None:
        return raw
    squared = sum(
        (r - sum(b * f for b, f in zip(beta, row))) ** 2
        for row, r in zip(features, residuals))
    return math.sqrt(squared / (n - terms))


def _position_pattern_r2(entries: list[tuple[int, float, float, int, float]]
                         ) -> float:
    """How much of the residual variance a plane in position explains.

    The R^2 of a least-squares plane fit of the residual on (x, y)
    over ``entries`` — 0.0 when the entries are degenerate or carry
    no variance. A moved beacon's residual is a smooth function of
    position (louder near its new home, quieter far from it), so
    the plane catches a real share of the variance; a steady
    offset's residuals are pure noise, so the plane catches only
    the ~2/n a fit on noise always catches. The residual's
    correlation with distance from the calibrated position was
    measured and rejected as the discriminator (near zero — the
    pattern is a localised dip, not a monotone trend in distance),
    but the plane fit measures the pattern's gradient in x and y
    directly, and it separates: on three loops, seeds 1-100, a
    7 m move fits 0.054 to 0.244, a steady offset at most 0.068.
    """
    if len(entries) < 8:
        return 0.0
    xs = [entry[1] for entry in entries]
    ys = [entry[2] for entry in entries]
    rs = [entry[4] for entry in entries]
    mx, my, mr = _mean(xs), _mean(ys), _mean(rs)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxr = sum((x - mx) * (r - mr) for x, r in zip(xs, rs))
    syr = sum((y - my) * (r - mr) for y, r in zip(ys, rs))
    det = sxx * syy - sxy * sxy
    if det == 0:
        return 0.0
    bx = (sxr * syy - syr * sxy) / det
    by = (syr * sxx - sxr * sxy) / det
    ss_tot = sum((r - mr) ** 2 for r in rs)
    if ss_tot == 0:
        return 0.0
    ss_res = sum((r - (mr + bx * (x - mx) + by * (y - my))) ** 2
                 for x, y, r in zip(xs, ys, rs))
    return 1.0 - ss_res / ss_tot


def _residual_distance_correlation(
        entries: list[tuple[int, float, float, int, float]],
        beacon: Beacon) -> float | None:
    """Correlation of the residual with distance from calibration.

    Over ``entries`` (the floor's long history), the Pearson
    correlation between each reading's residual and the
    device's estimated distance from the beacon's calibrated
    position — None under eight readings, where a correlation
    means nothing (the same floor the plane fit uses). A
    beacon displaced away from the ward reads weakest near
    its calibrated corner and recovers with distance, so its
    residual climbs with distance and the correlation runs
    high; a draining battery loses the same dB at every
    distance, so its correlation is only whatever pattern
    the reference geometry writes into the residuals. That
    pattern is real — genuine mean-leg re-walks median 0.36
    — which is why this is carried as evidence with a high
    gate (see REWALK_DISTANCE_CORRELATION_MAX), not read as
    a sign test. The distance is the in-plane distance to
    the calibrated (x, y): the entries are the beacon's own
    floor's readings by default, so no slab term belongs in
    it.
    """
    if len(entries) < 8:
        return None
    distances = [math.hypot(entry[1] - beacon.x,
                            entry[2] - beacon.y)
                 for entry in entries]
    residuals = [entry[4] for entry in entries]
    return _correlation(distances, residuals)


@dataclass(frozen=True)
class DriftAlarm:
    """A beacon whose RSSI baseline has shifted.

    ``id`` is the beacon, ``mean_residual_db`` is the mean of
    ``observed - predicted`` RSSI over the rolling window (positive
    means the beacon reads louder than its calibration says it
    should — power up, or moved closer), and ``samples`` is how many
    readings are in the window.

    Validated at construction (v0.155.0): a non-empty beacon
    id, a finite mean residual (normalised to float), and a
    sample count of at least 1 — a mean over no readings is
    not a status the monitor can report. The residual's size
    is not gated here: ``DriftMonitor.status`` reports it
    inside the alarm threshold too, and only ``alarm`` applies
    the threshold. Re-audited in v0.172.0 — every field
    normalises to its plain builtin type (see
    ``__post_init__``).
    """

    id: str
    mean_residual_db: float
    samples: int

    def __post_init__(self) -> None:
        # Whole input first: every field's type before the
        # sample count's range, so a nan residual beside zero
        # samples names the residual.
        if not isinstance(self.id, str):
            raise ValueError(
                "drift alarm id must be a non-empty string: "
                f"got {self.id!r}")
        mean = _finite_float(
            self.mean_residual_db, "mean_residual_db")
        if (not isinstance(self.samples, int)
                or isinstance(self.samples, bool)):
            raise ValueError(
                "drift alarm samples must be an int: "
                f"got {self.samples!r}")
        # Re-audited in v0.172.0, following the
        # BatteryTelemetry/ForecastFlag audit (v0.171.0): the
        # id and sample count did not normalise, and subclasses
        # can lie about the checks — an empty id whose
        # __bool__ returns True constructed, as did a
        # zero-sample count whose __lt__ returns False, while
        # a float-subclass residual whose __float__ returns
        # nan was stored as nan (``_finite_float`` now reads
        # the carried value). Emptiness and the count's range
        # are read on the plain str/int each field carries —
        # ``int.__int__``, since ``int(value)`` would call the
        # subclass's own ``__int__`` — and the plain values
        # are what is stored.
        plain_id = _plain_str(self.id)
        plain_samples = int.__int__(self.samples)
        if not plain_id:
            raise ValueError(
                "drift alarm id must be a non-empty string: "
                f"got {plain_id!r}")
        if plain_samples < 1:
            raise ValueError(
                "drift alarm samples must be at least 1: "
                f"got {plain_samples!r}")
        object.__setattr__(self, "id", plain_id)
        object.__setattr__(self, "mean_residual_db", mean)
        object.__setattr__(self, "samples", plain_samples)

    def to_dict(self) -> dict:
        """JSON-friendly form, for the stream output and dashboards."""
        return {
            "id": self.id,
            "mean_residual_db": self.mean_residual_db,
            "samples": self.samples,
        }


@dataclass(frozen=True)
class DriftClassification:
    """What kind of drift a beacon has, and the evidence for it.

    ``verdict`` is one of ``"healthy"``, ``"battery-sag"``,
    ``"moved"``, ``"noisy"`` or ``"uncertain"`` — see the module
    docstring for what each signature looks like. ``floor`` is the
    floor whose window the verdict rests on — the beacon's own
    floor by default, or the floor asked for. ``mean_residual_db``
    and ``residual_std_db`` are the rolling window's mean and
    spread; ``time_slope_db_per_step`` and ``time_correlation``
    are the window's residual trend over time;
    ``revisit_delta_db`` is the mean change in residual at the same
    spot between visits (None when the device never revisited a
    spot — under five pairs — so the time trend is the only
    evidence); ``revisit_pairs`` is how many matched pairs that
    delta rests on; ``level_drop_db`` is how far the residual level
    fell from the first quarter to the last quarter of the floor's
    long history (None when the history is too short to split) —
    the check that keeps a steady offset from reading as a sag;
    ``level_drop_se_db`` is the standard error of that fall — how
    precisely the level drop is known (None when the history is
    too short to split) — the number that says whether the fall
    is real or noise: on a single loop the fall's standard error
    is about 1 dB while the slow sag's whole fall is under 1 dB,
    so the fall sits inside 1.5 standard errors of zero on most
    seeds and no significance gate can call it without also
    calling noise;
    ``late_decline_db`` is how far the level fell in the late
    interval — the mean of the last third of the history minus
    the mean of the middle third (None when the history is too
    short to split into thirds) — the check that keeps a step or
    a cliff in one interval from reading as a sag;
    ``spread_growth_db`` is how far the residual spread grew
    from the first third of the history to the last (None when
    the history is too short to estimate a spread per third) —
    the check that keeps a whole-walk noise excursion from
    reading as a sag through the longer history, since a dying
    battery gets noisier as it drains and an excursion does not;
    ``early_revisit_delta_db`` is the mean change in residual at
    revisited spots over the first two-thirds of the floor's long
    history — the decline before the late interval (None when
    fewer than five pairs match there) — the check that keeps a
    late cliff from reading as a sag through the short window,
    since a sag declines from the start and a cliff only declines
    late; ``mid_first_spread_growth_db`` is how far the residual
    spread grew from the first third of the history to the middle
    third (None when the history is too short to estimate a
    spread per third) — the check that keeps a noise excursion
    that starts early and keeps falling from reading as a sag
    through the short window, since a dying battery gets noisier
    as it drains and an excursion's middle third can read much
    quieter than its first; ``first_third_spread_db`` is the
    residual spread of the first third of the history (None when
    the history is too short to estimate a spread per third) —
    the check that keeps a beacon that was noisy from the start
    from reading as a sag through the short window, since a dying
    battery starts fresh and only gets noisy as it drains, while
    a noisy beacon already spreads past twice the expected noise
    in its first third; ``acceleration_db_per_step`` is how much
    the residual decline steepened across the history — the second
    half's slope minus the first half's (None when the history is
    too short to slope either half) — the number that says whether
    the decline accelerates the way a draining battery's must: the
    loss grows with the square of the charge used, so a sag's
    second half falls faster than its first, while a steady
    offset's slopes are pure noise in both halves. On a single
    loop the acceleration carries about 0.15 standard errors of
    signal — the sag's whole steepening is about 0.02 dB per
    reading against about 0.2 dB per reading of noise in the
    difference of two half-slopes — so no gate on it can call the
    sag without also calling noise, and it is carried for
    inspection, not gated on; ``long_history_readings`` is how
    many readings the floor's long history holds — the history
    the level drop, the late decline, the spread gates and the
    fallback trend all read, against the short window's
    ``samples`` — so a verdict says how much walk it rests on:
    40 readings on a single loop of the default walk, 80 on a
    doubled loop, 96 when a draining beacon goes dark part-way
    through a quadrupled one. A longer walk is more evidence,
    not a sharper threshold, and the count is what makes that
    visible; ``window_span_m`` is how much ground the window
    covers — the walked path from its oldest reading to its
    newest, in metres — so a verdict says how much ward its
    window rests on, not just how many readings: a 20-reading
    window spans 23.2 m at the end of the default walk but only
    3.8 m at the end of a quadrupled one, while a distance window
    spans its size by construction (None when the beacon was
    never heard, so there is no window to span);
    ``detrended_residual_std_db`` is the window's residual spread
    after removing its position pattern — the white spread the
    ``noisy`` verdict rests on, against ``residual_std_db``'s raw
    spread (None when the beacon was never heard, so there is no
    window to detrend); ``peer_excess_spread_db`` is how far
    that detrended spread exceeds the peer beacons' median
    detrended spread on the same floor, in quadrature —
    sqrt(max(0, own^2 - peer_median^2)) — the spread this
    beacon carries that its peers on the same walk do not: a
    dying radio adds its own noise, a step adds none, and the
    peers measure the walk's own noise-and-geometry floor, so
    the excess is the evidence the re-walk confirmation gates
    on (None when no peer was heard on the floor, so there is
    no floor to exceed); ``samples`` is the window size;
    ``reason`` says in words why this verdict was reached.

    Validated at construction (v0.156.0), to the same field
    standard ``confirm_battery_sag`` (v0.144.0) and the
    export/load audit (v0.137.0) already enforced on a
    classification after the fact: a non-empty id and reason,
    an int floor (a basement is a floor), a known verdict,
    finite evidence numbers normalised to float — spreads,
    standard errors, the window span and the peer excess not
    negative, correlations in [-1, 1] — counts of at least 0
    (a zero-sample unheard verdict is real), optional evidence
    either None or held to the same standard, and a battery
    report sequence span that does not run backwards. The
    whole input's types are checked before any emptiness,
    membership or range, so the error names the field that is
    actually bad. Consistency between fields is deliberately
    not gated beyond the sequence span: a hand-built or
    older-export classification may carry a revisit delta
    with few pairs, telemetry without a report count, or a
    long history shorter than the window, and the monitor's
    own shapes are the loose kind the re-walk confirmation
    already accepts. Re-audited in v0.173.0 — every field
    normalises to its plain builtin type (see
    ``__post_init__``).
    """

    id: str
    floor: int
    verdict: str
    mean_residual_db: float
    residual_std_db: float
    time_slope_db_per_step: float
    time_correlation: float
    revisit_delta_db: float | None
    revisit_pairs: int
    samples: int
    reason: str
    level_drop_db: float | None = None
    level_drop_se_db: float | None = None
    late_decline_db: float | None = None
    spread_growth_db: float | None = None
    early_revisit_delta_db: float | None = None
    mid_first_spread_growth_db: float | None = None
    first_third_spread_db: float | None = None
    acceleration_db_per_step: float | None = None
    long_history_readings: int | None = None
    window_span_m: float | None = None
    detrended_residual_std_db: float | None = None
    battery_telemetry_loss_db: float | None = None
    battery_report_count: int | None = None
    battery_report_first_seq: int | None = None
    battery_report_last_seq: int | None = None
    residual_distance_correlation: float | None = None
    peer_excess_spread_db: float | None = None

    def __post_init__(self) -> None:
        # Whole input first: every field's type and finiteness
        # before any emptiness, verdict membership or range, so
        # a nan peer excess beside an empty id names the excess.
        # Re-audited in v0.173.0, following the
        # ExcludedBeacon/DriftAlarm audit (v0.172.0): the text,
        # floor and counts did not normalise, and subclasses
        # can lie about the checks — an empty id or reason
        # whose __bool__ returns True constructed, a bogus
        # verdict whose __eq__ returns True passed membership,
        # a negative count whose __lt__ returns False
        # constructed, and a reversed report sequence span
        # likewise, while a falsy non-empty id was rejected.
        # Emptiness, membership, ranges and the sequence span
        # are now read on the plain str/int each field carries
        # (``int.__int__``, since ``int(value)`` would call the
        # subclass's own ``__int__``), the numbers already
        # normalise through ``_finite_float``, and the plain
        # values are what is stored.
        text = {}
        for field in ("id", "verdict", "reason"):
            value = getattr(self, field)
            if not isinstance(value, str):
                raise ValueError(
                    f"drift classification {field} must be a "
                    f"non-empty string: got {value!r}")
            text[field] = _plain_str(value)
        if (not isinstance(self.floor, int)
                or isinstance(self.floor, bool)):
            raise ValueError(
                "drift classification floor must be an int: "
                f"got {self.floor!r}")
        floor = int.__int__(self.floor)
        numbers = {}
        for field in ("mean_residual_db", "residual_std_db",
                      "time_slope_db_per_step",
                      "time_correlation"):
            numbers[field] = _finite_float(
                getattr(self, field), field)
        counts = {}
        for field in ("revisit_pairs", "samples"):
            value = getattr(self, field)
            if (not isinstance(value, int)
                    or isinstance(value, bool)):
                raise ValueError(
                    f"drift classification {field} must be an "
                    f"int of at least 0: got {value!r}")
            counts[field] = int.__int__(value)
        for field in ("revisit_delta_db", "level_drop_db",
                      "level_drop_se_db", "late_decline_db",
                      "spread_growth_db",
                      "early_revisit_delta_db",
                      "mid_first_spread_growth_db",
                      "first_third_spread_db",
                      "acceleration_db_per_step", "window_span_m",
                      "detrended_residual_std_db",
                      "battery_telemetry_loss_db",
                      "residual_distance_correlation",
                      "peer_excess_spread_db"):
            value = getattr(self, field)
            if value is not None:
                numbers[field] = _finite_float(value, field)
        for field in ("long_history_readings",
                      "battery_report_count",
                      "battery_report_first_seq",
                      "battery_report_last_seq"):
            value = getattr(self, field)
            if value is not None:
                if (not isinstance(value, int)
                        or isinstance(value, bool)):
                    raise ValueError(
                        f"drift classification {field} must be "
                        f"an int of at least 0: got {value!r}")
                counts[field] = int.__int__(value)
        # Then emptiness, membership and ranges, on plain values.
        for field in ("id", "reason"):
            if not text[field]:
                raise ValueError(
                    f"drift classification {field} must be a "
                    f"non-empty string: got {text[field]!r}")
        if text["verdict"] not in VERDICTS:
            raise ValueError(
                "drift classification verdict must be one of "
                f"{VERDICTS}: got {text['verdict']!r}")
        for field in ("residual_std_db", "level_drop_se_db",
                      "first_third_spread_db", "window_span_m",
                      "detrended_residual_std_db",
                      "peer_excess_spread_db"):
            if field in numbers and numbers[field] < 0:
                raise ValueError(
                    f"{field} must not be negative: "
                    f"got {numbers[field]!r}")
        for field in ("time_correlation",
                      "residual_distance_correlation"):
            if field in numbers and not (
                    -1.0 <= numbers[field] <= 1.0):
                raise ValueError(
                    f"{field} must be in [-1.0, 1.0]: "
                    f"got {numbers[field]!r}")
        for field, value in counts.items():
            if value < 0:
                raise ValueError(
                    f"drift classification {field} must be an "
                    f"int of at least 0: got {value!r}")
        first_seq = counts.get("battery_report_first_seq")
        last_seq = counts.get("battery_report_last_seq")
        if (first_seq is not None and last_seq is not None
                and last_seq < first_seq):
            raise ValueError(
                "drift classification battery_report_last_seq "
                f"({last_seq!r}) is before "
                "battery_report_first_seq "
                f"({first_seq!r})")
        for field, value in text.items():
            object.__setattr__(self, field, value)
        object.__setattr__(self, "floor", floor)
        for field, value in numbers.items():
            object.__setattr__(self, field, value)
        for field, value in counts.items():
            object.__setattr__(self, field, value)

    def to_dict(self) -> dict:
        """JSON-friendly form, for the stream output, the exported
        track rows, and dashboards. ``revisit_delta_db`` is null
        when the device never revisited a spot, so no delta was
        measured, and ``level_drop_db`` is null when the history
        was too short to split into quarters, and
        ``level_drop_se_db`` is null with it, and
        ``late_decline_db`` is null when it was too short to
        split into thirds, and ``spread_growth_db`` is null when
        it was too short to estimate a spread per third, and
        ``early_revisit_delta_db`` is null when fewer than five
        pairs match in the first two-thirds of the history, and
        ``mid_first_spread_growth_db`` is null when it was too
        short to estimate a spread per third, and
        ``first_third_spread_db`` is null when it was too short
        to estimate a spread per third, and
        ``acceleration_db_per_step`` is null when it was too short
        to slope either half, and ``long_history_readings`` is
        null when the classification was written before the
        history length was carried, and ``window_span_m`` is null
        when the classification was written before v0.79.0, which
        first carried how much ground the window covers, and
        ``detrended_residual_std_db`` is null when the
        classification was written before v0.85.0, which first
        carried the spread after removing the position pattern,
        and ``battery_telemetry_loss_db`` is null when fewer than
        ten battery reports were fed or the classification was
        written before v0.100.0, which first carried it, and
        ``battery_report_count`` / ``battery_report_first_seq``
        / ``battery_report_last_seq`` say how many reports the
        telemetry rests on and which steps they arrived at
        (null count before v0.106.0, null sequences when no
        report was fed); ``residual_distance_correlation`` is
        the long history's residual correlated with distance
        from the calibrated position — a displaced beacon's
        residual recovers with distance, a drain's does not
        (null when the history is too short to correlate, or
        the classification was written before v0.112.0);
        ``peer_excess_spread_db`` is the detrended spread's
        quadrature excess over the peer beacons' median
        detrended spread on the same floor — the spread a
        dying radio adds that a step does not (null when no
        peer was heard on the floor, or the classification
        was written before v0.114.0)."""
        return {
            "id": self.id,
            "floor": self.floor,
            "verdict": self.verdict,
            "mean_residual_db": self.mean_residual_db,
            "residual_std_db": self.residual_std_db,
            "time_slope_db_per_step": self.time_slope_db_per_step,
            "time_correlation": self.time_correlation,
            "revisit_delta_db": self.revisit_delta_db,
            "revisit_pairs": self.revisit_pairs,
            "samples": self.samples,
            "reason": self.reason,
            "level_drop_db": self.level_drop_db,
            "level_drop_se_db": self.level_drop_se_db,
            "late_decline_db": self.late_decline_db,
            "spread_growth_db": self.spread_growth_db,
            "early_revisit_delta_db": self.early_revisit_delta_db,
            "mid_first_spread_growth_db":
                self.mid_first_spread_growth_db,
            "first_third_spread_db": self.first_third_spread_db,
            "acceleration_db_per_step": self.acceleration_db_per_step,
            "long_history_readings": self.long_history_readings,
            "window_span_m": self.window_span_m,
            "detrended_residual_std_db": self.detrended_residual_std_db,
            "battery_telemetry_loss_db":
                self.battery_telemetry_loss_db,
            "battery_report_count": self.battery_report_count,
            "battery_report_first_seq":
                self.battery_report_first_seq,
            "battery_report_last_seq":
                self.battery_report_last_seq,
            "residual_distance_correlation":
                self.residual_distance_correlation,
            "peer_excess_spread_db": self.peer_excess_spread_db,
        }


@dataclass(frozen=True)
class RewalkConfirmation:
    """What a second device's re-walk says about a sag verdict.

    ``outcome`` is ``"confirmed"``, ``"refuted"`` or
    ``"inconclusive"`` — see ``confirm_battery_sag``.
    ``first_verdict`` and ``rewalk_verdict`` are the two walks'
    classifications of the same beacon, and
    ``rewalk_mean_residual_db`` and
    ``rewalk_battery_telemetry_loss_db`` are the re-walk
    numbers the outcome rests on (the latter None when the
    re-walk carried too few battery reports to compare).
    ``reason`` says in words why this outcome was reached.

    Validated at construction (v0.157.0), to the same field
    standard the export/load audit (v0.137.0) already enforced
    on a confirmation in a track row after the fact: a
    non-empty id and reason, a known outcome and two known
    verdicts, finite re-walk numbers normalised to float
    (the telemetry loss either None or finite), report
    counts of at least 0 or None, and a battery report
    sequence span that does not run backwards. The whole
    input's types are checked before any emptiness,
    membership or range, so the error names the field that
    is actually bad. Consistency between fields is
    deliberately not gated beyond the sequence span,
    matching the shapes ``confirm_battery_sag`` and
    hand-built confirmations pass: a non-sag first verdict
    read inconclusive with telemetry carried, no telemetry
    at all, telemetry without a report count and a
    one-sided sequence span still construct as before.
    Re-audited in v0.174.0 — every field normalises to its
    plain builtin type (see ``__post_init__``).
    """

    id: str
    outcome: str
    reason: str
    first_verdict: str
    rewalk_verdict: str
    rewalk_mean_residual_db: float
    rewalk_battery_telemetry_loss_db: float | None
    rewalk_battery_report_count: int | None = None
    rewalk_battery_report_first_seq: int | None = None
    rewalk_battery_report_last_seq: int | None = None

    def __post_init__(self) -> None:
        # Whole input first: every field's type and finiteness
        # before any emptiness, membership or range, so a nan
        # telemetry loss beside an empty id names the loss.
        # Re-audited in v0.174.0, following the
        # DriftClassification/LivePosition re-audit (v0.173.0):
        # the text and count fields did not normalise, and
        # subclasses can lie about the checks — an empty id
        # or reason whose __bool__ returns True constructed,
        # a bogus outcome or verdict whose __eq__ returns
        # True passed membership, negative counts and a
        # reversed battery-report sequence span whose __lt__
        # returns False constructed, and a falsy non-empty
        # id was rejected. Emptiness, membership, ranges and
        # the sequence span are now read on the plain str/int
        # each field carries (``int.__int__``, since
        # ``int(value)`` would call the subclass's own
        # ``__int__``), the numbers already normalise through
        # ``_finite_float``, and the plain values are stored.
        text = {}
        for field in ("id", "outcome", "reason", "first_verdict",
                      "rewalk_verdict"):
            value = getattr(self, field)
            if not isinstance(value, str):
                raise ValueError(
                    f"re-walk confirmation {field} must be a "
                    f"non-empty string: got {value!r}")
            text[field] = _plain_str(value)
        numbers = {"rewalk_mean_residual_db": _finite_float(
            self.rewalk_mean_residual_db,
            "rewalk_mean_residual_db")}
        if self.rewalk_battery_telemetry_loss_db is not None:
            numbers["rewalk_battery_telemetry_loss_db"] = (
                _finite_float(
                    self.rewalk_battery_telemetry_loss_db,
                    "rewalk_battery_telemetry_loss_db"))
        counts = {}
        for field in ("rewalk_battery_report_count",
                      "rewalk_battery_report_first_seq",
                      "rewalk_battery_report_last_seq"):
            value = getattr(self, field)
            if value is not None:
                if (not isinstance(value, int)
                        or isinstance(value, bool)):
                    raise ValueError(
                        f"re-walk confirmation {field} must be "
                        f"an int of at least 0: got {value!r}")
                counts[field] = int.__int__(value)
        # Then emptiness, membership and ranges, on plain values.
        for field in ("id", "reason"):
            if not text[field]:
                raise ValueError(
                    f"re-walk confirmation {field} must be a "
                    f"non-empty string: got {text[field]!r}")
        if text["outcome"] not in REWALK_OUTCOMES:
            raise ValueError(
                "re-walk confirmation outcome must be one of "
                f"{REWALK_OUTCOMES}: got {text['outcome']!r}")
        for field in ("first_verdict", "rewalk_verdict"):
            if text[field] not in VERDICTS:
                raise ValueError(
                    f"re-walk confirmation {field} must be one "
                    f"of {VERDICTS}: got {text[field]!r}")
        for field, value in counts.items():
            if value < 0:
                raise ValueError(
                    f"re-walk confirmation {field} must be an "
                    f"int of at least 0: got {value!r}")
        first_seq = counts.get("rewalk_battery_report_first_seq")
        last_seq = counts.get("rewalk_battery_report_last_seq")
        if (first_seq is not None and last_seq is not None
                and last_seq < first_seq):
            raise ValueError(
                "re-walk confirmation "
                "rewalk_battery_report_last_seq "
                f"({last_seq!r}) is before "
                "rewalk_battery_report_first_seq "
                f"({first_seq!r})")
        for field, value in text.items():
            object.__setattr__(self, field, value)
        for field, value in numbers.items():
            object.__setattr__(self, field, value)
        for field, value in counts.items():
            object.__setattr__(self, field, value)

    def to_dict(self) -> dict:
        """JSON-friendly form, for dashboards and work orders."""
        return {
            "id": self.id,
            "outcome": self.outcome,
            "reason": self.reason,
            "first_verdict": self.first_verdict,
            "rewalk_verdict": self.rewalk_verdict,
            "rewalk_mean_residual_db":
                self.rewalk_mean_residual_db,
            "rewalk_battery_telemetry_loss_db":
                self.rewalk_battery_telemetry_loss_db,
            "rewalk_battery_report_count":
                self.rewalk_battery_report_count,
            "rewalk_battery_report_first_seq":
                self.rewalk_battery_report_first_seq,
            "rewalk_battery_report_last_seq":
                self.rewalk_battery_report_last_seq,
        }


# --- confirm_battery_sag input audit (v0.144.0) ------------------
# Following the filter constructor audit (v0.143.0): the re-walk
# confirmation still took both classifications on trust. A
# non-classification crashed with AttributeError; an int or empty
# id, a bogus verdict and a re-walk from another floor confirmed
# anyway (a bogus re-walk verdict corroborated through the mean
# leg, which only excludes ``moved``); a nan telemetry fell
# through both bars into a middle-band inconclusive, an inf one
# confirmed, a bool read as 1.0 dB, a string crashed with
# TypeError and an int too large to convert crashed formatting
# the reason with OverflowError; a nan/inf/bool mean, a nan or
# out-of-range distance correlation and a nan/inf/negative peer
# excess all confirmed (nan compares False to everything, so
# every gate read as passed or untriggered); report sequences
# took bools, floats and negatives, a reversed span read as a
# short-span inconclusive, and a negative/bool/string report
# count rode through onto the confirmation. Fields the outcome
# never reads were unchecked too, so a nan ``samples`` or
# ``residual_std_db`` confirmed, and a bad re-walk behind a
# non-sag first verdict (or no telemetry) was never looked at.
# Both classifications are now validated whole first — the same
# field standard the export/load audit (v0.137.0) enforces on a
# classification in a track row — and raise ValueError before
# any outcome exists, while every shape the monitor and the
# hand-built test classifications legitimately pass still
# confirms, refutes or reads inconclusive as before: int
# numbers, None optional evidence, a zero-sample unheard
# verdict and a non-sag first verdict included.

_VERDICTS = ("healthy", "battery-sag", "moved", "noisy",
             "uncertain")


def _check_classification_number(value, label: str,
                                 kind: str = "finite") -> None:
    """One classification number: finite, and in its range.

    ``_check_finite_number`` rejects bools, strings and
    nan/inf, but ``math.isfinite`` on an int too large to
    convert raises OverflowError, so that is folded into the
    same ValueError here (as in the filter audit).
    """
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)):
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(
            f"{label} must be a finite number: got {value!r}")
    if kind == "nonnegative" and value < 0:
        raise ValueError(
            f"{label} must not be negative: got {value!r}")
    if kind == "correlation" and not -1.0 <= value <= 1.0:
        raise ValueError(
            f"{label} must be in [-1.0, 1.0]: got {value!r}")


def _check_classification_count(value, label: str) -> None:
    if (not isinstance(value, int) or isinstance(value, bool)
            or value < 0):
        raise ValueError(
            f"{label} must be an int of at least 0: "
            f"got {value!r}")


def _check_classification(value, label: str) -> None:
    """One classification whole, before any outcome exists."""
    if not isinstance(value, DriftClassification):
        raise ValueError(
            f"{label} must be a DriftClassification: "
            f"got {value!r}")
    if not isinstance(value.id, str) or not value.id:
        raise ValueError(
            f"{label} id must be a non-empty string: "
            f"got {value.id!r}")
    if (not isinstance(value.floor, int)
            or isinstance(value.floor, bool)):
        raise ValueError(
            f"{label} floor must be an int: got {value.floor!r}")
    if value.verdict not in _VERDICTS:
        raise ValueError(
            f"{label} verdict must be one of {_VERDICTS}: "
            f"got {value.verdict!r}")
    _check_classification_number(
        value.mean_residual_db, f"{label} mean_residual_db")
    _check_classification_number(
        value.residual_std_db, f"{label} residual_std_db",
        "nonnegative")
    _check_classification_number(
        value.time_slope_db_per_step,
        f"{label} time_slope_db_per_step")
    _check_classification_number(
        value.time_correlation, f"{label} time_correlation",
        "correlation")
    _check_classification_count(
        value.revisit_pairs, f"{label} revisit_pairs")
    _check_classification_count(value.samples, f"{label} samples")
    if not isinstance(value.reason, str) or not value.reason:
        raise ValueError(
            f"{label} reason must be a non-empty string: "
            f"got {value.reason!r}")
    for field, kind in (
            ("revisit_delta_db", "finite"),
            ("level_drop_db", "finite"),
            ("level_drop_se_db", "nonnegative"),
            ("late_decline_db", "finite"),
            ("spread_growth_db", "finite"),
            ("early_revisit_delta_db", "finite"),
            ("mid_first_spread_growth_db", "finite"),
            ("first_third_spread_db", "nonnegative"),
            ("acceleration_db_per_step", "finite"),
            ("window_span_m", "nonnegative"),
            ("detrended_residual_std_db", "nonnegative"),
            ("battery_telemetry_loss_db", "finite"),
            ("residual_distance_correlation", "correlation"),
            ("peer_excess_spread_db", "nonnegative")):
        optional = getattr(value, field)
        if optional is not None:
            _check_classification_number(
                optional, f"{label} {field}", kind)
    for field in ("long_history_readings", "battery_report_count",
                  "battery_report_first_seq",
                  "battery_report_last_seq"):
        optional = getattr(value, field)
        if optional is not None:
            _check_classification_count(
                optional, f"{label} {field}")
    if (value.battery_report_first_seq is not None
            and value.battery_report_last_seq is not None
            and value.battery_report_last_seq
            < value.battery_report_first_seq):
        raise ValueError(
            f"{label} battery_report_last_seq "
            f"({value.battery_report_last_seq!r}) is before "
            f"battery_report_first_seq "
            f"({value.battery_report_first_seq!r})")


def _check_confirm_inputs(first, rewalk) -> None:
    """Both classifications whole, then that they are one beacon
    on one floor, before any outcome exists — so a bad re-walk
    cannot hide behind a non-sag first verdict or missing
    telemetry, and a verdict from another floor is not confirmed
    against this floor's re-walk."""
    _check_classification(first, "first")
    _check_classification(rewalk, "rewalk")
    if first.id != rewalk.id:
        raise ValueError(
            "re-walk confirmation needs the same beacon on both "
            f"walks: got {first.id!r} and {rewalk.id!r}")
    if first.floor != rewalk.floor:
        raise ValueError(
            "re-walk confirmation needs the same floor on both "
            f"walks: beacon {first.id!r} first read on floor "
            f"{first.floor}, re-walk on floor {rewalk.floor}")


def confirm_battery_sag(first: DriftClassification,
                        rewalk: DriftClassification
                        ) -> RewalkConfirmation:
    """Confirm or refute a ``battery-sag`` verdict by re-walk.

    ``first`` is the classification that called the sag;
    ``rewalk`` is a fresh monitor's classification of the same
    beacon from a second device walking the ward again later,
    fed that walk's battery reports as well as its readings.
    The re-walk carries evidence the first walk does not: a
    drain keeps draining, so its reported level keeps falling
    and predicts further RSSI loss, while a step change sits
    at its new level and its reports — honest ones, or a
    drifting bias that has stopped or saturated against zero —
    predict no further loss at all. No statistic on the first
    walk separates those inside the consistent-fall band
    (spread, late decline and timing alignment were each
    measured and rejected, v0.103.0/v0.104.0); the re-walk is
    the evidence with a later clock in it.

    Confirmed when the re-walk's reported decline predicts at
    least the telemetry gate's 1.5 dB of further loss and the
    re-walk's RSSI corroborates it — the re-walk itself reads
    ``battery-sag``, or its mean residual sits past the sag
    mean gate (-1.5 dB) on a re-walk that does not itself
    read ``moved``: a displaced beacon's deep mean is the
    move's signature, not a drain's, so a ``moved`` re-walk
    corroborates nothing through the mean leg and lands
    inconclusive however deep its mean sits (measured
    v0.111.0 — it removes a third of the moved-away fake
    confirmations at a cost of 2 of 120 canonical genuine).
    The mean leg also needs the re-walk's residual not to
    climb with distance from the calibrated position
    (correlation under 0.6 over the long history): a
    beacon displaced away reads weakest near its corner
    and recovers with distance, while a drain loses the
    same dB everywhere, and gating on that removes most of
    the moved-away fakes the verdict gate left standing
    (40 to 14 of 60) at a cost of 1 of 120 canonical
    genuine (measured v0.112.0). A re-walk carrying no
    correlation — an older classification, a short history
    — is judged on the verdict and mean alone, as before.
    Either corroboration leg also needs the beacon to be
    spread past its peers: its detrended residual spread
    must exceed the peer beacons' median detrended spread
    on the same walk, in quadrature, by at least
    ``REWALK_PEER_EXCESS_SPREAD_MIN_DB``. A dying radio adds
    its own noise and a step adds none, so a re-walk whose
    spread is only the walk's own noise-and-geometry floor
    — the floor the peers measure on that device and path —
    corroborates nothing however it reads, sag verdict
    included; that is the leg the earlier gates could not
    reach, and gating it removes most of the sag-leg fakes
    (33 to 8 across the measured variants) at a cost of
    22 of 376 genuine confirmations (measured v0.114.0).
    A re-walk carrying no peer excess — an older
    classification, no peer heard — is judged as before.
    Refuted when the re-walk's reports
    predict under 0.5 dB of further loss and the re-walk does
    not itself read ``battery-sag``: the decline stopped,
    which a drain's cannot. Everything else is inconclusive —
    no telemetry on the re-walk, a prediction between the two
    bars (a one-loop re-walk of a genuine drain predicts only
    about 1 dB, and a still-drifting bias saturating against
    zero predicts about 1.2 dB, so the middle band is where
    both honest limits live), strong telemetry the RSSI does
    not corroborate, or flat reports on a re-walk that reads
    sag anyway. A re-walk whose battery reports span fewer
    than ``REWALK_MIN_REPORT_SPAN`` sequence steps is also
    inconclusive however its prediction reads: the edge means
    sit too close together for a genuine drain to predict
    anything yet, so a short span refutes drains it has not
    watched long enough (measured v0.107.0). A first verdict
    that is not ``battery-sag`` has nothing to confirm and is
    inconclusive by construction. The two classifications must
    name the same beacon on the same floor.

    Both classifications are validated whole first (v0.144.0)
    and raise ValueError before any outcome exists — a bogus
    verdict, a nan/inf/bool telemetry, mean, correlation or
    peer excess, a malformed report count/sequence, or any
    other field outside the standard a classification in a
    track row already meets — so a bad input fails where it
    was made instead of confirming, refuting or reading
    inconclusive on numbers that were never measured.
    """
    _check_confirm_inputs(first, rewalk)
    telemetry = rewalk.battery_telemetry_loss_db

    def outcome(name: str, reason: str) -> RewalkConfirmation:
        return RewalkConfirmation(
            id=first.id, outcome=name, reason=reason,
            first_verdict=first.verdict,
            rewalk_verdict=rewalk.verdict,
            rewalk_mean_residual_db=rewalk.mean_residual_db,
            rewalk_battery_telemetry_loss_db=telemetry,
            rewalk_battery_report_count=(
                rewalk.battery_report_count),
            rewalk_battery_report_first_seq=(
                rewalk.battery_report_first_seq),
            rewalk_battery_report_last_seq=(
                rewalk.battery_report_last_seq))

    if first.verdict != "battery-sag":
        return outcome(
            "inconclusive",
            f"first verdict is {first.verdict!r}, not "
            "'battery-sag': nothing to confirm")
    if telemetry is None:
        return outcome(
            "inconclusive",
            "re-walk carried too few battery reports to "
            "compare: a re-walk without telemetry cannot "
            "separate a continuing drain from a level step")
    if (rewalk.battery_report_first_seq is not None
            and rewalk.battery_report_last_seq is not None
            and rewalk.battery_report_last_seq
            - rewalk.battery_report_first_seq
            < REWALK_MIN_REPORT_SPAN):
        span = (rewalk.battery_report_last_seq
                - rewalk.battery_report_first_seq)
        return outcome(
            "inconclusive",
            f"re-walk battery reports span only {span} steps "
            f"(under the {REWALK_MIN_REPORT_SPAN}-step minimum): "
            "the first and last report means sit too close "
            "together for a continuing drain to predict "
            "anything yet, so this re-walk has not watched "
            "long enough to decide — walk it again, longer")
    if telemetry >= TELEMETRY_PREDICTED_LOSS_MIN_DB:
        distance_correlation = (
            rewalk.residual_distance_correlation)
        distance_pattern = (
            distance_correlation is not None
            and distance_correlation
            >= REWALK_DISTANCE_CORRELATION_MAX)
        corroborates = (
            rewalk.verdict == "battery-sag"
            or (rewalk.verdict != "moved"
                and not distance_pattern
                and rewalk.mean_residual_db
                <= SAG_MEAN_MAX_DB))
        peer_excess = rewalk.peer_excess_spread_db
        if (corroborates and peer_excess is not None
                and peer_excess
                < REWALK_PEER_EXCESS_SPREAD_MIN_DB):
            return outcome(
                "inconclusive",
                "re-walk reports predict "
                f"{telemetry:.2f} dB of further loss and the "
                "re-walk RSSI reads as corroboration "
                f"(verdict {rewalk.verdict!r}, mean residual "
                f"{rewalk.mean_residual_db:.2f} dB), but the "
                "beacon is not spread past its peers: its "
                "detrended spread exceeds the peer beacons' "
                f"median by only {peer_excess:.2f} dB in "
                "quadrature, under the "
                f"{REWALK_PEER_EXCESS_SPREAD_MIN_DB:.1f} dB a "
                "dying radio's own noise adds — a step "
                "carries only the walk's own spread, so this "
                "corroborates nothing until the beacon is "
                "checked")
        if corroborates:
            return outcome(
                "confirmed",
                "re-walk reports predict "
                f"{telemetry:.2f} dB of further loss and the "
                "re-walk RSSI corroborates it "
                f"(verdict {rewalk.verdict!r}, mean residual "
                f"{rewalk.mean_residual_db:.2f} dB): the drain "
                "is still draining")
        if (rewalk.verdict == "moved"
                and rewalk.mean_residual_db <= SAG_MEAN_MAX_DB):
            return outcome(
                "inconclusive",
                "re-walk reports predict "
                f"{telemetry:.2f} dB of further loss and its "
                f"mean residual is {rewalk.mean_residual_db:.2f} "
                "dB, but the re-walk itself reads 'moved': a "
                "displaced beacon reads that deep without "
                "draining, so the mean corroborates nothing "
                "until the beacon's position is checked")
        if (distance_pattern
                and rewalk.mean_residual_db <= SAG_MEAN_MAX_DB):
            return outcome(
                "inconclusive",
                "re-walk reports predict "
                f"{telemetry:.2f} dB of further loss and its "
                f"mean residual is {rewalk.mean_residual_db:.2f} "
                "dB, but its residual climbs with distance "
                "from the calibrated position (correlation "
                f"{distance_correlation:.2f}): a beacon "
                "displaced away from the ward reads weakest "
                "near its corner and recovers with distance, "
                "while a drain loses the same dB everywhere, "
                "so the mean corroborates nothing until the "
                "beacon's position is checked")
        return outcome(
            "inconclusive",
            "re-walk reports predict "
            f"{telemetry:.2f} dB of further loss but the "
            "re-walk RSSI does not corroborate it "
            f"(verdict {rewalk.verdict!r}, mean residual "
            f"{rewalk.mean_residual_db:.2f} dB)")
    if telemetry < REWALK_REFUTED_TELEMETRY_MAX_DB:
        if rewalk.verdict == "battery-sag":
            return outcome(
                "inconclusive",
                "re-walk reports predict only "
                f"{telemetry:.2f} dB of further loss yet the "
                "re-walk itself reads 'battery-sag': the two "
                "evidence sources disagree")
        return outcome(
            "refuted",
            "re-walk reports predict only "
            f"{telemetry:.2f} dB of further loss and the "
            f"re-walk reads {rewalk.verdict!r}: the decline "
            "stopped, as a step's does and a drain's cannot")
    return outcome(
        "inconclusive",
        "re-walk reports predict "
        f"{telemetry:.2f} dB of further loss, between the "
        f"{REWALK_REFUTED_TELEMETRY_MAX_DB} dB refutation bar "
        f"and the {TELEMETRY_PREDICTED_LOSS_MIN_DB} dB "
        "confirmation gate: too much decline to refute, too "
        "little to confirm — walk it again, longer")


# --- DriftMonitor constructor input audit (v0.142.0) -------------
# Following the PositioningEngine audit (v0.141.0): the monitor
# every tracker wraps still took its configuration on trust. A
# string/dict layout and a non-``Beacon`` entry crashed with
# AttributeError, and a duplicated beacon id silently overwrote
# the earlier beacon in the id dict (and shared one set of
# windows between the two). The count tunables were compared, not
# checked: a nan ``window``/``min_samples``/``revisit_gap``/
# ``long_window`` passed every comparison (nan compares False to
# everything) and constructed, a fractional or float ``window``/
# ``history``/``long_window`` crashed inside the first
# observation's deque, a bool ``min_samples``/``revisit_gap`` read
# as 1, and a string count crashed with TypeError. The float
# tunables were the same: a bool read as 1.0, a nan/inf threshold,
# noise level, radius, floor model or battery loss constructed
# fine — a nan ``drift_threshold_db`` never alarms, an inf
# ``noise_db`` never reads noisy, a nan ``window_distance_m``
# rode along unchecked under the readings unit, which never
# reads it — and a string one crashed with TypeError. The
# constructor now validates the whole input first and raises
# ValueError before any state exists, while every shape the
# library legitimately passes still constructs: a tuple or
# single-beacon layout, int float-tunables, a zero
# ``floor_attenuation_db``, ``long_window=None`` (the full
# history) and a valid distance window under either unit.


def _check_monitor_inputs(beacons, window, window_unit,
                          window_distance_m, drift_threshold_db,
                          min_samples, noise_db, history,
                          revisit_gap, revisit_radius_m,
                          floor_height_m, floor_attenuation_db,
                          long_window,
                          battery_max_rssi_loss_db) -> tuple:
    """The monitor configuration whole, before any state exists.

    Returns ``(layout, long_window)``: the layout as a fresh
    list, so mutating the caller's list afterwards cannot
    rewrite a running monitor's beacons, and the long window
    resolved (None means the full history).
    """
    if not isinstance(beacons, (list, tuple)):
        raise ValueError(
            f"beacons must be a list or tuple of Beacon: "
            f"got {beacons!r}")
    if len(beacons) < 1:
        raise ValueError("drift monitor needs at least one beacon")
    seen = set()
    for beacon in beacons:
        if not isinstance(beacon, Beacon):
            raise ValueError(f"not a Beacon: {beacon!r}")
        if beacon.id in seen:
            raise ValueError(
                f"duplicate beacon id {beacon.id!r}: one beacon "
                f"cannot count twice in a layout")
        seen.add(beacon.id)
    for label, count in (("window", window),
                         ("min_samples", min_samples),
                         ("history", history),
                         ("revisit_gap", revisit_gap),
                         ("long_window", long_window)):
        if count is None and label == "long_window":
            continue
        if (not isinstance(count, int)
                or isinstance(count, bool)
                or count < 1):
            raise ValueError(
                f"{label} must be an int of at least 1: "
                f"got {count!r}")
    if window_unit not in WINDOW_UNITS:
        raise ValueError(
            "window_unit must be one of "
            f"{', '.join(WINDOW_UNITS)}: got {window_unit!r}")
    for label, value, allow_zero in (
            ("window_distance_m", window_distance_m, False),
            ("drift_threshold_db", drift_threshold_db, False),
            ("noise_db", noise_db, False),
            ("revisit_radius_m", revisit_radius_m, False),
            ("floor_height_m", floor_height_m, False),
            ("floor_attenuation_db", floor_attenuation_db, True),
            ("battery_max_rssi_loss_db",
             battery_max_rssi_loss_db, False)):
        _check_finite_number(value, label)
        if (value < 0 if allow_zero else value <= 0):
            raise ValueError(
                f"{label} must be "
                f"{'non-negative' if allow_zero else 'positive'}: "
                f"got {value!r}")
    if min_samples > window:
        raise ValueError(
            "min_samples cannot exceed window: "
            f"got min_samples={min_samples}, window={window}")
    if history < window:
        raise ValueError(
            "history must be at least window: "
            f"got history={history}, window={window}")
    if long_window is None:
        long_window = history
    if long_window < window:
        raise ValueError(
            "long_window must be at least window: "
            f"got long_window={long_window}, window={window}")
    if long_window > history:
        raise ValueError(
            "long_window cannot exceed history: "
            f"got long_window={long_window}, history={history}")
    return list(beacons), long_window


class DriftMonitor:
    """Watch a stream of observations for beacons drifting off calibration.

    ``window`` is how many recent readings per beacon per floor the
    rolling mean covers — each beacon keeps one window per floor it
    was heard on, and the alarm and the classification read the
    window for the beacon's own floor by default, so a verdict on
    a multi-floor walk always rests on the beacon's own geometry
    instead of whichever floor the window happens to cover.
    ``window_unit`` is what the window is measured in —
    ``"readings"`` keeps the last ``window`` readings (the
    default), ``"distance"`` keeps the readings covering the last
    ``window_distance_m`` metres of walked path, so the window
    covers the same ground however densely the walk is sampled —
    and ``window_distance_m`` is that distance (24 m by default,
    the ground the 20-reading window covers on the default walk).
    The default stays readings: on the simulated walks a distance
    window costs slow-sag detection (its mean is diluted by
    fresher readings) without repairing the moved beacon on a
    quadrupled loop, whose verdict rides the long-history route
    either way — see the README v0.79.0 notes for the measured
    comparison. A time window is not offered: on evenly-spaced
    walks it holds exactly the last 20 readings, so its tallies
    are identical to readings, and it would need timestamps the
    monitor does not receive.
    ``drift_threshold_db`` is the mean residual that trips an alarm
    (5 dB by default, matching the survey health check);
    ``min_samples`` is how many readings a beacon needs in its
    window before it can alarm at all. ``noise_db`` is the
    deployment's expected RSSI noise (2 dB by default, matching the
    simulator) — the noisy verdict fires when a beacon's residual
    spread is more than twice it. ``history`` is how many readings
    per beacon are kept for revisit matching (500 by default, long
    enough for two loops of the default walk); ``revisit_gap`` is
    how many readings must separate two visits to the same spot
    before they count as a revisit, and ``revisit_radius_m`` is how
    close two readings must be to count as the same spot.
    ``floor_height_m`` and ``floor_attenuation_db`` are the floor
    model for multi-floor positions (3 m and 15 dB by default,
    matching the simulator): the predicted RSSI for a beacon on
    another floor accounts for the vertical gap and the slab, and
    revisit pairs only match readings on the same floor.
    ``long_window`` is how many recent readings per beacon per
    floor the long history covers (the full history by default):
    the sag check consults it for a slow drain the short window's
    mean cannot see, and the moved check consults it for a spread
    the short window's readings cannot settle, while the alarm and
    the noisy verdict keep reading the short window. It must be at
    least ``window`` and at most ``history``.
    ``battery_max_rssi_loss_db`` is the battery model's loss at
    an empty cell (6 dB by default, matching ``BatteryModel``),
    used to convert a reported battery decline into the RSSI
    loss it predicts — see ``observe_battery``.

    The configuration is validated whole at construction
    (v0.142.0) and raises ValueError eagerly — the layout must
    be a list or tuple of at least one ``Beacon`` with unique
    ids, the counts (``window``, ``min_samples``, ``history``,
    ``revisit_gap``, ``long_window``) ints of at least 1 with
    ``min_samples`` no more than ``window`` and ``window`` no
    more than ``long_window`` no more than ``history``, and the
    float tunables finite numbers of the right sign under
    either window unit — so a bad configuration fails where it
    was made instead of never alarming, or crashing inside the
    first observation.
    """

    def __init__(self, beacons: list[Beacon],
                 window: int = DEFAULT_WINDOW,
                 window_unit: str = DEFAULT_WINDOW_UNIT,
                 window_distance_m: float = DEFAULT_WINDOW_DISTANCE_M,
                 drift_threshold_db: float = DEFAULT_DRIFT_THRESHOLD_DB,
                 min_samples: int = DEFAULT_MIN_SAMPLES,
                 noise_db: float = DEFAULT_NOISE_DB,
                 history: int = DEFAULT_HISTORY,
                 revisit_gap: int = DEFAULT_REVISIT_GAP,
                 revisit_radius_m: float = DEFAULT_REVISIT_RADIUS_M,
                 floor_height_m: float = DEFAULT_FLOOR_HEIGHT_M,
                 floor_attenuation_db: float = DEFAULT_FLOOR_ATTENUATION_DB,
                 long_window: int | None = None,
                 battery_max_rssi_loss_db: float =
                 DEFAULT_BATTERY_MAX_RSSI_LOSS_DB):
        beacons, long_window = _check_monitor_inputs(
            beacons, window, window_unit, window_distance_m,
            drift_threshold_db, min_samples, noise_db, history,
            revisit_gap, revisit_radius_m, floor_height_m,
            floor_attenuation_db, long_window,
            battery_max_rssi_loss_db)
        self._beacons = {b.id: b for b in beacons}
        self._window = window
        self._window_unit = window_unit
        self._window_distance_m = window_distance_m
        self._history_len = history
        self._long_window = long_window
        self._threshold = drift_threshold_db
        self._min_samples = min_samples
        self._noise_db = noise_db
        self._revisit_gap = revisit_gap
        self._revisit_radius_m = revisit_radius_m
        self._floor_height_m = floor_height_m
        self._floor_attenuation_db = floor_attenuation_db
        self._battery_max_rssi_loss_db = battery_max_rssi_loss_db
        # Reported battery levels per beacon, in arrival order,
        # each stamped with the step sequence it arrived at —
        # (seq, level). Telemetry is not tied to a floor or a
        # reference — the beacon reports its own charge — so no
        # restart ever clears it; only reset() does. Bounded by
        # the history length like every other per-beacon record.
        # The stamp is what lets a sparse report stream be told
        # from a dense one after the fact: the predicted loss
        # averages the first and last five reports, and without
        # their sequences a report every eighth step (whose edge
        # means sit well inside the walk) is indistinguishable
        # from one every step (see the README v0.106.0 notes).
        self._battery_reports: dict[
            str, deque[tuple[int, float]]] = {
            b.id: deque(maxlen=history) for b in beacons}
        # (sequence, x, y, floor, residual) per beacon per floor: the
        # rolling window for the alarm and the classification — one
        # window per floor, so the verdict on a multi-floor walk
        # rests on the beacon's own floor instead of whichever floor
        # a single mixed window happens to cover — and the longer
        # history, per beacon, for classification.
        self._observations: dict[str, dict[int, deque[tuple[int, float, float, int, float]]]] = {
            b.id: {} for b in beacons}
        # The long window per beacon per floor: the same readings as
        # the rolling window, kept longer — the slow-drift evidence.
        # A slow drain barely moves the short window's mean (on the
        # two-floor walk the own-floor window averages a fresh loop
        # with a drained one), but across the long window the
        # decline at revisited spots is measurable, so the sag
        # check consults this window, and the fast-sag fallback
        # reads its trend from it too, while the alarm and the
        # moved and noisy verdicts all keep reading the short one.
        self._long_observations: dict[str, dict[int, deque[tuple[int, float, float, int, float]]]] = {
            b.id: {} for b in beacons}
        self._history: dict[str, deque[tuple[int, float, float, int, float]]] = {
            b.id: deque(maxlen=history) for b in beacons}
        # The raw RSSI levels per beacon — (sequence, x, y, floor,
        # observed dBm) — kept alongside the residual history and
        # never restarted. A residual is the observed level minus
        # the level predicted at the consensus (estimated)
        # position, so a reference change writes a step into every
        # residual that straddles it, and the long history is
        # restarted to remove that step — which also removes the
        # pre-change decline a slow sag had built up. The raw
        # level is never touched by the reference, so it needs no
        # restart: a revisit comparison on raw levels — later
        # minus earlier at the same spot — cancels the path
        # pattern (the same spot reads the same distance) and
        # carries the genuine decline across the restart. The
        # restart clears the residual history only; the raw
        # history survives it, bounded by the same history
        # length. Cleared by reset(), and a fresh monitor starts
        # with none.
        self._raw_history: dict[str, deque[tuple[int, float, float, int, float]]] = {
            b.id: deque(maxlen=history) for b in beacons}
        # The full raw RSSI vector per reading — (sequence, floor,
        # {beacon_id: observed dBm}) — kept alongside the raw
        # histories and, like them, never restarted. It is what
        # the raw route's third read pairs on: positions
        # recomputed from the other beacons' levels alone,
        # leaving the beacon under test out of its own estimate
        # (see _loo_raw_revisit_delta). Bounded by the same
        # history length, cleared by reset().
        self._raw_vectors: deque[tuple[int, int, dict[str, float]]] = (
            deque(maxlen=history))
        # Floors whose long history was restarted against a new
        # consensus reference — see reset_long_history. While a
        # restarted floor's long history holds no more readings
        # than the short window, the fallback and long-history
        # sag routes stay silent (see classify): a fresh restart
        # leaves a short history behind, and a step the
        # exclusion writes into it afterwards reads as a decline
        # across a handful of readings. A floor that was never
        # restarted is not guarded — a short history there means
        # the beacon was heard few times, which is legitimate
        # evidence, not a fresh restart. Cleared by reset(),
        # and a fresh monitor starts with none.
        self._long_history_restarted: set[int] = set()
        self._seq = 0

    def _window_floor(self, beacon_id: str, floor: int | None) -> int:
        """Which floor's window to read: the floor asked for, or the
        beacon's own floor — the floor it is mounted on."""
        beacon = self._beacons[beacon_id]
        return beacon.floor if floor is None else floor

    def _window_for(self, beacon_id: str, floor: int
                ) -> deque[tuple[int, float, float, int, float]]:
        """The rolling window for one beacon on one floor — an empty
        deque when it was never heard there."""
        return self._observations[beacon_id].get(
            floor, deque(maxlen=self._window))

    def _trim_window(self, window: deque[tuple[int, float, float, int,
                                               float]]) -> None:
        """Drop the oldest readings while the window spans more
        than ``window_distance_m`` metres of walked path.

        The comparison is strict: a span of exactly the size
        keeps the readings, so a window whose oldest reading sits
        exactly one size back is the whole window. On the default
        walk the last 21 readings span 24.0 m in exact arithmetic
        and 24.000000000000004 m as computed, so the 24 m window
        holds exactly the 20 readings the count window holds
        there — and the sweeps pin that.
        """
        while (len(window) > 1
               and _window_span_m(window) > self._window_distance_m):
            window.popleft()

    def _long_window_for(self, beacon_id: str, floor: int
                ) -> deque[tuple[int, float, float, int, float]]:
        """The long window for one beacon on one floor — an empty
        deque when it was never heard there. The slow-drift
        evidence: the same readings as the rolling window, kept
        longer, so a decline spread over several loops is still
        measurable after the short window has forgotten the fresh
        readings it started from."""
        return self._long_observations[beacon_id].get(
            floor, deque(maxlen=self._long_window))

    def observe(self, position: tuple[float, float]
                | tuple[float, float, int],
                rssi: dict[str, float]) -> None:
        """Feed one observation: the device's position and the RSSI heard.

        ``position`` is ``(x, y)`` on a single floor, or ``(x, y,
        floor)`` in a multi-floor building (a two-tuple means floor
        0). The predicted RSSI is the 3D distance — the vertical gap
        is ``floor_height_m`` per floor of separation — minus the
        slab attenuation for a beacon on a different floor from the
        device, the same model the simulator uses, so a healthy
        beacon heard through a floor does not read as drift. The
        reading lands in that floor's window for the beacon, so
        each floor's window holds only readings taken on that
        floor. Beacons not in the monitor's beacon set are ignored
        rather than failing the stream.

        The whole observation is validated before any of it is
        recorded (v0.129.0): a non-finite position or RSSI used
        to land in the windows as a nan residual — no alarm, no
        verdict, just evidence quietly ruined — a string crashed
        with TypeError after the sequence had advanced, and a
        fractional or boolean floor keyed its own window. A
        rejected observation changes nothing.
        """
        if not isinstance(position, (tuple, list)):
            raise ValueError(
                "drift monitor needs an (x, y) or (x, y, floor) "
                f"position; got {position!r}")
        if len(position) == 2:
            x, y, floor = position[0], position[1], 0
        elif len(position) == 3:
            x, y, floor = position
        else:
            raise ValueError(
                "drift monitor needs an (x, y) or (x, y, floor) "
                f"position; got {len(position)} values")
        _check_finite_number(x, "position x")
        _check_finite_number(y, "position y")
        if not isinstance(floor, int) or isinstance(floor, bool):
            raise ValueError(
                f"position floor must be an int: got {floor!r}")
        _check_rssi(rssi, self._beacons)
        self._seq += 1
        self._raw_vectors.append((self._seq, floor, {
            beacon_id: observed for beacon_id, observed in rssi.items()
            if beacon_id in self._beacons}))
        for beacon_id, observed in rssi.items():
            beacon = self._beacons.get(beacon_id)
            if beacon is None:
                continue
            dz = self._floor_height_m * abs(floor - beacon.floor)
            distance = math.hypot(x - beacon.x, y - beacon.y, dz)
            predicted = distance_to_rssi(
                distance, beacon.rssi_at_1m, beacon.path_loss_exponent)
            if beacon.floor != floor:
                predicted -= self._floor_attenuation_db
            entry = (self._seq, x, y, floor, observed - predicted)
            windows = self._observations[beacon_id]
            if floor not in windows:
                # In distance mode the count must never trim the
                # window — the span does that — so the deque is
                # bounded by the history instead, which a
                # per-floor window can never exceed (it is a
                # subset of the beacon's history).
                windows[floor] = deque(maxlen=(
                    self._history_len
                    if self._window_unit == "distance"
                    else self._window))
            windows[floor].append(entry)
            if self._window_unit == "distance":
                self._trim_window(windows[floor])
            long_windows = self._long_observations[beacon_id]
            if floor not in long_windows:
                long_windows[floor] = deque(maxlen=self._long_window)
            long_windows[floor].append(entry)
            self._history[beacon_id].append(entry)
            self._raw_history[beacon_id].append(
                (self._seq, x, y, floor, observed))

    def observe_battery(self, battery: dict[str, float],
                        seq: int | None = None) -> None:
        """Feed reported battery levels: ``{beacon_id: level}``.

        Levels are fractions of full charge in [0, 1], as the
        beacon reports them — noisy and quantised is fine, the
        classifier averages the first and last few reports.
        Unknown beacon ids are ignored rather than failing the
        stream, the same convention as ``observe``; a level
        outside [0, 1] is a malformed report and raises.

        ``seq`` is the step sequence the reports arrived at, so
        a report can be aligned with the readings around it
        when reporting is sparse or dropouts break index
        alignment. It defaults to the monitor's own observation
        count — a report fed after ``observe`` for step N (as
        ``feed`` does) is stamped N, one fed before any
        observation is stamped 0. A caller whose steps are not
        the monitor's observations (the live tracker, whose
        monitor is fed held steps in a flush) passes its own
        step number instead. The stamp is recorded, never read
        by the classifier: no verdict moves because of it.
        """
        if seq is None:
            seq = self._seq
        if (not isinstance(seq, int) or isinstance(seq, bool)
                or seq < 0):
            raise ValueError(
                f"battery report seq must be a non-negative "
                f"int: got {seq!r}")
        # Every level checked before any is recorded, so a
        # rejected report leaves no partial telemetry behind
        # (v0.129.0; see _check_battery).
        _check_battery(battery, self._beacons)
        for beacon_id, level in battery.items():
            if beacon_id not in self._beacons:
                continue
            self._battery_reports[beacon_id].append((seq, level))

    def battery_reports(
            self, beacon_id: str) -> tuple[tuple[int, float], ...]:
        """The reports fed for one beacon: ``(seq, level)`` pairs
        in arrival order, oldest first. Empty when none were
        fed. Raises on an unknown beacon, like
        ``battery_telemetry_loss_db``."""
        if beacon_id not in self._beacons:
            raise ValueError(f"unknown beacon: {beacon_id!r}")
        return tuple(self._battery_reports[beacon_id])

    def _battery_report_span(
            self, beacon_id: str
    ) -> tuple[int, int | None, int | None]:
        """How many reports a beacon's telemetry rests on, and
        the step sequences of the first and last of them (None
        when no report was fed). Carried on every
        classification, so an exported verdict says whether its
        predicted loss came from a report every step or one
        every eighth step."""
        reports = self._battery_reports[beacon_id]
        if not reports:
            return 0, None, None
        return len(reports), reports[0][0], reports[-1][0]

    def battery_telemetry_loss_db(self, beacon_id: str
                                  ) -> float | None:
        """RSSI loss increase the reported decline predicts, dB.

        The mean of the first ``TELEMETRY_EDGE_REPORTS`` reports
        against the mean of the last that many, converted through
        the battery model: loss grows with the square of the
        charge used, so the predicted increase is
        ``max_loss * ((1 - end)^2 - (1 - start)^2)``. Negative
        when the reported level rose (a swapped cell, or noise).
        None when fewer than twice the edge count of reports were
        fed — no start-versus-end comparison exists yet.
        """
        if beacon_id not in self._beacons:
            raise ValueError(f"unknown beacon: {beacon_id!r}")
        reports = [level for _seq, level
                   in self._battery_reports[beacon_id]]
        edge = TELEMETRY_EDGE_REPORTS
        if len(reports) < 2 * edge:
            return None
        start = _mean(reports[:edge])
        end = _mean(reports[-edge:])
        return self._battery_max_rssi_loss_db * (
            (1.0 - end) ** 2 - (1.0 - start) ** 2)

    def feed(self, step: dict) -> None:
        """Feed one simulator step: ``{"true": (x, y[, floor]),
        "rssi": {...}}``, plus ``"battery_reports"`` when the
        step carries reported battery levels. The simulator's
        ``"battery"`` entry is the *true* charge — ground truth
        no deployment sees — so it is deliberately not fed as
        telemetry; a caller modelling reports puts them under
        ``"battery_reports"`` (see ``BatteryTelemetry``).

        The step is validated whole before any of it lands
        (v0.129.0): a missing ``"true"``/``"rssi"`` used to
        crash with KeyError, and a bad ``"battery_reports"``
        raised only after the observation was already recorded,
        so the caller could not retry the step without feeding
        it twice. A rejected step changes nothing; extra keys
        (the simulator's ``"battery"``, ``"true"`` companions)
        stay ignored."""
        if not isinstance(step, Mapping):
            raise ValueError(
                f"drift monitor step must be a mapping with "
                f"'true' and 'rssi': got {step!r}")
        missing = [key for key in ("true", "rssi")
                   if key not in step]
        if missing:
            raise ValueError(
                "drift monitor step needs 'true' and 'rssi'; "
                f"missing {', '.join(missing)}")
        reports = step.get("battery_reports")
        if reports is not None:
            _check_battery(reports, self._beacons)
        self.observe(step["true"], step["rssi"])
        if reports:
            self.observe_battery(reports)

    def reset(self) -> None:
        """Forget every reading — the rolling windows, the long
        windows, the revisit history, and the sequence — so a new
        device starts with a clean monitor, as a new ``LiveTracker``
        would."""
        for windows in self._observations.values():
            for observations in windows.values():
                observations.clear()
        for windows in self._long_observations.values():
            for observations in windows.values():
                observations.clear()
        for history in self._history.values():
            history.clear()
        for raw_history in self._raw_history.values():
            raw_history.clear()
        self._raw_vectors.clear()
        for reports in self._battery_reports.values():
            reports.clear()
        self._long_history_restarted.clear()
        self._seq = 0


    def reset_windows(self, floor: int) -> None:
        """Forget the rolling windows on one floor only — the
        readings the alarm and the classification's short window
        rest on.

        A live track's consensus reference can change hands
        mid-walk, and a rolling window that straddles the change
        mixes two references: its spread carries the step, which
        reads a healthy beacon as moved. Restarting the window
        against the new reference removes the step. The restart
        touches only the floor whose reference changed hands:
        another floor's windows were fed against that floor's own
        reference, and clearing them would unmonitor a floor the
        walk has already left. The long history is restarted
        alongside the window — see reset_long_history — so no
        history straddles the change either.
        """
        for windows in self._observations.values():
            observations = windows.get(floor)
            if observations is not None:
                observations.clear()

    def reset_long_history(self, floor: int) -> None:
        """Forget the long history on one floor only — the readings
        the level drop, the late decline, the spread gates and the
        fallback trend read — and the revisit history on that
        floor, which the revisit delta matches against.

        A live track's consensus reference can change hands
        mid-walk, and a long history that straddles the change
        mixes two references: the step between them reads as a
        decline across the whole history, so a beacon that went
        quiet in one step reads as a battery sag — its level
        falls about 6.5 dB from the first quarter to the last,
        its late interval falls about 5 dB, and its revisit
        delta reads about -7 dB, every gate a real sag would
        clear. Restarting the long history against the new
        reference removes the step: the checks read the
        post-change history alone, which is flat for a step
        change, so the beacon reads as off calibration instead
        of draining. The revisit history goes with it: a
        post-change reading matched against a pre-change one
        at the same spot compares two references, so the
        delta would carry the step too.

        The restart touches only the floor whose reference
        changed hands, for the same reason as the window
        restart: another floor's history was fed against that
        floor's own reference. The cost is the pre-change
        evidence: a genuine decline that spans the change
        loses the readings from before it, and the long checks
        go silent until the post-change history grows long
        enough to speak again — a slow sag whose reference
        flips mid-walk is harder to call, and a walk that
        ends soon after the change carries no long verdict
        at all. A flip between near-equal fits is noise, not
        a change of reference, so this restart fires on the
        same decisive flip as the window restart, and a
        history that never flips is never touched. The floor
        is marked restarted, so the fallback and long-history
        sag routes know the history is fresh: while it holds
        no more readings than the short window they stay
        silent (see classify), since a step the exclusion
        writes into a short fresh history reads as a decline.
        """
        for windows in self._long_observations.values():
            observations = windows.get(floor)
            if observations is not None:
                observations.clear()
        for beacon_id in self._history:
            history = self._history[beacon_id]
            kept = deque((entry for entry in history
                          if entry[3] != floor),
                         maxlen=history.maxlen)
            history.clear()
            history.extend(kept)
        self._long_history_restarted.add(floor)

    def fresh(self) -> "DriftMonitor":
        """An empty monitor with the same tuning as this one — the
        same window, threshold, minimum samples, noise level and
        revisit settings, but no readings yet.

        A ward tracks several devices at once, and each device's
        track is its own observation stream: one monitor per
        device, so one device's healthy readings never dilute
        another's alarm and resetting one device never clears
        another's window. ``MultiDeviceTracker`` builds each
        device's monitor this way from the monitor it was given.
        """
        return DriftMonitor(
            list(self._beacons.values()),
            window=self._window,
            window_unit=self._window_unit,
            window_distance_m=self._window_distance_m,
            drift_threshold_db=self._threshold,
            min_samples=self._min_samples,
            noise_db=self._noise_db,
            history=max(self._history[b].maxlen
                        for b in self._history),
            revisit_gap=self._revisit_gap,
            revisit_radius_m=self._revisit_radius_m,
            floor_height_m=self._floor_height_m,
            floor_attenuation_db=self._floor_attenuation_db,
            long_window=self._long_window,
            battery_max_rssi_loss_db=self._battery_max_rssi_loss_db)

    def status(self, beacon_id: str, floor: int | None = None
               ) -> DriftAlarm | None:
        """The rolling residual for one beacon, or ``None`` if unheard.

        ``floor`` names which floor's window to read; by default it
        is the beacon's own floor, so the reading rests on the
        beacon's own geometry rather than cross-floor readings.
        """
        if beacon_id not in self._beacons:
            raise ValueError(f"unknown beacon: {beacon_id!r}")
        observations = self._window_for(
            beacon_id, self._window_floor(beacon_id, floor))
        if not observations:
            return None
        residuals = [entry[4] for entry in observations]
        return DriftAlarm(
            id=beacon_id,
            mean_residual_db=_mean(residuals),
            samples=len(residuals))

    def alarm(self, beacon_id: str, floor: int | None = None
              ) -> DriftAlarm | None:
        """The active alarm for one beacon, or ``None`` if it is not alarming.

        A beacon alarms once it has at least ``min_samples`` readings
        in its window and the rolling mean residual is beyond the
        drift threshold in either direction. ``floor`` names which
        floor's window to read; by default it is the beacon's own
        floor.
        """
        state = self.status(beacon_id, floor)
        if state is None or state.samples < self._min_samples:
            return None
        if abs(state.mean_residual_db) > self._threshold:
            return state
        return None

    def alarms(self) -> list[DriftAlarm]:
        """Every beacon currently alarming, in beacon order."""
        return [a for a in (self.alarm(b.id) for b in self._beacons.values())
                if a is not None]

    def is_alarming(self, beacon_id: str) -> bool:
        """Whether the beacon is currently alarming."""
        return self.alarm(beacon_id) is not None

    def _revisit_delta(self, beacon_id: str, floor: int,
                       window: list[tuple[int, float, float, int, float]]
                       ) -> tuple[float | None, float | None, int]:
        """Mean change in residual at the same spot between visits.

        Each reading in the floor's rolling window is matched to the
        closest earlier reading at (nearly) the same position, at
        least ``revisit_gap`` readings earlier — on the same floor,
        so a reading upstairs never counts as revisiting the same
        spot downstairs. The matching is closest-earlier: each
        reading in the window takes the closest earlier reading
        at (nearly) the same position — and several window
        readings may take the same earlier one. On a dense single
        loop that is what happens at the closing corner: the two
        passes cross there at right angles, and all five closing
        readings match the corner reading itself, so the five
        "pairs" are five copies of one comparison — their mean's
        standard error reads about 0.8 dB while the mean actually
        varies by about 2.3 dB across seeds, because a noise draw
        on that one shared reading moves all five deltas together.
        One-to-one matching was measured and rejected, both ways
        it can be assigned: closest-pair-first and in-order both
        leave only three pairs — the two passes cross at the
        corner, so the fourth and fifth closing readings have no
        unused earlier reading within 1.0 m — and three pairs are
        under the five-pair minimum, so the revisit route goes
        silent entirely (the quadrupled-loop move falls to 6 of
        100 in-sample, 4 out of sample, under either assignment).
        "More pairs" is not available at this radius; the fix is
        a gate that knows how noisy the five pairs really are
        (see _revisit_stable), and that gate needs to know how
        many distinct earlier readings the pairs rest on — so
        this returns that count too. Returns
        ``(mean_delta, standard_error, pairs, distinct_earlier)``
        — or ``(None, None, pairs, distinct_earlier)`` when fewer
        than five pairs match, which is too few to trust.
        """
        history = self._history[beacon_id]
        deltas = []
        used_earlier: set[int] = set()
        for seq, x, y, _, residual in window:
            best = None
            for old_seq, old_x, old_y, old_floor, old_residual in history:
                if old_seq > seq - self._revisit_gap:
                    break
                if old_floor != floor:
                    continue
                distance = math.hypot(x - old_x, y - old_y)
                if best is None or distance < best[0]:
                    best = (distance, old_seq, old_residual)
            if best is not None and best[0] <= self._revisit_radius_m:
                used_earlier.add(best[1])
                deltas.append(residual - best[2])
        if len(deltas) < 5:
            return None, None, len(deltas), len(used_earlier)
        mean_delta = _mean(deltas)
        se = _stdev(deltas) / math.sqrt(len(deltas))
        return mean_delta, se, len(deltas), len(used_earlier)

    def _raw_revisit_delta(self, beacon_id: str, floor: int,
                           radius_m: float | None = None
                           ) -> tuple[float | None, float | None, int, int]:
        """Mean change in RAW RSSI at the same spot between visits.

        The same matching as :meth:`_revisit_delta` — each reading
        takes the closest earlier reading at (nearly) the same
        position, at least ``revisit_gap`` readings earlier, on the
        same floor — but the values are the observed levels, not
        the residuals, and both sides come from the raw history,
        which no restart ever clears. A residual revisit compares
        two references when its window straddles a restart, so
        the residual history is restarted and the comparison
        loses the pre-change readings; a raw revisit compares two
        levels at the same spot, and the reference never touches
        a level, so the whole walk is comparable and the decline
        a slow sag built up before the restart is still there to
        measure after it. The path pattern cancels — the same
        spot reads the same distance — so the delta is the
        beacon's own change, plus noise. ``radius_m`` is how
        close two readings must be to count as the same spot:
        the monitor's own radius by default, or the raw route's
        wider radius when the narrow one finds no decline —
        a wider net for pairs the position error kept apart.
        Returns ``(mean_delta, honest_se, pairs, distinct_earlier)``
        — or ``(None, None, pairs, distinct_earlier)`` when fewer
        than five pairs match. The standard error is the honest one
        (see :func:`_revisit_stable`): the larger of the scatter's
        own standard error and the count-based one,
        ``noise_db * sqrt(1/pairs + 1/distinct_earlier)`` — the
        pairs share earlier readings across loops, so the scatter
        understates how noisy the mean really is, the same way
        it does for the residual revisit on a dense single loop.
        """
        history = self._raw_history[beacon_id]
        radius = (self._revisit_radius_m if radius_m is None
                  else radius_m)
        deltas = []
        used_earlier: set[int] = set()
        for seq, x, y, entry_floor, raw in history:
            if entry_floor != floor:
                continue
            best = None
            for old_seq, old_x, old_y, old_floor, old_raw in history:
                if old_seq > seq - self._revisit_gap:
                    break
                if old_floor != floor:
                    continue
                distance = math.hypot(x - old_x, y - old_y)
                if best is None or distance < best[0]:
                    best = (distance, old_seq, old_raw)
            if best is not None and best[0] <= radius:
                used_earlier.add(best[1])
                deltas.append(raw - best[2])
        if len(deltas) < 5:
            return None, None, len(deltas), len(used_earlier)
        mean_delta = _mean(deltas)
        scatter_se = _stdev(deltas) / math.sqrt(len(deltas))
        honest_se = max(
            scatter_se,
            self._noise_db * math.sqrt(1.0 / len(deltas)
                                       + 1.0 / len(used_earlier)))
        return mean_delta, honest_se, len(deltas), len(used_earlier)

    def _loo_positions(
            self, beacon_id: str, floor: int
            ) -> dict[int, tuple[float, float]]:
        """Leave-one-out positions by reading sequence.

        Each reading's position recomputed by trilateration
        from the *other* beacons' raw levels at that reading,
        leaving the beacon under test out — only same-floor
        beacons take part, and a reading with fewer than three
        of them heard, or whose trilateration fails, is absent.
        In reading order, so a filter can be run over the
        values. Shared by the raw and Kalman-smoothed
        leave-one-out reads, which pair on the same positions
        and differ only in whether they are smoothed first.
        """
        positions: dict[int, tuple[float, float]] = {}
        for seq, entry_floor, vector in self._raw_vectors:
            if entry_floor != floor:
                continue
            points = []
            distances = []
            for other_id, observed in vector.items():
                if other_id == beacon_id:
                    continue
                other = self._beacons[other_id]
                if other.floor != floor:
                    continue
                points.append(other.position)
                distances.append(rssi_to_distance(
                    observed, other.rssi_at_1m,
                    other.path_loss_exponent))
            if len(points) < 3:
                continue
            try:
                positions[seq] = trilaterate(points, distances)
            except ValueError:
                continue
        return positions

    def _loo_step_noises_m(
            self, beacon_id: str, floor: int,
            positions: dict[int, tuple[float, float]]
            ) -> dict[int, float]:
        """Per-step geometry noise for leave-one-out positions.

        One RMS sigma in metres per reading sequence in
        ``positions``: the confidence ellipse the *other*
        same-floor beacons' geometry gives at that reading's
        leave-one-out position, from their raw levels'
        distances and path-loss exponents at the monitor's
        expected RSSI noise, reduced to its RMS sigma. A
        reading whose geometry is degenerate is absent, so
        the caller falls back to the measured noise there.
        The median step reads about 2.7 m on the sweep walks
        — three beacons locate worse than the four the
        measured 2 m was calibrated on — and a step whose
        leave-one-out estimate lands far from the ward reads
        far larger, which is the filter being told, correctly,
        to barely trust that step.
        """
        noises: dict[int, float] = {}
        for seq, entry_floor, vector in self._raw_vectors:
            if entry_floor != floor or seq not in positions:
                continue
            points = []
            distances = []
            exponents = []
            for other_id, observed in vector.items():
                if other_id == beacon_id:
                    continue
                other = self._beacons[other_id]
                if other.floor != floor:
                    continue
                points.append(other.position)
                distances.append(rssi_to_distance(
                    observed, other.rssi_at_1m,
                    other.path_loss_exponent))
                exponents.append(other.path_loss_exponent)
            if len(points) < 3:
                continue
            try:
                ellipse = estimate_uncertainty(
                    points, positions[seq], distances,
                    path_loss_exponents=exponents,
                    sigma_rssi_db=self._noise_db)
            except ValueError:
                continue
            noises[seq] = ellipse_rms_sigma(ellipse)
        return noises

    def _loo_raw_revisit_delta(
            self, beacon_id: str, floor: int,
            smoothed: bool = False,
            positions: dict[int, tuple[float, float]] | None = None,
            geometry_noise: bool = False,
            late_third: bool = False
            ) -> tuple[float | None, float | None, int, int]:
        """The raw revisit delta paired on leave-one-out positions.

        The same comparison as :meth:`_raw_revisit_delta` — later
        minus earlier raw level at the same spot, whole raw
        history, the monitor's own radius and gap, the honest
        standard error — but the spot is not the live track's
        estimated position. Each reading's position is recomputed
        by trilateration from the *other* beacons' raw levels at
        that reading, leaving the beacon under test out: the
        track's estimate includes the sagging beacon itself, so
        it drifts as the beacon drains and true revisits fall
        outside the radius, while the other beacons do not drain
        with it and their geometry still pairs the same spot
        across loops. Only other beacons mounted on the same
        floor take part — a cross-floor level carries the slab
        attenuation and the vertical gap, so its path-loss
        distance is not a ground distance — and a reading with
        fewer than three of them heard, or whose trilateration
        fails, simply does not pair. Returns the same
        ``(mean_delta, honest_se, pairs, distinct_earlier)`` as
        :meth:`_raw_revisit_delta`.

        With ``smoothed``, the leave-one-out positions are first
        run in reading order through the constant-velocity
        Kalman filter and its Rauch-Tung-Striebel smoother
        (:meth:`KalmanFilter.smooth`), at the measured 2 m
        measurement noise the smoothing path already uses
        (``MEASURED_MEASUREMENT_NOISE_M``, as a variance) and
        the filter's default process noise: the raw
        leave-one-out positions still err by metres, so true
        revisits fall outside the radius, and the smoother
        revises each position with the readings after it —
        legitimate here because classification reads a walk
        already recorded. A reading that did not pair raw does
        not pair smoothed either; the filter simply steps over
        it, one step per paired reading. ``positions`` may
        carry :meth:`_loo_positions` already computed for this
        beacon and floor, so the raw and smoothed reads share
        one trilateration pass; it is not mutated.

        With ``geometry_noise`` (which needs ``smoothed``),
        each step's measurement noise is instead that step's
        own leave-one-out geometry: the RMS sigma of the
        confidence ellipse the other beacons' positions and
        distances give at the leave-one-out position
        (:func:`beacon.uncertainty.ellipse_rms_sigma`, at the
        monitor's expected RSSI noise), the per-step noise
        the smoothing path already defaults to — so the
        filter trusts a step the other beacons pin down more
        than one they barely locate, instead of one isotropic
        number for the whole walk. A step whose geometry is
        degenerate falls back to the measured noise for that
        step. As a *replacement* for the scalar smoothed read
        this fakes on the pinned quiet step and loses sags
        the scalar read catches, so it is only ever read
        after the scalar smoothed read finds no decline (see
        :meth:`_raw_sag_reason`).

        With ``late_third``, only the later readings in the
        last third of the raw history pair — against the whole
        earlier history, at the same radius and gap. A sag's
        loss grows with the square of the charge used, so its
        decline is steepest late, while the whole-walk delta
        averages the early shallow pairs with the late steep
        ones and dilutes a slow drain below the bar; the
        last third is the same third the late-decline and
        spread-growth gates already read, not a fitted cut.
        It is only ever read after every whole-walk read finds
        no decline (see :meth:`_raw_sag_reason`): as a
        replacement it would throw away the early pairs the
        whole-walk reads rest on.
        """
        if positions is None:
            positions = self._loo_positions(beacon_id, floor)
        if smoothed and positions:
            kalman = KalmanFilter(
                measurement_noise=MEASURED_MEASUREMENT_NOISE_M ** 2)
            if geometry_noise:
                noises = self._loo_step_noises_m(
                    beacon_id, floor, positions)
                for seq, position in positions.items():
                    noise_m = noises.get(seq)
                    if noise_m is None:
                        kalman.update(position)
                    else:
                        kalman.update(
                            position, measurement_noise=noise_m ** 2)
            else:
                for position in positions.values():
                    kalman.update(position)
            positions = dict(zip(positions, kalman.smooth()))
        deltas = []
        used_earlier: set[int] = set()
        history = [entry for entry in self._raw_history[beacon_id]
                   if entry[3] == floor and entry[0] in positions]
        later = (history[2 * len(history) // 3:]
                 if late_third else history)
        for seq, _x, _y, _floor, raw in later:
            x, y = positions[seq]
            best = None
            for old_seq, _ox, _oy, _ofloor, old_raw in history:
                if old_seq > seq - self._revisit_gap:
                    break
                old_x, old_y = positions[old_seq]
                distance = math.hypot(x - old_x, y - old_y)
                if best is None or distance < best[0]:
                    best = (distance, old_seq, old_raw)
            if best is not None and best[0] <= self._revisit_radius_m:
                used_earlier.add(best[1])
                deltas.append(raw - best[2])
        if len(deltas) < 5:
            return None, None, len(deltas), len(used_earlier)
        mean_delta = _mean(deltas)
        scatter_se = _stdev(deltas) / math.sqrt(len(deltas))
        honest_se = max(
            scatter_se,
            self._noise_db * math.sqrt(1.0 / len(deltas)
                                       + 1.0 / len(used_earlier)))
        return mean_delta, honest_se, len(deltas), len(used_earlier)

    def _raw_sag_reason(self, beacon_id: str, floor: int,
                        long_mean: float,
                        long_window: list[tuple[int, float, float, int,
                                                float]]
                        ) -> str | None:
        """The raw-route sag verdict's reason — or ``None``.

        The battery-sag call across a restart, read from the raw
        levels: the raw revisit delta over the whole raw history,
        at the same bars as the residual revisit (-1.0 dB, 1.5
        standard errors, five pairs) and the same mean gate
        (-1.5 dB on the long history's mean, so the beacon still
        reads weak against the current reference). It runs where
        the guard is active — a restarted floor with a short
        post-restart history — so a floor that was never restarted
        keeps the routes above, and it also runs past the guard
        when battery telemetry predicts at least 1.5 dB of loss
        increase: dropping the guard on pair evidence alone fakes
        a step on almost every walk (see the README v0.97.0
        notes), but a step whose battery reports a normal drain
        predicts near-zero loss and never opens this route, so
        the telemetry is what separates the drain the guard was
        hiding from the step the guard was excluding. Strong
        telemetry also opens the consistent-fall band: a long
        mean in [-1.0, 0.0) dB — weaker than the reference at
        all, the sign gate, but not past the relaxed mean gate
        because the restart absorbed part of the decline — may
        fire a read whose observed fall does not exceed the
        predicted loss increase, and no other read there (see
        the README v0.102.0 notes). The caller
        supplies the long
        history's mean: the same number whether it is read off
        the post-restart history at the end of the walk or off
        the long window the classifier already holds. When the
        delta at the monitor's own radius finds no decline, the
        same gate is read again at the wider radius
        (``RAW_REVISIT_WIDE_RADIUS_M``): the live track's
        estimates err by a median 3.55 m, so a wider net catches
        pairs the narrow radius kept apart — and only then, so a
        seed the narrow route already calls a sag keeps its
        verdict and its reason. The wider radius stops at 1.5 m
        because 2.0 m fakes on a quiet step and a steady offset,
        while 1.5 m fires on neither anywhere it was measured.
        When the wider radius also finds no decline, the gate is
        read a third way, paired on leave-one-out positions
        (:meth:`_loo_raw_revisit_delta`) at the monitor's own
        radius — the other beacons' geometry, which the drain
        does not move. When that read also finds no decline,
        the gate is read a fourth way, paired on the same
        leave-one-out positions Kalman-smoothed
        (:meth:`_loo_raw_revisit_delta` with ``smoothed``) at
        the monitor's own radius: the raw leave-one-out
        positions still err by metres, and the smoother holds
        more true revisits inside the radius. Each later read
        is consulted only when every earlier one fails, so a
        seed an earlier read calls keeps its verdict and its
        reason, and no new threshold is fitted: the bars and
        the mean gate are the sag's own, the radius is the
        monitor's own, and the smoother's measurement noise is
        the measured value the smoothing path already uses.
        When that read also finds no decline, the gate is read
        a fifth way on the same smoothed leave-one-out
        positions with each step weighted by its own
        leave-one-out geometry (:meth:`_loo_raw_revisit_delta`
        with ``geometry_noise``) — and this read additionally
        needs five distinct earlier readings among its pairs,
        the same five the pair gate asks for, counted in spots
        rather than pairs: the geometry weighting's only
        false fires on the pinned quiet step pair five or six
        later readings against one or two earlier ones, one
        spot compared repeatedly, while every genuine sag it
        recovers pairs against twenty or more distinct
        earlier readings. When that read also finds no
        decline, the gate is read a sixth way on the scalar
        smoothed leave-one-out positions with only the later
        readings in the last third of the raw history pairing
        (:meth:`_loo_raw_revisit_delta` with ``late_third``),
        at the same bars, the same mean gate, and the same
        five-distinct-earlier count: a slow drain's decline
        is steepest late — its loss grows with the square of
        the charge used — so the whole-walk reads average
        its early shallow pairs with its late steep ones and
        can dilute it below the bar, while the last third
        reads the decline where it is largest. The third is
        the classifier's own thirds convention (the
        late-decline and spread-growth gates), not a fitted
        cut, and the read is consulted last, so a seed any
        earlier read calls keeps its verdict and its reason.
        """
        guard_active = (floor in self._long_history_restarted
                        and len(long_window) <= self._window)
        # Every read below carries the same mean gate, so a
        # beacon that does not read weak against the current
        # reference cannot fire any of them — check it before
        # computing the reads, several of which recompute
        # leave-one-out positions and smooth them. The verdicts
        # are identical; the reads are simply not computed for
        # a beacon the mean gate already excludes (see the
        # README v0.97.0 notes). The gate itself relaxes to
        # -1.0 dB only on telemetry evidence: a reported decline
        # predicting at least 1.5 dB of loss increase. Without
        # reports — or with reports predicting less — the gate
        # is the -1.5 dB it always was, checked first either way.
        # The same telemetry evidence is the only thing that
        # opens this route past the guard: on a longer walk the
        # post-restart history outgrows the window and the route
        # used to close however strong the reported decline was
        # (the 0.12-per-hour sag on five loops predicts 3.5 to
        # 4.0 dB and still read exactly its no-telemetry tally),
        # while a step change with a normally draining battery
        # predicts near-zero loss, so it stays excluded exactly
        # as before. Without telemetry nothing changes at all.
        telemetry_loss = self.battery_telemetry_loss_db(beacon_id)
        telemetry_strong = (telemetry_loss is not None
                            and telemetry_loss
                            >= TELEMETRY_PREDICTED_LOSS_MIN_DB)
        if not guard_active and not telemetry_strong:
            return None
        mean_gate = (TELEMETRY_RELAXED_MEAN_MAX_DB
                     if telemetry_strong else SAG_MEAN_MAX_DB)
        # The consistent-fall band: strong telemetry, and a
        # long mean weaker than the reference at all but not
        # past the relaxed gate — the band a reference restart
        # leaves a genuine drain in when it absorbs part of
        # the decline into the mean. There a read fires only
        # when its observed fall does not exceed the predicted
        # loss increase (see TELEMETRY_CONSISTENT_MEAN_MAX_DB);
        # past the relaxed gate the route is exactly as it was,
        # cap included nowhere, so no verdict it already
        # reached can be lost to the cap.
        consistent_band = (
            telemetry_strong
            and mean_gate <= long_mean
            < TELEMETRY_CONSISTENT_MEAN_MAX_DB)
        if long_mean >= mean_gate and not consistent_band:
            return None

        def consistent(delta: float) -> bool:
            return (not consistent_band
                    or -delta <= telemetry_loss)
        # When the verdict rests on telemetry — the relaxed mean
        # gate, or the route opening past the guard at all — the
        # reason says so: a reader must be able to tell which
        # evidence carried the call.
        telemetry_note = ""
        if consistent_band:
            telemetry_note = (
                f", and its reported battery decline predicts "
                f"{telemetry_loss:.2f} dB of RSSI loss increase "
                f"— at least the fall the pairs observe, so "
                f"the telemetry accounts for the whole decline "
                f"the mean gate cannot see past the restarted "
                f"reference")
        elif telemetry_strong and (not guard_active
                                   or long_mean
                                   >= SAG_MEAN_MAX_DB):
            telemetry_note = (
                f", and its reported battery decline predicts "
                f"{telemetry_loss:.2f} dB of RSSI loss increase "
                f"— the telemetry separates the drain from a "
                f"step the pair deltas cannot")
        history_label = ("post-restart history" if guard_active
                         else "long history")
        tail_phrase = (
            "the decline the restart cut away is still "
            "there in the levels the reference never touched"
            if guard_active else
            "the decline is there in the raw levels over the "
            "whole walk")
        (raw_delta, raw_delta_se, raw_pairs,
         _raw_distinct) = self._raw_revisit_delta(beacon_id, floor)
        if (raw_pairs >= 5
                and raw_delta is not None
                and raw_delta_se is not None
                and raw_delta < SAG_DELTA_MAX_DB
                and raw_delta < SAG_DELTA_MIN_T * raw_delta_se
                and consistent(raw_delta)):
            return (
                f"the raw RSSI at revisited spots fell "
                f"{raw_delta:.2f} dB over the whole walk "
                f"({raw_pairs} pairs) and the mean residual "
                f"over the {len(long_window)}-reading "
                f"{history_label} is {long_mean:.2f} dB — "
                f"{tail_phrase}{telemetry_note}")
        (wide_delta, wide_delta_se, wide_pairs,
         _wide_distinct) = self._raw_revisit_delta(
             beacon_id, floor, RAW_REVISIT_WIDE_RADIUS_M)
        if (wide_pairs >= 5
                and wide_delta is not None
                and wide_delta_se is not None
                and wide_delta < SAG_DELTA_MAX_DB
                and wide_delta < SAG_DELTA_MIN_T * wide_delta_se
                and consistent(wide_delta)):
            return (
                f"the raw RSSI at revisited spots within "
                f"{RAW_REVISIT_WIDE_RADIUS_M:.1f} m fell "
                f"{wide_delta:.2f} dB over the whole walk "
                f"({wide_pairs} pairs) and the mean residual "
                f"over the {len(long_window)}-reading "
                f"{history_label} is {long_mean:.2f} dB — "
                f"{tail_phrase}{telemetry_note}")
        loo_positions = self._loo_positions(beacon_id, floor)
        (loo_delta, loo_delta_se, loo_pairs,
         _loo_distinct) = self._loo_raw_revisit_delta(
             beacon_id, floor, positions=loo_positions)
        if (loo_pairs >= 5
                and loo_delta is not None
                and loo_delta_se is not None
                and loo_delta < SAG_DELTA_MAX_DB
                and loo_delta < SAG_DELTA_MIN_T * loo_delta_se
                and consistent(loo_delta)):
            return (
                f"the raw RSSI at revisited spots fell "
                f"{loo_delta:.2f} dB over the whole walk "
                f"({loo_pairs} pairs, paired on positions from "
                f"the other beacons alone) and the mean residual "
                f"over the {len(long_window)}-reading "
                f"{history_label} is {long_mean:.2f} dB — "
                f"{tail_phrase}{telemetry_note}")
        (smooth_delta, smooth_delta_se, smooth_pairs,
         _smooth_distinct) = self._loo_raw_revisit_delta(
             beacon_id, floor, smoothed=True,
             positions=loo_positions)
        if (smooth_pairs >= 5
                and smooth_delta is not None
                and smooth_delta_se is not None
                and smooth_delta < SAG_DELTA_MAX_DB
                and smooth_delta < SAG_DELTA_MIN_T * smooth_delta_se
                and consistent(smooth_delta)):
            return (
                f"the raw RSSI at revisited spots fell "
                f"{smooth_delta:.2f} dB over the whole walk "
                f"({smooth_pairs} pairs, paired on "
                f"Kalman-smoothed positions from the other "
                f"beacons alone) and the mean residual "
                f"over the {len(long_window)}-reading "
                f"{history_label} is {long_mean:.2f} dB — "
                f"{tail_phrase}{telemetry_note}")
        (geom_delta, geom_delta_se, geom_pairs,
         geom_distinct) = self._loo_raw_revisit_delta(
             beacon_id, floor, smoothed=True,
             positions=loo_positions, geometry_noise=True)
        if (geom_pairs >= 5
                and geom_distinct >= 5
                and geom_delta is not None
                and geom_delta_se is not None
                and geom_delta < SAG_DELTA_MAX_DB
                and geom_delta < SAG_DELTA_MIN_T * geom_delta_se
                and consistent(geom_delta)):
            return (
                f"the raw RSSI at revisited spots fell "
                f"{geom_delta:.2f} dB over the whole walk "
                f"({geom_pairs} pairs against {geom_distinct} "
                f"distinct earlier readings, paired on "
                f"Kalman-smoothed positions from the other "
                f"beacons alone, each step weighted by its own "
                f"geometry) and the mean residual "
                f"over the {len(long_window)}-reading "
                f"{history_label} is {long_mean:.2f} dB — "
                f"{tail_phrase}{telemetry_note}")
        (late_delta, late_delta_se, late_pairs,
         late_distinct) = self._loo_raw_revisit_delta(
             beacon_id, floor, smoothed=True,
             positions=loo_positions, late_third=True)
        if (late_pairs >= 5
                and late_distinct >= 5
                and late_delta is not None
                and late_delta_se is not None
                and late_delta < SAG_DELTA_MAX_DB
                and late_delta < SAG_DELTA_MIN_T * late_delta_se
                and consistent(late_delta)):
            return (
                f"the raw RSSI at revisited spots fell "
                f"{late_delta:.2f} dB in the last third of "
                f"the walk ({late_pairs} pairs against "
                f"{late_distinct} distinct earlier readings, "
                f"paired on Kalman-smoothed positions from "
                f"the other beacons alone) and the mean "
                f"residual over the {len(long_window)}-reading "
                f"{history_label} is {long_mean:.2f} dB — "
                f"{tail_phrase}{telemetry_note}")
        return None

    def classify(self, beacon_id: str, floor: int | None = None
                 ) -> DriftClassification:
        """Classify one beacon's drift: sag, move, noise, or unclear.

        See the module docstring for the signatures. ``floor`` names
        which floor's window the verdict rests on; by default it is
        the beacon's own floor, so a verdict on a multi-floor walk
        always reads the beacon's own geometry — a verdict taken
        from another floor's window is the same beacon seen through
        the slab, and the classification says which floor it was
        taken on. The verdict is ``"healthy"`` when nothing is off,
        ``"battery-sag"`` when the beacon reads weaker over time at
        the same spot, ``"moved"`` when the residual is stable at
        the same spot but wrong by a position-dependent amount,
        ``"noisy"`` when the residual spread is more than twice the
        expected noise, and ``"uncertain"`` when the beacon is off
        calibration but no signature fits — including when it has
        not been heard enough yet to tell, or not heard on its own
        floor at all.
        """
        if beacon_id not in self._beacons:
            raise ValueError(f"unknown beacon: {beacon_id!r}")
        floor = self._window_floor(beacon_id, floor)
        window = list(self._window_for(beacon_id, floor))
        samples = len(window)
        if samples == 0:
            count, first_seq, last_seq = (
                self._battery_report_span(beacon_id))
            return DriftClassification(
                id=beacon_id, floor=floor, verdict="uncertain",
                mean_residual_db=0.0, residual_std_db=0.0,
                time_slope_db_per_step=0.0, time_correlation=0.0,
                revisit_delta_db=None, revisit_pairs=0, samples=0,
                long_history_readings=0, window_span_m=None,
                battery_telemetry_loss_db=(
                    self.battery_telemetry_loss_db(beacon_id)),
                battery_report_count=count,
                battery_report_first_seq=first_seq,
                battery_report_last_seq=last_seq,
                reason=f"beacon unheard on floor {floor} — no "
                       "readings to classify")
        residuals = [entry[4] for entry in window]
        # How much ground the window covers — the walked path from
        # its oldest reading to its newest, in metres, measured
        # once and carried on every verdict below, so a verdict
        # says how much ward it rests on: a 20-reading window
        # spans 23.2 m at the end of the default walk but only
        # 3.8 m at the end of a quadrupled one, while a distance
        # window spans its size by construction.
        window_span_m = _window_span_m(window)
        # The window's spread after removing its position pattern
        # — the white spread the noisy verdict rests on. The
        # live-track reference's own position error varies
        # smoothly with position, so the excluded beacon's raw
        # spread is inflated by a pattern that is not noise; the
        # detrended spread is what the noisy gate reads, while
        # the moved checks keep reading the raw spread, since a
        # move's signature is a position pattern.
        detrended_std = _detrended_std(window)
        mean = _mean(residuals)
        std = _stdev(residuals)
        steps = list(range(samples))
        slope = _slope(steps, residuals)
        correlation = _correlation(steps, residuals)
        delta, delta_se, pairs, distinct_earlier = (
            self._revisit_delta(beacon_id, floor, window))
        # The level drop across the floor's long history — the
        # second piece of sag evidence, measured once and shared by
        # both revisit-based sag checks below. A sag is a process:
        # the level falls from the start of the walk to the end. A
        # steady offset is a level: weak from the first reading and
        # flat throughout, so the drop is near zero even when a
        # noise excursion in the tail fakes a revisit decline.
        long_window = list(self._long_window_for(beacon_id, floor))
        drop, drop_se = _level_drop(long_window)
        # The late decline across the floor's long history — the
        # second piece of sag evidence in the late interval,
        # measured once and shared by the short-window sag check
        # below. A sag is a process that accelerates: the level
        # falls steeply late, not just on average across the walk.
        # The standard error rides along for inspection (and for
        # tests) — the gate itself is magnitude-only, since the
        # late interval's noise is inflated by the dying
        # battery's own extra noise.
        late_decline, _late_se = _late_decline(long_window)
        # The spread growth across the floor's long history —
        # the standard deviation of the last third minus that of
        # the first, measured once and shared by the
        # long-history sag check below. A dying battery gets
        # noisier as it drains, so its spread grows across the
        # walk; a noise excursion's spread is constant, so its
        # growth is whatever the noise draws say. The standard
        # error rides along for inspection (and for tests) — the
        # gate itself is magnitude-only at 0.0, since a
        # significance test on a spread difference would punish
        # the sag for the very noise growth it measures.
        spread_growth, _growth_se = _spread_growth(long_window)
        # The mid-first spread growth across the floor's long
        # history — the standard deviation of the middle third
        # minus that of the first, measured once and shared by
        # the short-window sag check below. A dying battery gets
        # noisier as it drains, so its spread grows from the
        # first third to the middle one; a noise excursion's
        # spread is constant, so its middle third can read much
        # quieter than its first. The standard error rides along
        # for inspection (and for tests) — the gate itself is
        # magnitude-only at -1.0 dB, since a significance test on
        # a spread difference would punish the sag for the very
        # noise growth it measures.
        mid_first_growth, _mid_se = _mid_spread_growth(long_window)
        # The first third's spread across the floor's long
        # history — the standard deviation of the first third of
        # the readings, measured once and shared by the
        # short-window sag check below. A dying battery starts
        # fresh, so its first third spreads at the base noise;
        # a noisy beacon is noisy from the first reading, so its
        # first third already spreads past twice the expected
        # noise. The standard error rides along for inspection
        # (and for tests) — the gate itself is magnitude-only at
        # twice the expected noise, the same boundary the noisy
        # verdict uses.
        first_spread, _first_se = _first_spread(long_window)
        # The acceleration across the floor's long history — the
        # second half's slope minus the first half's, measured once
        # and carried on the classification for inspection. A
        # draining battery's loss grows with the square of the
        # charge used, so its decline steepens as the walk goes
        # on; a steady offset's slopes are pure noise in both
        # halves. The standard error rides along for inspection
        # (and for tests) — the statistic is not gated on, since
        # on a single loop it carries about 0.15 standard errors
        # of signal.
        acceleration = _acceleration(long_window)
        # The early revisit delta across the floor's long history —
        # the mean paired delta over the first two-thirds of the
        # history, the part before the late interval, measured once
        # and shared by the short-window sag check below. A sag
        # declines from the start, so its early revisits already
        # read weaker; a late cliff's excursion sits in the tail,
        # so its early revisits read the same level twice. The
        # standard error rides along for inspection (and for
        # tests) — the gate itself is the sign, since the question
        # is only whether the beacon read stronger early, not by
        # how much. The pair count rides along too: the gate needs
        # enough early pairs to trust the sign, and stays silent
        # when the early history holds too few.
        early_window = long_window[:2 * len(long_window) // 3]
        (early_delta, _early_se,
         early_pairs, _early_distinct) = self._revisit_delta(
             beacon_id, floor, early_window)

        # The trend over the floor's long history — the same
        # readings as the rolling window, kept longer. The
        # fallback's trend gate reads it, not the 20-reading
        # window alone: a real decline can hide in the window
        # while showing across the full history, and a noise
        # fluke in the last 20 readings can clear the window's
        # trend while the 40-reading history stays flat — on a
        # single loop the long window holds all 40 readings
        # (24 when the beacon goes dark mid-walk) against the
        # short window's 20, so the long trend is a real second
        # opinion, not the same readings twice — the same design
        # as the level drop, which already reads the long
        # window. The reported mean, slope, delta and pair count
        # stay the short window's — the same convention as the
        # long-history sag and moved verdicts — and the reason
        # says the trend rests on the longer history.
        long_trend_residuals = [entry[4] for entry in long_window]
        long_slope = _slope(list(range(len(long_trend_residuals))),
                            long_trend_residuals)
        long_half = len(long_trend_residuals) // 2
        long_half_delta = (
            _mean(long_trend_residuals[long_half:])
            - _mean(long_trend_residuals[:long_half])
            if long_half else 0.0)

        count, first_seq, last_seq = (
            self._battery_report_span(beacon_id))

        # The residual's correlation with distance from the
        # calibrated position, over the long history — the
        # evidence the re-walk confirmation's mean leg gates
        # on (v0.112.0): a displaced beacon's residual
        # recovers with distance, a drain's does not, and the
        # long history is where the reference geometry's own
        # pattern is weakest relative to the move's.
        distance_correlation = _residual_distance_correlation(
            long_window, self._beacons[beacon_id])

        # The detrended spread's excess over the peers — the
        # evidence the re-walk confirmation gates on
        # (v0.114.0): each peer beacon heard on this floor
        # contributes its own window's detrended spread, the
        # median of those is the walk's own
        # noise-and-geometry floor, and the excess in
        # quadrature is the spread this beacon carries that
        # the walk does not explain. A dying radio adds its
        # own noise, so its excess runs past 3 dB; a step
        # adds none, so its excess is whatever pattern its
        # corner writes beyond the peers'. None when no peer
        # was heard on the floor — no floor, no excess.
        peer_spreads = sorted(
            _detrended_std(list(self._window_for(other, floor)))
            for other in self._beacons
            if other != beacon_id
            and self._window_for(other, floor))
        if peer_spreads:
            mid = len(peer_spreads) // 2
            peer_median = (
                peer_spreads[mid] if len(peer_spreads) % 2
                else (peer_spreads[mid - 1]
                      + peer_spreads[mid]) / 2.0)
            peer_excess_spread = math.sqrt(max(
                0.0, detrended_std ** 2 - peer_median ** 2))
        else:
            peer_excess_spread = None

        def result(verdict: str, reason: str) -> DriftClassification:
            return DriftClassification(
                id=beacon_id, floor=floor, verdict=verdict,
                mean_residual_db=mean, residual_std_db=std,
                time_slope_db_per_step=slope,
                time_correlation=correlation,
                revisit_delta_db=delta, revisit_pairs=pairs,
                samples=samples, reason=reason,
                level_drop_db=drop, level_drop_se_db=drop_se,
                late_decline_db=late_decline,
                spread_growth_db=spread_growth,
                early_revisit_delta_db=early_delta,
                mid_first_spread_growth_db=mid_first_growth,
                first_third_spread_db=first_spread,
                acceleration_db_per_step=acceleration,
                long_history_readings=len(long_window),
                window_span_m=window_span_m,
                detrended_residual_std_db=detrended_std,
                battery_telemetry_loss_db=(
                    self.battery_telemetry_loss_db(beacon_id)),
                battery_report_count=count,
                battery_report_first_seq=first_seq,
                battery_report_last_seq=last_seq,
                residual_distance_correlation=distance_correlation,
                peer_excess_spread_db=peer_excess_spread)

        if samples < self._min_samples:
            # A window shorter than the minimum blocks the routes
            # below — they all read the window — but not the raw
            # route: its evidence is the whole raw history and the
            # post-restart long-history mean, neither of which the
            # window supplies. A walk that ends three readings
            # after the flip still carries the decline in its raw
            # levels (a slow sag reads battery-sag on seeds 52
            # and 88 with 4 and 3 post-restart readings, and on
            # 142, 160 and 161 out of sample), and no quiet step
            # or steady offset fires on it there — so the raw
            # route is consulted first, and only a beacon with no
            # raw case for a sag falls through to uncertain.
            long_mean_short = (
                _mean([entry[4] for entry in long_window])
                if long_window else 0.0)
            raw_reason = self._raw_sag_reason(
                beacon_id, floor, long_mean_short, long_window)
            if raw_reason is not None:
                return result("battery-sag", raw_reason)
            return result(
                "uncertain",
                f"only {samples} readings — need at least "
                f"{self._min_samples} to classify")

        # Battery sag: weaker overall, and falling at the same spot.
        # With revisits the delta is the evidence; without them the
        # trend has to carry it — read from the longer history
        # alone, at the same gates the window used to be judged
        # by. A noise fluke in the last 20 readings can clear
        # the window's trend while the 40-reading history stays
        # flat — a steady offset's short slope flukes to -0.167
        # and -0.155 dB per reading on seeds 57 and 84 while its
        # long slope sits at -0.026 and -0.052 — so the window's
        # trend on its own is not evidence of a process. Requiring
        # the window's trend too was measured and rejected: it
        # costs the sags that only show across the full history —
        # three fast sags in-sample that fire through the long
        # terms alone, and two more slow sags out of sample — for
        # one more offset repair (seed 144), so the gate is the
        # long trend, not both. A move cannot be ruled out, so
        # the reason says so. Either way the level
        # must actually have fallen across the walk: the revisit
        # delta alone can be faked by a noise excursion in the
        # tail of the walk (the steady-offset seed 11, whose
        # short-window delta is -1.84 dB while its level only falls
        # 0.75 dB from the first quarter to the last), so a sag
        # needs the drop too — below -1.0 dB and at least 1.5
        # standard errors from zero, the same convention as the
        # delta gate. A beacon whose drop does not clear the gate
        # falls through to the checks below instead of being
        # called a sag. The same drop gate now guards the
        # fallback too — a sag is a process, an offset is a level,
        # with or without revisits. When the history is too short
        # to split into quarters the drop is null and the fallback
        # stays silent, the same convention as the revisit path.
        # And the decline must be there late as well: the
        # short-window delta and the drop both measure the walk
        # on average, so a noise excursion that dips early and
        # flattens — or a cliff in one interval only — clears
        # them both while the level never falls in the late
        # interval, where a real sag's decline is steepest (the
        # loss grows with the square of the charge used). The
        # late-decline gate is magnitude-only — the last third
        # at least 1.0 dB below the middle third — because the
        # late interval's standard error is inflated by the
        # dying battery's own extra noise, so a significance
        # test there punishes the sag for its own symptom
        # (measured: the 1.5-SE leg blocks one true slow sag on
        # two loops and no additional misread). A sag blocked
        # here falls through to the long-history check below,
        # whose own gates still fire for a real decline, so the
        # cost of the gate is the verdict's route, not the
        # verdict itself. This is not long-delta agreement: the
        # long delta averages the early shallow decline with
        # the late steep one and so dilutes it, which is what
        # cost true sags when it was tried; the late decline
        # measures the late interval directly, where the sag is
        # strongest. And the decline must be there early as
        # well: the short-window call is vetoed when the beacon
        # read stronger at revisited spots over the first
        # two-thirds of the history — a sag declines from the
        # start, so its early revisits already read weaker,
        # while a late cliff's excursion sits in the tail and
        # its early revisits read the same level twice. The
        # veto is the sign of the early revisit delta (positive
        # means stronger early, which a draining battery cannot
        # do) and it needs at least 30 early pairs to trust
        # that sign, so it stays silent on a short history
        # (two loops hold 14 early pairs) and for a beacon
        # that went dark mid-walk (25). A sag blocked here
        # falls through to the long-history check below, the
        # same as a sag blocked by the late-decline gate. And
        # the spread must have grown from the first third to
        # the middle one: the short-window call is vetoed when
        # the middle third's spread is more than 1.0 dB below
        # the first third's — a dying battery gets noisier as
        # it drains, so a big shrink is the opposite of a sag
        # by more than any true sag shows (the weakest true
        # slow sag shrinks only -0.58 dB, two loops, seed 2),
        # while a noise excursion that starts early and keeps
        # falling reads much quieter in the middle third than
        # in the first (the last late cliff, seed 124, shrinks
        # -1.40 dB). The gate is magnitude-only at -1.0 dB —
        # the same 1.0 dB the late decline and the level drop
        # use — and it needs a history long enough to estimate
        # a spread per third (60 readings), so it stays silent
        # on a single loop. A sag blocked here falls through
        # to the long-history check below, whose own
        # spread-growth gate already vetoes the cliff, so the
        # cost of the gate is the verdict's route, not the
        # verdict itself. And the beacon must not have been
        # noisy from the start: the short-window call is vetoed
        # when the first third of the history already spreads
        # past twice the expected noise — a dying battery
        # starts fresh, so a spread past the noisy gate in the
        # first third is the beacon's own noise, not a drain,
        # while a noise excursion that fakes a decline can sit
        # on top of it (the last late cliff, seed 156, spreads
        # 4.78 dB in its first third). The gate is
        # magnitude-only at twice the expected noise — the same
        # boundary the noisy verdict itself uses, not a tuned
        # threshold — and it needs the same 60-reading history
        # as the other spread gates, so it stays silent on a
        # single loop. A sag blocked here falls through to the
        # long-history check below, whose own mean gate keeps
        # the cliff out (its long mean sits near zero), so the
        # cost of the gate is the verdict's route, not the
        # verdict itself.
        #
        # Whether the long history is actually longer than the
        # short window, or was never restarted against a new
        # reference: the fallback and long-history sag routes
        # below read the longer history alone, so they need
        # there to be one. On a floor whose history was
        # restarted, a fresh restart leaves a short history
        # behind, and a step the exclusion writes into it
        # afterwards reads as a decline across a handful of
        # readings — a steady offset reads battery-sag on 17
        # of 100 seeds out of sample through the fallback route
        # alone, its drop -4 to -8.6 dB across 13 to 18
        # readings, against 6 before the restart — so while
        # the restarted history holds no more readings than
        # the window, those routes stay silent, until it grows
        # past the window again. On a floor that was never
        # restarted the guard does not apply: a short history
        # there means the beacon was heard few times — a fast
        # sag heard 24 times under the distance window, whose
        # window holds all 24 — which is legitimate evidence,
        # not a fresh restart, and guarding it would cost the
        # very detections the routes exist for.
        long_window_longer_than_window = (
            floor not in self._long_history_restarted
            or len(long_window) > self._window)
        if mean < SAG_MEAN_MAX_DB:
            if pairs >= 5:
                if (delta is not None and delta_se is not None
                        and delta < SAG_DELTA_MAX_DB
                        and delta < SAG_DELTA_MIN_T * delta_se
                        and drop is not None and drop_se is not None
                        and drop < SAG_DROP_MAX_DB
                        and drop < SAG_DROP_MIN_T * drop_se
                        and late_decline is not None
                        and late_decline < SAG_LATE_DECLINE_MAX_DB
                        and not (early_delta is not None
                                 and early_pairs
                                 >= SAG_EARLY_DELTA_MIN_PAIRS
                                 and early_delta > 0.0)
                        and not (mid_first_growth is not None
                                 and mid_first_growth
                                 < SAG_MID_SPREAD_GROWTH_MAX_DB)
                        and not (first_spread is not None
                                 and first_spread
                                 > SAG_FIRST_SPREAD_NOISY_MULTIPLIER
                                 * self._noise_db)):
                    return result(
                        "battery-sag",
                        f"mean residual {mean:.2f} dB and the residual "
                        f"at revisited spots fell {delta:.2f} dB "
                        f"({pairs} pairs) and the level fell "
                        f"{drop:.2f} dB from the first quarter to "
                        f"the last quarter of the history and "
                        f"{late_decline:.2f} dB in the late interval "
                        f"— the beacon reads weaker at the same place "
                        "over time, and keeps falling")
            # The fallback reads the longer history alone — see
            # long_window_longer_than_window above — so on a
            # restarted floor it stays silent while the fresh
            # history holds no more readings than the window.
            elif (long_window_longer_than_window
                    and (long_slope <= SAG_SLOPE_MAX_DB_PER_STEP
                    or long_half_delta <= SAG_HALF_DELTA_MAX_DB)
                    and drop is not None and drop_se is not None
                    and drop < SAG_DROP_MAX_DB
                    and drop < SAG_DROP_MIN_T * drop_se):
                return result(
                    "battery-sag",
                    f"mean residual {mean:.2f} dB and the residual "
                    f"falls {long_slope:.2f} dB per reading over the "
                    f"longer {len(long_window)}-reading history and "
                    f"the level fell {drop:.2f} dB from the first "
                    f"quarter to the last quarter of the history — "
                    f"no revisits to confirm against, so a move "
                    f"cannot be ruled out")

        # The long window was already read above, for the level
        # drop — the same readings as the rolling window, kept
        # longer, so a signature spread over several loops is still
        # measurable after the short window has forgotten the
        # readings it started from. Empty (or shorter than the
        # short window) when the walk is too short for a longer
        # history to exist — then the long checks add nothing and
        # stay silent.
        long_residuals = [entry[4] for entry in long_window]
        long_mean = _mean(long_residuals) if long_residuals else 0.0
        long_std = _stdev(long_residuals) if long_residuals else 0.0
        long_delta, long_delta_se, long_pairs, long_distinct = (
            self._revisit_delta(beacon_id, floor, long_window)
            if long_window else (None, None, 0, 0))
        long_se_mean = (long_std / math.sqrt(len(long_window))
                        if long_window else 0.0)

        # Slow battery sag, over the longer history: the short
        # window's mean never reaches the sag gate on a slow drain
        # — on the two-floor walk the own-floor window averages a
        # fresh loop with a drained one, so the mean stays above
        # -1.5 dB even while the battery is dying — but the decline
        # is still there across the full per-floor history. The
        # long window is consulted for the sag only, and only with
        # the same revisit thresholds as the short-window test, so
        # this is a longer history, not a sharper threshold: the
        # beacon must read weaker at the same spot over the long
        # window (delta below -1.0 dB, at least 1.5 standard errors
        # from zero) and weaker overall across it (mean at least
        # 1.5 standard errors below zero — a noise fluke that fakes
        # a revisit decline leaves the mean near zero, so it cannot
        # borrow this route). The level must have fallen across the
        # history too — the same drop gate as the short-window
        # test, since a steady offset fakes a long revisit decline
        # the same way it fakes a short one. The noisy check runs
        # after this one, so a beacon whose long history proves a
        # decline is named for the decline even when its window
        # spreads wide — a dying battery gets noisier as it
        # drains, so the spread is the sag's own noise, not a
        # second fault. What keeps a genuinely noisy beacon out
        # of this route is the mean gate below, not the ordering:
        # its long mean sits near zero, not 1.5 standard errors
        # below it — a noise fluke that fakes a revisit decline
        # and a drop together still leaves the mean near zero
        # (seed 48: long delta -4.17 dB and drop -4.35 dB, but
        # long mean -0.16 dB) — and a moved beacon's revisit delta
        # is near zero, so it cannot borrow this route either.
        # And the spread must not have shrunk across the history:
        # this route's whole case is the long history, so a
        # long-history statistic contradicting it vetoes the
        # call — a dying battery gets noisier as it drains, so
        # its spread grows from the first third to the last,
        # while a noise excursion's spread is constant and can
        # shrink (three loops, seed 12: -0.12 dB, whose excursion
        # spans the whole walk and so clears the delta, mean and
        # drop gates). The gate is magnitude-only at 0.0 and
        # only applies when the history is long enough to
        # estimate a spread per third; a shorter history carries
        # no growth evidence and the call stands on the other
        # gates. The gate deliberately does not guard the
        # short-window route above: that verdict rests on the
        # short window, which the growth statistic does not speak
        # to — the two-loop slow sags whose growth flukes
        # negative (seed 92 at -0.05 dB) all fire through the
        # short route, so guarding it would cost real detections
        # to repair nothing this route does not already catch.
        # This route needs a longer history too — see
        # long_window_longer_than_window above — so a fresh
        # restart, which leaves a short history behind, cannot
        # borrow this route for a step the exclusion writes
        # into it afterwards; a floor that was never restarted
        # keeps the old gate, a history of at least min_samples.
        if (len(long_window) >= self._min_samples
                and long_window_longer_than_window):
            if (long_pairs >= 5
                    and long_delta is not None
                    and long_delta_se is not None
                    and long_delta < SAG_DELTA_MAX_DB
                    and long_delta < SAG_DELTA_MIN_T * long_delta_se
                    and long_mean < -SAG_LONG_MEAN_MIN_T * long_se_mean
                    and drop is not None and drop_se is not None
                    and drop < SAG_DROP_MAX_DB
                    and drop < SAG_DROP_MIN_T * drop_se
                    and (spread_growth is None
                         or spread_growth >= 0.0)):
                reason = (
                    f"over the longer {len(long_window)}-reading "
                    f"history on floor {floor} the residual at "
                    f"revisited spots fell {long_delta:.2f} dB "
                    f"({long_pairs} pairs) and the mean is "
                    f"{long_mean:.2f} dB and the level fell "
                    f"{drop:.2f} dB from the first quarter to "
                    f"the last quarter — the slow decline only "
                    f"shows across the full history, not in the "
                    f"{samples}-reading window")
                if spread_growth is not None:
                    reason += (
                        f", and the spread grew "
                        f"{spread_growth:.2f} dB from the first "
                        f"third to the last — a dying battery gets "
                        f"noisier as it drains")
                return result("battery-sag", reason)

        # Battery sag across a restart, read from the raw levels:
        # the routes above go silent on a restarted floor while
        # its long history holds no more readings than the short
        # window, because a step the exclusion writes into a
        # fresh residual history reads as a decline — and a slow
        # sag whose reference flips mid-walk loses the
        # pre-change decline evidence those routes would have
        # read. The raw levels never restart, so the decline is
        # still measurable: the raw revisit delta over the whole
        # raw history, at the same bars as the residual revisit
        # (-1.0 dB, 1.5 standard errors, five pairs) and the same
        # mean gate (-1.5 dB on the long history's mean, so the
        # beacon still reads weak against the current reference).
        # The standard error is the honest one — the larger of
        # the scatter's and the count-based one — since the raw
        # pairs share earlier readings across loops. Measured on
        # the pinned sweeps: on three loops it recovers 24 of
        # the 38 late-restart slow sags the guarded routes miss
        # (24 to 48 in-sample), and it fires on no quiet step
        # and no steady offset on one loop (126 and 48 seeds in
        # the same context) or on three — a step has almost no
        # revisits to compare on one loop, and on three its
        # post-restart level does not read weak, so the mean gate
        # keeps it out. It runs only where the guard is active —
        # a restarted floor with a short post-restart history —
        # so a floor that was never restarted keeps the routes
        # above, and it runs before the moved and noisy checks
        # below, so a proven decline is named for the decline
        # even when the window spreads wide, the same ordering
        # as the long-history sag route. A walk that ends within
        # a few readings of the flip consults it before the
        # minimum-samples return above, since its evidence does
        # not use the window at all.
        raw_reason = self._raw_sag_reason(
            beacon_id, floor, long_mean, long_window)
        if raw_reason is not None:
            return result("battery-sag", raw_reason)

        # Moved, over the longer history: the short window's spread
        # is an estimate from few readings, and a move whose spread
        # lands just under the gate is not a sharper threshold away
        # from being caught — it is more history away. When the
        # long window holds more readings than the short one, the
        # same moved gates are read off it instead: the same spread
        # above 2.5 dB, the same mean beyond 1.5 dB, the same
        # stable revisit (delta within 1.0 dB) — a longer history,
        # not a sharper threshold. A spread just under the gate
        # still counts when it is real excess over the noise (the
        # 1.5-SE test) *and* the residuals carry a position
        # pattern — a plane fit on (x, y) explaining at least
        # 0.08 of the variance — because a move's spread is
        # geometry, a pattern in position, while a steady offset's
        # spread is pure noise: on three loops the 7 m move's
        # spread-gate misses (seeds 64/73/74, long spread 2.42 to
        # 2.47 dB) fit 0.107 to 0.191, while the offset seeds
        # whose spread sits in the same band fit at most 0.044.
        # It runs before the noisy check below, so a proven move
        # is named for the move even when the short window's
        # spread flukes wide: a moved beacon's residuals spread
        # with position, and on a longer walk the final window can
        # spread past the noisy gate on noise alone (a 7 m move
        # reads noisy on 4/100 seeds over three loops, with a
        # long spread of 2.8 to 3.2 dB around a 4 dB mean and a
        # stable revisit delta over 81 pairs). What keeps a
        # genuinely noisy beacon out of this route is the mean
        # gate below, not the ordering: its long mean sits near
        # zero, not 1.5 dB from it — and a sagging beacon's
        # revisit delta is strongly negative, so it cannot borrow
        # this route either. The long spread must also sit below
        # the noisy gate (twice the expected noise): a move's
        # spread is a position pattern on top of the noise, 2.5 to
        # about 3.5 dB, while a noisy beacon's long history spreads
        # past 4 dB — without this cap the mean gate alone lets a
        # noisy beacon borrow the move route when its long mean
        # flukes past 1.5 dB (2/100 noisy seeds read moved on two
        # loops). When the long window holds no more readings than
        # the short one, it says nothing the short window has not
        # already said, and this check stays silent.
        spread_gate = long_std > MOVED_STD_MIN_DB
        pattern_route = (
            _spread_above_noise(long_std, len(long_window),
                                 self._noise_db)
            and _position_pattern_r2(long_window)
            >= MOVED_PATTERN_R2_MIN)
        if (len(long_window) > samples
                and (spread_gate or pattern_route)
                and long_std < 2.0 * self._noise_db
                and abs(long_mean) > MOVED_MEAN_MIN_DB
                and long_pairs >= 5
                and _revisit_stable(long_delta, long_delta_se,
                                    long_pairs, long_distinct,
                                    self._noise_db)):
            reason = (
                f"over the longer {len(long_window)}-reading "
                f"history on floor {floor} the residual at "
                f"revisited spots is stable ({long_delta:+.2f} dB "
                f"over {long_pairs} pairs) but the history spreads "
                f"{long_std:.2f} dB around a {long_mean:+.2f} dB "
                f"mean — the geometry is wrong, not the power")
            if pattern_route and not spread_gate:
                reason += (
                    f", and the spread is a position pattern, not "
                    f"noise: a plane fit on (x, y) explains "
                    f"{_position_pattern_r2(long_window):.2f} of "
                    f"the residual variance")
            return result("moved", reason)

        # Noise: the white spread more than twice the expected
        # RSSI noise, with no coherent decline. The spread the
        # gate reads is the detrended one — the residual after
        # removing its position pattern — not the raw spread. A
        # steady offset through the live track spreads past the
        # gate on its raw spread (median 5.21 dB) because the
        # consensus reference's own position error varies
        # smoothly along the walk and writes a pattern into the
        # excluded beacon's residual; the detrended spread (median
        # 3.46 dB) is the beacon's own noise, and a genuinely
        # noisy beacon's stays past the gate (median 6.32 dB)
        # because its extra noise is white and no pattern fit
        # removes it. It runs after the long-history sag and
        # moved checks above, so a proven decline or a proven
        # move is named for itself first — a dying battery gets
        # noisier as it drains, and a moved beacon's residuals
        # spread with position, so the spread is the fault's own
        # noise in both cases, not a second fault. A moved beacon
        # that escapes this gate still reads moved: the moved
        # checks read the raw spread, and the long-history one
        # runs before this gate.
        if detrended_std > 2.0 * self._noise_db:
            return result(
                "noisy",
                f"residual spread {detrended_std:.2f} dB after "
                f"removing the position pattern is more than twice "
                f"the expected {self._noise_db:.2f} dB noise "
                f"(raw spread {std:.2f} dB), with no steady "
                f"decline — the beacon is unreliable, not "
                f"miscalibrated")

        # Moved: stable at the same spot, wrong by a
        # position-dependent amount — the residuals spread out
        # around a shifted mean. Without revisits only a move
        # towards the walked area shows up (it reads louder), so
        # the fallback requires a positive mean. The spread in a
        # short window is a noisy estimate — 20 readings carry a
        # ~0.3 dB standard error — so a steady offset's short
        # window can fluke above the gate while its settled spread
        # sits at the noise level: on a single loop the offset's
        # short spread is 2.58 dB on seed 31 but its 40-reading
        # history spreads only 2.23 dB. When a longer history
        # exists, the fallback call needs it to agree that the
        # spread is real excess over the expected noise (at least
        # 1.5 standard errors above it, the same convention as
        # the sag gates) — the same guard v0.64.0 gave the
        # revisit path, which this fallback never had. A moved
        # beacon's spread survives the longer history, a noise
        # fluke does not, and the verdict falls through to
        # uncertain instead. When the long window holds no more
        # readings than the short one, it says nothing the short
        # window has not already said, and the call reads the
        # short window alone.
        if std > MOVED_STD_MIN_DB and abs(mean) > MOVED_MEAN_MIN_DB:
            if pairs >= 5:
                if _revisit_stable(delta, delta_se, pairs,
                                    distinct_earlier,
                                    self._noise_db):
                    if (len(long_window) <= samples
                            or _spread_above_noise(
                                long_std, len(long_window),
                                self._noise_db)):
                        reason = (
                            f"residual at revisited spots is stable "
                            f"({delta:+.2f} dB over {pairs} pairs) but "
                            f"the window spreads {std:.2f} dB around a "
                            f"{mean:+.2f} dB mean — the geometry is "
                            "wrong, not the power")
                        if len(long_window) > samples:
                            reason += (
                                f", and the longer "
                                f"{len(long_window)}-reading history "
                                f"spreads {long_std:.2f} dB, above the "
                                f"{self._noise_db:.2f} dB noise")
                        return result("moved", reason)
            elif mean > MOVED_MEAN_MIN_DB:
                if (len(long_window) <= samples
                        or _spread_above_noise(
                            long_std, len(long_window),
                            self._noise_db)):
                    reason = (
                        f"residuals spread {std:.2f} dB around a "
                        f"{mean:+.2f} dB mean with no steady decline "
                        "— no revisits to confirm against, so a "
                        "power change cannot be ruled out")
                    if len(long_window) > samples:
                        reason += (
                            f", and the longer "
                            f"{len(long_window)}-reading history "
                            f"spreads {long_std:.2f} dB, above the "
                            f"{self._noise_db:.2f} dB noise")
                    return result("moved", reason)

        # Off calibration, but no signature fits — say so.
        se_mean = std / math.sqrt(samples) if samples else 0.0
        if (abs(mean) > self._threshold
                or abs(mean) > max(UNCERTAIN_MIN_DB,
                                   UNCERTAIN_MIN_T * se_mean)):
            return result(
                "uncertain",
                f"mean residual {mean:+.2f} dB is off calibration "
                f"but the residual is steady at revisited spots "
                f"and shows no position pattern — a stabilised "
                "sag and a miscalibration look identical here")

        return result(
            "healthy",
            f"mean residual {mean:+.2f} dB and spread {std:.2f} dB "
            "are inside noise — the beacon matches its calibration")

    def classifications(self) -> list[DriftClassification]:
        """Every beacon's drift classification, in beacon order."""
        return [self.classify(b.id) for b in self._beacons.values()]
