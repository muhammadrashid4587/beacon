# beacon

A BLE indoor-positioning engine for hospitals. Pure Python 3 standard
library, no dependencies, no BLE hardware needed.

## What it is

- Fixed beacons with known `(x, y)` positions in a building.
- A log-distance path-loss model converting RSSI to distance.
- Trilateration (least squares, 3+ beacons) to estimate position,
  refined by Gauss-Newton from several seed points (the linear
  solution, the beacon centroid, each beacon) keeping the lowest
  residual, so a bad initial guess cannot trap the refinement.
- A constant-velocity Kalman filter smooths jittery estimates and
  tracks a walking device with less lag than a moving average; the
  moving average is still available as an opt-out
  (`PositioningEngine(..., filter="moving_average")`).
- A simulator that generates noisy RSSI readings from a true path,
  so the engine can be tested without real BLE hardware.
- Per-beacon calibration: fit each beacon's `rssi_at_1m` and
  path-loss exponent `n` from a walked survey (known positions plus
  observed RSSI), so the engine uses the real space's constants
  instead of the defaults.
- Fingerprinting mode: a radio map of averaged RSSI vectors per
  survey grid cell, located by k-nearest-neighbour matching in RSSI
  space — no path-loss model involved, so it keeps working where
  trilateration's distance inversion explodes.
- Multi-floor support: beacons carry a `floor` attribute, the
  engine votes on which floor the device is on (closer beacons vote
  harder; beacons heard through a floor slab vote weakly), then
  localises within that floor's 2D plane — with hysteresis so the
  reported floor does not flicker near a stairwell, and a filter
  reset on every floor change.
- Multi-floor fingerprinting: one radio map per floor, the floor
  classified by which floor's map holds the nearest fingerprint in
  RSSI space, then the k-NN lookup runs within that floor's map
  only — no path-loss model involved at any step.
- Beacon health: a walked survey flags each beacon as ok, drifting
  (its RSSI no longer matches its calibrated constants), or dead
  (never heard), so a broken beacon can be recalibrated or excluded
  from the engine instead of poisoning every estimate.
- Calibration drift alarm: a live monitor watches the observation
  stream and raises an alarm when a beacon's rolling mean RSSI
  residual crosses the 5 dB threshold, so a beacon that goes bad
  mid-shift is caught while the ward is running, not at the next
  re-walk — and the alarm clears on its own when the beacon
  recovers.
- Per-floor drift windows: each beacon keeps one rolling window
  per floor, and the drift classification reads the beacon's own
  floor — so a verdict taken mid-walk on a two-floor ward is the
  verdict taken at the end, instead of following whichever floor
  the window happens to cover.
- Trajectory smoothing: a recorded walk can be re-run through the
  Rauch-Tung-Striebel smoother, which revises each past position
  with the observations that came after it, so the replayed path
  is steadier and closer to the true path than the live estimates.
- Survey export/import: a walked survey (beacons with their
  calibration, the steps, and the built radio map) saves to a
  portable JSON file and loads back losslessly, so a survey can be
  shared or reused across runs without re-walking the ward.
- Position uncertainty: every raw estimate carries a 95%
  confidence ellipse, so a ward dashboard knows how much to trust
  each position — tight in the middle of the ward, stretched along
  the weak axis near an edge or where the beacons cluster on one
  side.
- Beacon placement advisor: given a room and a beacon count, it
  suggests where to mount the beacons so the 95% ellipse stays
  small across the whole room, instead of mounting them where it
  is convenient and finding out later that one corner is barely
  located — by mean ellipse, or by the worst point's ellipse
  (`objective="worst"`) with an optional relocation refinement
  (`refine=True`) for a ward that cares about its thinnest
  corner more than its average.
- Live tracking mode: a tracker that consumes a stream of RSSI
  readings as they arrive and emits a live position per reading,
  with the 95% confidence ellipse attached — partial scans merge
  across beacons, stale readings age out, and a beacon dropping
  out mid-stream degrades the track instead of breaking it.
- Beacon-failure fallback: a beacon that goes quiet mid-track is
  excluded from the estimate once it has been unheard for longer
  than the dark window, and the fallback is recorded on the live
  position — which beacon went dark and why — so a dashboard can
  see the track running on three beacons instead of four, and a
  beacon heard again rejoins after three consecutive readings,
  so one stray scan cannot flap a dying beacon back into the
  estimate.
- A live track accuracy report: score a recorded walk against
  ground truth — mean, median, 90th percentile and worst error,
  plus coverage (how much of the walk was actually located) and
  floor accuracy on multi-floor walks.
- A live track export: save a recorded track as JSON or CSV for a
  ward dashboard — one row per located position with the
  timestamp, the position, the floor, the 95% confidence ellipse,
  the beacons used, the beacons excluded, and the track's
  coverage — and the planner's forecast flags and alerts per row
  when the track was recorded with a plan, so an exported track
  is self-describing about upcoming battery milestones, and the
  drift monitor's alarms and alerts per row when the track was
  recorded with a monitor, so it is self-describing about a
  beacon going bad mid-shift too, and the monitor's drift
  classification per beacon per row — the verdict with the
  numbers it rests on — so the export also says what the monitor
  thinks is wrong with each beacon, not just which ones are
  alarming.
- A ward-map overlay: plot an exported live track on the ward
  plan as a self-contained SVG — ward outline, beacons at their
  known positions, the track path with start and end markers,
  and one 95% confidence ellipse per point, coloured by how wide
  it is, with a legend — so a dashboard can show where the
  device went and how much to trust each point. With
  `--map-drift` a beacon alarming at the end of the track is
  badged on the map with its drift classification, so the bad
  beacon reads as bad at a glance.
- A per-beacon coverage heatmap on the ward-map overlay: shade
  the ward grid by the positioning quality the beacon layout
  gives at each cell, so a dashboard can see where the ward is
  well covered and where a device would be guessing — before
  any device walks there.
- A live-track replay: play an exported track back as an
  animated SVG — a dot glides along the path, the trail draws
  itself behind it, the 95% confidence ellipse for the current
  step appears with the dot, and a timestamp label steps through
  the track's own times — SMIL animation, no JavaScript, looping
  by default, so a dashboard can watch a shift play back.
- Multi-device replay: the replay plays every device's track
  together — one dot, trail, ellipse series and timestamp label
  per device, each in its own colour — with the per-frame drift
  badges, the timeline strip and the forecast checks computed
  per device from that device's own rows, so one tag's alarm
  never colours another tag's track.
- Multi-device tracking: one tracker for the whole ward, with a
  separate live track per device id — a patient tag, a nurse's
  badge, a pump on a trolley — each with its own filter and floor
  state, so the tracks never smear into each other.
- Per-floor layout validation: check every floor's beacons before
  deployment — a floor with fewer than three beacons, or with
  beacons so clustered they cannot triangulate, is flagged
  `cannot_triangulate`, and a floor whose worst 95% error is above
  the 10 m limit is flagged `thin`, with a plain-language warning
  saying which floor to fix and why.
- Battery degradation: a beacon's RSSI weakens and gets noisier
  as its battery drains, and the beacon goes dark below a cutoff
  — so a walk with a draining beacon shows the error growing
  while the beacon is dying, and the battery level rides on the
  live positions and the exported track rows.
- Battery telemetry as drift evidence: reported battery levels
  (noisy, whole-percent, sometimes dropped — never the true
  charge) feed the drift monitor, which converts the reported
  decline into the RSSI loss it predicts; a decline predicting
  at least 1.5 dB of loss lets the raw route read its mean gate
  at -1.0 dB and opens it past its restart guard on a longer
  walk, separating a drain from a step change in the band
  where the pair deltas cannot; and in the band above that
  gate, where a reference restart absorbed part of the decline
  into the mean, a fall no larger than the loss the reports
  predict still counts, because the telemetry accounts for
  the whole observed decline.
- Second-device re-walk confirmation: a `battery-sag` verdict
  can be checked by a fresh monitor on a second device
  walking the ward again later (`confirm_battery_sag`) — a
  drain keeps draining, so the re-walk's reports predict
  further loss with the RSSI corroborating, while a step sits
  at its level and its reports predict no further loss once a
  drifting reporting bias stops or saturates; the outcome is
  confirmed, refuted, or honestly inconclusive in the band
  between, where a too-short re-walk and a still-drifting
  bias both live. Battery reports are stamped with the step
  they arrived at, and the stamp rides on every
  classification and through the track export, so a
  prediction made from sparse reporting says so, and a
  re-walk whose reports span under 40 steps decides nothing
  however its prediction reads. The confirmation rides on
  the live track itself (`LiveTracker(..., rewalk_of=...)`)
  and through its JSON/CSV export, so a verdict and its
  re-walk travel in one file instead of being joined by hand.
  Coverage is measured (v0.109.0): reporting every fourth
  step preserves a late drain's confirmations, a third loop
  recovers an early drain's at any reporting density but
  confirms a still-drifting reporting lie at the dense
  rate, and neither helps once the beacon has gone dark.
  And the third loop is read for everyone or not at all
  (v0.113.0): extending only an inconclusive re-walk keeps
  every two-loop confirmation and adds the ones the third
  loop turns, fakes included, while reading the outcome at
  three loops collects the fake confirmations that fall
  back on the longer history too. Corroboration also needs
  the beacon spread past its peers (v0.114.0): its
  detrended residual spread must exceed the peer beacons'
  median on the same walk by 3 dB in quadrature, because a
  dying radio adds its own noise and a step adds none —
  the gate that finally reaches the sag-verdict leg.
  Its excess does not grow into a third loop (v0.115.0):
  the level separates a drain from a step, the change
  does not, so no growth gate ships — but a peer-blocked
  early drain is worth the third loop, read for everyone,
  while a peer-blocked late drain is dark already and
  walking will not rescue it. Nor does a lower threshold
  rescue it (v0.116.0): the 2.5 dB peer-blocked rescue
  that looked free in sample buys one genuine
  confirmation for six fakes on fresh seeds, so the
  3 dB gate stands at both lengths.
  Geometry is measured too (v0.110.0): refutation survives
  an offset or jittered re-walk path, a noisier device and
  a beacon moved between walks, while confirmation swings
  with all three — walk the same loop, and trust a
  refutation under any of it.
- Deployment planner: from each beacon's battery model and its
  current charge, the hours until it goes dark, until its RSSI
  loss crosses 3 dB, and until its extra noise crosses 2 dB —
  plus when the ward drops below three lit beacons and can no
  longer triangulate at all, so replacement cells are scheduled
  before the ward goes blind instead of after.
- Battery-swap replacement schedule: the planner's forecasts as
  a work order — each beacon's swap-by time, soonest first, with
  the milestone that drives it (dark, 3 dB loss, or 2 dB noise)
  and an optional lead time so the cells are ordered ahead of
  the failure, plus the ward's hard deadline for keeping
  triangulation.
- A planner-aware ward-map overlay: the overlay takes a
  deployment plan — each beacon is annotated with its forecast
  horizon and coloured by its forecast status, and the planner
  heatmap shades each cell by when its coverage first degrades,
  so the map shows not just the coverage now but when it will
  thin.
- Planner forecast flags on the live track: a tracker given a
  deployment plan carries the planner's forecast on every live
  position — one flag per beacon, the soonest of its dark, 3 dB
  loss and 2 dB noise milestones with the hours remaining — and
  a plain-language alert for every beacon whose milestone falls
  inside the forecast window, so the track warns about a beacon
  about to start lying before it does.
- Planner forecast flags on multi-device tracks: the same
  forecast flags on every device's live position — one per
  beacon, the soonest milestone with its hours remaining —
  counted down from each device's own first reading, so a tag
  that shows up mid-shift warns on its own clock, and the flags
  ride on a null line too, so a device too thin to locate still
  warns about a beacon about to go dark.
- Drift flags on multi-device tracks: the same drift alarms on
  every device's live position — one monitor per device, so a
  tag alarming on a beacon going bad never dilutes or clears
  another tag's alarm, and resetting one device clears only
  its monitor.
- Per-device series on the ward-map overlay: a multi-device
  track renders one series per device on the static overlay —
  each device's own dots, trail and ellipses in its own colour,
  its own start and end markers, and its drift alarms read off
  that device's own rows — grouped and coloured the same way
  as the replay, so the overlay and the replay cannot disagree
  about which rows belong to which device, and a single-device
  track renders exactly as before.
- A combined multi-device track export: the tracker records
  every device's track as it runs and writes all of them as
  one file — `MultiDeviceTracker.export_track_json` /
  `export_track_csv`, or `--export-json` / `--export-csv` on
  `python -m beacon.multi_device` — the per-device exports
  with their rows concatenated, each row carrying its device,
  so a ward dashboard can replay the whole shift from one
  file; the rows are the same `multi_track_rows` rows the
  overlay and the replay group by device, so the file cannot
  disagree with them about which rows belong to which device,
  and a single device exports exactly the single-device file
  for its track.
- A multi-device track accuracy report: score every device's
  recorded track against its own ground truth — one
  `TrackReport` per device plus an overall report over every
  device's located steps pooled together — so a ward can see
  which tag's walk went wrong instead of one blended number
  hiding it.
- A CLI for the multi-device track accuracy report:
  `python -m beacon.multi_device --demo --evaluate` scores the
  two demo walks against their ground truth and prints the
  report — one line per device plus the overall line, in the
  same fields as the single-device demo summary — and
  `--evaluate-json PATH` writes the same report as JSON, so
  the demo's verdict is available from the command line
  instead of only in code.
- A CLI that runs a simulated walk and prints estimated vs true
  positions with error statistics.

## What it is not

- It does not talk to real BLE hardware. There is no scanner, no
  Bluetooth stack, no phone app. The engine consumes RSSI
  observations; in production those would come from a BLE scanner.
- Real-world accuracy depends on calibration. The defaults
  (`rssi_at_1m = -59 dBm`, path-loss exponent `n = 2.0`) are typical
  BLE values, not measurements from any real ward. Walls, people,
  metal beds and multipath all shift RSSI; expect to re-fit `n` and
  `rssi_at_1m` per space, and expect metres of error in a busy ward
  until you do.

## Quickstart

```sh
make test   # run the tests
make demo   # simulated walk through a 20 x 12 m ward
make live-demo   # the same walk, streamed through live tracking mode
```

Or directly:

```sh
python3 -m beacon.cli --steps 10 --noise 2.0 --seed 7
python3 -m beacon.tracking --demo   # live tracking on a simulated walk
```

The CLI uses the Kalman filter by default; pass
`--filter moving_average` to compare against the old default.
`--noise` is the simulated RSSI noise (default 2.0 dB, 0 for a
noiseless walk; a negative or non-finite sigma exits 2): since
v0.125.0 it also scores the per-step ellipses behind the
smoothed summary, which were always scored at 2 dB before —
measured on the seed-7 demo, the smoothed mean error moves
0.60 → 0.53 m at 0.5 dB, stays 0.83 m at 1 dB and 1.29 m at
the 2 dB default, and cuts 2.88 → 2.66 m at 4 dB (worst
6.91 → 5.63 m), because the smoother now trusts each step as
much as the walk's own noise earned. Every `--noise` surface
is audited as of v0.125.0: the walk paths simulate at it, the
ellipse paths (`--placement`, `--validate-layout`,
`--map-heatmap`) assume it, and where it cannot affect the
output — `--deployment-plan`, `--replacement-schedule`, and
`--map-overlay` without `--map-heatmap` — a non-default value
is rejected (exit 2) instead of silently ignored, as it was
before (`0`, `1`, `4`, `-1`, `inf` and `nan` all printed the
identical output there). The other walk-shaping globals got
the same audit in v0.126.0: `--steps`, `--seed`, `--filter`
and `--smoothing-noise-m` were silently ignored on every
surface that simulates no walk (`--placement`,
`--deployment-plan`, `--replacement-schedule`,
`--validate-layout`, `--map-overlay`, and `--drift-sweep`,
which takes `--sweep-seeds` instead), and `--filter` /
`--smoothing-noise-m` were silently ignored by
`--fingerprint` and `--drift-classify`, whose walks run no
position filter and no smoother — a non-default value on
those surfaces is now rejected (exit 2), the default typed
or not stays accepted, and `--steps` below 1 where steps
are used is an error instead of an IndexError crash on the
default walk or all-`uncertain` verdicts over an empty
`--drift-classify` walk, as it was before. The mode-specific
flags got the same audit in v0.127.0: dispatch was a
precedence chain, so a second mode flag was silently dropped
(`--placement --deployment-plan` printed the placement) and a
mode-specific flag on the wrong surface was silently ignored
wherever the chain reached a mode before its gate, or where
it had no gate at all — `--long-window`, the `--map-*`
family, `--battery-levels`/`--drain-rate` and
`--swap-lead-hours` ran the default walk untouched,
`--battery-levels` on a plain `--map-overlay` (no
`--map-planner`) and `--replay-step-seconds` on the static
overlay rendered the identical SVG, and `--drift-sweep
--battery-degrade D` swept without the degrade. Exactly one
mode may now be selected and every mode-specific flag must
belong to it (exit 2, every offending flag named; a default
typed or not stays accepted). Invalid values inside a mode
were fixed with it: a non-finite `--drain-rate` printed
`nan`/`0.0` forecast hours, a non-finite `--swap-lead-hours`
read as "now", a non-finite `--replay-step-seconds` rendered
nan timing, a non-finite `--move-beacon` displacement
printed verdicts over nan residuals, `--long-window` below
the window crashed with a traceback (a long window past the
monitor's old 500-reading history, or a multi-floor walk
whose window outgrew it, crashed too — the history now sizes
to the walk), a duplicated `--battery-levels` beacon
silently overwrote the first level, and a missing map input
or unwritable map/sweep-JSON output crashed instead of
exiting 2. The tracking CLIs (`python -m beacon.tracking`,
`python -m beacon.multi_device`) got the same audit in
v0.128.0: `--battery-drain-per-hour` and `--drift-beacon` on
a stream, the forecast inputs (`--forecast-window-hours`,
`--drain-rate`, `--battery-levels`) without `--forecast`,
and `--smoothing-noise-m` with no smoothed output were
silently ignored, as were the tracker tunables,
`--forecast` and `--drift` on `--evaluate-smoothed-file`,
which runs no tracker at all — every flag must now belong
to its surface (exit 2, every offending flag named; a
default typed or not stays accepted). Non-finite values
passed every `<= 0` check there (`nan` compares False to
everything): a `nan` stale window, sigma, forecast window,
drain or drift offset now exits 2, a duplicated
`--battery-levels` beacon is an error instead of a silent
overwrite, two output flags naming one path no longer
overwrite each other, an unwritable export/report path
exits 2 instead of crashing, and a stream line carrying a
non-finite `t` or RSSI fails the run instead of poisoning
the track. The library `feed()` methods behind the CLIs got
the same audit in v0.129.0: a nan `t` passed the
backwards-timestamp check (nan compares False to everything),
returned `None` and set the plan clock to nan, an inf `t`
wedged the track so every later reading "went backwards", a
bool fed as 1.0 (timestamp, RSSI and battery alike), a string
crashed after the timestamp had already advanced, a battery
level the drift monitor rejected was stored first and rode on
every later position, a multi-device first reading with a nan
`t` silently created the device and recorded a null step, and
the drift monitor took nan positions and RSSI into its
windows as nan residuals and recorded a step's observation
before rejecting its bad `battery_reports`. Every `feed()`
now validates the whole reading before any state moves and
raises `ValueError` — a rejected reading changes nothing and
can be corrected and fed again — while unknown beacon ids
stay ignored, values and all, and an empty RSSI scan still
ages the merged readings. The one-shot `estimate`/`locate`
library methods got the same audit in v0.130.0: an inf RSSI
inverted to a 0 m distance and silently dragged `estimate` to
that beacon, a bool estimated and located as 1 dBm, a nan
returned a nan floor confidence, nan fingerprint distances and
a nan located position (and classified a floor at confidence
1.0 on a nan distance), an inf crashed `locate` dividing by a
zero weight, `k` took a bool as 1 and inf as "every cell", and
the stateful surfaces moved before they raised — a two-beacon
set on another floor switched the engine's floor and reset
its filter, then raised, and `smooth_walk` reset the engine
before feeding steps one by one, so a bad step halfway
destroyed the previous track. Every one-shot surface now
validates the whole input first and raises `ValueError` — a
rejected estimate moves no floor and no filter, a rejected
walk leaves the previous track intact — while unknown beacon
ids still raise, this family's convention, unlike the stream's
ignore. The survey/map-building surfaces got the same audit in
v0.131.0: an inf `grid_points` width hung forever and a nan
one made nan cells, a nan RSSI or position in a survey step was
averaged into a fingerprint cell, a string RSSI crashed `add`
after the beacons before it had already been summed, an empty
sample created a phantom cell, a multi-floor step on a floor
with no beacons (or hearing only other floors' beacons) was
silently dropped, calibration fitted `(nan, nan)` constants
and swallowed every error as "too little data" (so a
multi-floor survey silently calibrated nothing), and the
`from_dict` loaders coerced strings, truncated fractional
counts, let duplicate cells/floors/beacons overwrite or share,
dropped unknown keys, and loaded a radio map for different
beacons than the survey's. `Beacon` itself, `grid_points`, the
fingerprint maps' construction/`add`/`from_survey`/`from_dict`,
the calibration fits and `Survey` (build, direct construction,
import and export) now validate the whole input first and
raise `ValueError` — a rejected sample changes no cell, a
rejected survey builds no map — while cross-floor readings
still drop out of a floor's fingerprints, a beacon with too
little calibration data is still left unchanged, and map-only
and steps-only surveys still round-trip. The health check and
the simulator got the same audit in v0.132.0: a nan RSSI or
position averaged into an `ok` health verdict at a nan mean
residual, a survey of only unknown beacon ids reported every
beacon dead, duplicate beacon ids shared one residual list, a
nan drift threshold classified everything `ok`, a duplicated
health-report entry overwrote the earlier verdict, a nan
simulator path point poisoned its step's readings, a negative
path-loss exponent inverted the model, batteries keyed by an
unknown id were silently dropped so that beacon never degraded,
a fractional floor simulated a device between floors, and a nan
`rectangular_walk` width produced a nan path.
`assess_beacon_health`/`healthy_beacons` (and `BeaconHealth`
itself), `simulate_walk`/`simulate_multifloor_walk`,
`rectangular_walk`/`two_floor_walk` and `BatteryModel` now
validate the whole input first and raise `ValueError` — a
rejected survey produces no verdict, a rejected walk generates
no steps — while a step that heard nothing still counts as
dead-beacon evidence, the simulator's `battery` step key stays
ignored by the health check, and a stop at a beacon's own
position is scored (and simulated) at the model's minimum
distance instead of crashing. The deployment planner and the
replacement schedule got the same audit in v0.133.0: a nan loss
threshold forecast nan hours to it, an inf noise threshold
forecast never, a bool level read as a full cell, an empty ward
planned as never dark, a hand-built forecast claiming `ok` at
0 hours to dark (or a nan horizon) scheduled a swap due now
for going dark, a duplicated or unsorted plan carried a
made-up earliest-dark into the ward deadline, and a bool lead
time pulled every swap an hour earlier.
`forecast_beacon`/`plan_deployment` (and `BeaconForecast`/
`DeploymentPlan` themselves) and `replacement_schedule` (and
`SwapEntry`/`ReplacementSchedule`) now validate the whole
input first and raise `ValueError` — one bad level rejects the
whole plan, a rejected schedule builds no work order — while a
never-reached milestone still reads `math.inf`, a dark beacon
whose loss threshold was never crossed keeps an inf loss
horizon, and a never-due swap still has no clock time.
The placement advisor and the layout validator got the same
audit in v0.134.0: a bool sigma scored at 1 dB, a float beacon
count advised as that many beacons, `refine="yes"` rode on the
advice, a duplicated beacon id double-counted one beacon in
every ellipse, a nan worst-error limit validated every floor
`ok` (no worst axis is above nan) while an inf limit never
called a floor thin, and a bad room, spacing or margin was
caught per floor and reported as `cannot_triangulate`,
blaming collinear beacons for a caller error.
`placement_uncertainty`/`score_layout`/`advise_placement`
(and `LayoutScore`/`PlacementAdvice` themselves) and
`validate_floor_layouts` (and `FloorLayoutVerdict`/
`LayoutValidation`) now validate the whole input first and
raise `ValueError` — one bad input rejects the whole layout,
a rejected validation produces no verdict — while coincident
or collinear beacons with distinct ids stay a geometry
verdict, and a floor with two beacons still validates
`cannot_triangulate`.
The coverage heatmap and the ward-map overlay got the same
audit in v0.135.0: a bool sigma, a duplicated beacon id or a
string `beacons` made every heatmap cell's ellipse raise, and
the degenerate-geometry handler turned that into a ward of
degenerate cells instead of a caller error, a nan cell
summarised to a nan mean, a nan semi-major coloured very loose
while a nan planner horizon coloured green, and the overlay
rendered a nan ward width, nan coverage in its header and
`drift="yes"` without complaint.
`coverage_heatmap`/`heatmap_summary`/`planner_heatmap`/
`planner_heatmap_summary`/`confidence_colour`/`planner_colour`
(and `CoverageCell`/`HeatmapSummary`/`PlannerCell`/
`PlannerHeatmapSummary` themselves) and `render_map_overlay`/
`write_map_overlay`/`load_track_for_overlay` now validate the
whole input first and raise `ValueError` — one bad row rejects
the whole track, a rejected write leaves any existing output
file untouched — while coincident beacons still give
degenerate (`None`) cells and a no-ellipse row still plots
grey.
The live-track replay got the same audit in v0.136.0: it was
the one rendering surface still taking its input on trust,
rendering a nan ward width, nan positions, decreasing
timestamps, a duplicated beacon, `drift="yes"` and forecast
flags with nan hours, while an int `title` crashed inside
`escape()`. `render_track_replay`/`write_track_replay` (and
`ForecastCheck` itself) now validate the whole input first —
reusing the overlay's row check, plus the forecast flags and
alerts only the replay reads — and raise `ValueError`, so a
rejected replay renders no SVG and a rejected write leaves
any existing output file untouched.
The live-track export and the track loaders got the same
audit in v0.137.0: the export wrote nan positions, a string
`heard` became one beacon per character, the loaders coerced
a bool `t` to 1.0, floor 0.5 to floor 0 and a header whose
steps and coverage disagreed with its rows, and several
writers truncated the output file before validating.
`track_rows`/`multi_track_rows`/`smooth_track_rows`, the
`track_to_dict` family, every `export_*` writer and
`track_from_dict`/`load_track_json`/`load_track_csv` now
validate the whole input first and raise `ValueError` — one
bad position or row rejects the whole track, a rejected
write leaves any existing output file untouched — while
legacy files missing newer keys or columns still load with
those fields empty.
The multi-device loaders got the same audit in v0.138.0:
the ground-truth loader coerced a bool `t` to 1.0, a string
`x` to a float and a bool floor to floor 1, and loaded nan
truth, unknown point fields, repeated JSON keys and
backwards timestamps; the smoothed-file loader crashed on a
JSON list; and `tracks_from_export_rows` trusted hand-built
rows and truths — a nan position rebuilt into the track, a
string `beacons_used` became one beacon per character, mixed
named/unnamed rows silently dropped the named ones, and a
row coverage disagreeing with the truth's steps was ignored.
`load_ground_truth`, `load_smoothed_track_file`,
`tracks_from_export_rows` and `parse_device_line` now
validate the whole input first and raise `ValueError` — one
bad point or row rejects the whole load, and the caller's
rows and truths are never mutated — while an unfloored
truth point, unnamed single-device rows and a legacy
smoothed header without a method still load as before.
The `MultiDeviceTracker` constructor and its `run_demo` got
the same audit in v0.139.0: each device's engine and tracker
are built lazily on its first reading, so bad configuration
constructed fine and failed — or silently poisoned a track —
on the first feed. A string layout (`"ABCD"` has length 4), a
non-`Beacon` entry and a duplicated beacon id all
constructed, a bool tunable read as 1 and a fractional
`readmit_after` rode along, a bogus `filter` and a nan
`floor_switch_confidence` raised only when the first device
arrived, and a string `plan`/`drift_monitor` crashed on the
first feed — as did a plan forecasting beacons the layout
does not have or missing ones it does, and a drift monitor
built from a different layout, verdicting against geometry
the ward does not have. `run_demo` had the same holes plus
its own: a string `drift_beacon` (`"A:12"`) crashed indexing
it, a three-tuple crashed unpacking after the walks were
simulated, a bool offset ran as +1 dB, `return_truths="yes"`
returned truths, and `output_stream=None` printed the demo
to stdout. Both now validate the whole input first and raise
`ValueError` — the constructor eagerly, the demo before any
walk is simulated or line printed, so a rejected demo writes
nothing — while a tuple layout, int tunables,
`filter="moving_average"`, a plan/monitor for exactly the
layout's beacons and a list `drift_beacon` pair still run.
The `LiveTracker` constructor and its `run_demo` got the same
audit in v0.140.0: a string/None `engine` constructed fine and
crashed on the first feed, a bool tunable read as 1 and a
fractional `readmit_after` rode along, a string
`plan`/`drift_monitor` crashed on the first feed — as did a
plan forecasting beacons the engine does not have or missing
ones it does, and a drift monitor built from a different
layout, verdicting against geometry the ward does not have —
and `rewalk_of` took a string, None or a non-classification
entry into a crash, with a prior verdict from another floor
set to be confirmed against this floor's classification.
`run_demo` had the same holes plus its own: a string
`drift_beacon` (`"A:12"`) and a string drain crashed, a
three-tuple crashed unpacking, a bool offset ran as +1 dB, and
`output_stream=None` printed the demo to stdout. Both now
validate the whole input first and raise `ValueError` — the
constructor eagerly, the demo before any walk is simulated or
line printed, so a rejected demo writes nothing — while int
tunables, a plan/monitor for exactly the engine's beacons, a
list `rewalk_of`, an int drain and a list `drift_beacon` pair
still run.
The `PositioningEngine` constructor got the same audit in
v0.141.0: a string layout (`"ABCD"` has length 4), a dict or
None layout and a non-`Beacon` entry crashed with
AttributeError/TypeError, a duplicated beacon id silently
overwrote the earlier beacon in the id dict — three beacons
with a repeated id constructed an engine holding two, below
the minimum it had just checked — a bool `path_loss_exponent`
estimated at n=1, an inf one pinned every distance to 1 m and
the estimate to the ward centre, a string/zero/negative one
only failed inside the first estimate, a bool `filter_window`
read as a window of 1, a fractional or string one crashed
inside the moving-average filter, any window rode along
unchecked under the Kalman filter (which never reads it), and
a bool `floor_switch_confidence` read as 1.0 while a string
one crashed with TypeError. The constructor now validates the
whole input first and raises `ValueError` before any state
exists, while a tuple layout, an int exponent, an int
confidence of 1 and a valid window under either filter still
construct and estimate.
The `DriftMonitor` constructor got the same audit in
v0.142.0: a string or dict layout and a non-`Beacon` entry
crashed with AttributeError, a duplicated beacon id silently
overwrote the earlier beacon in the id dict, a nan `window`,
`min_samples`, `revisit_gap` or `long_window` passed every
comparison (nan compares False to everything) and constructed,
a fractional or float `window`/`history`/`long_window` crashed
inside the first observation's deque, a bool `min_samples` or
`revisit_gap` read as 1, and the float tunables took bools as
1.0 and nan/inf values that never alarm or never read noisy —
a nan `drift_threshold_db` never alarms, an inf `noise_db`
never reads noisy, and a nan `window_distance_m` rode along
unchecked under the readings unit, which never reads it —
while a string tunable crashed with TypeError. The constructor
now validates the whole input first and raises `ValueError`
before any state exists, while a tuple or single-beacon
layout, int float-tunables, a zero `floor_attenuation_db`,
`long_window=None` and a valid distance window under either
unit still construct and observe.
The two filter constructors got the same audit in v0.143.0:
a bool `window` read as a window of 1, a fractional, float,
nan or inf one crashed inside the moving average's deque with
TypeError and a string/None one crashed comparing it, and the
Kalman noises were compared, not checked — a bool read as 1.0,
a nan or inf `process_noise`/`measurement_noise` passed the
positivity comparison and constructed, then poisoned the
second update to `(nan, nan)` and every smoothed position
after it, while a string/None one crashed with TypeError.
Both constructors now validate the whole input first and
raise `ValueError` before any state exists, while a window of
1, int noises and a tiny positive noise still construct and
update.
`confirm_battery_sag` got the same audit in v0.144.0: both
classifications were taken on trust, so a non-classification
crashed with AttributeError, an int or empty id, a bogus
verdict and a re-walk from another floor confirmed anyway, a
nan telemetry fell through both bars into a middle-band
inconclusive while an inf one confirmed, a bool read as
1.0 dB, a string crashed with TypeError and an int too large
to convert crashed formatting the reason with OverflowError,
a nan/inf/bool mean, a nan or out-of-range distance
correlation and a nan/inf/negative peer excess all confirmed
(nan compares False to everything, so every gate read as
passed or untriggered), report sequences took bools, floats
and negatives, a reversed span read as a short-span
inconclusive, and a negative/bool/string report count rode
through onto the confirmation — and fields the outcome never
reads, or a bad re-walk behind a non-sag first verdict, were
never looked at. Both classifications are now validated
whole first, to the same field standard a classification in
a track row already meets, and raise `ValueError` before any
outcome exists, while int numbers, None optional evidence, a
zero-sample unheard verdict and a non-sag first verdict
still confirm, refute or read inconclusive as before.
`KalmanFilter.update`'s per-step noise overrides got the
same audit in v0.145.0: a bool `measurement_noise` read as
1.0, a nan or inf one passed the positivity comparison and
poisoned the state, the history and every smoothed position
after it to nan, a string or list one crashed with TypeError
and an int too large to convert crashed with OverflowError,
and the covariance override was the same hole — a bool or
inf diagonal read as a variance (inf poisoning the track to
nan), a string entry crashed in the determinant, a scalar
covariance crashed on `len()`, a huge near-singular
covariance overflowed squaring its off-diagonal, and a
genuinely positive-definite tiny one (`[[1e-200, 0], [0,
1e-200]]`) was rejected because its determinant underflowed
to 0.0. Both overrides are now validated whole — including
the one that loses when both are given, so the error names
the one that is actually bad — before any state or history
is touched, so a rejected step leaves the filter exactly as
it was, while an int or tiny scalar noise, a tuple covariance
with int entries, a negative off-diagonal and a tiny
diagonal covariance still update.
The position `KalmanFilter.update` weights got the same audit
in v0.146.0: a string `"ab"` was stored as the state and
returned as the first position, a three-tuple was returned
whole while only its first two entries were tracked, a bool
read as 1, a nan or inf coordinate poisoned the state, the
history and every smoothed position after it, a None, scalar
or dict crashed with TypeError/KeyError, a one-tuple with
IndexError, a string coordinate crashed on the second update,
and an int too large to convert crashed with OverflowError
there too. The position is now validated whole — together
with the noise overrides, before any state or history is
touched — so a rejected step leaves the filter exactly as it
was, while an int pair, a list pair, negative and tiny
coordinates still update.
The moving average's position got the same audit in
v0.147.0: it was appended before ever being looked at, so a
three-tuple was stored whole while only its first two entries
were averaged, a bool read as 1, a nan or inf coordinate
poisoned every average until it aged out of the window, and
a string, None, scalar, dict or one-tuple crashed with
TypeError/KeyError/IndexError *after* the append — the bad
entry stayed in the history, evicting a good one from a full
window and crashing or poisoning every later update too —
while an int too large to convert crashed with OverflowError
the same way. The position is now validated whole, with the
same check the Kalman update uses, before the history is
touched, so a rejected step leaves the filter exactly as it
was, while an int pair, a list pair, negative and tiny
coordinates still update.
The uncertainty/ellipse helpers got the same audit in
v0.148.0: `PositionUncertainty` validated nothing, so a bool
axis read as 1.0, a nan axis produced a nan covariance and rms
sigma, an inf axis an inf/nan covariance, a zero axis crashed
`contains` with ZeroDivisionError, a negative one contained
points anyway, a semi-minor above the semi-major rode through
(the track export already rejects that triple), and a
string/None/huge-int field crashed the helpers with
TypeError/OverflowError — while `ellipse_rms_sigma` never
looked at the angle, so a nan/inf/string angle passed. The
helpers took a non-ellipse on trust (AttributeError), and
`contains` read a bool/nan/inf point as inside/outside and a
three-tuple centre by its first two entries.
`ellipse_from_covariance` crashed on a scalar/None/string
entry, read a bool diagonal as a variance, overflowed on a
huge near-singular covariance, and returned inf axes for a
huge diagonal one whose axes are representable.
`estimate_uncertainty` crashed on None/string/scalar beacons,
positions, distances and exponents, read bools as 1, silently
dropped a negative or inf distance (the inf one still
counting toward the three-beacon minimum while contributing
nothing), misreported nan inputs and an inf exponent as
degenerate geometry, and its absolute determinant threshold
was scale-dependent, so a large finite `sigma_rssi_db` (1e6)
or tiny distances read as degenerate too. Every helper now
validates its whole input first and raises `ValueError` —
angle included where the outcome never reads it — and the
covariance eigen-decomposition and trilateration weights are
computed scaled, so huge/tiny covariances, sigmas, distances
and exponents give their representable ellipse instead of
inf, nan or a degenerate misreport, while int/tuple inputs, a
zero distance at a beacon, equal axes, any finite angle and a
tiny positive axis still work.

`trilaterate` itself got the same audit in v0.149.0: a bool
distance or coordinate read as 1, a bytes beacon read as its
byte values, a string/None/dict/set container or entry
crashed with `TypeError`/`KeyError`, a nan/inf coordinate or
distance was misreported as a non-finite position, and an
int too large to convert crashed with `OverflowError`. Its
absolute determinant threshold was scale-dependent too: a
tiny but determined layout (1e-200 m) read as collinear,
and huge finite coordinates/distances (1e308) overflowed
the normal equations into a non-finite misreport. Both
inputs are now validated whole first and raise `ValueError`
— every entry, even past a length mismatch — and the solve
runs centred on the first beacon and scaled by the layout's
own span, with a relative collinearity check, so huge, tiny
and far-offset layouts give their representable position,
while int/tuple/list inputs, a zero distance and negative
coordinates still solve.

The path-loss model itself got the same audit in v0.150.0:
`distance_to_rssi`/`rssi_to_distance` took their inputs on
trust, so a bool distance, RSSI or exponent read as 1, a
string or None crashed with `TypeError`, nan/inf inputs
returned nan, inf or 0.0, an int too large to convert crashed
`rssi_to_distance` with `OverflowError`, and
`distance_to_rssi` accepted a zero or negative exponent — a
flat or inverted model — that `rssi_to_distance` and `Beacon`
both reject. Extreme finite inputs overflowed the naive
arithmetic too: 1 m with a huge exponent returned nan
(inf × log10(1)), a huge RSSI gap over a huge exponent
returned nan (inf / inf) though the distance is about
1.58 m, and a genuinely unrepresentable result raised
`OverflowError` or returned inf. All three inputs are now
validated whole first and raise `ValueError`, the exponent
must be positive in both directions, and the arithmetic runs
scaled by powers of two, so representable extremes give
their value and unrepresentable ones raise `ValueError`,
while int inputs, the sub-0.1 m clamp and a distance below
the smallest subnormal underflowing to 0.0 still behave as
before.


Calibration got the same treatment in v0.151.0: the samples
were already validated, but the `fit_path_loss` /
`calibrate_beacon` arithmetic ran unscaled, so a flat survey
at a huge RSSI overflowed the mean and raised a plain
overflow error — crashing `calibrate_survey` instead of
leaving that beacon unchanged — a representable huge fit was
rejected the same way, a negative distance was reported
before a later nan sample was looked at, and a sample across
the float range from its beacon leaked an inf distance. The
fit now validates every sample whole before any sign check,
runs the least squares scaled by a power of two, and derives
an overflowing distance in log space, so a flat or rising
RSSI is unfittable at any magnitude and representable
extremes fit.

The `BatteryTelemetry` constructor got the same audit in
v0.152.0: `Beacon` was audited in v0.131.0 and
`BatteryModel` in v0.132.0, but this constructor was missed,
so a nan noise or quantum passed its comparisons and crashed
the first report converting nan to int, an inf quantum
silently reported 0.0 for every level, a bool noise or
quantum read as 1.0, a string crashed with `TypeError`, an
int too large to convert crashed the report with
`OverflowError`, and a bool level reported a full cell.
Extreme finite parameters crashed too: a huge noise draw
and a subnormal quantum both overflowed `round()` on an inf
ratio. Every field is now validated whole first and raises
`ValueError`, the level is checked before the rng is touched
so a rejected report consumes no randomness, and the
quantisation gives the clamped report the extreme
parameters represent, while int parameters, banker's
rounding at a half-quantum and a quantum above the whole
range still behave as before.

The `Position` and `FloorEstimate` constructors got the same
audit in v0.153.0: both result types validated nothing, so a
nan or string coordinate, a bool floor silently meaning floor
1 and a `floor_confidence` of 2 or nan constructed a `Position`
no estimate could have produced, and a `FloorEstimate` could
name a floor its own scores never heard, claim a confidence
of 7 or nan, carry empty scores, or alias the caller's scores
dict so mutating it afterwards rewrote the frozen estimate.
Both now validate the whole input first and raise `ValueError`
— every field a finite number and the floor an int before any
range check, so the error names the field that is actually
bad — a `FloorEstimate` must agree with its own scores (the
floor a highest scorer, the confidence its share of the
total, computed scaled so huge or tiny scores give their
share instead of overflowing the sum), and the scores are
copied, while int coordinates, a basement floor, a zero
`floor_confidence` (the hysteresis case), a tied vote and a
zero score beside the winner still construct as before.


The `LivePosition` constructor got the same audit in
v0.154.0: `Position` and `FloorEstimate` were audited in
v0.153.0, but the result type the live tracker hands every
caller validated nothing, so a nan `t`, a string coordinate, a
bool floor silently meaning floor 1 and a `floor_confidence`
of 2 all constructed, a string `heard` rode along to export
as one beacon per character, duplicate heard and battery ids
and a battery level of 2 were accepted, and list fields
aliased the caller's list so mutating it afterwards rewrote
the frozen position — the export audit caught some of this at
export time, far from the mistake. The constructor now
validates the whole input first and raises `ValueError` —
every field's type and finiteness before any range or
duplicate check, so the error names the field that is
actually bad — list fields are copied to tuples and numbers
normalised to float, while int coordinates, a basement floor,
a zero `floor_confidence` and a beacon both heard and
excluded (the readmission state the tracker itself emits
while a dark beacon's streak runs) still construct as before.

The `ExcludedBeacon`, `ForecastFlag` and `DriftAlarm`
constructors got the same audit in v0.155.0: `LivePosition`
was audited in v0.154.0, but the nested result types it
carries validated nothing themselves, so an excluded beacon
with an empty id or reason, a forecast flag claiming `never`
in 3 hours (or a milestone in nan hours under a made-up
status), and a drift alarm with a nan residual over zero
samples all constructed, and only some of it was caught later
at export. All three now validate the whole input first and
raise `ValueError` — every field's type before any range,
membership or consistency check, so the error names the field
that is actually bad — and numbers normalise to float. A
flag's consistency is deliberately the loose kind
`forecast_flags` itself emits as a track runs: `hours` is
the soonest remaining horizon and the named milestone's
horizon is that soonest (`never` exactly when every horizon
is inf), but the status is the plan-time status, so elapsed
time flooring the horizons at zero neither rewrites it nor
makes the floored milestone win the tie it now sits in; and
a drift alarm's residual is not gated on size, because
`DriftMonitor.status` reports it inside the alarm threshold
too.

The `DriftClassification` constructor got the same audit in
v0.156.0: `confirm_battery_sag` (v0.144.0) and the
export/load audit (v0.137.0) already enforced a field
standard on a classification after the fact, but the
constructor itself validated nothing, so an empty id, a
bogus verdict, a nan mean over negative samples, a
correlation of 2, a negative spread and a reversed
battery-report sequence span all constructed, and only some
of it was caught later, far from the mistake. It now
validates the whole input first and raises `ValueError` —
every field's type and finiteness before any emptiness,
membership or range, so the error names the field that is
actually bad — to that same standard, and numbers normalise
to float. Consistency between fields is deliberately loose
beyond the sequence span, matching the shapes the monitor
and hand-built classifications pass: a zero-sample unheard
verdict, a basement floor, `None` optional evidence, a
revisit delta with few pairs and telemetry without a report
count still construct as before. `_correlation` is clamped
to [-1, 1] alongside, since a perfectly correlated series
could round to 1.0000000000000002 and the monitor's own
verdict would then fail its constructor.


The `RewalkConfirmation` constructor got the same audit in
v0.157.0: `DriftClassification` was audited in v0.156.0 and
the export/load audit (v0.137.0) already enforced a field
standard on a confirmation in a track row after the fact,
but the constructor itself validated nothing, so an empty
id, a bogus outcome or verdict, a nan re-walk mean or
telemetry loss, a bool report count and a reversed
battery-report sequence span all constructed, and only some
of it was caught later, far from the mistake. It now
validates the whole input first and raises `ValueError` —
every field's type and finiteness before any emptiness,
membership or range, so the error names the field that is
actually bad — to that same standard, and numbers normalise
to float. Consistency between fields is deliberately loose
beyond the sequence span, matching the shapes
`confirm_battery_sag` and hand-built confirmations pass: a
non-sag first verdict read inconclusive with telemetry
carried, no telemetry at all, telemetry without a report
count and a one-sided sequence span still construct as
before.

The `TrackReport` constructor got the same audit in
v0.158.0: `RewalkConfirmation` was audited in v0.157.0,
but the accuracy report the scorer builds validated
nothing itself, so zero steps, more located steps than
scored, a coverage above 1 or disagreeing with
`located / steps`, a nan or negative error, a median
worse than the 90th percentile and a floor accuracy of
2 all constructed, and only some of it was caught later,
far from the mistake. It now validates the whole input
first and raises `ValueError` — every field's type and
finiteness before any range or consistency, so the error
names the field that is actually bad — to the standard
the scorer itself emits: at least one step and one
located step, coverage in (0, 1] and exactly
`located / steps`, error figures not negative with
median no worse than p90 and neither the mean nor p90
worse than the worst step, and a floor accuracy of
`None` or in [0, 1]; numbers normalise to float. Beyond
those definitional relations the figures are not
cross-gated: a mean above p90 on a skewed walk or below
the median, and a floor accuracy that is not a whole
share of the located steps, still construct as before.

The `MultiDeviceTrackReport` constructor got the same
audit in v0.159.0: `TrackReport` was audited in v0.158.0,
but the report that pools one per device validated nothing
itself, so an empty `by_device`, a blank device id, a
non-report value or overall, and an overall that was no
pool of its devices at all — steps that did not sum, a
mean that was not the located-weighted mean, a median or
p90 outside every device's, a worst step no device walked,
a floor accuracy set when a device had none — all
constructed, and the frozen report aliased the caller's
dict. It now validates the whole input first and raises
`ValueError` — every field's type before any emptiness or
consistency, so the error names the field that is actually
bad — to the standard the scorer itself emits: a non-empty
dict of non-empty device ids to reports, overall steps and
located steps the per-device sums, its mean the
located-weighted mean, its median and p90 within the
per-device range, its worst step the worst device's, and
its floor accuracy set exactly when every device's is, as
their located-weighted share; `by_device` is copied.
Beyond those pooled relations the figures are not
cross-gated: a median or p90 anywhere inside the
per-device range, rather than the exact pooled quantile,
still constructs as before.

The `WalkResult`, `SweepCell` and `SweepResult`
constructors got the same audit in v0.160.0:
`MultiDeviceTrackReport` was audited in v0.159.0, but the
sweep harness's own result types validated nothing, so a
walk result with zero loops, an unknown scenario, verdicts
missing the target beacon (so `verdict_d` KeyErrored) or
naming a bogus verdict, an alarming set naming a beacon
outside the ward and negative restarts all constructed; a
sweep cell with no seeds, verdict tallies that did not sum
to its seeds, alarms beyond the seed count, a fake sag on
the target beacon itself and a nan restart median all
constructed; and a sweep result holding non-cells at a
negative or nan noise constructed, with every container
aliased to the caller's. They now validate the whole input
first and raise `ValueError` — every field's type and
finiteness before any membership, range or tally relation,
so the error names the field that is actually bad — to the
standard `run_walk` and `run_drift_sweep` themselves emit:
exactly the ward's four beacons with known verdicts, a
filled cell's tally summing to its seed count, fake sags
only on the other beacons, and a finite non-negative noise;
containers are copied and numbers normalise to float.
Loose shapes still construct: a cell with the default
empty tallies, an empty sweep result awaiting its cells,
duplicate cells, seeds in any order and an alarming beacon
read healthy.

The `BeaconHealth` and `CoverageCell` constructors got the
same audit in v0.161.0: both were validated in earlier audits
(v0.132.0 and v0.135.0), but a `"drifting"` verdict at exactly
0.0 dB still constructed, although drifting means the mean
residual crossed a positive threshold and no threshold does
that at zero; the whole input was not checked first, so a
bogus status beside a nan mean residual named the status
rather than the field that is actually bad; and numbers did
not normalise, so a hand-built verdict or cell carried ints
where `assess_beacon_health` and `coverage_heatmap` emit
floats. They now validate the whole input first and raise
`ValueError` — every field's type and finiteness before
membership, ranges, relations or positivity — reject the
zero-mean drifting verdict, and normalise numbers to float.
Loose shapes still construct: an `"ok"` verdict at a large
mean and a `"drifting"` verdict at a small non-zero mean
(surveys run with other thresholds), a dead verdict, and a
degenerate `None`-axis cell.

The `HeatmapSummary` and `PlannerCell` constructors got the
same audit in v0.162.0: both were validated in v0.135.0, but
the whole input was not checked first, so a worst below the
mean beside a nan sigma named the relation and negative
planner hours beside a non-string limiting beacon named the
hours, rather than the field that is actually bad; numbers
did not normalise, so a hand-built summary or planner cell
carried ints where `heatmap_summary` and `planner_heatmap`
emit floats; and a sigma too large to convert (`10**400`)
crashed `HeatmapSummary` with `OverflowError` instead of
raising `ValueError`. They now validate the whole input
first and raise `ValueError` — every field's type and
finiteness before positivity, ranges, membership or the
summary/stable relations — and normalise numbers to float,
the summary's worst point included. Loose shapes still
construct: a stable planner cell, a cell degrading at 0
hours, a one-defined-cell summary whose mean equals its
worst, and a whitespace limiting-beacon id (`Beacon` itself
allows one).

The `PlannerHeatmapSummary` constructor got the same audit
in v0.163.0: it was validated in v0.135.0, but the whole
input was not checked first — the counts were range-checked
before every other field, so a nan horizon beside a zero
grid named `n_cells` and negative hours beside a non-string
earliest beacon named the hours, rather than the field that
is actually bad — and numbers did not normalise, so a
hand-built summary carried ints where
`planner_heatmap_summary` emits floats. It now validates
the whole input first and raises `ValueError` — every
field's type and finiteness before the hours' sign,
milestone membership, count ranges or the
all-or-nothing/stable relations, an hours or point value
too large to convert (`10**400`) included — and normalises
numbers to float, the earliest point included. Loose shapes
still construct: an all-stable summary, a degradation at 0
hours, every milestone, and a whitespace earliest-beacon id
(`Beacon` itself allows one).

The `LayoutScore` and `PlacementAdvice` constructors got
the same audit in v0.164.0: both were validated in
v0.134.0, but the whole input was not checked first — a
negative mean beside a nan worst point named the mean, a
worst below the mean beside a string count named the
relation, an outside-room beacon beside a non-score named
the beacon, and a bogus objective beside a nan sigma
named the objective, rather than the field that is
actually bad — numbers did not normalise, so a hand-built
score or advice carried ints where `score_layout` and
`advise_placement` emit floats, and a sigma too large to
convert (`10**400`) crashed `PlacementAdvice` with
`OverflowError` instead of raising `ValueError` (the
shared sigma check is fixed too, so the other surfaces
using it raise `ValueError` as well). They now validate
the whole input first and raise `ValueError` — every
field's type and finiteness before positivity, count
ranges, objective membership or the score/spot/room
relations — and normalise numbers to float, the score's
worst point included. Loose shapes still construct: a
one-defined-point score whose mean equals its worst, a
worst point at negative coordinates (a score carries no
room), advice at the room's edges, and advised beacons
carrying their own calibration or floor (`score_layout`
reads each beacon's exponent, and the advice is a 2D
layout).

The `Beacon` constructor got the same audit in v0.165.0:
it was validated in v0.131.0, but the whole input was not
checked first — an empty id beside a nan x named the id,
and a negative exponent beside a string floor named the
exponent's sign, rather than the field that is actually
bad — numbers did not normalise, so a hand-built
`Beacon("A", 0, 0)` carried ints where the survey/map
loaders emit floats, and a coordinate or calibration
constant too large to convert (`10**400`) crashed the
constructor with `OverflowError` instead of raising
`ValueError`. It now validates the whole input first and
raises `ValueError` — every field's type and finiteness
before the id's emptiness or the exponent's positivity —
and normalises numbers to float. Loose shapes still
construct: a whitespace id, negative coordinates, a
basement (negative) floor, and a tiny positive exponent.

The `FloorLayoutVerdict` and `LayoutValidation`
constructors got the same audit in v0.166.0: both were
validated in v0.134.0, but the whole input was not checked
first — zero beacons beside a string warnings named the
count's range, a bogus status beside a non-score named the
status membership, no verdicts beside a nan sigma named
the empty verdicts, and a duplicated floor beside a string
sigma named the floor order, rather than the field that is
actually bad — and the sigma did not normalise, so a
hand-built `LayoutValidation(verdicts, sigma_rssi_db=2)`
carried an int where `validate_floor_layouts`' default is
a float. They now validate the whole input first and raise
`ValueError` — every field's type and finiteness before
the count ranges, status membership, warning blankness,
floor order or sigma positivity, a sigma too large to
convert (`10**400`) included — and normalise the sigma to
float. Loose shapes still construct: a basement
(negative) floor, a `cannot_triangulate` verdict with
three or more beacons (collinear), list warnings and
verdicts, and a tiny positive sigma.

The `BeaconForecast` and `DeploymentPlan` constructors got
the same audit in v0.167.0: both were validated in v0.133.0,
but the whole input was not checked first — a level above 1
beside a string drain named the level's range, negative
hours beside a nan threshold named the hours, no forecasts
beside a nan earliest named the empty forecasts, and a
duplicated beacon beside a string earliest named the
duplicate, rather than the field that is actually bad — a
horizon too large to convert (`10**400`) crashed with
`OverflowError` instead of raising `ValueError`, and the
numbers did not normalise, so a hand-built forecast or plan
carried ints where `forecast_beacon` and `plan_deployment`
emit floats. They now validate the whole input first and
raise `ValueError` — every field's type and finiteness
before the id's emptiness, ranges, signs, relations, status
membership, forecast count, duplicate ids or soonest-dark
order, a huge horizon included — and normalise the numbers
to float. Loose shapes still construct: a whitespace id,
zero thresholds, inf horizons on a beacon that does not
drain, and list forecasts.

The `SwapEntry` and `ReplacementSchedule` constructors got
the same audit in v0.168.0: both were validated in v0.133.0,
but the whole input was not checked first — an empty id
beside a nan swap-by named the id, a negative swap-by beside
a string horizon named the swap-by's sign, a reason that
disagrees with the horizons beside a non-string status named
the reason, no entries beside a nan deadline named the empty
entries, and a duplicated beacon beside a string deadline
named the duplicate, rather than the field that is actually
bad — and the numbers did not normalise, so a hand-built
entry or schedule carried ints where `replacement_schedule`
emits floats. They now validate the whole input first and
raise `ValueError` — every field's type and finiteness
before the id's emptiness, signs, reason/status membership,
the reason/swap/status relations, entry count, duplicate ids
or soonest-swap order, a horizon or deadline too large to
convert (`10**400`) included — and normalise the hours to
float. Loose shapes still construct: a whitespace id, tie
reasons, a never swap, and list entries.

The `FingerprintMap` and `MultiFloorFingerprintMap`
constructors got the same audit in v0.169.0: both were
validated in v0.131.0, but the whole input was not checked
first — an empty beacon id beside a non-string id named the
empty id, a duplicated id beside a non-string named the
duplicate, an empty floor map beside a string floor named
the empty map, and a beacon duplicated across floors beside
a non-map value named the duplicate, rather than the field
that is actually bad — a floor map's own beacon ids were
taken on trust, and `FingerprintMap.beacon_ids` was the
map's own mutable list, so appending a duplicate id after
construction desynchronised the ids from every cell's
sums/counts: `locate` crashed with `IndexError` and
`to_dict` emitted a map `from_dict` rejects. They now
validate the whole input first and raise `ValueError` —
every type before emptiness, uniqueness or cross-floor
overlap, each floor map's ids re-checked — and
`beacon_ids` is read-only and hands back a copy. Loose
shapes still construct: a whitespace id, tuple ids, a
single floor, and a negative floor.

The `BatteryModel` and `ForecastCheck` constructors got the
same audit in v0.170.0: `BatteryModel` was validated in
v0.132.0 and `ForecastCheck` in v0.136.0, but a battery field
too large to convert (`10**400`) crashed with `OverflowError`
instead of raising `ValueError`, `ForecastCheck` did not
check the whole input first — an empty beacon beside nan
hours named the beacon, a bogus milestone beside a non-string
status named the milestone, a never/finite disagreement
beside a non-string outcome named the disagreement, and a
negative active frame beside a string alarm frame named the
active frame's sign, rather than the field that is actually
bad — and neither constructor normalised its numbers, so a
hand-built model or check carried ints where the defaults and
`_forecast_check` emit floats. They now validate the whole
input first and raise `ValueError` — every field's type and
finiteness before emptiness, membership, signs, ranges or
relations, a huge int included — and normalise the numbers
to float. Loose shapes still construct: a zero-drain model
with a zero cutoff, a whitespace beacon id, a never forecast
contradicted by an early alarm, and a pending check.

The `BatteryTelemetry` and `ForecastFlag` constructors got
the same audit in v0.171.0: `BatteryTelemetry` was audited in
v0.152.0 and `ForecastFlag` in v0.155.0, but the telemetry's
numbers did not normalise, so a hand-built telemetry carried
ints where the defaults carry floats, and the flag deferred
nan hours to its range pass, so an empty beacon beside nan
hours named the beacon and a bogus milestone beside a nan
horizon named the milestone, rather than the field that is
actually bad. They now validate the whole input first and
raise `ValueError` — every field's type and finiteness, nan
hours included (+inf, never, stays legitimate), before
emptiness, membership, signs, ranges or relations, a huge
int included — and normalise the numbers to float. Loose
shapes still construct: a silent telemetry with a quantum
above the whole range, a whitespace beacon id, a never
flag, and horizons elapsed time floored at zero under the
plan-time status.

The `ExcludedBeacon` and `DriftAlarm` constructors got the
same audit in v0.172.0: both were audited in v0.155.0 and
already checked the whole input first, but their fields did
not normalise to plain builtin types, and subclasses can lie
about the checks — an empty id or reason whose `__bool__`
returns True constructed, breaking the non-empty invariant,
a zero-sample count whose `__lt__` returns False constructed
too, and a float-subclass residual whose `__float__` returns
nan passed the finiteness check on its real value and was
stored as nan. They now normalise every field to plain
`str`/`float`/`int`, reading the carried value rather than
the subclass's override, and read emptiness and ranges on
the plain values, still raising `ValueError` with the whole
input checked first, a huge residual included. Loose shapes
still construct: a whitespace id, a small in-threshold
residual, and a single sample.

The `DriftClassification` and `LivePosition` constructors
got the same audit in v0.173.0: both were audited in
v0.156.0 and v0.154.0, but their text, floor and count
fields did not normalise to plain builtin types, and
subclasses can lie about the checks — an empty id, reason,
heard id, battery id or alert whose `__bool__` returns
True constructed, a bogus verdict whose `__eq__` returns
True passed membership, negative counts and a reversed
battery-report sequence span whose `__lt__` returns False
constructed, and a duplicate heard id whose `__repr__`
lies hid from the duplicate check — and `LivePosition`
read emptiness inside its tuple checks, before later
fields' types, so an empty heard id beside a bad excluded
entry named the heard id rather than the field that is
actually bad. They now normalise every field to plain
`str`/`int`/`float`/tuple, reading the carried value
rather than the subclass's override, and read emptiness,
membership, ranges, duplicates and the sequence span on
the plain values, still raising `ValueError` with the
whole input checked first, nan and a huge int included.
Loose shapes still construct: a whitespace id, a basement
floor, a zero-sample unheard verdict, a beacon heard and
excluded at once, and battery/confidence boundary values.

The `ForecastFlag` and `RewalkConfirmation` constructors
got the same audit in v0.174.0: the flag was audited in
v0.155.0 and re-audited in v0.171.0 and the confirmation
in v0.157.0, but their text and count fields did not
normalise to plain builtin types, and subclasses can lie
about the checks — an empty beacon id, id or reason whose
`__bool__` returns True constructed, a bogus milestone,
status, outcome or verdict whose `__eq__` returns True
passed membership (the bogus milestone then read as
`never` beside infinite horizons), negative report counts
and a reversed battery-report sequence span whose `__lt__`
returns False constructed, and a horizon carrying -5
whose `__float__` returns 5.0 passed the sign check and
stored 5.0. They now normalise every field to plain
`str`/`int`/`float`, reading the carried value rather
than the subclass's override, and read emptiness,
membership, ranges, relations and the sequence span on
the plain values, still raising `ValueError` with the
whole input checked first, nan and a huge int included.
Loose shapes still construct: a whitespace id, a never
flag, horizons floored at zero under the plan-time status,
a non-sag first verdict read inconclusive, no telemetry,
and a one-sided sequence span.

The `BeaconForecast` and `DeploymentPlan` constructors got
the same audit in v0.175.0: both were audited in v0.133.0
and re-audited in v0.167.0, but their text and container
fields did not normalise to plain builtin types, and
subclasses can lie about the checks — an empty beacon id
whose `__bool__` returns True constructed, a bogus status
whose `__eq__` returns True passed membership, a falsy
non-empty id was rejected, and a forecasts list/tuple
subclass could lie about its entries, carrying valid
forecasts while reporting none or carrying none while
yielding a valid ward. They now normalise every field to
plain `str`/`float`/tuple, reading the carried value rather
than the subclass's override, and read emptiness,
membership, the status agreement, the forecast count,
duplicates and the soonest-dark order on the plain values,
still raising `ValueError` with the whole input checked
first, nan and a huge int included. Loose shapes still
construct: a whitespace id, list forecasts, and inf
horizons on a beacon that does not drain.

The `SwapEntry` and `ReplacementSchedule` constructors got
the same audit in v0.176.0: both were audited in v0.133.0
and re-audited in v0.168.0, but their text and container
fields did not normalise to plain builtin types, and
subclasses can lie about the checks — a bogus reason or
status whose `__eq__` returns True passed membership, a
falsy non-empty id, reason or status was stored as the
subclass it arrived as, and an entries list/tuple subclass
could lie about its entries, carrying a valid schedule
while reporting none or carrying none while yielding one.
They now normalise every field to plain `str`/`float`/tuple,
reading the carried value rather than the subclass's
override, and read emptiness, membership, the reason and
status agreements, the entry count, duplicates and the
soonest-swap order on the plain values, still raising
`ValueError` with the whole input checked first, nan and a
huge int included. Loose shapes still construct: a
whitespace id, list entries, and a never swap on a beacon
that does not drain.


The `FingerprintMap` and `MultiFloorFingerprintMap`
constructors got the same audit in v0.177.0: both were
audited in v0.131.0 and re-audited in v0.169.0, but their
container and scalar fields did not normalise to plain
builtin types, and subclasses can lie about the checks — an
empty beacon id whose `__bool__` returns True constructed, a
falsy non-empty id was rejected, an id whose `__eq__`
returns True hid a duplicate, a beacon-id list/tuple subclass
could carry valid ids while reporting none or carry none
while yielding some, a floor-map dict subclass was checked
on the floor its `items()` yielded while the carried floor
was stored, a floor int subclass carrying 0 sat beside a
plain 0 as a second floor 0, and a map subclass could lie
about its ids and cell count. They now normalise every field
to plain `str`/`int`/tuple/dict, reading the carried value
rather than the subclass's override, and read emptiness,
uniqueness, the floor count, duplicate floors, map emptiness
and the cross-floor overlap on the plain values, still
raising `ValueError` with the whole input checked first.
Loose shapes still construct: a whitespace id, tuple ids, a
non-dict mapping of floors, and a negative floor.

The `BatteryModel` and `ForecastCheck` constructors got the
same audit in v0.178.0: both were re-audited in v0.170.0,
but `ForecastCheck`'s text and frame fields did not
normalise to plain builtin types, and subclasses can lie
about the checks — an empty beacon whose `__bool__` returns
True constructed, a falsy non-empty beacon was rejected, a
bogus milestone, status or outcome whose `__eq__` returns
True passed membership (the bogus milestone then read as
`never` beside inf hours), and negative or out-of-order
frames whose `__lt__`/`__le__` return False constructed.
`BatteryModel`'s fields are all numeric and already
normalise to plain `float` through `_finite_float`, so a
numeric subclass is read by its carried value. They now
normalise every field to plain `str`/`float`/`int`, reading
the carried value rather than the subclass's override, and
read emptiness, membership, signs, frame minimums and
relations on the plain values, still raising `ValueError`
with the whole input checked first, nan and a huge int
included. Loose shapes still construct: a whitespace beacon
id, a zero-drain model, a never forecast contradicted by an
early alarm, and a pending check.


The `BatteryTelemetry`, `FloorLayoutVerdict` and
`LayoutValidation` constructors got the same audit in
v0.179.0: `BatteryTelemetry`'s fields are all numeric and
already normalise to plain `float` through `_finite_float`,
so a numeric subclass is read by its carried value, but the
verdict pair's fields did not normalise to plain builtin
types, and subclasses can lie about the checks — a bogus
status whose `__eq__` returns True passed membership, a
zero/two-beacon count whose `__lt__` returns False passed
the count checks, a blank warning whose `strip()` returns
text passed blankness, a warnings or verdicts list/tuple
subclass could carry items while reporting none or carry
none while yielding some, and a score whose
`degenerate_points` is a falsy int subclass carrying a
positive count let an `ok` verdict claim no degenerate
points. They now normalise every field to plain
`int`/`str`/`float`/tuple, reading the carried value rather
than the subclass's override, and read the count range,
membership, blankness, status relations, verdict count and
floor order on the plain values, still raising `ValueError`
with the whole input checked first, nan and a huge int
included; `LayoutValidation.by_floor` reads its floor
argument as a plain int too. Loose shapes still construct:
a basement floor, list warnings/verdicts, a
cannot_triangulate verdict with three or more beacons, and
zero-noise telemetry.

The `LayoutScore` and `PlacementAdvice` constructors got
the same audit in v0.180.0: their axes, dimensions and
sigma already normalise to plain `float` through
`_finite_float`, so a numeric subclass is read by its
carried value, but the counts, the worst-point and beacons
containers and the objective did not normalise to plain
builtin types, and subclasses can lie about the checks — a
zero, negative or grid-filling count whose comparisons
return False passed the count ranges, a worst-point or
beacons list/tuple subclass could carry items while
reporting none or carry none while yielding some, a bogus
objective whose `__eq__` returns True passed membership,
and a beacon carrying a str-subclass id was read through
its lying equality. They now normalise every field to
plain `int`/`str`/`float`/tuple/list, reading the carried
value rather than the subclass's override (each beacon's
id and position included), and read the count ranges,
membership, duplicate/P1..Pn/spot/room relations on the
plain values, still raising `ValueError` with the whole
input checked first, nan and a huge int included. Loose
shapes still construct: a one-defined-point score, a worst
point at negative coordinates, advice at the room's edges,
and tuple beacons.

Use it as a library:

```python
from beacon import Beacon, PositioningEngine

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
engine = PositioningEngine(beacons)
x, y = engine.estimate({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8})
```

In a multi-floor building, give each beacon its floor and use
`estimate_with_floor`, which returns a `Position` carrying the
floor and the confidence of the floor vote:

```python
from beacon import Beacon, PositioningEngine

beacons = [Beacon("A", 0, 0, floor=0), Beacon("B", 20, 0, floor=0),
           Beacon("C", 20, 12, floor=0), Beacon("D", 0, 12, floor=0),
           Beacon("E", 0, 0, floor=1), Beacon("F", 20, 0, floor=1),
           Beacon("G", 20, 12, floor=1), Beacon("H", 0, 12, floor=1)]
engine = PositioningEngine(beacons)
pos = engine.estimate_with_floor({"A": -80.1, "B": -84.3, "C": -82.0,
                                  "D": -79.5, "E": -62.4, "F": -70.8,
                                  "G": -68.2, "H": -60.1})
# pos.x, pos.y, pos.floor == 1, pos.floor_confidence
```

## Model

RSSI follows the log-distance model `RSSI(d) = rssi_at_1m - 10*n*log10(d)`.
Distances feed a linearised least-squares trilateration, refined by
Gauss-Newton on the true distance residuals; the refinement runs from
several seed points (linear solution, beacon centroid, each beacon)
and keeps the lowest-residual result, so a bad initial guess cannot
trap it or let it diverge — on 2,000 noisy walks the worst
single-seed error was ~32,500 m against ~93 m multi-seed. The result
passes through a constant-velocity Kalman filter (state `(x, y, vx,
vy)`, one step per observation), which predicts the next position
from the estimated velocity and so lags less behind a walking device
than the moving average it replaced as the default in v0.5.0; the
moving average (window 5) is still available via
`filter="moving_average"`. Each beacon carries its
own `rssi_at_1m` and `n` (defaults -59 dBm and 2.0); the engine uses
each beacon's own constants unless a single global exponent is passed
to `PositioningEngine`, which overrides them. Passing
`filter="moving_average"` swaps the Kalman filter back for the
moving average.

## Calibration

Walk the space once, recording the RSSI from each beacon at known
positions, then fit each beacon's constants with least squares
(`RSSI` against `log10(d)`):

```python
from beacon import Beacon, PositioningEngine, calibrate_survey
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
survey = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                       noise_db=0.0, seed=7)   # a walked survey
calibrated = calibrate_survey(beacons, survey)
engine = PositioningEngine(calibrated)
```

`calibrate_beacon(beacon, samples)` fits one beacon from
`((x, y), rssi)` pairs; `fit_path_loss(samples)` fits
`(rssi_at_1m, n)` from `(distance, rssi)` pairs directly. A beacon
with too little survey data (fewer than two distinct distances) is
left unchanged, and a fit is rejected when RSSI does not decrease
with distance. Since v0.131.0 the whole survey is validated
before any beacon is fitted — finite positions and readings,
known beacon ids, single-floor steps — so invalid input raises
`ValueError` instead of fitting `(nan, nan)` constants or being
swallowed as "too little data"; a stop at the beacon's own
position fits at the model's minimum distance instead of
silently leaving that beacon uncalibrated.

## Fingerprinting

Trilateration trusts the path-loss model: when the model is wrong
the distance inversion explodes and the estimate lands kilometres
away. Fingerprinting trusts the survey instead. Walk a grid over
the space once, record the RSSI vector at each cell, and locate by
matching the live vector against the map:

```python
from beacon import build_fingerprint_map, grid_points
from beacon.simulate import simulate_walk

cells = grid_points(20.0, 12.0, spacing=2.0)   # 60 cells, 1 m margin
survey = simulate_walk(cells, beacons, noise_db=0.0, seed=7)
radio_map = build_fingerprint_map(beacons, survey)
x, y = radio_map.locate({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8})
```

`locate` is k-nearest-neighbour in RSSI space (root-mean-square
distance over the beacons heard) and returns the
inverse-distance-weighted centroid of the `k` nearest cells
(`k=3` by default); `k=1` returns the single best-matching cell.
An exact fingerprint match returns that cell directly. Repeated
survey passes over a cell are averaged. A beacon unheard in an
observation is left out of the comparison rather than filled with
a made-up value, so a partially-heard vector still locates.
`radio_map.nearest(observations, k)` returns the ranked cells with
their RSSI distances for inspection. Since v0.130.0 the
observation set and `k` are validated whole before any cell is
scored — finite RSSI numbers only, no bools or strings standing
in for readings, `k` an int of at least 1, unknown ids still
raising — on `locate`/`nearest` and on the multi-floor map's
`classify_floor`/`locate`/`locate_with_floor` alike, instead of
a nan position, an inf crash, or a floor classified at
confidence 1.0 on a nan distance. Since v0.131.0 building the
map is audited the same way: `grid_points`, the map
constructors, `add`, `from_survey`/`build_*_fingerprint_map`
and `from_dict` validate the whole input first, so a nan step
is rejected instead of averaged into a cell, a rejected sample
changes no cell, and a step hearing only other floors' beacons
records no phantom cell.

Measured accuracy (simulator, 2 dB RSSI noise, 2 m grid): mean
error about 2.1 m with a noisy survey, comparable to trilateration's
2.2 m on the same walks — and unlike trilateration it needs no
calibrated path-loss constants at all.

The k knob is on the CLI too (v0.120.0): `--fingerprint` surveys
the default ward on the 2 m grid and locates a simulated walk,
printing mean, median and worst error, and `--fingerprint-k K`
sets how many nearest cells the lookup averages (default 3, the
library default). Survey and walk both run at `--noise`; the walk
is seeded `seed + 1000` so its noise is independent of the
survey's — one shared seed flatters every k, because the walk
then replays the survey's noise. Measured that way (seeds 1, 2,
3, 7, 11, 2 dB): mean error 2.61 m at k=1, 2.13 m at k=3,
2.03 m at k=4, 2.01 m at k=5 and 2.08 m at k=8, so the default
sits near the optimum and snapping to a single cell is the
expensive choice; a k past the 60-cell map caps at the map size
and drags every estimate toward the ward centre (5.28 m on the
default seed).

```bash
python3 -m beacon.cli --fingerprint
python3 -m beacon.cli --fingerprint --fingerprint-k 1
python3 -m beacon.cli --fingerprint --fingerprint-k 5 --noise 3
```

## Multi-floor

Give each beacon a `floor` (`Beacon("E", 0, 0, floor=1)`; the
default is 0, so single-floor code is unaffected) and the engine
votes on the floor before localising within it. Each heard beacon
votes for its own floor with weight `1 / distance` from the
path-loss model, so near beacons count more than far ones — and
beacons on an adjacent floor are heard through the slab, so their
apparent distance is inflated and they vote weakly. The winning
floor's share of the total weight is its confidence
(`estimate_floor` returns the vote, its confidence, and every
floor's score for inspection).

`estimate_with_floor` returns a `Position(x, y, floor,
floor_confidence)`. The floor only switches when the winning
floor's confidence clears 0.6 (configurable via
`floor_switch_confidence`); a 50/50 vote near a stairwell keeps the
current floor instead of flickering. A floor change resets the
smoothing filter, since the device has moved to a different plane.
When fewer than three beacons are heard on the winning floor, the
engine falls back to all heard beacons rather than failing — the
(x, y) degrades (cross-floor distances are inflated by the slab)
but the floor stays right. A floor with no beacons heard scores
zero and cannot win. `estimate` still returns `(x, y)`; in a
single-floor building the vote is trivial and the result is
identical to before.

The simulator models a floor as 3 m of vertical separation plus
15 dB of slab attenuation for beacons on a different floor from the
device (`simulate_multifloor_walk`, path points are
`(x, y, floor)`; `two_floor_walk` walks the ward downstairs then
upstairs).

Measured accuracy (simulator, 2 dB RSSI noise, two-floor ward,
4 beacons per floor): floor classification is 100% correct on
seeds 1, 2, 3, 7, 11, and within-floor mean error is 2.1–2.4 m —
comparable to the single-floor engine's 1.8–2.6 m on the same walks.
A noiseless vote from mid-ward reports the correct floor at 0.85
confidence.

## Multi-floor fingerprinting

Fingerprinting works per floor too, with no path-loss model
involved at any step. Survey each floor's grid (the same
`grid_points` cells, walked once per floor) and build one radio
map per floor:

```python
from beacon import build_multifloor_fingerprint_map, grid_points
from beacon.simulate import simulate_multifloor_walk

cells = grid_points(20.0, 12.0, spacing=2.0)
path = ([(x, y, 0) for x, y in cells]
        + [(x, y, 1) for x, y in cells])
survey = simulate_multifloor_walk(path, beacons, noise_db=2.0, seed=7)
maps = build_multifloor_fingerprint_map(beacons, survey)
pos = maps.locate_with_floor({"A": -80.1, "B": -84.3, "C": -82.0,
                              "D": -79.5, "E": -62.4, "F": -70.8,
                              "G": -68.2, "H": -60.1})
# pos.x, pos.y, pos.floor == 1, pos.floor_confidence
```

`locate_with_floor` classifies the floor first, then runs the k-NN
lookup within that floor's map only. The floor is classified by
matching the live RSSI vector against every floor's map: the floor
whose map holds the nearest fingerprint in RSSI space wins. That
works because a beacon heard through the slab reads ~15 dB weaker
than the same beacon surveyed on its own floor, so the wrong
floor's map matches badly (about 14 dB away) while the right
floor's matches within the noise (about 1 dB). Each floor's map is
built from that floor's beacons only, the same restriction the
trilateration engine applies when it localises within a floor, so
a cell on the wrong floor can never drag the estimate across
floors. `classify_floor` returns the floor, its confidence, and
every floor's nearest-fingerprint distance for inspection; the
confidence is the runner-up distance's share of the two best
distances, so it is near 1.0 when the winner matches far better
than any other floor and 0.5 when two floors match equally well.
`locate` returns just the `(x, y)` with the floor still classified
first. A floor whose beacons were not heard is skipped rather than
failing the classification, and an observation sharing no beacons
with any floor's map raises instead of returning a made-up
position.

Measured accuracy (simulator, 2 dB RSSI noise, two-floor ward,
4 beacons per floor, noisy survey): floor classification is 100%
correct on seeds 1, 2, 3, 7, 11, and within-floor mean error is
1.95–2.38 m — comparable to single-floor fingerprinting's
1.83–2.30 m on the same walks. A noiseless classification from
mid-ward reports the correct floor at 0.94–0.95 confidence.

## Beacon health

A beacon that has died, been moved, or had its transmit power
changed poisons every estimate it feeds, because its RSSI no longer
matches the path-loss model. Survey the ward once (a walked survey
with known positions, the same shape `simulate_walk` returns) and
check each beacon against the model:

```python
from beacon import assess_beacon_health, healthy_beacons
from beacon.simulate import rectangular_walk, simulate_walk

survey = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                       noise_db=2.0, seed=7)
report = assess_beacon_health(beacons, survey)
# [BeaconHealth(id='A', status='ok', mean_residual_db=0.4, ...), ...]
engine = PositioningEngine(healthy_beacons(beacons, report))
```

Each entry reports a status — `ok`, `drifting` (mean RSSI residual
beyond the 5 dB threshold, so the beacon moved, its power changed,
or something is shielding it), or `dead` (never heard during the
survey) — plus the mean residual in dB and how many steps heard it.
`healthy_beacons` keeps only the `ok` beacons, so the engine is
built from beacons that can be trusted. A beacon whose transmit
power rose 15 dB pulls a noiseless estimate 5.6 m off; dropping
it brings the error back to 0 m. Multi-floor surveys are
rejected: the slab attenuation would look like drift. Since
v0.132.0 the whole survey is validated before any residual is
taken — finite positions and readings, known beacon ids, a
finite positive threshold, beacons on one floor — so invalid
input raises `ValueError` instead of an `ok` verdict at a nan
mean residual or an all-dead report for a survey of unknown ids;
a step that heard nothing still counts toward the expected
samples, and `healthy_beacons` rejects a report with duplicate
or inconsistent entries instead of silently dropping beacons.
The simulator behind the survey is audited the same way:
`simulate_walk`/`simulate_multifloor_walk` and
`rectangular_walk`/`two_floor_walk` validate the path, beacons,
noise, exponent, seed, batteries and room geometry whole before
any step is generated.

## Calibration drift alarm

The health check above is a one-shot verdict on a finished survey.
A ward that is already running needs the same verdict live: a
beacon whose transmit power changed, that was moved, or that a
trolley is now shielding starts poisoning estimates the moment it
goes bad, and nobody re-walks the ward every hour to find out.
`DriftMonitor` watches the observation stream — feed it each
observation as it arrives, together with the device's position
(from a reference tag at a known spot, or any ground truth the
deployment has), and it keeps a rolling window of RSSI residuals
per beacon and alarms when a beacon's rolling mean residual
crosses the 5 dB threshold:

```python
from beacon import DriftMonitor
from beacon.simulate import rectangular_walk, simulate_walk

monitor = DriftMonitor(beacons)   # window=20 readings, 5 dB threshold
for step in simulate_walk(rectangular_walk(20, 12, 10), beacons,
                          noise_db=2.0, seed=7):
    monitor.feed(step)
monitor.alarms()   # [] while every beacon matches its calibration
```

`alarms()` returns the beacons currently alarming, each with its
rolling mean residual in dB and how many readings are in its
window; `alarm(id)` and `is_alarming(id)` check one beacon, and
`status(id)` reports the rolling mean even when it is not alarming.
A beacon needs at least 5 readings in its window before it can
alarm, so a single noisy reading never trips it — only a sustained
shift does. The alarm clears on its own when the rolling mean
comes back inside the threshold, so a beacon that recovers (the
trolley moved away) stops alarming without anyone resetting the
monitor. Unknown beacon ids in an observation are ignored rather
than failing the stream. A multi-floor position is accepted too:
`observe` takes `(x, y, floor)` (a two-tuple still means floor
0), and the predicted RSSI accounts for the 3 m vertical gap per
floor of separation and the 15 dB slab attenuation for a beacon on
another floor — the same model the simulator uses — so a healthy
beacon heard through a slab does not read as drift, and revisit
pairs only match readings on the same floor.

Measured behaviour (simulator, 2 dB RSSI noise): a healthy walk
raises no alarms; a beacon reading 12 dB too loud alarms with a
rolling mean of about +12 dB while the other three stay silent; a
beacon reading 8 dB too quiet alarms the other way. A short drift
that leaves the 5-reading window stops alarming on its own, and
feeding a healthy walk after a drifted one clears the alarm.

## Classifying drift: battery sag or a moved beacon

An alarm says a beacon drifted, not why — and the fix depends on
the why. A dying battery means send someone with a replacement
cell; a moved beacon means re-survey its position; a noisy beacon
means check the radio. `DriftMonitor.classify(id)` names the
cause, as a `DriftClassification` with a `verdict` — `healthy`,
`battery-sag`, `moved`, `noisy` or `uncertain` — plus the numbers
the verdict rests on (window mean and spread, time slope and
correlation, revisit delta and pair count) and a `reason` in
words. `classifications()` classifies every beacon at once.

The three causes leave different signatures, and the test that
separates a sag from a move is the revisit: the monitor keeps a
history (500 readings per beacon by default) alongside the
rolling window, and pairs each recent reading with the closest
earlier reading at (nearly) the same spot, at least 10 readings
earlier. A draining battery reads weaker at the same spot over
time — the `BatteryModel` loses RSSI with the square of the
charge used and adds noise as the cell drains — while a move
cannot change what a beacon reads like at a fixed spot, so a
falling revisit delta means sag. A moved beacon is the opposite:
its residual is stable at the same spot but wrong by a
position-dependent amount, so the window's residuals spread out
(std above 2.5 dB) around a shifted mean (beyond 1.5 dB). A
noisy beacon's spread is more than twice the expected RSSI noise
(2 dB by default, so above 4 dB) with no steady decline. A
steady offset fits none of these — a battery that sagged and
then stabilised looks exactly like a miscalibration — so the
classifier says `uncertain` instead of guessing.

The revisit test is what makes this work: within a single pass,
time and position are confounded (the device walks from one side
of the ward to the other as the battery drains), so a declining
residual could be either a sag or a move. Walk the loop twice
and the two come apart. Without revisits the classifier falls
back to the trend over the longer history — a strong monotonic
decline, or a second half of the history much weaker than the
first — which catches a fast sag about half the time on a single
pass (50/100 seeds) but cannot rule a move out, and the reason
says which evidence was used. And the revisit delta alone is not
enough for a sag: a noise excursion in the tail of the walk can
fake a decline at revisited spots, so the sag call also requires
the residual level to have fallen across the walk — the mean of
the last quarter of the floor's long history at least 1.0 dB
below the mean of the first quarter, at least 1.5 standard
errors from zero. A sag is a process, a steady offset is a
level, and the drop is the test that tells them apart: the
offset reads weak from the first reading and stays flat, so its
drop is near zero whatever the tail's noise does. The
classification carries the drop as `level_drop_db`, so the
evidence for or against a sag is visible on every verdict.

```sh
python3 -m beacon.cli --drift-classify --seed 7
python3 -m beacon.cli --drift-classify --seed 7 --battery-degrade D
python3 -m beacon.cli --drift-classify --seed 7 --move-beacon D:5,-5
```

`--drift-classify` walks the loop twice and prints each beacon's
verdict with its mean and spread, revisit delta and pair count,
and the reason, under a header naming the simulated noise and
seed. `--noise` sets that noise (default 2.0 dB; the monitor
still expects its calibrated 2 dB, so a noisier walk reads
`noisy`, as a ward noisier than calibration should): seed 7,
beacon A's residual spread is 0.00 dB at `--noise 0`, 1.17 at
1 dB, 2.35 at 2 dB and 4.69 at 4 dB. This path always honoured
the knob, but a bad sigma was mishandled before v0.124.0:
`--noise -1` silently mirrored to 1 dB and `inf`/`nan` printed
all-`healthy` verdicts over nan residuals, exit 0; both now
exit 2, while 0 stays legal — a noiseless walk, unlike the
ellipse paths where zero noise is undefined. `--battery-degrade D` drains D at 0.3 per hour
(120 s steps, level 1.0 down to 0.20 across the two loops, still
heard throughout); `--move-beacon D:5,-5` simulates D displaced
5 m east and 5 m south of its calibrated corner, at (5, 7).

Measured behaviour (simulator, 2 dB RSSI noise, two-loop ward
walk, beacon D, seeds 1, 2, 3, 7, 11 — the other three beacons
stay `healthy` in every scenario):

| scenario | verdicts |
|---|---|
| healthy | `healthy` 5/5 (mean -0.90 to +0.38 dB) |
| D draining, 0.3/hr | `battery-sag` 5/5 (mean -2.17 to -4.73 dB, revisit delta -1.97 to -5.50 dB) |
| D moved (0, 12) to (5, 7) | `moved` 5/5 (mean +2.92 to +4.21 dB, spread 2.60 to 3.38 dB; seed 11 through the longer history — its short-window revisit delta is -1.84 dB, but over 41 pairs it settles to -1.00 dB) |
| D moved 1.4 m, to (1, 11) | `uncertain` 3/5, `healthy` 2/5 on the canonical seeds — never `moved` or `battery-sag` there; across seeds 1–100 it reads `moved` on 18, so the 1.4 m move sits at the detection floor, not below it |
| D with 5 dB extra noise | `noisy` 5/5 (spread 4.33 to 6.68 dB) |
| D steady -6 dB offset | `uncertain` 5/5 (mean -5.62 to -6.90 dB, alarming on D throughout) |

The misses are honest limits, not bugs to tune away. The slow
sag's mean residual (-2.17 to -4.73 dB) never reaches the 5 dB
alarm threshold, so the v0.25.0 alarm misses it entirely — the
classifier catches it through the revisits. A move under about
2 m is invisible at 2 dB noise: its residual pattern is smaller
than the noise, so the classifier calls it `healthy` or
`uncertain` rather than inventing a cause. A steady offset used
to misread as a sag on seed 11, because the noise itself drifts
down -1.84 dB over that walk — the level-drop check fixes that
one (see the v0.63.0 notes at the end): the offset's level only
falls 0.75 dB from the first quarter to the last, against a 1.0
dB gate, so it stays `uncertain`. The same noise fluke used to
turn the moved beacon's seed-11 verdict `uncertain`, since the
monitor could not rule a decline out from the short window
alone — the longer history fixes that one (see the v0.62.0 notes
at the end): over 41 pairs the delta settles to -1.00 dB,
inside the same 1.0 dB gate by 0.004 dB, which is a knife-edge,
not a comfortable margin. No statistic in the window can tell a
real decline from that fluke; the fix is a longer history (more
loops), not a sharper threshold. On a single pass
with no revisits, the fallback catches the fast 1.2-per-hour sag
on 4/5 seeds (seed 11's decline is buried in the noise: slope
-0.05 dB per reading) and a beacon moved away from the ward
reads like a steady offset, so it comes back `uncertain`. The
fallback's sag call now needs the level to have fallen across
the walk too — the same -1.0 dB, 1.5-standard-error drop gate as
the revisit path (see the v0.66.0 notes at the end): a steady
-6 dB offset's within-window slope flukes below the trend gate
on seed 13 (-0.202 dB per reading) while its level only falls
0.45 dB, so it used to read `battery-sag` and now reads
`uncertain`. A
beacon moved towards the ward reads `moved` on a single pass on
5/5 seeds, and a steady +6 dB offset reads `uncertain` on 5/5 —
the fallback's moved call now needs the longer history to agree
the spread is real, the same guard the revisit path got in
v0.64.0 (see the v0.65.0 notes at the end): on seed 31 the
offset's short window spreads 2.58 dB, over the moved gate, but
its 40-reading history spreads only 2.23 dB, under the 2.34 dB
the agreement needs.

## Deployment planner

The drift classifier says why a beacon is already misbehaving; a
ward that has to schedule battery replacements needs to know
*when* each beacon will go dark, before it does. `plan_deployment`
forecasts that from the same `BatteryModel` the simulator uses —
no new model, no simulation, just the model's own algebra: the
level falls linearly, so the hours until any target level are
`(level now - level target) / drain rate`, and the RSSI loss and
extra noise at that level follow from the model's square and
linear laws:

```python
from beacon import BatteryModel, plan_deployment

plan = plan_deployment({
    "A": BatteryModel(drain_rate_per_hour=0.05),
    "B": BatteryModel(drain_rate_per_hour=0.05),
    "C": BatteryModel(drain_rate_per_hour=0.05),
    "D": BatteryModel(drain_rate_per_hour=0.05),
}, levels={"D": 0.2})   # D measured at 20% charge, the rest fresh
# plan.forecasts — soonest-dark first, each with hours_to_dark,
# hours_to_rssi_loss_db (3 dB by default), hours_to_extra_noise_db
# (2 dB by default), and a status: ok, degrading or dark
# plan.earliest_dark_hours — 3.0 for D above
# plan.hours_until_fewer_than(3) — when fewer than three beacons
# are still lit, and the ward can no longer triangulate at all
plan.to_dict()   # JSON-friendly; never-reached horizons are null
```

A milestone a beacon never reaches is `math.inf`, not a made-up
number: a beacon that does not drain never goes dark, and a
beacon whose loss at its cutoff level is below the threshold
never reads that weak — it just goes quiet first (at the 0.05
cutoff the loss is 6 × 0.95² = 5.42 dB, so a 6 dB loss threshold
is never reached). A beacon already past a threshold reports 0
hours for it, and a beacon measured below its cutoff is `dark`
with 0 hours to dark; a beacon already past the 3 dB loss
threshold is `degrading`. `levels` takes measured charges — a
beacon cannot be forecast above its model's initial charge, and
a level for an unknown beacon id is rejected rather than
silently ignored. Since v0.133.0 the whole ward is validated
before any beacon is forecast — a non-empty mapping of string
ids to `BatteryModel`s, measured levels for known beacons
(an explicit `None` is not a measurement; leave the beacon
out for a fresh cell), finite thresholds — so invalid input
raises `ValueError` and no partial plan is produced, instead
of nan hours from a nan threshold or an empty ward planning
as never dark; `BeaconForecast` and `DeploymentPlan`
themselves reject inconsistent hand-built values (a status
that disagrees with its horizons, duplicate or unsorted
forecasts, a made-up earliest-dark). The CLI plans the
default ward:

```sh
python3 -m beacon.cli --deployment-plan
python3 -m beacon.cli --deployment-plan --battery-levels A=0.9,B=0.6,C=0.4,D=0.2
python3 -m beacon.cli --deployment-plan --drain-rate 0.1
```

Measured behaviour: four fresh beacons draining at 0.05 per hour
go dark in 19.0 hours each, cross 3 dB of RSSI loss in 14.1 hours
and 2 dB of extra noise in 13.3 hours — the noise and the loss
arrive hours before the dark, which is the point: the beacon
starts lying well before it disappears. With measured levels
0.9, 0.6, 0.4, 0.2 the ward's earliest dark is D at 3.0 hours
(D is already past both thresholds at 20% charge, so it reads
`degrading`), and the ward drops below three lit beacons at 7.0
hours, when C goes dark — four hours of warning between the
first beacon dying and triangulation failing. A drain rate of
zero reports every horizon as `never`. The forecast has no
simulated readings in it, so `--noise` cannot affect it: a
non-default value is rejected since v0.125.0 instead of
silently ignored.

## Battery-swap replacement schedule

A forecast is not a work order: nobody schedules a battery
change from "dark in 19.0 hours". `replacement_schedule` turns
a `DeploymentPlan` into the list a technician actually works
from — one entry per beacon, soonest swap first, each with the
swap-by time in hours from now, the milestone that drives it,
and the forecast's own status:

```python
from beacon import BatteryModel, plan_deployment, replacement_schedule

plan = plan_deployment({
    "A": BatteryModel(drain_rate_per_hour=0.05),
    "B": BatteryModel(drain_rate_per_hour=0.05),
    "C": BatteryModel(drain_rate_per_hour=0.05),
    "D": BatteryModel(drain_rate_per_hour=0.05),
}, levels={"D": 0.2})   # D measured at 20% charge, the rest fresh
schedule = replacement_schedule(plan)
# schedule.entries — D first, swap by 0.0h, reason "3 dB loss"
# (D is already past both the loss and the noise thresholds, and
# the loss wins the tie); then C, B, A, each on its 2 dB noise
# milestone. schedule.ward_deadline_hours — 7.0, when the ward
# drops below three lit beacons.
schedule.to_dict()   # JSON-friendly; a never-due swap is null
entry.due_at()       # the swap-by time as a clock time, or None
```

The swap is due at the beacon's *first* milestone, not at the
dark: by the time a beacon goes dark it has already been lying
for hours, so the schedule replaces it when it first starts
lying. `lead_time_hours` pulls every swap earlier by the same
margin — order the cells a day ahead and the schedule says so —
floored at zero, so a beacon already past a milestone is due
now, not in the past; a negative lead time is rejected, since a
schedule cannot push a swap later than the beacon's own
forecast. A beacon that never drains never needs a swap
(`swap_by_hours` is `math.inf`, reason `never`), and the
schedule carries the ward deadline from the plan, so the swaps
can be checked against the hard date triangulation fails.
Since v0.133.0 the schedule validates its input whole — a real
`DeploymentPlan` and a finite, non-negative lead time — and
`SwapEntry`/`ReplacementSchedule` reject inconsistent
hand-built values (a reason that is not the soonest milestone,
a swap due after its milestone, duplicate or unsorted
entries, a ward deadline the entries' own dark horizons do
not imply), so a nan horizon can no longer schedule a swap
due now for going dark. The CLI prints the same list, with
clock times, reusing
`--battery-levels` and `--drain-rate` from the planner:

```sh
python3 -m beacon.cli --replacement-schedule
python3 -m beacon.cli --replacement-schedule --battery-levels A=0.9,B=0.6,C=0.4,D=0.2
python3 -m beacon.cli --replacement-schedule --swap-lead-hours 24
```

Measured behaviour: four fresh beacons at 0.05 per hour are all
due in 13.3 hours on their 2 dB noise milestone, and the ward
deadline is 19.0 hours. With measured levels 0.9, 0.6, 0.4, 0.2
the order is D now (3 dB loss), C in 1.3 hours, B in 5.3 hours,
A in 11.3 hours — all on the 2 dB noise milestone except D —
and the ward deadline is 7.0 hours, so the C swap at 1.3 hours
is the one that keeps the ward triangulating. A 24-hour lead
puts every fresh beacon's swap at now, which is the honest
answer when the cells should already have been ordered. Like
the planner it is built on, the schedule rejects a
non-default `--noise` (v0.125.0) rather than ignoring it.

## Planner-aware ward-map overlay

The deployment planner says when each beacon goes dark; the ward
map is where that forecast belongs, next to the coverage it
threatens. `render_map_overlay(..., plan=plan)` annotates every
beacon with its forecast horizon — the soonest of its three
milestones, e.g. `2 dB noise in 13.3h`, `3 dB loss now`, or
`dark now` — and colours its diamond by its forecast status
(blue ok, amber degrading, red dark), with a legend line carrying
the plan's earliest dark and when the ward drops below three lit
beacons. `render_map_overlay(..., plan=plan, planner=True)`
shades the ward grid the same way, but by time instead of by
quality: `planner_heatmap` grids the ward (2 m cells, 1 m off
the walls) and gives each cell the soonest forecast milestone
among its three nearest beacons — the beacons whose RSSI would
dominate the solve there, so the ones the cell depends on — with
the limiting beacon and milestone on the cell, so the map shows
not just the coverage now but when it will thin. The cells are
coloured red inside 4 hours, amber inside 12, green beyond, and
teal where the beacons never drain, so a dashboard can see at a
glance which corner of the ward needs a battery first. The
planner shading and the coverage heatmap cannot be combined —
they would paint the same cells in different colours — and a
beacon in the layout with no forecast in the plan raises instead
of being drawn as if it were stable. The CLI renders it directly,
reusing `--battery-levels` and `--drain-rate` for the plan:

```sh
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track.svg --map-planner
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track.svg --map-planner --battery-levels A=0.9,B=0.6,C=0.4,D=0.2
```

Measured behaviour: on the default ward with four fresh beacons
at 0.05 per hour every cell degrades at 13.3 hours (the 2 dB
noise milestone comes first for all four), so the whole planner
heatmap is green. With measured levels 0.9, 0.6, 0.4, 0.2 the
earliest cell is (1, 1) m at 0.0 hours — D is already past 3 dB
of loss — while the far corner (19, 1) m holds until 1.3 hours
(C's 2 dB noise milestone), and all 60 cells are red: every
cell's three nearest beacons include C or D, so the whole ward
starts degrading within 1.3 hours. The overlay's canvas grows
with its legend, so the plan and planner summary lines are never
clipped below the SVG — the plain overlay's legend already
overflowed its 560 px canvas before this change, and now renders
at 594 px.
Since v0.135.0 the planner heatmap validates its whole input
first: unique real beacons, positive finite dimensions and
spacing, and a real `DeploymentPlan` covering the layout — and
a hand-built `PlannerCell`/`PlannerHeatmapSummary` must agree
with itself (a stable cell names no limiting beacon, an
earliest degradation means some cell actually degrades), while
`planner_colour` rejects a nan, inf or negative horizon
instead of colouring it green or red.

## Drift alarms on the ward-map overlay

The overlay shows where the device went; with `--map-drift`
it also shows which beacon was going bad when the walk ended.
`render_map_overlay(..., drift=True)` reads the drift alarms
and classifications off the track's last plotted row — the
alarm state at the end of the track — and marks every beacon
still alarming with a red ring and a red "!" badge, plus a
label with its rolling mean residual in dB and the drift
classification verdict when the monitor gave one, e.g. `ALARM
+13.2 dB · moved`. The legend carries the same state in one
line, `Drift alarms at end of track: A +13.2 dB (moved)`,
or `none` when nothing alarms. The marking composes with the
planner-aware overlay: a beacon carries its forecast horizon
on one line and its drift alarm on the next, and the legend
drops a line so the alarm label under a bottom-row beacon
never prints over it.

```sh
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track.svg --map-drift
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track.svg --map-drift --map-planner
```

A beacon that alarmed mid-track and cleared is not marked:
the overlay shows the end state, not the history, so a badge
means the beacon was still alarming when the walk ended. A
track recorded without a drift monitor carries empty alarms,
so nothing is marked — an unmarked beacon means no alarm was
recorded, not that the beacon is healthy. And the badge marks
what the monitor recorded, not a ground-truth diagnosis: the
monitor's reference is the track's own estimate with its worst
beacon left out, so the badge names the beacon that disagrees
with the consensus of the others, and the verdict on the label
is the same hint the classifier gives, not a verdict on the
hardware.

Measured behaviour: on the default ward walk, seed 7, with
beacon A reading 12 dB too loud, the overlay badges A only —
`ALARM +13.2 dB · moved`, summary `A +13.2 dB (moved)`
— the same alarm and verdict the export carries on the last
row. Seeds 1 and 3 badge A only too, at +14.1 dB and +12.7 dB;
the verdict differs by seed (`noisy` on seed 1, `moved` on
seeds 3 and 7), because the classifier's verdict is a hint
from the same consensus-referenced monitor, and the overlay
carries it as recorded.

## Drift alarms on the live-track replay

The static overlay shows which beacon was going bad when the
walk ended; the replay shows it too, while the shift plays
back — frame by frame. `render_track_replay(..., drift=True)`
reads the drift alarms and classifications off each plotted
row and marks the beacons alarming on that row with the same
red ring and red "!" badge, plus the same label — its rolling
mean residual in dB and the drift classification verdict when
the monitor gave one, e.g. `ALARM +13.2 dB · moved` — but
the marking for a frame is visible only while that frame is
current, so the badge animates with the replay: a beacon that
alarmed mid-track and cleared is badged while it was alarming
and unmarked once it cleared, and a beacon that only starts
alarming late appears part-way through. The legend carries the
alarm history in one line, e.g. `Drift alarms during replay: A
+13.2 dB (moved), frames 14–39`, with each beacon's frame
range and the residual and verdict at its last alarming frame
— or `none` when nothing alarms on any frame. The marking
composes with the replay's coverage heatmap, and the legend
drops a line so the alarm label under a bottom-row beacon
never prints over it — and the replay's canvas now grows with
its legend, so no legend line is ever clipped below it (the
plain replay's own "Replay:" line already ran past the 560 px
canvas before this change).

```sh
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track-replay.svg --map-replay --map-drift
python3 -m beacon.cli --map-overlay ward-a-track.json --map-replay --map-drift --map-heatmap
```

The same limits as the overlay apply: a track recorded
without a drift monitor marks nothing — an unmarked beacon
means no alarm was recorded, not that the beacon is healthy —
and the badge marks what the monitor recorded, not a
ground-truth diagnosis: the monitor's reference is the
track's own estimate with its worst beacon left out, so the
alarm names the beacon that disagrees with the consensus of
the others, and the verdict on the label is the same hint the
classifier gives, not a verdict on the hardware.
What the per-frame marking adds over the end-of-track badge
is the history: a beacon that alarmed and cleared is no
longer invisible, so a flicker that the static overlay never
showed now plays back as a badge that appears and disappears
— and the frame range in the legend says exactly when.

Measured behaviour: on the default ward walk with beacon A
reading 12 dB too loud, the replay badges A on frames 14–39
— the first alarm is frame 14, when the tally settles and the
held steps flush, at +12.0 dB on seed 7 (+13.3 dB seed 1, +13.2 dB
seed 3) — and the summary reads `A +13.2 dB (moved),
frames 14–39` on seed 7 (+14.1 dB `noisy` seed 1, +12.7 dB
`moved` seed 3), the same final alarm and verdict the
overlay carries, since both read the same last row. The C
flicker the old live-position reference showed on seed 7 —
C badged on frames 25–33 at +5.0 to +5.1 dB, `moved` — is
gone: the consensus reference leaves loud A out of the fit,
so the dragged estimate no longer blames C, and seeds 1 and
3 badge A only, as they did before.

Under the replay, a drift-alarm timeline strip shows the same
history as coloured segments — one row per beacon that alarmed,
one segment per contiguous run of alarming frames, coloured by
the drift classification verdict on those frames (amber moved,
blue battery-sag, purple noisy, grey uncertain — red when no
classification was recorded), labelled with the beacon and its
frame ranges, with a legend key for each colour shown — so a
viewer can see at a glance when each alarm started and ended,
and what the monitor thought was wrong, without stepping
through the frames. The strip reuses the same per-frame alarm
data the badges use, so it can never disagree with them: a
beacon that alarmed, cleared and alarmed again gets one segment
per alarm, not one run covering the gap, and a segment splits
when the verdict changes mid-alarm, so each segment carries
exactly the verdict the badges on those frames carry — the row
label still gives the alarm's full span, merged across verdict
changes. With no alarms the strip is an empty labelled track, so
the absence of segments reads as no alarm recorded rather than
a missing strip. `python3 -m beacon.cli --map-overlay
ward-a-track.json --map-output ward-a-track-replay.svg
--map-replay --map-drift` renders it (v0.41.0). Measured
behaviour: on the default ward walk with beacon A reading 12 dB
too loud, the strip shows A 14–39 on seed 7 and no C — A
amber for frames 14–23, grey for 24–28, and amber again for
29–39, where it calls it moved, matching the per-frame badges
exactly; seeds 1 and 3 show A only.

## Per-frame forecast check on the live-track replay

The replay shows the drift alarms; it never showed whether
the planner's forecast saw the drift coming. `render_track_replay(..., forecast=True)`
marks each frame's beacons whose planner forecast is due
inside the forecast window on that frame — an amber "F" badge
with a label carrying the milestone, its hours remaining, and
the check's outcome — and the legend carries one line per
beacon with the same check, so the replay says whether the
forecast predicted the drift that actually followed:

- `confirmed` — the beacon alarmed at a later frame, at or
  after the milestone's time: the drift arrived when the
  forecast said it would. A beacon forecast to cross 3 dB loss
  now that alarms later in the track is confirmed.
- `contradicted` — the beacon alarmed before the milestone's
  time: the drift came far earlier than the battery model said
  it would, so the drift is not battery-driven — a power change
  or a move, not a dying cell — and the fix is to check the
  beacon, not to schedule a battery swap.
- `not observed` — no later frame alarms on it: the forecast
  has not been borne out within this track. A short track
  cannot confirm a forecast hours away, and a due forecast the
  monitor never catches is the consensus reference's known
  miss — a beacon that goes quiet halfway through a short walk
  leaves the monitor one window of readings, and the alarm
  lands on it on only about 6 in 10 such walks.
- `pending` — the forecast was only active on the last frame,
  so there is no later frame to check against.

The check reads the forecast flags and the drift alarms off
the same per-frame rows the badges use, so it can never
disagree with them: the forecast is judged from the first
frame it was active, and the drift that followed is the
beacon's first alarm after that frame. A track recorded
without a plan marks nothing — the legend says no plan was
recorded — and a plan with nothing due inside the window
says no forecast was due. A track recorded without a monitor
can only ever say "not observed", since no alarm was recorded
to confirm or contradict the forecast.

```sh
python3 -m beacon.tracking --demo --forecast --battery-levels A=0.2,B=0.9,C=0.9,D=0.9 --drift --drift-beacon A:12 --export-json ward-a-track.json
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track-replay.svg --map-replay --map-drift --map-forecast
```

The same honest limits as the drift flags apply: the check
compares the forecast's timing against the alarms the monitor
recorded, not against a ground-truth diagnosis — a beacon
alarming early for a power offset contradicts a battery
forecast for the wrong reason in the same way it alarms on
the right beacon for the wrong cause. The check says
whether the drift arrived when the forecast said it would,
not why it arrived.

Measured behaviour (v0.42.0): on the default ward walk, seed
7, with beacon A reading 12 dB too loud and the plan's levels
A=0.2, B=0.9, C=0.9, D=0.9 — A due 3 dB loss now, the rest due
2 dB noise in 11.3 h — the replay marks all four beacons on
every frame and checks A `confirmed, alarm from frame 14`,
and B, C and D `not observed in this track`. C used to read
`contradicted, alarm from frame 25` — its 11.3 h forecast
against a flicker alarm 25 seconds in — but the consensus
reference no longer blames C, so the contradicted outcome no
longer appears on this walk.

## Replay of multi-device tracks

The replay played one device's track; a ward runs several tags
at once, and a shift is all of them together. `track_rows(...,
device="tag-1")` tags a track's rows with its device — the tag
rides the JSON export and the CSV export (a new `device`
column, last, empty for a single unnamed device), and
`multi_track_rows({"tag-1": positions_a, "tag-2": positions_b})`
combines several devices' tracks into one row list, each
device's rows keeping that device's own coverage — so a
combined file is just the per-device exports with their `rows`
concatenated. `render_track_replay` on combined rows plays
every device together: one dot, trail, ellipse series and
timestamp label per device, each in its own colour, on its own
timing — a device that starts late or walks fewer steps still
plays at its own pace — and the drift badges, the timeline
strip and the forecast checks are computed per device from
that device's own rows, so one tag's alarm never colours
another tag's track. The legend carries one line per device
for the replay length, the alarm history and the forecast
check. A row with no device is one unnamed device, so a
single-device track renders exactly as before, and old
exports (no `device` key or column) load with the device
defaulting to None.

```sh
python3 -m beacon.cli --map-overlay ward-a-and-b.json --map-output ward-a-and-b-replay.svg --map-replay --map-drift --map-forecast
```

The same honest limits as the drift flags and the forecast
check apply, per device: the badges mark what each device's
own monitor recorded, and the check judges each device's
forecast against that device's own alarms — so a tag that
never alarms can only ever say "not observed", even when
another tag on the same beacons confirms the same forecast.
Two devices alarming on the same beacon at the same time
share that beacon's badge spot, and the strip and legend tell
them apart. The static overlay renders the same per-device
series, so a multi-device file reads the same on the map and
in the replay — the replay adds the motion, the overlay the
still picture.

Measured behaviour (v0.43.0): two simulated walks through one
`MultiDeviceTracker` — tag-1 forward, seed 7, with beacon A
reading 12 dB too loud, tag-2 the reverse walk, seed 11,
healthy — with the plan's levels A=0.2, B=0.9, C=0.9, D=0.9:
the replay draws two dots, two trails, 80 ellipses and 80
timestamp labels; tag-1 alarms on A frames 14–39 (moved,
then uncertain, then moved again) and C never alarms,
tag-2 alarms on nothing; tag-1's forecast checks read A
`confirmed, alarm from frame 14`, and B, C and D `not observed
in this track`, while tag-2 — carrying the same forecasts,
due on the same beacons — reads all four `not observed in
this track`.

## Planner forecast flags on the live track

The planner-aware overlay shows when coverage will thin, but
only when someone opens the map. A dashboard watching the live
track needs the same warning in the stream itself: a beacon
that is about to start lying should flag while the ward is
running, not at the next map render. `LiveTracker` takes an
optional deployment plan, and every live position it emits
carries one `ForecastFlag` per beacon — the soonest of its
dark, 3 dB loss and 2 dB noise milestones, with the hours
remaining and all three horizons riding along — plus a
plain-language alert for every beacon whose soonest milestone
falls inside the forecast window (24 hours by default):

```python
from beacon import (BatteryModel, Beacon, LiveTracker,
                    PositioningEngine, plan_deployment)

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
plan = plan_deployment({
    b.id: BatteryModel(drain_rate_per_hour=0.05) for b in beacons},
    levels={"D": 0.2})   # D measured at 20% charge
tracker = LiveTracker(PositioningEngine(beacons), plan=plan)
live = tracker.feed({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}, t=0.0)
# live.forecasts — D first: milestone "3 dB loss", hours 0.0,
# status "degrading"; the rest "2 dB noise" in 13.3 h
# live.forecast_alerts — ("D: 3 dB loss now (degrading)", ...)
```

The milestone names match the replacement schedule's reasons,
with the same tie-breaking (going dark beats reading weak,
reading weak beats reading noisy), so the flag and the work
order never disagree about which milestone drives a beacon. A
beacon that never drains flags `never` with infinite horizons,
which serialise as null, and never alerts. The plan is taken
as made at the first reading's timestamp, so the horizons count
down as the track runs — a milestone that passes mid-track
reads 0.0 hours remaining rather than going negative — and
`reset()` restarts the clock for a new device. A tracker
without a plan is unaffected: both fields are empty. The
stream carries the flags too, including on a line whose
position is null, so a dashboard sees a beacon about to go
dark even on a step that could not be located:

```sh
python3 -m beacon.tracking --demo --forecast
python3 -m beacon.tracking --demo --forecast --battery-levels A=0.9,B=0.6,C=0.4,D=0.2
python3 -m beacon.tracking --demo --forecast --forecast-window-hours 1.0
```

Measured behaviour: on the default ward with four fresh
beacons at 0.05 per hour every flag reads `2 dB noise in
13.3h (ok)` and all four alert inside the 24-hour window,
while a 1-hour window alerts on none of them — the flags are
still on the position, only the warnings go quiet. With
measured levels 0.9, 0.6, 0.4, 0.2 the flags read D `3 dB
loss now (degrading)`, C `2 dB noise in 1.3h (ok)`, B in
5.3 h and A in 11.3 h — the same order and milestones as the
replacement schedule, now riding on the live track.

## Planner forecast flags on multi-device tracks

The forecast flags above ride on one device's track; a ward
dashboard runs several tags at once, and a nurse's badge
should warn about a dying beacon just as a patient tag does.
`MultiDeviceTracker` takes the same optional deployment plan,
and every device's live position carries the same flags — one
per beacon, the soonest milestone with its hours remaining,
with the plain-language alerts inside the forecast window —
because each device's tracker is built with the plan:

```python
from beacon import (BatteryModel, Beacon, MultiDeviceTracker,
                    plan_deployment)

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
plan = plan_deployment({
    b.id: BatteryModel(drain_rate_per_hour=0.05) for b in beacons},
    levels={"D": 0.2})   # D measured at 20% charge
tracker = MultiDeviceTracker(beacons, plan=plan)
tag1 = tracker.feed("tag-1", {"A": -62.1, "B": -71.4,
                              "C": -68.0, "D": -59.8}, t=0.0)
# tag1.forecasts — D first: "3 dB loss", 0.0 hours, "degrading"
# tag1.forecast_alerts — ("D: 3 dB loss now (degrading)", ...)
```

The plan is taken as made at each device's own first reading,
not at the first tag's: each device's clock is its own, so a
tag that shows up an hour into the shift counts its horizons
down from when it started, and resetting one device restarts
only its clock. A tracker without a plan is unaffected: both
fields are empty on every device. The stream carries the flags
too, including on a null line, so a device too thin to locate
still warns about a beacon about to go dark:

```sh
python3 -m beacon.multi_device --demo --forecast
python3 -m beacon.multi_device --demo --forecast --battery-levels A=0.9,B=0.6,C=0.4,D=0.2
python3 -m beacon.multi_device --demo --forecast --forecast-window-hours 1.0
```

Measured behaviour: on the default ward with four fresh
beacons at 0.05 per hour both demo devices flag `2 dB noise
in 13.3h (ok)` and all four alert inside the 24-hour window.
With measured levels 0.9, 0.6, 0.4, 0.2 both devices flag D
`3 dB loss now`, C in 1.3 h, B in 5.3 h and A in 11.3 h —
the same flags as the single-device track, on every device.
A tag starting one hour after the first and running five more
hours flags 8.3 h remaining while the second tag, four hours
in, flags 9.3 h — the two clocks really are separate.

## Drift flags on the live track

The drift monitor watches the observation stream for a beacon
going bad — but it needs a position to compare each beacon's
RSSI against, and a live tracker has no ground truth: the only
position it has is its own estimate. `LiveTracker` takes an
optional `DriftMonitor` and feeds it each located step's fresh
readings together with a consensus reference position — the
position the other beacons agree on, with the most disagreeing
beacon left out — so the position carries the beacons
currently alarming — each with its rolling mean RSSI residual
in dB and how many readings are in its window — plus a
plain-language alert per alarming beacon:

```python
from beacon import Beacon, DriftMonitor, LiveTracker, PositioningEngine

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
tracker = LiveTracker(PositioningEngine(beacons),
                      drift_monitor=DriftMonitor(beacons))
live = tracker.feed({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}, t=0.0)
# live.drift_alarms — () while every beacon matches its calibration
# live.drift_alerts — () likewise
```

The monitor is only fed on steps that locate — a step too thin
to produce a position has no reference to check against — and
only with the beacons heard in that reading that sit on the
track's current floor, since a beacon heard through a slab
would read as drift. The reference is fitted once per beacon
with that beacon left out, scored by how well the remaining
beacons agree with the fit, and chosen on a rolling 20-step
tally that only changes exclusion when a challenger fits a
third better, so the reference does not flip-flop between
beacons on a healthy walk; with fewer than four beacons heard
on the floor no exclusion leaves three to fit from, so the
live position itself is the reference there. The alarms ride
on a null line too, so a dashboard sees a beacon going bad
even on a step that could not be located, and `reset()`
clears the monitor along with the track — and the reference's
exclusion tally with it — so a new device starts with a clean
window and no opinion about which beacon disagrees. The alert
states only what the alarm establishes — `A: RSSI +13.2 dB off
calibration` — and the classification verdict is deliberately
not in it: with the track's own estimate as the reference the
verdict is a hint, not a diagnosis, so it stays available
through `tracker.drift_classifications()` for inspection
instead of riding on the position. The stream carries the
flags with `--drift`, and `--drift-beacon A:12` (demo only)
offsets one beacon's RSSI by that many dB for the whole demo
walk, so the demo shows a beacon going bad mid-track:

```sh
python3 -m beacon.tracking --demo --drift
python3 -m beacon.tracking --demo --drift --drift-beacon A:12
python3 -m beacon.tracking --drift < readings.jsonl
```

The reference is the track's own estimate with its worst beacon
left out, not ground truth, so the monitor is a consistency
check on the live track — each beacon checked against the
position the consensus of the others produced — and the
measured behaviour shows both sides of that. A beacon reading
too loud is caught: it alarms on the right beacon at close to
its full offset, because the reference never includes it. A
beacon reading too quiet is caught too: the reference leaves
it out, so its residual stays at full size instead of being
absorbed into the estimate, and the alarm lands on it — the
old miss, where the dragged estimate blamed a healthy beacon
instead, is repaired. What the live track still cannot do is
a slow sag: the sag's decline is too slow for one window to
see, so it almost never alarms through the live track (0 of
100 seeds in-sample, 1 out of sample) even though the same
monitor fed a reference position classifies it. A
move alarms now, on about 7 in 10 walks, because the
reference exposes its position-dependent residual pattern.
The reliable per-beacon verdict still comes from feeding the
monitor a reference position (a reference tag at a known
spot), as `DriftMonitor` documents; the live-track flags say
the track is inconsistent and name the beacon that disagrees
with the consensus, and the verdict stays a hint, not a
diagnosis — the reference is a raw three-beacon fit, so a
steady offset's residuals spread wider than against the
filtered live estimate. The `noisy` verdict reads the spread
after removing the residual's position pattern (see the
v0.85.0 notes at the end), so the reference error's smooth
pattern no longer reads as noise and a steady offset reads
`uncertain` instead — a steady offset the other way still
reads `moved`, since a positive offset is indistinguishable
from a move toward the ward once the reference error inflates
the spread past the moved gate.

Measured behaviour (simulator, 2 dB RSSI noise, default ward
walk, seeds 1, 3, 7 — the alarms below are the final state
after the 40-step walk):

- Healthy walk: no alarms on any seed. Seed 11 classifies A
  `moved` and D `uncertain` with no alarm — false verdicts,
  not false alarms: the reference is a raw three-beacon fit,
  so healthy residuals spread wider than against the
  filtered live estimate, and the moved check reads that raw
  spread.
- A reading 12 dB too loud alarms on A from step 4 — as soon
  as the monitor has its 5 readings — at a rolling mean of
  +11.4 to +13.2 dB at the first alarm (+12.7 to +14.1 dB at
  the end of the walk), close to the full offset because the
  reference never includes A, and only A alarms at the end.
  The C flicker the old reference showed on seed 7 is gone.
- A reading 6 dB too loud alarms on A on every seed, at
  +6.7 to +8.1 dB — where the old reference attenuated it under
  the threshold and missed it. A reading 2 dB too loud alarms
  on only 2 of 100 seeds in each sample: the miss is the
  threshold itself now, not the drag — the residual sits just
  under it, and the noise occasionally pushes it over.
- C reading 8 dB too quiet — the battery-sag direction —
  alarms on C, not on a healthy beacon, at -6.9 to -8.1 dB,
  which the classifier calls `uncertain` while the other
  three stay healthy. On 100-seed sweeps D 8 dB too quiet
  alarms on D on 87 seeds in-sample and 88 out of sample,
  and on no other beacon on any seed; D 12 dB too quiet
  alarms on D on 100 of 100, and D 12 dB too loud the same.
  A beacon that goes 8 dB quiet halfway through the walk
  alarms on D on 60 of 100 seeds in-sample (61 out of
  sample) — one window of readings is all the monitor gets.
  The track's mean error in the quiet-beacon scenario is
  11–59 m, so the track is already broken by the time the
  alarm fires — the fix is the alarm's identity, not the track.
- A beacon draining at 0.3 per hour over two loops never
  alarms (0 of 100 seeds in-sample, 1 out of sample) and
  classifies `noisy` on most seeds, `battery-sag` on about a
  fifth. A beacon moved 7 m alarms on D on 68 of 100 seeds
  in-sample (70 out of sample) and classifies `noisy` on
  most seeds, `moved` on about one in seven.

## Drift flags on multi-device tracks

The drift flags above ride on one device's track; a ward
dashboard runs several tags at once, and a nurse's badge
should warn about a dying beacon just as a patient tag does.
`MultiDeviceTracker` takes the same optional drift monitor,
and every device's live position carries the beacons
currently alarming on that device's own track — each with its
rolling mean RSSI residual in dB and how many readings are in
its window — plus a plain-language alert per alarming beacon:

```python
from beacon import Beacon, DriftMonitor, MultiDeviceTracker

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
tracker = MultiDeviceTracker(beacons,
                             drift_monitor=DriftMonitor(beacons))
tag1 = tracker.feed("tag-1", {"A": -62.1, "B": -71.4,
                              "C": -68.0, "D": -59.8}, t=0.0)
# tag1.drift_alarms — () while every beacon matches its calibration
# tag1.drift_alerts — () likewise
```

Each device gets its own fresh monitor with the same tuning
(`DriftMonitor.fresh()`), not one monitor shared across the
ward: a shared window would mix two devices' readings, so one
tag's healthy readings would dilute another tag's alarm, and
resetting one device would clear the monitor for every device.
The monitor passed in is a template for the tuning — it is
never fed itself — and `reset("tag-1")` clears only tag-1's
monitor, so a tag handed to a new patient starts with a clean
window while the other tags keep alarming. A tracker without a
monitor is unaffected: both fields are empty on every device.
The alarms ride on a null line too, so a device too thin to
locate still warns about a beacon going bad, and
`tracker.drift_alarms(device_id)`, `drift_alerts(device_id)`
and `drift_classifications(device_id)` expose one device's
monitor without a position in hand. The stream carries the
flags with `--drift`, and `--drift-beacon A:12` (demo only)
offsets one beacon's RSSI on tag-1's walk only, so the demo
shows one device alarming while the other stays quiet:

```sh
python3 -m beacon.multi_device --demo --drift
python3 -m beacon.multi_device --demo --drift --drift-beacon A:12
python3 -m beacon.multi_device --drift < readings.jsonl
```

The same honest limit as the single-device track applies per
device: the reference is each track's own estimate with its
worst beacon left out, not ground truth, so the alarm says
that device's track is inconsistent and names the beacon
that disagrees with the consensus of the others, and the
verdict stays a hint, not a diagnosis — the reference is
a raw three-beacon fit, so a steady offset may read `noisy`
instead of `uncertain`.

Measured behaviour (simulator, 2 dB RSSI noise, default ward
walk, seeds 1, 3, 7 — the alarms below are the final state
after each device's 40-step walk):

- Healthy walks: no alarms on either device, on any seed.
- A reading 12 dB too loud on tag-1's walk only alarms on A
  for tag-1 at a rolling mean of +12.7 to +14.1 dB, while
  tag-2 stays quiet — the monitors are separate, so tag-2's
  healthy readings never dilute tag-1's alarm. The same
  offset on both devices' walks alarms on A for both.
- C reading 8 dB too quiet on tag-1's walk alarms on C, not
  on a healthy beacon, at -6.9 to -8.1 dB, while tag-2 stays
  quiet — the alarm is per device, not shared across them.
- Resetting tag-1 after both devices alarm clears only
  tag-1's monitor; tag-2 keeps alarming.

## Trajectory smoothing

The live filter is causal: each estimate only uses the observations
up to that step, so it lags behind turns and keeps some jitter. For
a recorded walk the future is already known, so the walk can be
smoothed after the fact. `smooth_walk` runs the whole walk through
the Kalman filter, then runs the Rauch-Tung-Striebel backward
recursion over the recorded forward pass, revising each past
position with the observations that came after it:

```python
from beacon import Beacon, PositioningEngine
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
steps = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                      noise_db=2.0, seed=7)
engine = PositioningEngine(beacons)
smoothed = engine.smooth_walk([step["rssi"] for step in steps])
# one (x, y) per step, in order; the last one equals the last live
# estimate, since nothing comes after it to revise it with
```

`KalmanFilter.smooth()` exposes the same recursion directly for a
filter fed by hand, and returns `[]` before any update or after a
reset. Smoothing needs the Kalman filter: the moving-average
opt-out keeps no forward-pass history, so `smooth_walk` raises on
an engine built with `filter="moving_average"`. A walk that changes
floor is rejected too — the floor change resets the filter
mid-walk, so only the final segment's history would survive; split
the walk per floor instead.

Measured accuracy (simulator, 2 dB RSSI noise, default ward walk):
smoothing cuts the mean error on every seed 1, 2, 3, 7, 11 — seed 1:
1.97 m to 1.31 m; seed 2: 2.57 m to 1.71 m; seed 3: 2.63 m to
1.83 m; seed 7: 2.16 m to 1.48 m; seed 11: 1.83 m to 1.18 m. A
stationary device's jitter (3 dB noise, 60 steps) drops from 5.32 m
to 3.15 m of combined axis standard deviation.

## Survey export/import

Walking a ward once is the expensive part of fingerprinting, so
the survey should survive the run that collected it. A `Survey`
bundles the beacons (positions plus their fitted calibration
constants), the walked steps, and the radio map built from them,
and saves the whole thing as one JSON file:

```python
from beacon import Survey
from beacon.simulate import simulate_walk, grid_points

cells = grid_points(20.0, 12.0, spacing=2.0)
steps = simulate_walk(cells, beacons, noise_db=2.0, seed=7)
survey = Survey.build(beacons, steps)   # builds the radio map
survey.save("ward-a-survey.json")

loaded = Survey.load("ward-a-survey.json")
x, y = loaded.fingerprint_map().locate({"A": -62.1, "B": -71.4})
```

The round trip is lossless: beacons keep their calibrated
`rssi_at_1m` and path-loss exponent, steps keep their exact
positions and RSSI values, and the radio map keeps its per-cell
sums and sample counts rather than just the averaged fingerprints
— so samples added after an import are averaged with the original
weights, and the imported map locates identically to the original.
A survey imported without a map (`Survey(beacons, steps)`,
`radio_map=None`) rebuilds it from the steps on demand, and a
map-only survey (no steps) still locates. Multi-floor surveys
round-trip the same way, one map per floor. `Survey.from_dict`
rejects files that are not beacon surveys and versions it does
not understand, instead of loading garbage — and since
v0.131.0 the whole file is validated (finite beacon/step/map
values, unique beacons, no unknown keys, a radio map matching
the survey's beacons and floors), as is direct `Survey`
construction and export. `calibrated_beacons()`
fits the beacons from the survey's steps; it refuses multi-floor
surveys, whose cross-floor readings would corrupt the fit.

## Position uncertainty

A position estimate on its own does not say how much to trust it.
A device in the middle of the ward, heard by beacons spread around
it, is pinned down tightly; the same device near the ward's edge,
heard by beacons all on one side, is well located along one axis
and barely located across it. `estimate_with_uncertainty` returns
the raw estimate together with a 95% confidence ellipse for it:

```python
from beacon import Beacon, PositioningEngine

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
engine = PositioningEngine(beacons)
x, y, unc = engine.estimate_with_uncertainty(
    {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8})
# unc.semi_major, unc.semi_minor (metres), unc.angle_deg
# (orientation of the major axis, degrees from +x)
unc.contains(10.0, 6.0, (x, y))   # is a point inside the ellipse?
```

The ellipse comes from the weighted least-squares covariance of
the trilateration: each Jacobian row is the unit vector from a
beacon to the estimate, weighted by `1 / sigma_d`, where the
distance noise `sigma_d` follows from the RSSI noise
(`sigma_rssi_db`, 2.0 dB by default) through the log-distance
model — a steeper path-loss exponent turns the same RSSI noise
into a smaller distance error, so calibrated beacons get tighter
ellipses. The eigenvalues of the covariance give the axes, scaled
by the 95% chi-square quantile for 2 degrees of freedom. The
ellipse describes one raw trilateration, not the filtered track:
it is the uncertainty of the geometry and the RSSI noise at this
step. Fewer than three beacons, or a geometry whose covariance is
singular (the estimate sitting on the beacon line), raises instead
of returning a made-up ellipse.

Measured behaviour (simulator, 2 dB RSSI noise, 200 trials per
seed): the true position lands inside the 95% ellipse in 90–95%
of trials across seeds 1, 2, 3, 7, 11 — close to the nominal 95%,
slightly under it because the linearisation and the estimated
distances are themselves noisy. A symmetric four-beacon square
gives a near-circular ellipse; beacons clustered on one wall
stretch the ellipse more than 2:1 along the weak axis.

## Beacon placement

Beacons usually end up where it is convenient to mount them —
the corners, the walls — not where the geometry is good, and
geometry is what decides how well a device can be located. The
confidence ellipse measures that directly: at any point in the
room, the ellipse's semi-major axis is the worst-case 95%
positioning error there. `score_layout` averages that axis (and
reports the worst point) over a grid of test points, and
`advise_placement` picks the layout greedily — the first beacon
nearest the room centre, the second as far from it as possible,
each further beacon where it most reduces the mean semi-major
axis:

```python
from beacon import advise_placement, score_layout

advice = advise_placement(20.0, 12.0, 4)   # a 20 x 12 m ward
# advice.beacons: P1 (9, 5), P2 (19, 11), P3 (5, 11), P4 (9, 1)
# advice.score.mean_semi_major: 4.30 m
score_layout(beacons, 20.0, 12.0)          # score any layout
```

The greedy choice optimises the mean, so it trades the worst
point for the average one: on the default ward the four-corner
layout averages 6.30 m with a worst point of 8.33 m, while the
advised layout averages 4.30 m but its worst point (the far
corner, thinly covered) is 11.16 m — over the layout
validator's 10 m limit, so the advised layout itself validates
`thin`. Two knobs address that (v0.117.0):
`advise_placement(..., objective="worst")` ranks each greedy
addition by the worst point's axis instead of the mean, and
`refine=True` follows the greedy pass with single-beacon
relocations, each beacon trying every unused candidate spot
while a move improves the objective. Measured on the default
ward, the objective alone only reaches a 10.68 m worst point
(mean 4.40 m) — still thin, because the first two beacons are
placed by spread and no placed beacon moves — while worst +
refine reaches 8.82 m worst at a 4.88 m mean and validates ok,
still well under the corners' mean though not their worst
point. Refining the mean instead is the cautionary tale: mean
3.70 m, worst 15.41 m. Six advised beacons still beat every
four-beacon layout on both measures (2.78 m mean, 7.20 m worst
greedy; 2.95 m / 3.84 m worst + refine, at about 16 s of
relocation scans against under a second greedy), so adding
beacons remains the stronger lever — rearranging four is now
at least possible. The knobs are on the CLI too (v0.118.0),
and the room size joined them in v0.119.0 — each dimension
defaults independently to the ward's, so `--room-width 10`
alone advises for a 10 x 12 m room:

```bash
python3 -m beacon.cli --placement
python3 -m beacon.cli --placement --objective worst --refine
python3 -m beacon.cli --placement --placement-beacons 6
python3 -m beacon.cli --placement --room-width 10 --room-height 8
python3 -m beacon.cli --placement --noise 4
```

The noise knob joined them in v0.121.0: `--noise` sets the
assumed RSSI noise the scores are quoted at (default 2.0 dB).
Before that the placement path silently ignored it, so
`--noise 4` printed the 2 dB scores. The ellipse scales
linearly with the noise and the advised spots do not move,
since every candidate layout scales together — measured on
the default ward, four beacons, mean greedy: 2.15 m mean /
5.58 m worst at 1 dB, 4.30 / 11.16 at 2 dB, 8.60 / 22.33 at
4 dB, same four spots throughout (worst + refine likewise:
2.44 / 4.41 at 1 dB, 9.76 / 17.63 at 4 dB). So the knob
changes what a layout promises, not where the beacons go;
the header prints the noise (`noise 4 dB`) and
`PlacementAdvice.sigma_rssi_db` carries it, so a quoted score
keeps its assumption. A noise that is not positive and finite
is rejected — at zero the ellipse is undefined everywhere,
which used to be misreported as a degenerate layout.
Since v0.134.0 the whole placement input is validated first:
real beacons with unique ids, an int beacon count, positive
finite room/spacings/sigma, a room that fits both grids'
margins, and a bool `refine` — a duplicated beacon no longer
votes twice in every ellipse, and a hand-built `LayoutScore`
or `PlacementAdvice` must be one a layout could have
produced (no nan mean, no worst below the mean, advised
spots P1..Pn inside the room).

It prints each advised spot plus both score measures — mean
and worst 95% semi-major axis, with the worst point's
coordinates — so refining the mean cannot hide its 15.41 m
worst point behind the 3.70 m mean. Room size is the dominant
term, ahead of the objective: four beacons advise to a 2.29 m
mean / 4.80 m worst in a 10 x 8 m room (worst + refine:
2.20 m / 2.85 m), the default ward's 4.30 m / 11.16 m, and
6.74 m / 37.06 m in a 30 x 20 m hall — where even six beacons
only reach 4.38 m / 12.48 m, still over the validator's 10 m
worst-point limit, so a hall that size needs more beacons, not
better placement of four. A dimension that is not positive and
finite is rejected rather than gridded forever. Adding a beacon can only add
information to the least-squares system, so the mean uncertainty
never gets worse as beacons are added. The advice assumes the
log-distance model with the beacons' own exponents and the
stated RSSI noise (2.0 dB by default), and it knows nothing
about walls, metal beds, or dead zones in the real ward — treat
the suggested spots as a starting point, then survey and
calibrate.

## Live tracking

Everything above answers one-shot questions: one observation set,
one position. A ward dashboard needs the opposite — a device that
keeps reporting, and a position that keeps updating as readings
arrive. `LiveTracker` wraps a `PositioningEngine` and turns the
observation stream into a live track:

```python
from beacon import Beacon, LiveTracker, PositioningEngine

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
tracker = LiveTracker(PositioningEngine(beacons))
live = tracker.feed({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}, t=0.0)
# live.x, live.y, live.floor, live.floor_confidence,
# live.uncertainty (the 95% ellipse), live.heard
```

Readings merge across beacons, so a scan that only hears two
beacons still updates the track from the beacons heard a moment
ago — BLE scans rarely hear every beacon on every scan. A reading
older than `stale_after` seconds (5 s by default) ages out of the
merged set, so a beacon that has gone quiet stops anchoring the
track to where the device was when it was last heard. When fewer
than three fresh beacons remain, `feed` returns `None` instead of
a made-up position, and the last good position stays available as
`tracker.last_position` until a fresh reading revives the track.
Unknown beacon ids are ignored rather than failing the stream,
and timestamps must not go backwards — a replayed or misordered
scan is rejected. Since v0.129.0 the reading is validated whole
before any of it lands: `t` and every known beacon's RSSI must
be finite numbers (a bool is not a reading, a string is not
coerced), battery levels must be finite fractions in [0, 1],
and a rejected reading raises `ValueError` and changes
nothing — no timestamp advance, no stored battery, no device
created on the multi-device tracker, no observation recorded
on the drift monitor — so it can be corrected and fed again
instead of poisoning the track or being fed twice. The ellipse comes from the same beacon subset
the engine localised on (the winning floor's beacons, or every
heard beacon when fewer than three were heard there), and is
`None` on the rare step whose geometry is degenerate.

The stream format is JSON lines, one reading per line — the shape
a BLE scanner would emit:

```sh
python3 -m beacon.tracking < examples/live-stream.jsonl
```

Each input line produces one output line with the live position
attached (`"position": null` on a reading too thin to locate, with
the fresh beacons listed either way so a dashboard can see the
track starving). `examples/live-stream.jsonl` is twelve readings
from a simulated walk in which beacon D dies after step 7, so the
last four lines arrive without it. `python3 -m beacon.tracking
--demo` runs a full simulated walk through the tracker instead,
with no scanner and no input file.

Measured behaviour (simulator, 2 dB RSSI noise, default ward walk,
seed 7): the live track's mean error is 2.16 m over the 40-step
walk, the same as the one-shot engine's — the tracker adds no
error of its own. With beacon D dropping out at step 20 the mean
error is 2.43 m and the track keeps emitting on three beacons; the
ellipse widens as the geometry thins (mean semi-major axis 6.32 m
with four beacons, 7.42 m after D drops).

## Beacon-failure fallback

Stale readings already age out of the merged set, so a beacon
that goes quiet stops anchoring the track — but nothing said so.
A dashboard watching the track could see it drop from four
beacons to three and not know whether a beacon died, was
shielded, or was simply never installed. `LiveTracker` now
names the fallback: a beacon heard before, then unheard for
longer than `dark_after` (10 s by default), counts as dark, and
the live position carries it as an `ExcludedBeacon` — the beacon
id and the reason, e.g. `"no reading for 12.0s (dark after
10.0s)"`:

```python
from beacon import Beacon, LiveTracker, PositioningEngine

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
tracker = LiveTracker(PositioningEngine(beacons))
tracker.feed({"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}, t=0.0)
# ... D goes quiet; eleven seconds after its last reading:
live = tracker.feed({"A": -62.1, "B": -71.4, "C": -68.0}, t=11.0)
# live.heard == ("A", "B", "C")
# live.excluded == (ExcludedBeacon(id="D",
#     reason="no reading for 11.0s (dark after 10.0s)"),)
tracker.excluded   # the same list, without a position in hand
```

The dark window is longer than the stale window (`dark_after`
must be at least `stale_after`, 5 s by default), so a beacon is
only called dark once it has already aged out of the estimate —
the two windows never disagree about whether a beacon is in the
position. A beacon never heard is not excluded: there is no
fallback to record for a beacon that was never part of the track.
A beacon heard again is not trusted back at once: it must be
heard on `readmit_after` consecutive readings (3 by default)
before it rejoins the estimate, so a beacon flickering at the
edge of range — heard once, missed, heard again — cannot flap
in and out of the solve. While it is coming back the exclusion
stays on the position with the reason counting its progress
(`"heard again, 1 of 3 fresh readings to re-admit"`), and a
missed reading resets the count to zero; `readmit_after=1`
restores the old single-reading re-admission. The exclusion
travels with the position into its JSON form and into the stream
output (`python -m beacon.tracking`), including on a line whose
position is null, so a dashboard sees why a track is running
thin. `--dark-after` and `--readmit-after` tune the windows from
the command line.

Measured behaviour (simulator, 2 dB RSSI noise, default ward
walk, seed 7, beacon D dying at step 20): D is first recorded
excluded at step 30, eleven seconds after its last reading; the
track keeps emitting on three beacons with coverage 1.0 and a
mean error of 2.43 m — the same as before the fallback was
recorded — and the degradation shows up where it should, in the
uncertainty: the ellipse's semi-major axis widens from 7.65 m
just before D drops to 8.68 m after it is excluded.

## Live track accuracy report

The README's accuracy numbers above were measured by hand, once.
A ward that re-runs its walks — after moving a beacon, after a
recalibration, after a firmware change — needs the same verdict in
code, on every walk. `evaluate_live_track` scores a recorded
track against ground truth, step by step:

```python
from beacon import LiveTracker, PositioningEngine, evaluate_live_track
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
steps = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                      noise_db=2.0, seed=7)
tracker = LiveTracker(PositioningEngine(beacons))
positions = [tracker.feed(step["rssi"], float(i))
             for i, step in enumerate(steps)]
report = evaluate_live_track(positions, [step["true"] for step in steps])
# report.mean_error_m, report.median_error_m, report.p90_error_m,
# report.max_error_m, report.coverage, report.floor_accuracy
report.to_dict()   # JSON-friendly, for dashboards and regression logs
```

The report is a `TrackReport`: how many steps were scored, how
many produced a position, and `coverage` — the located share —
so a track starved by dead beacons shows up as low coverage
rather than silently short. The error figures (mean, median,
90th percentile, worst step) are computed over the located steps
only. Ground truth is one `(x, y)` per step, or `(x, y, floor)`
on a multi-floor walk, in which case `floor_accuracy` is the
share of located steps whose floor was right (it is `None` when
the truth carries no floors). A walk with no located step at all
raises instead of reporting zeroes — with nothing located there
is no error to summarise, and a report of zeroes would hide the
failure. Length mismatches, mixed two- and three-tuple truth, and
empty walks raise the same way.

Measured behaviour (simulator, 2 dB RSSI noise, default ward walk,
seed 7): mean error 2.16 m, median 2.08 m, 90th percentile
4.14 m, worst step 6.70 m, coverage 1.0. With beacon D dropping
out at step 20 the coverage stays 1.0 — three beacons still
locate — and the dropout shows up in the error instead (mean
2.43 m, worst step 7.63 m). On the two-floor walk the floor
accuracy is 1.0 with a mean error of 2.53 m. Even a noiseless
walk is not exact through the live tracker: the Kalman filter
lags the walk around the corners, so the mean error is 0.31 m
and the worst step 1.02 m.

## Live track export

A live track is only useful while the dashboard is watching it.
A ward that wants the track afterwards — to replay a shift, to
audit where a device went, to feed a dashboard that was not
running at the time — needs the track as a file. `track_rows`
turns a recorded track into one row per located position, and
`export_track_json` / `export_track_csv` save it:

```python
from beacon import LiveTracker, PositioningEngine, export_track_csv
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
steps = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                      noise_db=2.0, seed=7)
tracker = LiveTracker(PositioningEngine(beacons))
positions = [tracker.feed(step["rssi"], float(i))
             for i, step in enumerate(steps)]
export_track_csv(positions, "ward-a-track.csv")
```

Each row carries the timestamp, the (x, y) in metres, the floor
and its confidence, the 95% confidence ellipse (semi-major,
semi-minor, angle — empty when the step's geometry was
degenerate), the beacons the estimate was built from, the
beacons excluded as dark with their reasons, the battery level
reported for each beacon at that step, and the track's
overall coverage — the located share of the walk, the same on
every row. When the track was recorded with a deployment plan
(`--forecast` on the CLI), each row also carries the planner's
forecast flags — one per beacon, the soonest milestone with its
hours remaining — and the plain-language alerts for the beacons
due inside the forecast window, so the exported track warns
about a beacon about to start lying without the plan alongside
it; a track recorded without a plan exports empty flags and
alerts. When the track was recorded with a drift monitor
(`--drift` on the CLI), each row also carries the drift alarms
— the beacons alarming at that step, each with its rolling mean
RSSI residual in dB and how many readings are in its window —
and the plain-language alert per alarming beacon, so the
exported track warns about a beacon going bad mid-shift without
the monitor alongside it; a track recorded without a monitor
exports empty alarms and alerts. The alarms say only what the
monitor establishes: the monitor's reference is the track's own
estimate, not ground truth, so a beacon 8 dB too quiet can
alarm on the wrong beacon — the export carries the alarms as
recorded, without claiming a ground-truth attribution. Steps
that produced no position are not rows, since
there is no position to write, but they are counted in the
coverage, so a starved track never pretends it was complete;
the JSON file's header carries the step counts and the coverage
too. Both formats round-trip: `load_track_json` /
`load_track_csv` read back exactly the rows `track_rows`
produced, so an export can be verified by loading it again.
`examples/live-track-export.json` and
`examples/live-track-export.csv` are the default demo walk
exported both ways. The CLI saves the track the same way:

```sh
python3 -m beacon.tracking --demo --export-csv ward-a-track.csv
python3 -m beacon.tracking < readings.jsonl --export-json track.json
```

Measured behaviour (simulator, 2 dB RSSI noise, default ward
walk, seed 7): the demo export is 40 rows over 40 steps,
coverage 1.0, and the JSON and CSV exports load back to
identical rows. With beacon D dying at step 20 the rows from
step 30 run on three beacons and record D excluded with its
reason, while the coverage stays 1.0.
Since v0.137.0 the export and the loaders validate the whole
input before any row or file is produced: real positions with
finite coordinates, an int floor, confidence and battery in
range, unique beacons used and excluded (never both),
forecast, drift and re-walk state that agrees with itself,
one coverage and non-decreasing timestamps per device, a
JSON header whose steps, located count and coverage agree
with its rows, and smoothing knobs checked even when the
chosen method ignores them. A rejected export leaves any
existing output file untouched, legacy files missing newer
keys or columns still load with those fields empty, and the
demo exports above load back to identical rows.

## Ward-map overlay

An exported track is a table; a ward dashboard wants a picture.
`render_map_overlay` plots the track on the ward plan as a
self-contained SVG — no dependencies, no JavaScript, openable in
a browser or embeddable in a dashboard:

```python
from beacon import load_track_json, render_map_overlay
from beacon.cli import default_beacons

rows = load_track_json("ward-a-track.json")
svg = render_map_overlay(rows, default_beacons())
open("ward-a-track.svg", "w").write(svg)
```

The SVG draws the ward outline with a 5 m grid, the beacons as
labelled diamonds at their known positions, the track as a path
through the located points with S (start) and E (end) markers,
and one 95% confidence ellipse per point — coloured by how wide
it is (green tight, semi-major ≤ 2 m; amber loose, ≤ 5 m; red
very loose, above 5 m; grey where the geometry was degenerate
and the point has no ellipse), with a legend explaining the
colours. The header carries the floor, the point count and the
coverage, so a thin track shows up as thin. A multi-floor track
plots one floor only — the most common floor in the track by
default, or the floor named with `floor=` — so two floors never
land on top of each other. The CLI renders it directly:

```sh
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track.svg
python3 -m beacon.cli --map-overlay ward-a-track.csv --map-floor 1
```

Measured behaviour: the default demo export
(`examples/live-track-export.json`, 40 rows, coverage 1.0)
renders 40 track points, 40 ellipses, all four beacons, and the
same SVG from the CSV export — JSON and CSV are the same track.
Since v0.135.0 the overlay validates its whole input before
any SVG is built: unique real beacons, positive finite ward
dimensions, spacing and sigma (checked even with both heatmaps
off), bool `heatmap`/`planner`/`drift`, an int `floor`, a
string `title`, and every row — the raw track's and the
smoothed rows', on every floor, not just the plotted one — on
the fields the overlay reads (finite position and timestamp,
int floor, coverage in (0, 1] and one located share per
device, timestamps that do not go backwards within a device,
sane ellipses, well-formed drift alarms naming beacons on the
map). A rejected `write_map_overlay` leaves any existing
output file untouched.

## Coverage heatmap

The overlay above shows where a device *went*; it says nothing
about where a device *could* be located well. The heatmap fills
that gap: `coverage_heatmap` grids the ward (2 m cells, 1 m off
the walls) and scores each cell with the 95% ellipse semi-major
axis the beacon layout would give there — the same uncertainty
model behind the placement advisor and the overlay's per-point
ellipses, so the heatmap and the track agree about where the
ward is thin. `render_map_overlay(..., heatmap=True)` shades
each cell in the same confidence colours as the ellipses (green
tight, amber loose, red very loose), under the track, and adds
a summary line to the legend — mean and worst semi-major axis
over the cells, and where the worst cell is. Degenerate cells
are left unshaded rather than coloured as if they were covered.
The CLI renders it directly:

```sh
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track.svg --map-heatmap
python3 -m beacon.cli --map-overlay ward-a-track.json --map-heatmap --noise 4
```

Measured behaviour: on the default four-corner layout the
heatmap is 60 cells with a mean 95% semi-major axis of 6.26 m
and a worst cell of 7.78 m at (9, 1) m — the corners cover the
ward thinly everywhere, which is exactly what the placement
advisor's advised layout (mean 4.30 m) improves on. The heatmap
is a layout verdict, not a track verdict: it depends only on
the beacons, so it is the same for every track on that ward.

The noise knob reached this path in v0.123.0 (`--noise`,
default 2.0 dB) — the same gap v0.121.0 closed for
`--placement` and v0.122.0 for `--validate-layout`. Before
that `--map-heatmap` silently ignored it on the overlay and
the replay alike: `--noise 1` and `--noise 4` rendered the
identical 2 dB heatmap and `nan` exited 0. The cells scale
linearly with the noise and the worst cell does not move —
mean / worst 3.13 / 3.89 m at 1 dB, 6.26 / 7.78 m at 2 dB,
12.53 / 15.56 m at 4 dB, worst at (9, 1) m throughout — so
the knob changes what the layout promises, not where it is
thinnest. The legend prints the noise and
`HeatmapSummary.sigma_rssi_db` carries it, so a quoted
heatmap keeps its assumption. A noise that is not positive
and finite is rejected (exit 2) instead of shading a ward of
degenerate cells, which is what the library reported before.
Without `--map-heatmap` the noise has nothing to act on — the
per-point ellipses come from the export — so since v0.125.0 a
non-default `--noise` there is rejected (exit 2, suggesting
`--map-heatmap`) instead of rendering the identical SVG at
every sigma, `nan` included, as it did before.
Since v0.135.0 the heatmap validates its whole input first:
a bool sigma, a duplicated beacon id or a string `beacons`
used to make every cell's ellipse raise, and the
degenerate-geometry handler reported a ward of degenerate
cells instead of a caller error — all now raise `ValueError`
before any cell is scored, as do a duplicated grid point in
`heatmap_summary` and a hand-built cell or summary no heatmap
could have produced (nan axis, worst below the mean). The
only `None` cells left are genuinely degenerate geometry.

## Live track replay

The static overlay shows where a device went; a replay shows
when it was where. `render_track_replay` turns an exported
live track into a self-contained animated SVG — no JavaScript,
just SMIL, so it plays in a browser or a dashboard embed as-is:

```python
from beacon import load_track_json, render_track_replay
from beacon.cli import default_beacons

rows = load_track_json("ward-a-track.json")
svg = render_track_replay(rows, default_beacons())
open("ward-a-track-replay.svg", "w").write(svg)
```

A dot glides along the track on the track's own key times (the
dot's `cx` / `cy` animate through the projected positions), the
trail draws itself behind it (a polyline whose
`stroke-dashoffset` animates from its full length to zero), the
95% confidence ellipse for the current step appears with the
dot — coloured by the same confidence bands as the static
overlay, and absent where the step's geometry was degenerate —
and a timestamp label steps through the track's own timestamps,
so a pause between readings shows up as a pause in the replay.
Each frame is on screen from the midpoint with the previous
frame to the midpoint with the next, so the ellipse and the
label switch while the dot is gliding between positions. The
replay loops by default (`loop=False` plays it once), at
`seconds_per_step` per step (1 s by default), and it plots one
floor only — the most common floor by default, or the floor
named with `floor=` — with the same optional coverage heatmap
as the static overlay, and with `--map-drift` the same drift
alarm marking as the static overlay: a red ring and a red "!"
badge on every beacon still alarming at the end of the track.
The CLI renders it directly:

```sh
python3 -m beacon.cli --map-overlay ward-a-track.json --map-output ward-a-track-replay.svg --map-replay
python3 -m beacon.cli --map-overlay ward-a-track.json --map-replay --replay-step-seconds 0.5
python3 -m beacon.cli --map-overlay ward-a-track.json --map-replay --map-drift
```

Measured behaviour: the default demo export
(`examples/live-track-export.json`, 40 rows, t = 0–39 s) replays
as 40 frames in 39 s at the default 1 s per step, with 40
ellipses and 40 timestamp labels, and the same SVG from the CSV
export — JSON and CSV are the same track.
`examples/live-track-replay.svg` is that replay, ready to open
in a browser.
Since v0.136.0 the replay validates its whole input before
any frame is built: unique real beacons, positive finite ward
dimensions, spacing, sigma and `seconds_per_step` (checked
even with the heatmap off), bool `loop`/`heatmap`/`drift`/
`forecast`, an int `floor`, a string `title`, and every row —
the raw track's and the smoothed rows', on every floor — on
the fields the replay reads, forecast flags and alerts
included (unique beacons on the map, a known milestone and
status, hours from now with inf only for `never`, one alert
per beacon naming a flag on the row). A rejected
`write_track_replay` leaves any existing output file
untouched, and the demo replay above is byte-identical.

## Multi-device tracking

A ward has more than one tracked device — a patient tag, a
nurse's badge, a pump on a trolley — and one `LiveTracker`
tracks one device: its Kalman filter state, its floor vote,
and its dark-beacon bookkeeping all belong to that device's
track. Feeding two devices through one tracker would smear
them into a single position somewhere between them.
`MultiDeviceTracker` keeps one `LiveTracker` per device id,
each with its own `PositioningEngine`, over the same shared
beacon layout, and routes each reading to the right track:

```python
from beacon import Beacon, MultiDeviceTracker

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
tracker = MultiDeviceTracker(beacons)
tag1 = tracker.feed("tag-1", {"A": -62.1, "B": -71.4,
                              "C": -68.0, "D": -59.8}, t=0.0)
tag2 = tracker.feed("tag-2", {"A": -70.0, "B": -65.0,
                              "C": -60.0, "D": -72.0}, t=0.0)
# tag1.x, tag1.y — tag-1's position; tag2.x, tag2.y — tag-2's
tracker.positions()   # {"tag-1": ..., "tag-2": ...} — the
                      # dashboard snapshot of every device
```

Devices are created lazily, on their first reading, so a
deployment never has to declare its tags up front — a new tag
showing up mid-shift just starts tracking. Each device's clock
is its own: timestamps only have to be non-decreasing *per
device*, so readings from different devices can interleave in
any order, and one device going quiet never stalls another's
track — the quiet device's last position just stays where it
was. A device that hears too few beacons returns `None` for
that reading while the other devices keep locating, and it is
left out of `positions()` rather than reported with a made-up
position. `reset(device_id)` forgets one device's track (a tag
handed to a new patient starts fresh) and `remove(device_id)`
drops the device entirely. The stream format is the same JSON
lines as single-device tracking, with the device attached:

```sh
python3 -m beacon.multi_device < readings.jsonl
python3 -m beacon.multi_device --demo   # two simulated walks,
                                        # one forward, one in reverse
```

Each input line produces one output line with the device and
its live position attached (`"position": null` on a reading
too thin to locate). The tracker windows (`--stale-after`,
`--dark-after`, `--readmit-after`, `--sigma-rssi`) are shared
by every device's tracker. One honest limitation: every
device shares one beacon layout, so a tag that walks into a
part of the building the layout does not cover is located
badly, not handed off to a different layout — and estimates
are not clamped to the room, so a filtered position can sit
just outside the ward's walls.

Measured behaviour (simulator, 2 dB RSSI noise, default ward
walk, one device forward and one in reverse): the forward
device's mean error is 2.16 m (the same as the single-device
track on that walk — sharing the tracker adds no error of its
own), the reverse device's is 1.72 m, and the two tracks stay
9.43 m apart on average, so they are genuinely two tracks
rather than one smeared position.

## Per-floor layout validation

The engine localises within one floor's 2D plane, so each floor
needs its own beacons — three at least, spread out enough that
the geometry pins a device down. A floor that fails that test
does not fail loudly today: with fewer than three beacons heard
on the winning floor the engine falls back to beacons from other
floors, whose cross-floor distances are inflated by the slab
attenuation, so positions on that floor degrade silently. A
floor whose beacons are clustered on one wall is just as quiet
about it — the estimates still come out, only with a very wide
confidence ellipse in the thin corners. `validate_floor_layouts`
scores every floor before deployment, with the same 95%
confidence-ellipse model as the placement advisor, and reports a
verdict per floor:

```python
from beacon import Beacon, validate_floor_layouts

beacons = [Beacon("A", 0, 0, floor=0), Beacon("B", 20, 0, floor=0),
           Beacon("C", 20, 12, floor=0), Beacon("D", 0, 12, floor=0),
           Beacon("E", 0, 0, floor=1), Beacon("F", 20, 0, floor=1)]
validation = validate_floor_layouts(beacons, 20.0, 12.0)
validation.ok   # False — floor 1 has only two beacons
validation.by_floor(1).status   # "cannot_triangulate"
validation.warnings()
# ["floor 1 has only 2 beacons — the engine needs 3 to
#  triangulate, so it falls back to beacons on other floors,
#  whose cross-floor distances are inflated by the slab
#  attenuation"]
```

Each verdict is a `FloorLayoutVerdict`: the floor, how many
beacons it carries, a status — `ok`, `thin` (it triangulates,
but the worst point in the room is looser than the limit), or
`cannot_triangulate` (fewer than three beacons, or a geometry —
collinear or coincident beacons — under which no test point
gives a defined uncertainty) — the floor's `LayoutScore`, or
`None` when it cannot triangulate, and the plain-language
warnings behind the status. A floor with no beacons at all
never appears as a verdict: only floors that carry beacons are
validated, so a missing floor is a deployment gap, not a
verdict. The worst-error limit is 10 m by default
(`max_worst_semi_major`), and the test grid uses the placement
advisor's 0.5 m margin, so a beacon never lands exactly on a
test point and is never reported as a coverage hole for merely
coinciding with the grid. The CLI validates the default layout:

```sh
python3 -m beacon.cli --validate-layout
# layout validation: noise 2 dB
# floor 0: ok (4 beacons, mean 95% error 6.30 m, worst 8.32 m)
python3 -m beacon.cli --validate-layout --noise 4
# layout validation: noise 4 dB
# floor 0: thin (4 beacons, mean 95% error 12.59 m, worst 16.65 m)
#   warning: floor 0's worst 95% error is 16.65 m at (0.5, 2.5) m,
#   above the 10.0 m limit — add a beacon or move one toward that corner
# (exits 1)
```

The noise knob reached this path in v0.122.0 (`--noise`,
default 2.0 dB) — the same gap v0.121.0 closed for
`--placement`. Before that `--validate-layout` silently
ignored it: every noise, `inf` and `nan` included, printed
the 2 dB verdict and exited 0. The ellipse scales linearly
with the noise, so the verdict itself flips — the default
four corners read mean 3.15 m / worst 4.16 m and `ok` at
1 dB, 6.30 / 8.32 and `ok` at 2 dB, still `ok` at 2.4 dB
(7.56 / 9.99), then `thin` at 2.5 dB (7.87 / 10.41, over
the 10 m limit) and 12.59 / 16.65 at 4 dB. The header
prints the noise and `LayoutValidation.sigma_rssi_db`
carries it, so a quoted verdict keeps its assumption. A
noise that is not positive and finite is rejected (exit 2)
instead of misreported as `cannot_triangulate` blaming
collinear beacons, which is what the library did with a bad
sigma before this version.
Since v0.134.0 the whole validation input is checked before
any floor is scored: a nan `max_worst_semi_major` used to
validate every floor `ok` and an inf one never called a
floor thin, a bool limit read as 1 m, duplicated beacon ids
counted one beacon twice, and a bad room, spacing or margin
was caught per floor and reported as `cannot_triangulate`
— all now raise `ValueError`, including on a floor too thin
to score, so the only `cannot_triangulate` left is a
genuinely thin floor. Hand-built verdicts must agree with
their score and warnings, and an empty `LayoutValidation`
no longer reads `ok`.

The check carries the same honest limits as the placement
advisor: it assumes the log-distance path-loss model with the
beacons' own exponents and the stated RSSI noise, and it knows
nothing about walls, metal beds, or dead zones in the real ward
— a floor that validates `ok` still needs a walked survey and
calibration before the numbers are trusted.

Measured behaviour: the default four-corner layout validates
`ok` on the 20 x 12 m ward (mean 6.30 m, worst 8.32 m), and a
two-floor building with four beacons downstairs and two upstairs
validates `ok` downstairs and `cannot_triangulate` upstairs. The
placement advisor's mean-optimal layout validates `thin` — its
worst 95% error is 11.16 m at its far corner, above the 10 m
limit, which is the same trade the advisor's own notes describe
(it trades the worst point for the mean); raising the limit to
12 m accepts it. Three beacons mounted at the same spot validate
`cannot_triangulate`, and three beacons on one line validate
`thin` with test points on the line reported as undefined.

## Battery degradation

A beacon does not die all at once. As its cell drains, its
transmit power sags — the signal gets weaker — and the readings
get noisier, until the cell can no longer power the radio and
the beacon goes dark. That slow decline poisons positioning
long before the beacon disappears: the engine trusts the
path-loss model, so a beacon reading weaker than its calibration
says looks farther away than it is, and the estimate is pulled
towards it. `BatteryModel` describes one beacon's decline — a
linear drain (`drain_rate_per_hour`, a fraction of a full charge
per hour), a loss that grows with the square of the charge used
(up to `max_rssi_loss_db`, 6 dB by default, so the beacon looks
about twice as far away on an empty cell) and extra RSSI noise
that grows linearly with the charge used (up to
`max_extra_noise_db`, 3 dB by default), and a `cutoff` (0.05 by
default) below which the beacon goes dark:

```python
from beacon import BatteryModel
from beacon.simulate import rectangular_walk, simulate_walk

model = BatteryModel(drain_rate_per_hour=1.2)   # ~50 minutes left
steps = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                      noise_db=2.0, seed=7, batteries={"D": model},
                      step_seconds=120.0)
# steps[0]["battery"]["D"] == 1.0; D is unheard from step 24,
# when its level crosses the 0.05 cutoff
```

`batteries` is one model for every beacon, or a dict of models
by beacon id — a beacon with no model runs on a fresh cell and
never degrades — and it works the same way in
`simulate_multifloor_walk`. Each step carries `"battery":
{id: level}`, so the walk's battery state can be fed straight
into the tracker: `LiveTracker.feed(rssi, t,
battery=step["battery"])` attaches the levels to the live
position (`LivePosition.battery`), and a beacon that goes dark
with an exhausted level is excluded with the battery named as
the cause — `"battery exhausted at 0.04 — no reading for 120.0s
(dark after 10.0s)"` — instead of only the silence, so a
dashboard can tell a beacon that died from a drained cell from
one that was shielded or unplugged. The battery rides into the
exported track rows too (`track_rows`, JSON and CSV — files
written before v0.25.0 load back with an empty battery dict),
and the tracking demo drains beacon D on request:

```sh
python3 -m beacon.tracking --demo --battery-drain-per-hour 150
```

The demo walk is 40 seconds, so the drain rate is a
time-compression knob — 150 per hour drains D from full to its
cutoff in about 23 seconds of it.

Measured behaviour (simulator, 2 dB RSSI noise, default ward
walk, seed 7, beacon D draining at 1.2 per hour over 120 s
steps): the live track's mean error is 5.09 m against 2.16 m
with D healthy, and the coverage stays 1.0 — the track never
stops locating. The error grows while D is dying, not after it
is dead: steps 0–5 (D healthy) average 2.19 m, steps 12–19 (D
at 0.52 down to 0.24) average 13.66 m, and once D goes dark at
step 24 the three-beacon track recovers to 3.36 m over the rest
of the walk. Across seeds 1, 2, 3, 7, 11 the degraded mean is
4.51, 4.85, 47.70, 5.09 and 3.24 m against a healthy 1.97,
2.57, 2.63, 2.16 and 1.83 m — seed 3 is the warning: while D is
nearly dead but still heard, the estimate diverges to about
280 m, the same distance-inversion explosion a wrong path-loss
model causes, so a dying beacon is worse for the track than a
dead one, and the drift alarm is the tool that catches it
before the battery does.

## Measured accuracy (simulator, not the real world)

Default ward walk, 2 dB RSSI noise: mean error about 2.2 m (1.8-2.6 m
across seeds) with the Kalman filter, which became the default in
v0.5.0; the moving average it replaced gave 2.3-3.0 m on the same
walks (seed 1: 1.97 m vs 2.77 m; seed 2: 2.57 m vs 2.96 m; seed 3:
2.63 m vs 2.69 m; seed 7: 2.16 m vs 2.73 m; seed 11: 1.83 m vs
2.30 m). The test suite asserts mean error under 4.0 m on a fixed
seed as a regression guard, and under 4.0 m on every seed 1, 2, 3, 7,
11 for the default engine. Real hardware will be worse until
calibrated.

Calibration matters more than the filter: in a ward whose true
constants are `n = 3.0` and `rssi_at_1m = -65 dBm`, the default
assumptions (`n = 2.0`, `-59 dBm`) give a mean error of about
5.7×10⁷ m — the distance inversion explodes and trilateration
diverges, so the uncalibrated engine is unusable there. Calibrating
from one noiseless survey walk recovers the true constants exactly
and brings mean error back to 2.2–2.5 m across seeds 1, 2, 3, 7, 11
(seed 7: 2.46 m mean, 2.37 m median).

## Roadmap

- Kalman filter in place of the moving average — done: the
  filter is implemented (v0.3.0), the multi-seed accuracy
  comparison is done (Kalman beats the moving average on seeds 1,
  2, 3, 7, 11, v0.4.0), trilateration refines from several seed
  points keeping the lowest residual, and the Kalman filter is now
  the default, with the moving average kept as an opt-out
  (`filter="moving_average"`, v0.5.0)
- Fingerprinting mode (RSSI vectors per room/zone) — done:
  `FingerprintMap` with a surveyed radio map, k-NN `locate()` with
  inverse-distance-weighted centroid (`k=3` default, `k=1` returns
  the best cell), `grid_points` survey grids, repeated samples
  averaged per cell, unheard beacons left out of the comparison
  (v0.6.0); noisy-survey mean error ~2.1 m, comparable to
  trilateration, with no path-loss model involved. The k knob
  reached the CLI in v0.120.0 (`--fingerprint` with
  `--fingerprint-k K`, default 3; the walk is seeded
  `seed + 1000` so its noise is independent of the survey's,
  which a shared seed flatters — k=3 reads 1.88 m instead of
  2.13 m over seeds 1, 2, 3, 7, 11 at 2 dB; k=1 costs
  2.61 m, k=5 is the measured optimum at 2.01 m, and a k
  past the 60-cell map caps at the map size).
- Multi-floor support (beacon z coordinate, floor detection) —
  done: `Beacon.floor`, a `1 / distance` floor vote with a
  confidence score, `estimate_with_floor` returning a `Position`
  with the floor attached, 0.6-confidence hysteresis against floor
  flicker, a filter reset on floor change, a fallback to all heard
  beacons when fewer than three are heard on the winning floor, and
  a multi-floor simulator (3 m floor height, 15 dB slab
  attenuation) with a two-floor walk fixture (v0.7.0); floor
  classification 100% on seeds 1, 2, 3, 7, 11, within-floor mean
  error 2.1–2.4 m, comparable to single-floor mode.
- Multi-floor fingerprinting (radio map per floor) — done:
  `MultiFloorFingerprintMap` with one `FingerprintMap` per floor,
  `classify_floor` matching the live RSSI vector against every
  floor's map (the floor whose map holds the nearest fingerprint
  wins), `locate_with_floor` returning a `Position` with the floor
  and its confidence, and `build_multifloor_fingerprint_map`
  building the per-floor maps from a multi-floor survey (v0.8.0);
  floor classification 100% on seeds 1, 2, 3, 7, 11, within-floor
  mean error 1.95–2.38 m, comparable to single-floor
  fingerprinting's 1.83–2.30 m, with no path-loss model involved.
- Beacon health / outlier detection (dead or drifting beacons) —
  done: `assess_beacon_health` checks each beacon against a walked
  survey and reports `ok`, `drifting` (mean RSSI residual beyond
  the 5 dB threshold), or `dead` (never heard), and
  `healthy_beacons` builds the engine from the `ok` beacons only
  (v0.9.0); excluding a beacon whose transmit power rose 15 dB
  brings a noiseless estimate from 5.6 m off back to 0 m.
- Trajectory smoothing (replay a recorded walk with the future
  known) — done: `PositioningEngine.smooth_walk` runs a walk
  through the Kalman filter and then the Rauch-Tung-Striebel
  backward recursion over the recorded forward pass, revising each
  past position with the observations that came after it, and
  `KalmanFilter.smooth()` exposes the recursion directly (v0.10.0);
  mean error falls on every seed 1, 2, 3, 7, 11 (1.97→1.31 m,
  2.57→1.71 m, 2.63→1.83 m, 2.16→1.48 m, 1.83→1.18 m), and a
  stationary device's jitter drops from 5.32 m to 3.15 m. A walk
  that changes floor is rejected (split it per floor), and the
  moving-average opt-out raises, since it keeps no forward-pass
  history to smooth over.
- Survey export/import (share a walked survey across runs) —
  done: `Survey` bundles the beacons (positions plus fitted
  calibration), the walked steps, and the built radio map into one
  JSON file (`save`/`load`, `to_dict`/`from_dict`), and the round
  trip is lossless — the map keeps its per-cell sums and sample
  counts, so samples added after an import average with the
  original weights, and the imported map locates identically to
  the original (v0.11.0); a map-less survey rebuilds its map from
  the steps on demand, a map-only survey still locates, and
  multi-floor surveys round-trip one map per floor.
- Calibration drift alarm (catch a beacon going bad while the
  ward is running) — done: `DriftMonitor` watches the live
  observation stream, keeps a rolling window of RSSI residuals
  per beacon (window 20, 5 dB threshold, 5 readings before it
  can alarm), and raises a `DriftAlarm` when a beacon's rolling
  mean residual crosses the threshold, clearing it on its own
  when the beacon recovers (v0.12.0); a healthy walk raises no
  alarms, a beacon 12 dB too loud alarms at about +12 dB while
  the others stay silent, and a short drift that leaves the
  window stops alarming by itself.
- Position uncertainty (confidence ellipse per estimate) —
  done: `estimate_uncertainty` derives a 95% confidence ellipse
  from the trilateration's weighted least-squares covariance,
  with per-beacon distance noise propagated from the RSSI noise
  through the log-distance model, and
  `PositioningEngine.estimate_with_uncertainty` returns the raw
  estimate with its ellipse attached (v0.13.0); the true
  position lands inside the ellipse in 90–95% of trials across
  seeds 1, 2, 3, 7, 11, a symmetric layout gives a near-circular
  ellipse, and beacons clustered on one wall stretch it more
  than 2:1 along the weak axis.
- Beacon placement advisor (where to mount the beacons) —
  done: `placement_uncertainty` gives the 95% ellipse a layout
  would give at any point in the room, `score_layout` averages
  that semi-major axis (and reports the worst point) over a
  test grid, and `advise_placement` picks the layout greedily —
  first beacon nearest the room centre, second farthest from
  it, each further beacon where it most reduces the mean
  semi-major axis (v0.14.0); on the default 20 x 12 m ward the
  advised four-beacon layout averages 4.30 m against the
  corners' 6.30 m, though its worst point is worse (11.16 m
  vs 8.33 m) since the mean-optimal layout leaves the far
  corner thin — six advised beacons beat the corners on both
  measures (2.78 m mean, 7.20 m worst), and adding a beacon
  never worsens the mean. A worst-point objective and a
  relocation refinement followed in v0.117.0: worst alone
  reaches only 10.68 m worst on four beacons (still `thin`),
  worst + refine reaches 8.82 m and validates ok at a 4.88 m
  mean, and refining the mean sacrifices the worst point
  (3.70 m mean, 15.41 m worst).
  The knobs reached the CLI in v0.118.0 (`--placement`
  with `--objective mean|worst`, `--refine` and
  `--placement-beacons N`, printing both score measures),
  and the room size in v0.119.0 (`--room-width` /
  `--room-height`, each defaulting independently to the
  ward's 20 m / 12 m; four beacons advise to 2.29 m mean /
  4.80 m worst in a 10 x 8 m room against 6.74 m / 37.06 m
  in a 30 x 20 m hall, and non-finite dimensions are
  rejected instead of gridded forever). The noise knob
  followed in v0.121.0 (`--noise`, default 2.0 dB, previously
  silently ignored on the placement path): scores scale
  linearly with it (2.15 m mean / 5.58 m worst at 1 dB,
  8.60 / 22.33 at 4 dB on the default ward) and the advised
  spots do not move, and a non-positive or non-finite noise
  is rejected instead of misreported as a degenerate
  layout.
  The advisor was audited in v0.134.0:
  `placement_uncertainty`/`score_layout`/`advise_placement`/
  `LayoutScore`/`PlacementAdvice` validate the whole input —
  unique real beacons, an int count, positive finite room,
  spacings and sigma, both grids fitting the room, a bool
  `refine`, a score whose worst is not below its mean and
  whose degenerate count leaves a defined point, advised
  spots P1..Pn distinct and inside the room — before any
  layout is scored, so a rejected input raises `ValueError`
  instead of a bool sigma scoring at 1 dB, a float count
  advising as that many beacons, or a duplicated beacon
  voting twice.
- Live tracking mode (stream RSSI readings, emit a live position
  per reading) — done: `LiveTracker` wraps the engine, merges
  partial scans across beacons, ages out readings older than
  `stale_after` (5 s by default), returns `None` instead of a
  made-up position when fewer than three fresh beacons remain
  (`last_position` keeps the last good one), and attaches the
  95% confidence ellipse from the same beacon subset the engine
  localised on; `python -m beacon.tracking` reads JSON-line
  readings from stdin and prints one JSON line per reading
  (`--demo` runs a simulated walk, `examples/live-stream.jsonl`
  is twelve readings in which beacon D dies after step 7)
  (v0.15.0); on the default ward walk the live track's mean error
  is 2.16 m, and 2.43 m with beacon D dropping out at step 20 —
  the tracker adds no error of its own.
- Live track accuracy report (score a recorded walk against
  ground truth) — done: `evaluate_live_track` returns a
  `TrackReport` with mean, median, 90th percentile and worst error
  over the located steps, plus `coverage` (the located share of
  the walk) and `floor_accuracy` on multi-floor walks, with a
  `to_dict()` for dashboards and regression logs; empty walks,
  length mismatches, and walks with nothing located raise instead
  of reporting zeroes (v0.16.0); on the default ward walk, seed 7,
  mean 2.16 m, median 2.08 m, p90 4.14 m, worst 6.70 m, coverage
  1.0 — and a beacon dropout shows up in the error (mean 2.43 m)
  rather than the coverage, which stays 1.0 on three beacons.
- Beacon-failure fallback (record which beacon went dark and why)
  — done: `LiveTracker` counts a beacon heard before, then
  unheard for longer than `dark_after` (10 s by default, never
  shorter than the 5 s stale window), as dark, and records it on
  the `LivePosition` as an `ExcludedBeacon` with the reason, in
  the position's JSON form, and in the stream output; a beacon
  never heard is not excluded, and a beacon heard again rejoins
  on its own (v0.17.0); on the default ward walk, seed 7, with
  beacon D dying at step 20, D is first recorded excluded at
  step 30, the track keeps coverage 1.0 at 2.43 m mean error, and
  the ellipse's semi-major axis widens from 7.65 m to 8.68 m.
- Beacon-failure re-admission (a dark beacon must prove it is
  back) — done: a dark beacon heard again stays excluded until
  it has been heard on `readmit_after` consecutive readings (3
  by default, `readmit_after=1` restores single-reading
  re-admission), with the exclusion reason counting its progress
  and a missed reading resetting the count, so a flickering
  beacon cannot flap in and out of the estimate (v0.18.0); on
  the default ward walk, seed 7, with beacon D dying at step 20
  and returning at step 35, D is first recorded excluded at step
  30, stays excluded through its first two readings back, and
  re-admits at step 37 — the track keeps coverage 1.0 at 2.31 m
  mean error (median 2.13 m, 90th percentile 4.14 m, worst step
  6.70 m).
- Live track export (save a recorded track for a ward dashboard)
  — done: `track_rows` turns a recorded track into one row per
  located position (timestamp, x, y, floor, confidence ellipse,
  beacons used, beacons excluded, track coverage), and
  `export_track_json` / `export_track_csv` save it, with
  `load_track_json` / `load_track_csv` reading back exactly the
  same rows; `python -m beacon.tracking` takes `--export-json`
  and `--export-csv` in both demo and stream mode, and
  `examples/live-track-export.json` / `.csv` are the default
  demo walk exported both ways (v0.19.0); on the default ward
  walk, seed 7, the export is 40 rows over 40 steps at coverage
  1.0, and with beacon D dying at step 20 the rows from step 30
  run on three beacons and record D excluded — steps that
  produced no position are counted in the coverage, not hidden.
  The export and the track loaders were audited in v0.137.0:
  `track_rows`/`multi_track_rows`/`smooth_track_rows`, the
  `track_to_dict` family, every `export_*` writer and
  `track_from_dict`/`load_track_json`/`load_track_csv`
  validate the whole input — finite positions, int floor,
  unique beacons, self-consistent forecast/drift/re-walk
  state, a header that agrees with its rows — before any row
  or file is produced, so a nan position or a coerced bool
  `t` rejects the whole track and a rejected write leaves
  the existing output file untouched, while legacy files
  missing newer keys or columns still load.
- Ward-map overlay (plot an exported live track on the ward plan)
  — done: `render_map_overlay` renders an exported track as a
  self-contained SVG — ward outline with a 5 m grid, beacons as
  labelled diamonds, the track as a path with start and end
  markers, and one 95% confidence ellipse per point, coloured by
  its semi-major axis (green ≤ 2 m, amber ≤ 5 m, red above, grey
  with no ellipse), with a legend and the floor, point count and
  coverage in the header; a multi-floor track plots one floor
  only, the most common by default or the floor named with
  `floor=`; `load_track_for_overlay` reads a `.json` or `.csv`
  export, `write_map_overlay` writes the SVG to a file, and
  `python -m beacon.cli --map-overlay track.json
  [--map-output map.svg] [--map-floor N]` renders it from the
  command line (v0.20.0); on the default demo export (40 rows,
  coverage 1.0) the overlay renders 40 points, 40 ellipses and
  all four beacons, and the JSON and CSV exports render the
  identical SVG.
- Per-beacon coverage heatmap  identical SVG. The overlay was audited in v0.135.0:
  `render_map_overlay`/`write_map_overlay`/
  `load_track_for_overlay` validate the whole input — unique
  real beacons, positive finite dimensions/spacing/sigma,
  bool flags, int floor, every row on every floor — before
  any SVG is built, so a nan ward, nan coverage or
  `drift="yes"` renders nothing and a rejected write leaves
  the existing output file untouched.
- Per-beacon coverage heatmap on the ward-map overlay — done:
  `coverage_heatmap` grids the ward and scores each cell with
  the 95% ellipse semi-major axis the beacon layout would give
  there, from the same uncertainty model as the placement
  advisor, and `render_map_overlay(..., heatmap=True)` shades
  each cell in the same confidence colours as the per-point
  ellipses, under the track, with a mean/worst summary line in
  the legend; `python -m beacon.cli --map-overlay track.json
  --map-heatmap` renders it from the command line (v0.21.0); on
  the default four-corner layout the heatmap is 60 cells with a
  mean semi-major axis of 6.26 m and a worst cell of 7.78 m at
  (9, 1) m — the corners cover the ward thinly everywhere, which
  the advised layout (mean 4.30 m) improves on. The CLI's
  `--noise` reached this path in v0.123.0 (default 2.0 dB,
  previously silently ignored on the overlay and the replay,
  `nan` included): the cells scale linearly (3.13 / 3.89 m
  mean / worst at 1 dB, 12.53 / 15.56 m at 4 dB, worst cell
  (9, 1) m throughout), a bad noise exits 2 instead of reading
  as degenerate geometry, and `HeatmapSummary.sigma_rssi_db`
  carries the assumption.
- Live-track replay animation  carries the assumption. The heatmap was audited with the
  overlay in v0.135.0: `coverage_heatmap`/`heatmap_summary`/
  `confidence_colour` (and `CoverageCell`/`HeatmapSummary`)
  validate the whole input before any cell is scored, so a
  bool sigma or duplicated beacon is a caller error instead
  of a ward of degenerate cells, and a nan cell no longer
  summarises to a nan mean; coincident beacons still give
  degenerate cells.
- Live-track replay animation (replay an exported live track
  as an animated sequence) — done: `render_track_replay`
  renders an exported track as a self-contained animated SVG —
  a dot gliding along the path on the track's key times, the
  trail drawing itself behind it, the 95% confidence ellipse
  for the current step appearing with the dot, and a timestamp
  label stepping through the track's own times — SMIL animation,
  no JavaScript, looping by default at 1 s per step
  (`--replay-step-seconds` to change it, `loop=False` to play
  it once), one floor only, with the same optional coverage
  heatmap as the static overlay; `write_track_replay` writes
  the SVG to a file, and `python -m beacon.cli --map-overlay
  track.json --map-replay` renders it from the command line
  (v0.22.0); on the default demo export (40 rows, t = 0–39 s)
  the replay is 40 frames in 39 s with 40 ellipses and 40
  timestamp labels, and the JSON and CSV exports replay the
  identical SVG. The replay was audited in v0.136.0:
  `render_track_replay`/`write_track_replay` (and
  `ForecastCheck`) validate the whole input — unique real
  beacons, positive finite dimensions/spacing/sigma/step,
  bool flags, int floor, every row on every floor, forecast
  flags/alerts — before any frame is built, so a nan ward or
  `drift="yes"` renders nothing and a rejected write leaves
  the existing output file untouched.
- Multi-device tracking (track several devices at once on one
  beacon layout) — done: `MultiDeviceTracker` keeps one
  `LiveTracker` (and its own `PositioningEngine`) per device
  id, created lazily on the device's first reading, and routes
  each reading to the right track — `feed(device_id, rssi, t)`,
  `last_position(device_id)`, `positions()` for the dashboard
  snapshot of every device, `reset(device_id)` to forget one
  track, `remove(device_id)` to drop a device; each device's
  clock is its own, so interleaved readings never share a
  clock and a quiet device never stalls another's track, and a
  device too thin to locate returns `None` while the others
  keep locating; `python -m beacon.multi_device` reads JSON
  lines with the device attached and prints one line per
  reading with the device and its live position (`--demo` runs
  two simulated walks, one forward and one in reverse)
  (v0.23.0); on the default ward walk, seed 7 forward and seed
  11 in reverse, the forward device's mean error is 2.16 m —
  the same as the single-device track, so sharing the tracker
  adds no error — the reverse device's is 1.72 m, and the two
  tracks stay 9.43 m apart on average. The roadmap grows as
  new needs surface — multi-device tracking is the latest
  addition.
- Per-floor layout validation (can every floor triangulate?) —
  done: `validate_floor_layouts` scores each floor's beacons
  with the same 95% ellipse model as the placement advisor and
  reports a `FloorLayoutVerdict` per floor — `ok`, `thin` (the
  worst 95% error is above the 10 m default limit), or
  `cannot_triangulate` (fewer than three beacons, or a
  collinear/coincident geometry under which no test point gives
  a defined uncertainty) — with plain-language warnings naming
  the floor to fix and why, and `python -m beacon.cli
  --validate-layout` validates the default layout from the
  command line, exiting non-zero when a floor is thin or cannot
  triangulate (v0.24.0); the default four-corner layout
  validates `ok` (mean 6.30 m, worst 8.32 m), a floor with two
  beacons validates `cannot_triangulate`, the placement
  advisor's mean-optimal layout validates `thin` at its far
  corner (worst 11.16 m), three coincident beacons validate
  `cannot_triangulate`, and three beacons on one line validate
  `thin` with the test points on the line reported as undefined.
  The CLI's `--noise` reached this path in v0.122.0 (default
  2.0 dB, previously silently ignored, `inf`/`nan` included):
  the default corners are `ok` at 2.4 dB (worst 9.99 m) and
  `thin` at 2.5 dB (worst 10.41 m), a bad noise exits 2
  instead of reading as `cannot_triangulate`, and
  `LayoutValidation.sigma_rssi_db` carries the assumption.
  The validator was audited with the placement advisor in
  v0.134.0: `validate_floor_layouts`/`FloorLayoutVerdict`/
  `LayoutValidation` validate the whole input — unique real
  beacons, a positive finite limit, room, spacing, margin
  and sigma, verdicts whose status agrees with their score
  and warnings, one verdict per floor in floor order —
  before any floor is scored, so a nan limit no longer
  validates every floor `ok`, a bad room/spacing/margin is
  a caller error instead of a `cannot_triangulate` verdict
  blaming the geometry, and an empty validation no longer
  reads `ok`. Coincident/collinear geometry and two-beacon
  floors still verdict as before.
- Battery degradation (a beacon's RSSI as its battery drains) —
  done: `BatteryModel` drains a beacon's charge linearly
  (`drain_rate_per_hour`), weakens its RSSI with the square of
  the charge used (up to 6 dB by default) and adds noise linearly
  with the charge used (up to 3 dB by default), and goes dark
  below the 0.05 cutoff; `simulate_walk` and
  `simulate_multifloor_walk` take `batteries` (one model, or one
  per beacon id) and `step_seconds`, report each step's levels,
  and leave a dark beacon out of the readings; `LiveTracker.feed`
  takes the step's battery state, `LivePosition` carries it, a
  beacon that goes dark with an exhausted level is excluded with
  the battery named as the cause, and the battery rides into the
  exported track rows (JSON and CSV, with pre-v0.25.0 files still
  loading); `python -m beacon.tracking --demo
  --battery-drain-per-hour 150` drains beacon D mid-demo
  (v0.25.0); on the default ward walk, seed 7, with D draining
  at 1.2 per hour over 120 s steps, the live track's mean error
  is 5.09 m against 2.16 m healthy — 2.19 m over steps 0–5,
  13.66 m over steps 12–19 while D is dying, 3.36 m over steps
  24–39 once D is dark and the track runs on three beacons — at
  coverage 1.0 throughout.
- Drift classification (battery sag or a moved beacon?) —
  done: `DriftMonitor.classify` names the cause of a drift —
  `healthy`, `battery-sag`, `moved`, `noisy` or `uncertain` —
  from the residual signatures, with the revisit delta as the
  test that separates a sag from a move (same spot, read again
  later: a draining battery reads weaker, a move cannot change
  what a beacon reads like at a fixed spot), a within-window
  trend as the fallback when the device never revisits a spot,
  and `uncertain` instead of a guess when no signature fits;
  `python -m beacon.cli --drift-classify` walks the loop twice
  and prints every beacon's verdict, with `--battery-degrade D`
  and `--move-beacon D:5,-5` to show it a real sag and a real
  move (v0.26.0); measured on two-loop ward walks, seeds 1, 2,
  3, 7, 11: a slow sag is called `battery-sag` 5/5, a 7 m move
  is called `moved` 4/5 (seed 11 `uncertain`), 5 dB of extra
  noise is called `noisy` 5/5, and a steady -6 dB offset is
  called `uncertain` 5/5 (v0.63.0: the sag call now also requires
  the residual level to have fallen across the walk, so the
  seed-11 noise fluke no longer reads as a decline), while a move
  under about 2 m is invisible at 2 dB noise and comes back
  `healthy` or `uncertain`. The CLI's `--noise` reached the
  drift sweep in v0.124.0 (default 2.0 dB, previously silently
  ignored — `0`, `1`, `4`, `inf` and `nan` all printed the 2 dB
  table) and a bad sigma on `--drift-classify` now exits 2
  instead of mirroring (`-1`) or reading all-`healthy` over nan
  residuals (`inf`/`nan`); on two loops, seeds 1–20, the slow
  sag reads `battery-sag` 20/20 at 0 dB, 7/20 at 1 dB, 3/20 at
  2 dB and 1/20 at 4 dB. The remaining `--noise` surfaces were
  audited in v0.125.0: the default walk's smoothed summary is
  now scored at the walk's own sigma (smoothed mean 2.88 →
  2.66 m at 4 dB, the 2 dB default untouched at 1.29 m) and a
  bad sigma there exits 2 instead of mirroring or crashing;
  `--deployment-plan`, `--replacement-schedule` and
  `--map-overlay` without `--map-heatmap`, where the knob
  cannot affect the output, reject a non-default value
  instead of ignoring it; and the library entry points reject
  bad sigmas of their own (`simulate_walk` /
  `simulate_multifloor_walk` mirrored a negative `noise_db`
  and poisoned every reading at `inf`/`nan`,
  `estimate_uncertainty` misreported `inf`/`nan` as a
  degenerate geometry, and `--smoothing-noise-m inf` smoothed
  the demo track to nan). The remaining walk-shaping globals
  were audited in v0.126.0: `--steps`, `--seed`, `--filter`
  and `--smoothing-noise-m` are rejected at non-default
  values on the surfaces that simulate no walk
  (`--placement`, `--deployment-plan`,
  `--replacement-schedule`, `--validate-layout`,
  `--map-overlay`, `--drift-sweep`), `--filter` and
  `--smoothing-noise-m` likewise on `--fingerprint` and
  `--drift-classify` (no filter or smoother runs there),
  and `--steps` below 1 is an error where steps are used —
  it crashed the default walk with IndexError and read as
  all-`uncertain` over an empty drift-classify walk before;
  the library's `rectangular_walk` / `two_floor_walk` reject
  `steps_per_side` below 1 instead of returning an empty
  path.
  The mode-specific flags were audited in v0.127.0: exactly
  one mode may be selected (a second mode flag used to be
  silently dropped by the dispatch precedence chain) and
  every mode-specific flag must belong to the selected mode
  — `--long-window`, the `--map-*` family,
  `--battery-levels`/`--drain-rate` (planner surfaces only:
  `--deployment-plan`, `--replacement-schedule`,
  `--map-overlay --map-planner`), `--swap-lead-hours`
  (`--replacement-schedule` only) and
  `--replay-step-seconds` (the replay only) were silently
  ignored on surfaces that cannot use them, the default
  walk included. Non-finite `--drain-rate`,
  `--swap-lead-hours`, `--replay-step-seconds` and
  `--move-beacon` values, a duplicated `--battery-levels`
  beacon, and missing/unwritable map and sweep-JSON paths
  are errors (exit 2) instead of nan output, a silent
  overwrite or a traceback; `--long-window` below the
  window is an error with the flag named, and the monitor
  history sizes to the walk so a long window past 500 (or a
  multi-floor `--steps` past 62) classifies instead of
  crashing. The library entry points reject the non-finite
  values of their own (`BatteryModel`,
  `replacement_schedule`, `render_track_replay`). The
  tracking CLIs were audited the same way in v0.128.0:
  every `beacon.tracking` / `beacon.multi_device` flag must
  belong to its surface (the demo knobs need `--demo`, the
  forecast inputs need `--forecast`, `--smoothing-noise-m`
  needs a smoothed output, and `--evaluate-smoothed-file`
  rejects the tracker tunables, `--forecast` and `--drift`
  it cannot use), non-finite numeric values exit 2 instead
  of passing the `<= 0` checks, a duplicated
  `--battery-levels` beacon and two outputs naming one
  path are errors instead of silent overwrites, unwritable
  export/report paths exit 2 instead of crashing, and a
  stream line with a non-finite `t` or RSSI fails the run.
  The library entry points reject the non-finite values of
  their own (`LiveTracker`, `MultiDeviceTracker` — eagerly,
  not on the first device — and both `run_demo`s). The
  library `feed()` methods were audited the same way in
  v0.129.0: `LiveTracker.feed`, `MultiDeviceTracker.feed`
  and `DriftMonitor.feed` (with `observe`/`observe_battery`)
  validate the whole reading — finite `t`, RSSI, position
  and battery levels, no bools or strings standing in for
  numbers, an int floor, a step carrying `true` and `rssi`
  — before any state moves, so a rejected reading raises
  `ValueError`, changes nothing, and can be fed again
  corrected, instead of a nan timestamp wedging the track,
  a rejected battery level riding on later positions, a
  device created by a bad first reading, or a drift step
  recorded before its `battery_reports` were rejected.
  Unknown beacon ids stay ignored, values and all. The
  one-shot library methods were audited the same way in
  v0.130.0: `estimate`/`estimate_raw`/`estimate_with_floor`/
  `estimate_floor`/`estimate_with_uncertainty` (sigma
  included), `smooth_walk`, and the fingerprint maps'
  `locate`/`nearest`/`classify_floor`/`locate_with_floor`
  validate the whole input — finite RSSI, no bools or
  strings, an int `k`, a list of mappings for a walk —
  before any of it is used, so a rejected estimate raises
  `ValueError` and moves no floor and no filter, and a
  rejected walk leaves the previous track intact, instead
  of an inf RSSI dragging the estimate to a beacon, a nan
  position or floor confidence, a floor switch committed
  before trilateration raised, or a half-fed filter after
  `smooth_walk` reset the engine. Unknown beacon ids still
  raise on these surfaces. The survey/map-building surfaces
  were audited the same way in v0.131.0: `Beacon`,
  `grid_points`, the fingerprint maps'
  construction/`add`/`from_survey`/`from_dict`, the
  calibration fits (`fit_path_loss`, `calibrate_beacon`,
  `calibrate_survey`) and `Survey` build/construction/import/
  export validate the whole input — finite positions, RSSI
  and calibration constants, unique non-empty beacon ids, an
  int floor, steps of one consistent shape hearing only known
  beacons, exact serialised keys, non-negative int sample
  counts — before any of it is used, so a rejected sample
  raises `ValueError` and changes no cell and a rejected
  survey builds no map, instead of an inf grid hanging, a nan
  step averaged into a fingerprint, a half-summed sample, a
  phantom cell, `(nan, nan)` calibration constants, or a
  loader coercing/truncating/overwriting its way to a
  different survey than the file described. Cross-floor
  readings still drop from a floor's fingerprints, an
  unfittable beacon is still left unchanged, and map-only /
  steps-only surveys still round-trip. The health check and
  the simulator were audited the same way in v0.132.0:
  `assess_beacon_health`/`healthy_beacons`/`BeaconHealth`,
  `simulate_walk`/`simulate_multifloor_walk`,
  `rectangular_walk`/`two_floor_walk` and `BatteryModel`
  validate the whole input — finite positions, RSSI, noise,
  exponent, threshold and room geometry, known unique beacon
  ids, an int floor and seed, battery models keyed by known
  beacons, consistent health verdicts — before any of it is
  used, so a rejected survey raises `ValueError` and produces
  no verdict and a rejected walk generates no steps, instead
  of an `ok` verdict at a nan residual, an all-dead report for
  unknown ids, a duplicated report entry overwriting a
  verdict, nan readings from a nan path point, an inverted
  path-loss model, a silently undegraded beacon, or a nan
  rectangular path. A step that heard nothing still counts as
  dead-beacon evidence, extra step keys stay ignored, and a
  stop at a beacon's own position reads at the model's
  minimum distance.
- Deployment planner (when does each beacon go dark?) — done:
  `plan_deployment` forecasts each beacon's hours to dark, to 3 dB
  of RSSI loss, and to 2 dB of extra noise from its `BatteryModel`
  and its measured charge — closed-form on the model's own laws
  (linear drain, loss with the square of the charge used, noise
  linear in it), with `math.inf` for a milestone the beacon never
  reaches (no drain, or dark before the loss gets that bad), a
  `dark` / `degrading` / `ok` status per beacon, and
  `hours_until_fewer_than(3)` for when the ward can no longer
  triangulate; `python -m beacon.cli --deployment-plan` plans the
  default ward, with `--battery-levels` for measured charges and
  `--drain-rate` for the burn rate (v0.27.0); four fresh beacons
  at 0.05 per hour go dark in 19.0 hours, cross 3 dB of loss in
  14.1 hours and 2 dB of noise in 13.3 hours — the beacon starts
  lying hours before it disappears — and with measured levels
  0.9, 0.6, 0.4, 0.2 the earliest dark is 3.0 hours and the ward
  drops below three lit beacons at 7.0 hours. The planner and
  the replacement schedule built on it were audited in
  v0.133.0: `forecast_beacon`/`plan_deployment`/
  `BeaconForecast`/`DeploymentPlan` and
  `replacement_schedule`/`SwapEntry`/`ReplacementSchedule`
  validate the whole input — string ids, real battery models,
  measured levels for known beacons, finite thresholds and
  lead time, horizons that are hours-from-now or inf, a status
  and swap reason that agree with those horizons, unique
  soonest-first forecasts and entries, an earliest-dark and
  ward deadline the horizons themselves imply — before any
  forecast or swap is produced, so a rejected ward raises
  `ValueError` instead of forecasting nan hours from a nan
  threshold, planning an empty ward as never dark, or
  scheduling a swap due now off a nan horizon. A
  never-reached milestone still reads inf, and a never-due
  swap still has no clock time.
- Planner-aware ward-map overlay (the map shows when coverage
  thins, not just where it is thin) — done: `render_map_overlay`
  takes a `DeploymentPlan` and annotates each beacon with its
  forecast horizon (`2 dB noise in 13.3h`, `3 dB loss now`,
  `dark now`) with its diamond coloured by forecast status, and
  `planner_heatmap` shades each cell by the soonest forecast
  milestone among its three nearest beacons (red inside 4 hours,
  amber inside 12, green beyond, teal where the beacons never
  drain), with the limiting beacon and milestone on the cell and
  the plan's earliest dark and below-three-lit-beacons horizons
  in the legend; `python -m beacon.cli --map-overlay track.json
  --map-planner` renders it, reusing `--battery-levels` and
  `--drain-rate` for the plan (v0.28.0); four fresh beacons give
  an all-green planner heatmap at 13.3 hours, while measured
  levels 0.9, 0.6, 0.4, 0.2 turn all 60 cells red — every cell's
  three nearest include C or D, so the whole ward starts
  degrading within 1.3 hours.
  levels 0.9, 0.6, 0.4, 0.2 turn all 60 cells red — every cell's
  three nearest include C or D, so the whole ward starts
  degrading within 1.3 hours. The planner heatmap was audited
  with the overlay in v0.135.0: `planner_heatmap`/
  `planner_heatmap_summary`/`planner_colour` (and
  `PlannerCell`/`PlannerHeatmapSummary`) validate the whole
  input — unique beacons, a real plan covering the layout,
  cells and summaries that agree with themselves — and a nan
  horizon no longer colours green.
- Planner forecast flags on the live track — done: `LiveTracker`
  takes an optional `DeploymentPlan` and every live position
  carries one `ForecastFlag` per beacon — the soonest of its
  dark, 3 dB loss and 2 dB noise milestones with the hours
  remaining, all three horizons riding along — plus a
  plain-language alert (`D: 3 dB loss now (degrading)`) for
  every beacon whose milestone falls inside the forecast window
  (24 hours by default); `python -m beacon.tracking --demo
  --forecast` attaches the plan to the stream, reusing
  `--battery-levels` and `--drain-rate`, and the flags ride on
  null lines too (v0.30.0); four fresh beacons flag `2 dB noise
  in 13.3h (ok)` and all alert inside 24 hours but none inside
  1 hour, while measured levels 0.9, 0.6, 0.4, 0.2 flag D `3 dB
  loss now`, C in 1.3 h, B in 5.3 h, A in 11.3 h — the same
  order and milestones as the replacement schedule. The roadmap
  grows as new needs surface — the forecast flags are the latest
  addition.
- Planner forecast flags on multi-device tracks — done:
  `MultiDeviceTracker` takes the same optional `DeploymentPlan`
  and passes it to every device's `LiveTracker`, so every
  device's live position carries the same forecast flags — one
  per beacon, soonest milestone with its hours remaining, with
  the plain-language alerts inside the forecast window (24
  hours by default) — counted down from each device's own first
  reading, so a tag that shows up mid-shift warns on its own
  clock, and resetting one device restarts only its clock; the
  flags ride on null lines too, and `python -m
  beacon.multi_device --demo --forecast` attaches the plan,
  reusing `--battery-levels` and `--drain-rate` (v0.31.0); four
  fresh beacons flag `2 dB noise in 13.3h (ok)` on both demo
  devices, and measured levels 0.9, 0.6, 0.4, 0.2 flag D `3 dB
  loss now`, C in 1.3 h, B in 5.3 h, A in 11.3 h — the same
  flags as the single-device track, on every device.
- Forecast flags in exported track rows — done: `track_rows`
  carries the same per-beacon forecast flags and alerts the live
  track already exposes — the soonest milestone with its hours
  remaining, all three horizons riding along — on every exported
  row, in both JSON and CSV, so an exported track is
  self-describing about upcoming battery milestones without the
  plan alongside it; a track recorded without a plan exports
  empty flags and alerts, and exports written before this change
  still load, with the forecasts defaulting to empty (v0.32.0);
  measured levels 0.9, 0.6, 0.4, 0.2 flag D `3 dB loss now`, C
  in 1.3 h, B in 5.3 h, A in 11.3 h on every row, and the JSON
  and CSV exports load back to identical rows. The roadmap
  grows as new needs surface — the exported forecast flags are
  the latest addition.
- Drift flags on the live track — done: `LiveTracker` takes an
  optional `DriftMonitor` and feeds it each located step's
  fresh readings together with the live position just computed,
  so every live position carries the beacons currently alarming
  — each with its rolling mean RSSI residual in dB and how many
  readings are in its window — plus a plain-language alert per
  alarming beacon (`A: RSSI +8.5 dB off calibration`); the
  alarms ride on null lines too, only the beacons on the
  track's current floor are fed to the monitor, `reset()`
  clears the monitor with the track, and `python -m
  beacon.tracking --drift` attaches the monitor to the stream,
  with `--drift-beacon A:12` (demo only) offsetting one
  beacon's RSSI so the demo shows a beacon going bad (v0.33.0);
  measured on the default ward walk, seeds 1, 3, 7: a beacon
  12 dB too loud alarms on the right beacon from step 4 at +8.0
  to +8.5 dB, a beacon 6 dB too loud never alarms, and a beacon
  8 dB too quiet alarms on the wrong beacon — the
  self-referenced monitor is a consistency check on the track,
  not a diagnosis, and the reliable verdict still comes from
  feeding the monitor a reference position.
- Drift flags on multi-device tracks — done:
  `MultiDeviceTracker` takes the same optional `DriftMonitor`
  and gives each device's tracker its own fresh monitor with
  the same tuning, so every device's live position carries the
  beacons currently alarming on its own track, with a
  plain-language alert per alarming beacon; the alarms ride on
  null lines too, `reset("tag-1")` clears only tag-1's
  monitor, and `python -m beacon.multi_device --drift`
  attaches the monitor to the stream, with `--drift-beacon
  A:12` (demo only) offsetting one beacon's RSSI on tag-1's
  walk so the demo shows one device alarming while the other
  stays quiet (v0.34.0); measured on the default ward walk,
  seeds 1, 3, 7: a beacon 12 dB too loud on one device's walk
  alarms on the right beacon for that device at +8.0 to
  +8.5 dB while the other device stays quiet, and a beacon
  8 dB too quiet alarms on the wrong beacon for that device
  only — the same self-referenced limit as the single-device
  track, per device.
- Drift alarms in exported track rows — done: `track_rows`
  carries the same drift alarms and alerts the live track
  already exposes — the beacons alarming at that step, each
  with its rolling mean RSSI residual in dB and how many
  readings are in its window, plus the plain-language alert
  per alarming beacon — on every exported row, in both JSON
  and CSV, so an exported track is self-describing about a
  beacon going bad mid-shift without the monitor alongside it;
  a track recorded without a monitor exports empty alarms and
  alerts, and exports written before this change still load,
  with the drift alarms defaulting to empty (v0.35.0);
  measured on the default ward walk, seed 7, with beacon A
  reading 12 dB too loud: the first exported row carrying an
  alarm is row 4, `A: RSSI +9.2 dB off calibration` on 5
  readings, and the last row still alarms on A only at
  +8.5 dB on 20 readings — the same alarm the live track
  carries, now on the file. The alarms say only what the
  monitor establishes: the monitor's reference is the track's
  own estimate, not ground truth, so a beacon 8 dB too quiet
  can alarm on the wrong beacon — the export carries the
  alarms as recorded, without claiming a ground-truth
  attribution. The roadmap grows as new needs surface — the
  exported drift alarms are the latest addition.
- Drift classifications in exported track rows — done:
  `track_rows` carries the same per-beacon drift
  classifications the live track already exposes — one
  classification per beacon per row, the verdict (healthy,
  battery-sag, moved, noisy, uncertain) with the numbers it
  rests on — on every exported row, in both JSON and CSV, so an
  exported track says what the monitor thinks is wrong with
  each beacon, not just which ones are alarming, without the
  monitor alongside it; a track recorded without a monitor
  exports empty classifications, and exports written before
  this change still load, with the classifications defaulting
  to empty (v0.36.0); measured on the default ward walk, seed
  7, with beacon A reading 12 dB too loud: the first rows
  classify every beacon `uncertain` — one reading is not
  enough to classify — from row 4 A classifies `moved` at
  +9.2 dB on 5 readings while the other three stay `healthy`,
  and on the last row A is `uncertain` at +8.5 dB on 20
  readings with a null revisit delta (too few revisits to
  measure one), while C inherits a false `moved` verdict at
  +2.9 dB — the estimate dragged towards loud A spreads C's
  residuals around a shifted mean. The verdicts are a hint
  from the same self-referenced monitor as the alarms, not a
  diagnosis, and the export carries them as recorded. On a
  multi-device track each device's rows carry only its own
  monitor's verdicts: with A 12 dB too loud on tag-1's walk
  only, tag-1's last row classifies A `uncertain` at +8.5 dB
  while tag-2's last row classifies every beacon `healthy`.
- Drift alarms on the ward-map overlay — done:
  `render_map_overlay(..., drift=True)` marks every beacon
  alarming on the track's last plotted row with a red ring
  and a red "!" badge, plus a label with its rolling mean
  residual in dB and the drift classification verdict, e.g.
  `ALARM +8.5 dB · uncertain`, and a legend line carrying the
  alarm state at the end of the track; the marking composes
  with the planner-aware overlay, and the legend drops a line
  so the alarm label under a bottom-row beacon never prints
  over it; `python -m beacon.cli --map-overlay track.json
  --map-drift` renders it (v0.37.0); measured on the default ward walk
  with beacon A reading 12 dB too loud: the overlay badges A
  only, at +8.5 dB on seed 7 (+8.4 dB seed 1, +8.0 dB seed 3),
  with the verdict the monitor gave (`moved` on seed 1,
  `uncertain` on seeds 3 and 7). The badge marks what the
  monitor recorded, not a ground-truth diagnosis: a beacon
  8 dB too quiet can alarm on the wrong beacon, a beacon that
  alarmed and cleared is not marked, and a track recorded
  without a monitor marks nothing — an unmarked beacon means
  no alarm was recorded, not that it is healthy.
- Drift alarms on the live-track replay — done:
  `render_track_replay(..., drift=True)` marks every beacon
  alarming on the track's last plotted row with the same red
  ring, red "!" badge and label as the static overlay, and the
  legend carries the same summary line; the badge is static —
  it marks the end state, not the alarm history — and the
  marking composes with the replay's coverage heatmap, while
  the replay's canvas now grows with its legend so no legend
  line is ever clipped (the plain replay's own "Replay:" line
  already ran past the 560 px canvas); `python -m beacon.cli
  --map-overlay track.json --map-replay --map-drift` renders
  it (v0.38.0); measured on the default ward walk with beacon
  A reading 12 dB too loud: the replay badges A only, at
  +8.5 dB on seed 7 (+8.4 dB seed 1, +8.0 dB seed 3), with the
  same verdicts as the overlay. The same limits as the overlay
  apply: cleared alarms unmarked, no-monitor tracks mark
  nothing, and the badge marks what the monitor recorded, not
  a ground-truth diagnosis.
- Drift alarms animated per frame on the live-track replay —
  done: `render_track_replay(..., drift=True)` now reads the
  drift alarms and classifications off each plotted row
  instead of the last row only, and marks the beacons alarming
  on that row with the same red ring, red "!" badge and label
  as the static overlay — one group per alarming frame,
  visible only while that frame is current, so the badge
  animates with the replay: a beacon that alarmed mid-track
  and cleared is badged while it was alarming and unmarked
  once it cleared, and the legend carries the alarm history
  in one line, with each beacon's frame range and the residual
  and verdict at its last alarming frame; `python -m
  beacon.cli --map-overlay track.json --map-replay --map-drift`
  renders it (v0.39.0); measured on the default ward walk with
  beacon A reading 12 dB too loud: the replay badges A on
  frames 4–39 — the first alarm is frame 4, at +9.2 dB on seed
  7 — and on seed 7 it also badges C on frames 25–33 at +5.0
  to +5.1 dB, the flicker the end-of-track badge never showed,
  since C is quiet again by the last row; seeds 1 and 3 badge
  A only. The same limits as the overlay apply: no-monitor
  tracks mark nothing, and the badge marks what the monitor
  recorded, not a ground-truth diagnosis.
- Drift-alarm timeline strip under the live-track replay — done:
  `render_track_replay(..., drift=True)` draws a horizontal timeline
  strip under the replay canvas — one row per beacon that alarmed,
  with a coloured segment per contiguous run of alarming frames,
  labelled with the beacon and its frame ranges, so a viewer can see
  at a glance when each alarm started and ended without stepping
  through the frames; the strip reuses the same per-frame alarm data
  the badges use, so a beacon that alarmed, cleared and alarmed again
  gets one segment per alarm, and with no alarms the strip is an empty
  labelled track; `python -m beacon.cli --map-overlay track.json
  --map-replay --map-drift` renders it (v0.40.0); measured on the
  default ward walk with beacon A reading 12 dB too loud: seed 7 shows
  A 4–39 and C 25–33, matching the per-frame badges exactly, and seeds
  1 and 3 show A only.
- Verdict-coloured timeline strip segments — done: each strip segment
  is coloured by the drift classification verdict on its frames
  (amber moved, blue battery-sag, purple noisy, grey uncertain, red
  when no classification was recorded), with a legend key for each
  colour shown, and a segment splits when the verdict changes
  mid-alarm, so the strip's colours are the badges' verdicts, not a
  second opinion — the row label still gives the alarm's full span;
  `python -m beacon.cli --map-overlay track.json --map-replay
  --map-drift` renders it (v0.41.0); measured on the default ward
  walk with beacon A reading 12 dB too loud: seed 7 shows A amber
  for frames 4–6 (moved) then grey for 7–39 (uncertain), and C amber
  throughout 25–33 (moved). The roadmap grows as new needs surface
  — the forecast check is the latest addition.
- Per-frame forecast check on the live-track replay — done:
  `render_track_replay(..., forecast=True)` marks each frame's
  beacons whose planner forecast is due inside the forecast window
  on that frame — an amber "F" badge with a label carrying the
  milestone, its hours remaining, and the check's outcome — and the
  legend carries one line per beacon with the same check: whether
  the forecast predicted the drift that actually followed —
  `confirmed` (alarmed at or after the milestone's time),
  `contradicted` (alarmed before it — the drift is not
  battery-driven), `not observed` (no later alarm in this track),
  or `pending` (only live on the last frame); the check reads the
  forecast flags and the drift alarms off the same per-frame rows
  the badges use, so it can never disagree with them; `python -m
  beacon.cli --map-overlay track.json --map-replay --map-forecast`
  renders it (v0.42.0); measured on the default ward walk, seed 7,
  with beacon A reading 12 dB too loud and the plan's levels A=0.2,
  B=0.9, C=0.9, D=0.9: A is confirmed from frame 4, C is
  contradicted from frame 25 against an 11.3 h forecast, and B and D
  are not observed.
- Replay of multi-device tracks — done: `track_rows(...,
  device="tag-1")` tags a track's rows with its device, the tag
  riding the JSON export and a new `device` column on the CSV
  export, and `multi_track_rows` combines several devices'
  tracks into one row list; `render_track_replay` on combined
  rows plays every device together — one dot, trail, ellipse
  series and timestamp label per device, each in its own colour
  and on its own timing — with the drift badges, the timeline
  strip and the forecast checks computed per device from that
  device's own rows, so one tag's alarm never colours another
  tag's track; a row with no device is one unnamed device, so a
  single-device track renders exactly as before, and old exports
  load with the device defaulting to None; `python -m beacon.cli
  --map-overlay tracks.json --map-replay --map-drift --map-forecast`
  renders it (v0.43.0); measured on two simulated walks through
  one `MultiDeviceTracker` — tag-1 forward, seed 7, with beacon
  A reading 12 dB too loud, tag-2 the reverse walk, seed 11,
  healthy, plan levels A=0.2, B=0.9, C=0.9, D=0.9: two dots, two
  trails, 80 ellipses and 80 timestamp labels; tag-1 alarms on A
  frames 4–39 and C frames 25–33, tag-2 on nothing; tag-1's
  forecast checks read A confirmed from frame 4 and C
  contradicted from frame 25, while tag-2 reads all four not
  observed. The static overlay renders the same two walks as
  two series (v0.44.0): two trails, 80 ellipses and 80 dots,
  two start and two end markers, tag-1 pink and tag-2 blue —
  the same colours as the replay's dots — and the drift badge
  on A names tag-1 only, `tag-1: A +8.5 dB (uncertain);
  tag-2: none`, with a single-device overlay byte-identical
  to v0.43.0.
- Steady-offset misread as a moved beacon — done (v0.64.0): on
  the tripled two-floor walk at the default 20-reading window, a
  steady -6 dB offset read `moved` on seed 1 — the short window's
  spread is 2.70 dB, 0.20 dB over the moved gate, around a -5.96
  dB mean with a stable revisit delta — a noise-inflated spread,
  not a position-dependent pattern. The level-drop check (v0.63.0)
  fixed the same offset misreading as a sag; the moved call now
  has its own discriminator, in the same design: when a longer
  history exists, the short-window moved call needs it to agree
  that the spread is real — the long window's spread must clear
  the 2 dB expected noise by at least 1.5 standard errors. The
  offset's 120-reading history spreads 2.09 dB, 0.70 standard
  errors above noise, so it reads `uncertain` on 5/5 seeds, while
  the moved beacon's long spread is 2.57 to 2.95 dB, 4.4 to 7.4
  standard errors above noise, so it stays `moved` on 5/5. A
  residual-vs-distance correlation was measured and rejected: the
  moved beacon reads louder almost everywhere, since it moved
  towards the ward interior, so its correlation with distance is
  near zero (-0.05 over the long history on seed 1) and the
  offset's is the same size. The margin is honest but thin — the
  offset's long spread clears the noise test by only 0.10 dB on
  seed 1, and on two loops seed 3's short spread sits 0.01 dB
  under the moved gate with a long spread that would pass the
  test, so a slightly unluckier noise draw could still misread
  it (see the v0.64.0 notes at the end).
- The no-revisit fallback gets the same guard — done (v0.65.0):
  the v0.64.0 agreement check only guarded the moved call that
  has revisits to confirm against, but a single pass has no
  revisits, so the fallback read the short window alone — and a
  steady +6 dB offset's short window flukes above the moved gate
  about one time in twenty, the same ~0.3 dB standard error on a
  20-reading spread. On seed 31 it spreads 2.58 dB around a
  +6 dB mean and read `moved`. The fallback now needs the longer
  history to agree the spread is real, the same 1.5-standard-error
  test over the expected noise: the offset's 40-reading history
  spreads 2.23 dB, under the 2.34 dB the agreement needs, so it
  reads `uncertain`, while a beacon moved towards the ward keeps
  its `moved` on 5/5 seeds (long spread 2.53 to 2.92 dB).
- The no-revisit sag fallback gets the level-drop gate — done
  (v0.66.0): the v0.63.0 level-drop check guarded the sag call
  that has revisits to confirm against, but the no-revisit
  fallback read the within-window trend alone — and a steady
  -6 dB offset's slope flukes below the -0.15 dB-per-reading
  trend gate about one time in fifty, the same noise that fakes
  a revisit decline on the two-loop walk. On seed 13 it slopes
  -0.202 dB per reading and read `battery-sag`. The fallback
  now needs the same drop the revisit path needs — the mean of
  the last quarter of the history at least 1.0 dB below the
  first, at least 1.5 standard errors from zero: the offset's
  level only falls 0.45 dB, so it reads `uncertain`, while the
  fast sag's level falls 2.47 to 4.67 dB and keeps its
  `battery-sag` on 4/5 seeds. The roadmap grows as new needs
  surface — the level-drop gate on the no-revisit sag fallback
  is the latest addition.

## Combined multi-device track export

The replay and the overlay could already read a combined
file, but nobody wrote one: a ward dashboard had to collect
each device's positions itself and concatenate the per-device
exports by hand. `MultiDeviceTracker` now records every
device's track as it runs — one position per reading, None
for a reading too thin to locate, so the coverage stays
honest — and `export_track_json(path)` /
`export_track_csv(path)` write all of them as one combined
file directly, in the same JSON and CSV formats as the
single-device export, with the same header (total steps,
located rows, overall coverage) and the device in the last
CSV column; `python -m beacon.multi_device --demo
--export-json ward-a-and-b.json --export-csv
ward-a-and-b.csv` does the same at the end of a run, and the
stream mode exports when the stream ends. The rows are the
same `multi_track_rows` rows the overlay and the replay group
by device, so the exported file replays and overlays exactly
like the per-device exports it was combined from — the JSON
and CSV files load back to identical rows, the replay draws
the same dots and timestamp labels from either, and the
overlay renders the same two series. A device's recorded
track goes with it when the device is reset or removed, so a
tag handed to a new patient stops appearing in the export
until its next reading, and exporting a tracker that has
tracked nothing raises instead of writing an empty file.

```sh
python3 -m beacon.multi_device --demo --export-json ward-a-and-b.json
python3 -m beacon.multi_device --demo --export-json ward-a-and-b.json --export-csv ward-a-and-b.csv
```

Measured behaviour (v0.45.0): two simulated walks through
one `MultiDeviceTracker` — tag-1 forward, seed 7, tag-2 the
reverse walk, seed 11 — export to 80 rows, 40 per device,
header steps 80, located 80, coverage 1.0, and the JSON and
CSV files load back to the same rows `multi_track_rows`
produces; a one-device tracker exports a file identical to
the single-device export for that device's track; a tag fed
one thin reading before its walk exports 80 rows from 81
steps, header coverage 80/81, with that tag's rows carrying
its own 40/41 coverage while the other tag's stay at 1.0.
The roadmap grows as new needs surface — the combined
multi-device export is the latest addition.

## Multi-device track accuracy report

The single-device accuracy report scores one walk; a ward
runs several tags at once, and one blended number hides which
tag's walk went wrong — a pump that spent the shift behind a
metal bed and a nurse's badge that tracked cleanly do not
deserve the same verdict. `evaluate_multi_device_track`
scores every device's recorded track against its own ground
truth and returns a `MultiDeviceTrackReport` — one
`TrackReport` per device, each with the same mean, median,
90th percentile, worst error, coverage and floor accuracy as
the single-device report, plus an `overall` report over every
device's located steps pooled together:

```python
from beacon import MultiDeviceTracker, evaluate_multi_device_track
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
forward = simulate_walk(rectangular_walk(20.0, 12.0, 10), beacons,
                        noise_db=2.0, seed=7)
reverse = simulate_walk(
    list(reversed(rectangular_walk(20.0, 12.0, 10))), beacons,
    noise_db=2.0, seed=11)
tracker = MultiDeviceTracker(beacons)
for i, step in enumerate(forward):
    tracker.feed("tag-1", step["rssi"], float(i))
for i, step in enumerate(reverse):
    tracker.feed("tag-2", step["rssi"], float(i))
report = evaluate_multi_device_track(tracker.tracks(), {
    "tag-1": [step["true"] for step in forward],
    "tag-2": [step["true"] for step in reverse],
})
# report.by_device["tag-1"].mean_error_m — 2.16 m
# report.by_device["tag-2"].mean_error_m — 1.72 m
# report.overall.mean_error_m — 1.94 m over 80 steps
report.to_dict()   # JSON-friendly, for dashboards and regression logs
```

The tracks are the lists `MultiDeviceTracker.tracks()` returns
— one `LivePosition` (or None, for a reading too thin to
locate) per reading, in feed order — so the report scores the
track the tracker actually recorded, including its thin steps:
a device's coverage is its own located share, and the overall
coverage counts every device's thin steps. Each device is
scored with the same rules as `evaluate_live_track` — the two
lists for a device must be the same length, a device's truth
must not mix two- and three-tuples, and a device with nothing
located raises instead of reporting zeroes — and the tracks
and the truths must name the same devices, so a missing tag's
truth is a mistake, not a silent omission. The overall report
pools the errors, so its 90th percentile and worst step are
computed over the pooled error list, not averaged from the
per-device figures — the overall worst step is the worst
device's worst step — and its mean is the located-weighted mean
of the per-device means. The overall floor accuracy is only set
when every device's truth carries floors; a device whose truth
has no floors still gets its own report, with its floor
accuracy None. A single device through the multi-device scorer
is the same report the single-device scorer gives, overall
included.

Measured behaviour (v0.46.0): two simulated walks through one
`MultiDeviceTracker` — tag-1 forward, seed 7, tag-2 the reverse
walk, seed 11 — score tag-1 at mean 2.16 m, median 2.08 m, 90th
percentile 4.14 m, worst step 6.70 m, and tag-2 at mean 1.72 m,
median 1.69 m, 90th percentile 2.94 m, worst step 3.25 m, both
at coverage 1.0; the overall report is 80 steps, 80 located,
mean 1.94 m, median 1.91 m, 90th percentile 3.10 m, worst step
6.70 m, coverage 1.0 — the same per-device means the
multi-device tracking section measured by hand, now in code.
The roadmap grows as new needs surface — the multi-device
accuracy report is the latest addition.

## CLI wiring for the multi-device track accuracy report

The report lived in code only: a ward that wanted the demo's
verdict had to write the scoring call itself. `python -m
beacon.multi_device --demo --evaluate` prints it at the end
of the demo run — after the 80 JSON stream lines, one line
per device plus the overall line, in the same fields as the
single-device demo summary (steps, located, coverage, mean,
median, 90th percentile, worst error, and floor accuracy when
the truth carries floors):

```sh
python3 -m beacon.multi_device --demo --evaluate
python3 -m beacon.multi_device --demo --evaluate-json ward-report.json
```

`--evaluate-json PATH` writes the same report as JSON —
`MultiDeviceTrackReport.to_dict()`, one `TrackReport` per
device plus the overall report — for dashboards and regression
logs, and composes with `--export-json` / `--export-csv`, so
one run produces the combined track file and its verdict
together. `format_multi_device_report(report)` is the same
text for library use, and `run_demo(..., return_truths=True)`
returns the demo's ground truth alongside the tracker, so the
report can be scored without re-running the walks. Both flags
are demo-only: a stream has no ground truth to score against,
so `--evaluate` or `--evaluate-json` without `--demo` is
rejected instead of reporting zeroes. The evaluation scores
the tracks the tracker actually recorded — including any
`--drift-beacon` offset on tag-1's walk, so the report shows
the drifted device's error growing while the other tag stays
put. `--evaluate-smoothed` / `--evaluate-smoothed-json PATH`
score the same walks again after smoothing each device's
track, in the same report shape — see "Smoothed-track
accuracy report" below.

Measured behaviour (v0.47.0): the healthy demo prints tag-1
at mean 2.16 m, median 2.08 m, 90th percentile 4.14 m, worst
step 6.70 m, tag-2 at mean 1.72 m, median 1.69 m, 90th
percentile 2.94 m, worst step 3.25 m, and the overall line at
80 steps, 80 located, mean 1.94 m, median 1.91 m, 90th
percentile 3.10 m, worst step 6.70 m, coverage 1.0 — the same
numbers the library report gives. With beacon A reading 12 dB
too loud on tag-1's walk only (`--drift --drift-beacon A:12`),
tag-1's mean rises to 4.14 m (median 4.50 m, worst step
7.51 m) while tag-2 stays at 1.72 m, and the overall mean
rises to 2.93 m — the per-device lines show which tag went
wrong instead of one blended number hiding it.
The roadmap grows as new needs surface — the CLI wiring for
the multi-device accuracy report is the latest addition.

## Smoothed-track export

The exported track is the live filter's output: causal, so it
lags behind turns and keeps some jitter. For a recorded walk
the future is already known, so the walk can be smoothed after
the fact and exported smoothed alongside the raw track —
`smooth_track_rows` re-runs each device's located positions
through the Kalman filter and the Rauch-Tung-Striebel backward
recursion (the same smoothing `PositioningEngine.smooth_walk`
performs on a walk), revising each past position with the
observations that came after it, and the smoothed rows export
exactly like the raw ones:

```python
from beacon import MultiDeviceTracker, smooth_track_rows
from beacon.export import (export_smoothed_multi_track_json,
                           export_smoothed_track_json)
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
forward = simulate_walk(rectangular_walk(20.0, 12.0, 10), beacons,
                        noise_db=2.0, seed=7)
reverse = simulate_walk(
    list(reversed(rectangular_walk(20.0, 12.0, 10))), beacons,
    noise_db=2.0, seed=11)
tracker = MultiDeviceTracker(beacons)
for i, step in enumerate(forward):
    tracker.feed("tag-1", step["rssi"], float(i))
for i, step in enumerate(reverse):
    tracker.feed("tag-2", step["rssi"], float(i))
export_smoothed_multi_track_json(tracker.tracks(),
                                 "ward-a-and-b-smoothed.json")
# or per device, from rows already exported:
# smooth_track_rows(load_track_json("ward-a-track.json"))
```

`smooth_track_rows(rows)` takes a row list as `track_rows`
produces — or as `load_track_json` / `load_track_csv` loads
back — and returns new rows with only the (x, y) revised:
the timestamp, the floor, the confidence ellipse, the beacons
used and excluded, the battery, the forecasts, the drift state
and the coverage are the recorded step's own, carried
unchanged. The ellipse is the live estimate's, not the
smoothed position's, so it still reads as wide as the live
geometry was. `smoothed_track_to_dict` /
`smoothed_multi_track_to_dict` and
`export_smoothed_track_json` / `export_smoothed_track_csv` /
`export_smoothed_multi_track_json` /
`export_smoothed_multi_track_csv` build and write the smoothed
export directly from recorded tracks, and
`MultiDeviceTracker.export_smoothed_track_json` /
`export_smoothed_track_csv` write the combined smoothed file
from the tracker — the same file shape, format and version as
the raw export, so the smoothed file loads back with
`load_track_json` / `load_track_csv` and renders in the
overlay and the replay exactly like the raw one, with a
`smoothed` flag and the `smoothing_method` in the JSON header
so the file says it is smoothed instead of looking like a raw
export. Rows from several devices are smoothed per device, so
one tag's walk never pulls another tag's positions, and a
series that changes floor is split at the change and each run
smoothed on its own — the live filter resets on a floor
change, so the smoother does too — instead of smoothing
across two planes. `method="moving_average"` runs the
moving-average filter over the series instead, the same
opt-out the engine offers; on a track that is already
live-filtered it adds lag and measures worse than the raw
track, so the Rauch-Tung-Striebel method is the default. The
smoother's measurement noise is a parameter too —
`measurement_noise_m`, the standard deviation in metres of
the estimates being smoothed, defaulting to the measured
2 m (see the calibrated noise model below) — and it is
ignored by the moving-average method, which has no noise
model. The
CLIs export the smoothed file alongside the raw one:

```sh
python3 -m beacon.multi_device --demo --export-json ward-a-and-b.json --export-smoothed-json ward-a-and-b-smoothed.json
python3 -m beacon.tracking --demo --export-smoothed-json ward-a-track-smoothed.json
```

Measured behaviour (v0.48.0, re-measured in v0.56.0): on the
two-device demo walk the smoothed export cuts tag-1's mean
error from 2.16 m to 1.29 m and tag-2's from 1.72 m to 0.98 m
— overall 1.94 m to 1.14 m over the 80 located steps — and on
the single-device demo walk it cuts the mean on every seed 1,
2, 3, 7, 11 (seed 1: 1.97 m to 1.15 m; seed 2: 2.57 m to
1.60 m; seed 3: 2.63 m to 1.72 m; seed 7: 2.16 m to 1.29 m;
seed 11: 1.83 m to 1.04 m). The moving-average opt-out on the
same single-device walk measures 2.93 m against the raw
2.16 m — worse than doing nothing, which is why it stays the
opt-out.

## Smoothed track on the ward-map overlay and replay

The smoothed export is a file; a dashboard still has to see
the smoothed path next to the raw one. `render_map_overlay`
and `render_track_replay` both take the smoothed export's
rows — `smoothed_rows`, as `load_track_json` loads a smoothed
export file — and draw each device's smoothed track alongside
its raw one: on the overlay a dashed trail in that device's
own colour, the same colour as its raw trail, with a hollow
dot per smoothed point; in the replay a hollow dot gliding
along the smoothed positions on the same key times as the raw
dot, over a dashed trail in the device's own colour, with the
legend keying each device's smoothed series. The renders never
smooth the raw rows themselves — they draw the export's own
(x, y), so the overlay and the replay cannot disagree with the
export about where the smoothed track went, and a smoothed
file from a different walk (a device the track never had, a
device missing, a different step count, or different
timestamps) is refused instead of drawn over the wrong track.
The smoothed trail in the replay is drawn whole from the
start, so it reads as where the smoothed path ends up while
the raw trail draws itself; the ellipses stay on the raw
frames only, since the ellipse is the live estimate's, not
the smoothed position's. With no smoothed rows both renders
are exactly as before — a single-device track is byte-identical
to the render without smoothing.

```sh
python3 -m beacon.cli --map-overlay ward-a-and-b.json --map-smoothed ward-a-and-b-smoothed.json --map-output ward-a-and-b-map.svg
python3 -m beacon.cli --map-overlay ward-a-and-b.json --map-smoothed ward-a-and-b-smoothed.json --map-replay --map-output ward-a-and-b-replay.svg
```

Measured behaviour (v0.49.0, re-measured in v0.56.0): on the
two-device demo walk the dashed trails on the overlay,
unprojected back to metres, score exactly the smoothed
export's numbers — tag-1 1.29 m against the raw 2.16 m, tag-2
0.98 m against 1.72 m, overall 1.14 m against 1.94 m over the
80 located steps — and on the single-device demo walk the
rendered smoothed trail scores 1.29 m against the raw 2.16 m
on seed 7. The improvement the map shows is the improvement
the export measured, not a second opinion.
The roadmap grows as new needs surface — the smoothed-track
rendering on the overlay and the replay is the latest addition.

## Smoothed-track accuracy report

The overlay and the replay draw the smoothed track, and the
export measures it — but until now nothing scored it the way
the raw track is scored, so the improvement the map showed
had no report of its own. `evaluate_smoothed_multi_device_track`
scores every device's recorded track against its own ground
truth after smoothing, in the same report shape as
`evaluate_multi_device_track`: one `TrackReport` per device
plus the overall report over every device's located steps
pooled together — mean, median, 90th percentile and worst
error, plus coverage, and floor accuracy when the truth
carries floors — so the smoothed and raw reports read the
same way and a ward can compare them line for line. The
smoothing is the same `smooth_track_rows` the smoothed export
uses — each device's located steps re-run through the
Rauch-Tung-Striebel smoother (or the moving-average opt-out,
`method="moving_average"`, the same opt-out the engine
offers) and written back onto the track's located steps in
order — so the report scores exactly the positions the
overlay and the replay draw from the smoothed export, and the
scoring is the shared `evaluate_multi_device_track` itself,
so the raw and smoothed reports cannot disagree about what
counts as an error. A step too thin to locate stays
unlocated, so the coverage is the raw track's and the smoothed
report never claims a step the tracker never located. The CLI
scores the demo walks the same way, alongside the raw report:

```sh
python3 -m beacon.multi_device --demo --evaluate --evaluate-smoothed
python3 -m beacon.multi_device --demo --evaluate-smoothed-json smoothed-report.json
```

`--evaluate-smoothed` prints the smoothed report under a
"Smoothed track (Rauch-Tung-Striebel):" heading after the raw
one, and `--evaluate-smoothed-json PATH` writes it as JSON
with a `smoothed` flag and the smoothing method, so the
verdict is available from the command line instead of only in
code. Both need `--demo`, like `--evaluate`: a stream has no
ground truth to score against.

Measured behaviour (v0.50.0, re-measured in v0.56.0): on the
two-device demo walk the smoothed report cuts tag-1's mean
error from 2.16 m to 1.29 m (median 1.01 m, p90 2.73 m, worst
3.37 m) and tag-2's from 1.72 m to 0.98 m (median 0.80 m, p90
1.93 m, worst 2.85 m) — overall 1.94 m to 1.14 m (median
0.90 m, p90 2.40 m, worst 3.37 m) over the 80 located steps —
the same numbers the smoothed export and the rendered trails
measured, so the report, the export and the map now all
agree. The moving-average opt-out on the same walk measures
2.74 m against the raw 1.94 m — worse than doing nothing,
which is why it stays the opt-out.
The roadmap grows as new needs surface — the smoothed-track
accuracy report is the latest addition.

## Scoring a smoothed track file

The smoothed report scores the demo walks, but a ward that
recorded a real walk has a file, not a demo — a smoothed
export from a shift, and a ground truth from wherever the
walk's true positions are known. `--evaluate-smoothed-file`
scores that file from the command line, with no demo
involved: it loads the smoothed export (JSON or CSV, as
`--export-smoothed-json` / `--export-smoothed-csv` write it),
aligns its rows to the ground truth, and prints the same
per-device + overall report as `--evaluate-smoothed` — one
line per device plus the overall line over every device's
located steps pooled together — and
`--evaluate-smoothed-file-json PATH` writes the same report
as JSON, with a `smoothed` flag and the smoothing method,
so the verdict is available from the command line instead of
only in code.

The ground truth is a JSON file mapping each device id to
its true positions, one point per step of the walk, in step
order, each point carrying its timestamp on the same clock
as the track file's rows:

```json
{"tag-1": [{"t": 0.0, "x": 1.0, "y": 2.0},
           {"t": 1.0, "x": 1.5, "y": 2.5, "floor": 0}],
 "tag-2": [...]}
```

Rows are matched to truth steps by timestamp, not by
position in the file, so the alignment survives a step too
thin to locate: a truth step with no row stays unlocated and
counts against the coverage, exactly as the live track would.
The scoring itself is the shared `evaluate_multi_device_track`
over the file's own positions — the file is already smoothed,
so it is scored as it stands, not smoothed a second time —
which is what makes the file report and the demo's smoothed
report the same report: the same scorer, the same fields,
the same numbers for the same walk. As a library,
`load_ground_truth` reads the truth file,
`tracks_from_export_rows` rebuilds the per-device tracks
aligned to it, and `load_smoothed_track_file` loads the
export with its smoothing method. Since v0.138.0 all three
validate the whole input before anything is scored: finite
truth coordinates with an int floor or none, timestamps in
step order, rows meeting the export's one row standard, and
a row coverage that agrees with the truth's step count — a
bool or string number, a nan position, mixed named/unnamed
rows or a repeated JSON key reject the whole load instead
of scoring a misread file.

```sh
python3 -m beacon.multi_device --demo --export-smoothed-json ward-a-smoothed.json
python3 -m beacon.multi_device --evaluate-smoothed-file ward-a-smoothed.json --ground-truth ward-a-truth.json
python3 -m beacon.multi_device --evaluate-smoothed-file ward-a-smoothed.json --ground-truth ward-a-truth.json --evaluate-smoothed-file-json ward-a-smoothed-report.json
```

A JSON file whose header does not say `smoothed` is refused
rather than scored — a raw export scored as a smoothed one
would report the live filter's numbers under the smoother's
name — and a file and a truth that disagree about the walk
are refused too: a row whose timestamp has no truth step, a
device the truth names but the track never had, or rows with
no device when the truth names more than one. A single-device
export with no device on its rows scores against the truth's
single device. A CSV export carries no smoothing marker in
its columns, so it loads unchecked and the report records
the default RTS method — the file is assumed to be the
smoothed export the flag asks for. The rebuilt positions
carry the row's timestamp, (x, y), floor, ellipse, beacons
used and excluded, and battery; the forecast flags and drift
state are not rebuilt, since the report scores positions,
not the monitor.

Measured behaviour (v0.51.0, re-measured in v0.56.0): scoring
the demo's own smoothed export file reproduces the demo's
smoothed report exactly — tag-1 1.29 m, tag-2 0.98 m, overall
1.14 m over the 80 located steps, in JSON and in CSV — and a
track starved of one step scores 39 of 40 located on that
device, coverage 0.98, instead of silently dropping the step
from the denominator.
The roadmap grows as new needs surface — scoring a smoothed
track file is the latest addition.

## Smoothed-track accuracy in the demo summary

The multi-device demo prints its smoothed report, but the
single-device demo summary scored only the raw walk — the
smoothed track the overlay and the replay draw had no number
next to it. The demo now prints both: the raw summary as
before, then the smoothed summary under a
"Smoothed track (Rauch-Tung-Striebel):" heading, in the same
fields as the multi-device smoothed report — steps, located
steps, coverage, mean, median, 90th percentile and worst
error — so the single-device and multi-device views read the
same way. `evaluate_smoothed_live_track` scores one track
the same way `evaluate_smoothed_multi_device_track` scores
several: each device's located steps re-run through the same
`smooth_track_rows` the smoothed export uses, then scored by
the shared `evaluate_live_track`, so the raw and smoothed
summaries cannot disagree about what counts as an error, and
the demo's smoothed line is printed with the shared
`format_report_line`, so it cannot disagree with the library
report either. A step too thin to locate stays unlocated, so
the coverage is the raw walk's.

```sh
python3 -m beacon.cli --steps 10 --noise 2.0 --seed 7
```

Measured behaviour (v0.52.0, re-measured in v0.56.0): on the
default demo walk the smoothed summary cuts the mean error
from 2.16 m to 1.29 m (median 1.01 m, p90 2.73 m, worst
3.37 m) over the 40 located steps — the same numbers tag-1
scores in the multi-device smoothed report, since it is the
same forward walk, seed 7 — and smoothing helps on every
seed (1, 2, 3, 7, 11: raw 1.83–2.63 m, smoothed 1.04–1.72 m).
The moving-average opt-out smoothed over a Kalman track
measures 2.93 m against the raw 2.16 m — worse than doing
nothing, which is why it stays the opt-out — and smoothing a
moving-average walk helps a little (2.73 m to 2.54 m) but
stays worse than the Kalman default.
The roadmap grows as new needs surface — the smoothed-track
accuracy in the demo summary is the latest addition.

## Smoothed-track uncertainty ellipses on the overlay and replay

The smoothed track on the map and in the replay showed where
the smoothing put the device, but not how much the smoothing
trusted each revised position: the ellipses drawn were the
live estimate's, on the raw frames only. Each smoothed export
row now carries its own 95% ellipse — the
Rauch-Tung-Striebel smoother's posterior covariance at that
step (see `beacon.uncertainty.ellipse_from_covariance`), so
the ellipse is the smoother's own, tightened by the
observations that came after, instead of the live geometry's
reused at the new point — and the overlay draws one dashed
ellipse per smoothed point, in that device's own colour, while
the replay animates one per frame with the smoothed dot, with
a legend entry for it. The moving-average opt-out has no
covariance, so its smoothed rows carry no smoothed ellipse
and draw none — and a step whose smoothed covariance was
degenerate draws none either, rather than a made-up one. The
ellipses are the export's own data, like the smoothed
positions: the overlay and the replay draw what the smoothed
file says, and a smoothed file from a different walk is
refused instead of drawn.

```sh
python3 -m beacon.multi_device --demo --export-smoothed-json ward-a-smoothed.json
python3 -m beacon.cli --map-overlay ward-a-track.json --map-smoothed ward-a-track-smoothed.json --map-output ward-a-track.svg
python3 -m beacon.cli --map-overlay ward-a-track.json --map-smoothed ward-a-track-smoothed.json --map-replay --map-output ward-a-track-replay.svg
```

Measured behaviour (v0.53.0, re-measured in v0.56.0): on the
default demo walk the smoothed ellipse averages 1.82 m
semi-major against the raw ellipse's 6.32 m — the smoother
has seen the observations that came after, so it trusts each
revised position far more than the live geometry did — and
the overlay draws all 40 and the replay animates all 40,
from the JSON export and from the CSV export alike. The
smoothed ellipse is still near-circular on every seed
(semi-minor 1.82 m too) — the per-step noise is isotropic at
each step, so it still carries almost no orientation, unlike
the raw geometry ellipse, which stretches along the weak axis —
but its 95% claim is now an honest one: with the per-step
geometry noise (v0.56.0) 29 of the 40 true positions fall
inside the smoothed ellipse on the demo walk (25–36 across
seeds 1, 2, 3, 7, 11), against 33 of 40 inside the raw
ellipse. Before the calibration it was 20 of 40 on seed 7
(6–20 across seeds) at 1.14 m semi-major: the filter assumed
1 m measurement noise while the live estimates err by about
2 m, so the ellipse read tighter than the track's actual
accuracy. It still does not cover a full 95% on seeds 2 and
3 (26 and 25 of 40) — the per-step noise varies in size with
the geometry but stays isotropic at each step, so the ellipse
still cannot stretch along the weak axis, and the interval
stays an approximation, just a per-step one now.
The roadmap grows as new needs surface — the smoothed-track
uncertainty ellipse on the overlay and replay is the latest
addition.

## Calibrated smoother noise model

A 95% ellipse is a promise, and the smoother was breaking
it: its filter assumed 1 m measurement noise while the live
estimates it smooths err by about 2 m, so the smoothed
ellipse covered far fewer than 95% of the true positions —
20 of 40 on the demo walk, 6–20 across seeds. The fix is the
noise model, not the positions: the smoothing path now takes
a `measurement_noise_m` parameter — the standard deviation,
in metres, of the position estimates being smoothed — and
defaults it to the measured value
`MEASURED_MEASUREMENT_NOISE_M` (2.0 m, from
`beacon.filter`), squared into the Kalman filter's
measurement-noise variance. The parameter is plumbed through
the whole smoothing path — `smooth_track_rows`,
`smoothed_track_to_dict` / `smoothed_multi_track_to_dict`,
the four `export_smoothed_*` writers,
`MultiDeviceTracker.export_smoothed_track_json` /
`export_smoothed_track_csv`, and
`evaluate_smoothed_live_track` /
`evaluate_smoothed_multi_device_track` — so the overlay, the
replay, the export and the reports all draw and score the
same calibrated track, and passing 1.0 reproduces the old
numbers exactly. A non-positive value raises instead of
smoothing on a made-up noise, and the moving-average
opt-out ignores the parameter, since it has no noise model.
The live filter keeps its 1 m default: its positions carry no
covariance-based ellipse of their own, so the overconfidence
never showed there, and `PositioningEngine.smooth_walk` still
runs through the live filter and returns positions only.

```python
from beacon import smooth_track_rows
from beacon.export import load_track_json

smoothed = smooth_track_rows(load_track_json("ward-a-track.json"))
# or, on a space whose estimates err differently:
# smooth_track_rows(rows, measurement_noise_m=1.5)
```

Measured behaviour (v0.54.0): on the default demo walk the
smoothed ellipse widens from 1.14 m to 1.90 m mean semi-major
and now covers 30 of 40 true positions on seed 7 (21–37
across seeds 1, 2, 3, 7, 11), against 33 of 40 inside the raw
ellipse. The positions move too — a filter that trusts its
measurements less leans harder on its velocity model — and
the move is a small improvement, not a retune: the smoothed
mean error falls from 1.45 m to 1.34 m on seed 7 (1.26 m,
1.64 m, 1.92 m, 1.34 m, 1.11 m across seeds 1, 2, 3, 7, 11),
and the two-device report from 1.25 m to 1.13 m overall. The
honest limit stays honest: seeds 2 and 3 still cover only 26
and 21 of 40, because one isotropic number cannot capture
geometry-dependent error — the ellipse is calibrated to the
average error, not to each step's — so the interval is an
honest approximation, not a guarantee.
The roadmap grows as new needs surface — the calibrated
smoother noise model is the latest addition.

## The smoother noise on the command line

The noise value is a library parameter, but a ward dashboard
that only runs the CLIs had no way to set it — the smoothing
path always used the calibrated 2 m. `--smoothing-noise-m`
exposes it on every CLI that smooths: the single-device demo
summary (`python -m beacon.cli`), the live tracker's smoothed
exports (`python -m beacon.tracking --demo
--export-smoothed-json`), and the multi-device smoothed
exports and smoothed demo reports (`python -m beacon.multi_device
--demo --evaluate-smoothed`, `--export-smoothed-json` /
`--export-smoothed-csv`) — the same parameter the library
already takes, so the overlay, the replay, the export and the
reports all honour one value: smooth a track with the flag and
the file the overlay and the replay draw is the track the
report scores. It defaults to the calibrated
`MEASURED_MEASUREMENT_NOISE_M` (2.0 m), and a non-positive
value is rejected by the parser instead of smoothing on a
made-up noise. A track file scored with
`--evaluate-smoothed-file` is already smoothed, so the flag
does not re-smooth it — re-export the track with the flag
instead.

```sh
python3 -m beacon.cli --smoothing-noise-m 1.0
python3 -m beacon.tracking --demo --export-smoothed-json ward-a-track-smoothed.json --smoothing-noise-m 1.5
python3 -m beacon.multi_device --demo --evaluate-smoothed --smoothing-noise-m 1.0
```

Measured behaviour (v0.55.0): `--smoothing-noise-m 1.0`
reproduces the pre-0.54.0 numbers exactly — the single-device
smoothed mean error goes back from 1.34 m to 1.45 m on the
demo walk, the two-device overall mean from 1.13 m to 1.25 m,
and the smoothed ellipse from 1.90 m to 1.14 m mean
semi-major. The flag does not fix the honest limit from
v0.54.0: one isotropic number still cannot capture
geometry-dependent error, so seeds 2 and 3 still cover only 26
and 21 of 40 inside the smoothed ellipse — the flag lets a
space whose estimates err differently calibrate to its own
average error, it does not make the interval per-step.
The roadmap grows as new needs surface — the smoother noise
on the command line is the latest addition.

## Per-step geometry-aware smoother noise

One isotropic number cannot capture geometry-dependent error:
the smoother's noise was calibrated to the measured 2 m, but
seeds 2 and 3 still covered only 26 and 21 of 40 inside the
smoothed ellipse, because a step located by beacons clustered
on one side errs more than a step pinned down from all sides.
The smoothing path now defaults to a per-step noise: each step
is fed with the RMS sigma of its own live confidence ellipse
(`beacon.uncertainty.ellipse_rms_sigma` — the root-mean-square
of the standard deviations along the ellipse's axes, so a
stretched ellipse means a larger sigma), and the Kalman
filter's `update` takes that step's variance as an override
for that update only. A step with no live ellipse (degenerate
geometry) falls back to the measured 2 m for that step, so a
track that carries no ellipses at all smooths exactly like
the scalar 2 m. Passing an explicit `measurement_noise_m`
selects one scalar noise for every step instead — 1.0
reproduces the pre-0.54.0 numbers exactly, 2.0 the
v0.54.0/v0.55.0 calibrated ones — and the moving-average
opt-out ignores the parameter, since it has no noise model.
The single-device demo summary now attaches each step's
raw-geometry ellipse to its positions, so the demo itself
smooths on the per-step noise instead of falling back to the
scalar; the live tracker already carried the ellipse, so its
exports needed no change. The flag follows the same rule:
omit `--smoothing-noise-m` for the per-step noise, pass a
value for one scalar noise.

```sh
python3 -m beacon.cli
python3 -m beacon.cli --smoothing-noise-m 1.0
python3 -m beacon.multi_device --demo --evaluate-smoothed
```

Measured behaviour (v0.56.0): on the default demo walk the
smoothed mean error falls from 1.34 m to 1.29 m (median
1.01 m, p90 2.73 m, worst 3.37 m) and the smoothed ellipse
from 1.90 m to 1.82 m mean semi-major, covering 29 of 40 true
positions; the per-step sigmas run from 1.2 m on
geometrically strong steps to 3.7 m on weak ones, averaging
about 2.0 m — the same average the scalar was calibrated to,
so the change varies the noise per step instead of changing
it. The mean error improves on every seed (1, 2, 3, 7, 11:
1.26 m to 1.15 m, 1.64 m to 1.60 m, 1.92 m to 1.72 m,
1.34 m to 1.29 m, 1.11 m to 1.04 m) and total coverage rises
from 147 to 152 of 200 — seed 3's 21 of 40 becomes 25 —
while seed 2 stays at 26 of 40. The honest limit is the
reverse walk: the two-device overall mean is flat (1.13 m to
1.14 m), because tag-2's reverse walk gets slightly worse,
0.92 m to 0.98 m, while tag-1 improves 1.34 m to 1.29 m —
the per-step noise is a better default on the forward walks,
not a universal win. The full anisotropic version was tried
and abandoned: feeding each step its whole ellipse covariance
made most smoothed covariances degenerate (the backward
recursion's subtraction drives the minor eigenvalue
non-positive when the filter is overconfident along one
axis), so the per-step noise stays isotropic and the smoothed
ellipse stays near-circular — its size now follows the step's
geometry, its shape still does not.
The roadmap grows as new needs surface — the per-step
geometry-aware smoother noise is the latest addition.

## A numerically stable anisotropic smoother

The full anisotropic version failed on numerics, not on the
idea: the forward pass updated its covariance with the short
form `(I - K H) P`, which is not symmetric by construction,
so rounding drifted it off symmetry and off
positive-definiteness, and the smoother's backward subtraction
finished the job. This version fixes the numerics instead of
abandoning the idea. The filter's covariance update is now
the Joseph form, `(I - K H) P (I - K H)^T + K R K^T`, which
keeps the covariance symmetric and positive semi-definite by
construction; every stored covariance is symmetrised after
each step; and the smoother's backward pass symmetrises each
smoothed covariance and floors its position block's
eigenvalues at a small positive value (1 mm standard
deviation), so a degenerate smoothed covariance can never
leave a step without an ellipse. `KalmanFilter.update` takes
the full per-step covariance as `measurement_covariance` — a
symmetric positive-definite 2x2 matrix, so a step can be
trusted more along its strong axis than its weak one — and
`ellipse_covariance(ellipse)` builds that matrix from a live
confidence ellipse, the inverse of `ellipse_from_covariance`.

```python
from beacon import KalmanFilter, ellipse_covariance

kalman = KalmanFilter(measurement_noise=4.0)
for position, ellipse in zip(positions, ellipses):
    kalman.update(position,
                  measurement_covariance=ellipse_covariance(ellipse))
smoothed = kalman.smooth_with_covariance()
```

Measured behaviour (v0.57.0): the numerics are fixed — zero
degenerate smoothed covariances on all five demo seeds, where
the v0.56.0 attempt degenerated 33–37 of 40 per walk — and
the smoothed ellipses are genuinely anisotropic now, with a
mean axis ratio of 1.51 on the demo walk against 1.00 for the
near-circular isotropic ones (mean semi-major 1.75 m, mean
semi-minor 1.17 m). The eigenvalue floor never fires on the
demo walks: the Joseph form and the symmetrisation alone keep
every covariance healthy, so the floor is a backstop for
other walks, not a correction to these numbers. But the
anisotropic weighting still measures worse than the per-step
isotropic noise it was meant to replace, on both figures that
matter:

| seed | anisotropic mean | isotropic mean | anisotropic inside | isotropic inside |
|---|---|---|---|---|
| 1 | 1.37 m | 1.15 m | 21/40 | 36/40 |
| 2 | 1.59 m | 1.60 m | 19/40 | 26/40 |
| 3 | 2.05 m | 1.72 m | 15/40 | 25/40 |
| 7 | 1.85 m | 1.29 m | 19/40 | 29/40 |
| 11 | 1.14 m | 1.04 m | 29/40 | 36/40 |
| total | 1.60 m | 1.36 m | 103/200 | 152/200 |

Blending the anisotropic covariance halfway toward its own
isotropic RMS gives 1.38 m and 143 of 200; a quarter blend
gives 1.36 m and 150 of 200 — closer, still not beating the
isotropic default. The reason is what the smoother is fed:
live-filtered positions, whose error is dominated by the
filter's own dynamics and lag, not by the instantaneous
trilateration geometry — so the raw ellipse's shape misweights
the steps, trusting the "strong" axis too much in a direction
the filtered error does not follow, and the stretched
ellipses end up overconfident in the wrong direction. The
default therefore stays the per-step isotropic noise, and the
smoothed ellipses the overlay and the replay draw stay
near-circular. The anisotropic path is available at the
filter level, numerically stable, for a space where the
geometry does follow the filtered error — and the numbers
above are pinned in the tests, so a future change cannot
silently claim the anisotropic default wins.
The roadmap grows as new needs surface — the numerically
stable anisotropic smoother is the latest addition.

## Drift classification on multi-floor walks

The drift monitor used to reject multi-floor positions: a beacon
heard through a floor slab reads ~15 dB weaker than the path-loss
model predicts, so the slab looked like drift, and the live
tracker worked around it by feeding the monitor only the current
floor's beacons. The monitor is now floor-aware instead.
`DriftMonitor.observe` takes `(x, y, floor)` — a two-tuple still
means floor 0 — and the predicted RSSI is the 3D distance (3 m
of vertical separation per floor, `floor_height_m`) minus the
slab attenuation for a beacon on a different floor
(`floor_attenuation_db`, 15 dB), the same model the simulator
uses, so a healthy beacon heard through a slab reads as healthy.
Revisit pairs only match readings on the same floor, so a reading
upstairs never counts as revisiting the same spot downstairs. The
tracker passes the live position with its floor now, so a
floor-1 beacon is no longer read as 15 dB of drift the moment the
device goes upstairs.

```python
from beacon import DriftMonitor
from beacon.simulate import simulate_multifloor_walk, two_floor_walk

monitor = DriftMonitor(beacons)   # beacons on floors 0 and 1
for step in simulate_multifloor_walk(
        two_floor_walk(20, 12, 10), beacons, noise_db=2.0, seed=7):
    monitor.feed(step)   # step["true"] is (x, y, floor)
monitor.classifications()   # one verdict per beacon
```

```sh
python3 -m beacon.cli --drift-classify --multifloor --seed 7
python3 -m beacon.cli --drift-classify --multifloor --seed 7 --battery-degrade D
python3 -m beacon.cli --drift-classify --multifloor --seed 7 --move-beacon D:5,-5
```

`--multifloor` walks the two-floor ward twice — each floor's loop
twice, so revisits exist per floor — and classifies all eight
beacons. The window matters as much as the floor model: the
classifier's evidence is the rolling window, and the default
20-reading window only ever sees one floor's half-loop, where the
slab compresses the moved signature below its threshold — a moved
beacon reads `uncertain` on 4 of 5 seeds. The demo's window spans
a full two-floor cycle instead (80 readings at 10 steps per side),
and then the verdicts match the single-floor table. The verdict
follows the window, not the beacon: classified halfway through
the walk, at the end of the floor-0 pass with the window on D's
own floor, the moved beacon reads `moved` on 4 of 5 seeds; by the
end of the walk the window has moved upstairs and the same beacon
reads `uncertain` on 4 of 5.

Measured behaviour (v0.58.0): on the doubled two-floor walk,
2 dB RSSI noise, beacon D, seeds 1, 2, 3, 7, 11 — the other
seven beacons stay `healthy` in every scenario:

| scenario | verdicts |
|---|---|
| healthy | `healthy` 5/5 (mean -0.11 to +0.30 dB, revisit -0.03 to +0.48 dB, 80 pairs) |
| D draining, 0.3/hr | `battery-sag` 5/5 (mean -1.65 to -2.46 dB, revisit delta -1.14 to -2.02 dB); no alarm, the mean never reaches 5 dB |
| D moved (0, 12) to (5, 7) | `moved` 4/5 (mean +3.71 to +4.13 dB, spread 2.55 to 2.89 dB); seed 2 `uncertain` (spread 2.32 dB, under the 2.5 dB threshold) |
| D with 5 dB extra noise | `noisy` 5/5 (spread 4.76 to 5.92 dB) |
| D steady -6 dB offset | `uncertain` 5/5 (mean -5.70 to -6.11 dB), alarming on D throughout |

The misses are the same honest limits as the single-floor table,
not new bugs: a move's spread is compressed by the slab on the
other floor, so seed 2 falls just under the moved threshold, and
the slow sag's mean never reaches the 5 dB alarm threshold, so
the alarm misses it and only the classifier catches it. The
steady offset is actually cleaner here than on the single-floor
walk — `uncertain` on 5/5, where the single-floor walk misreads
one seed as a sag — because the longer window averages the noise
fluke out. What the longer window did not fix was a verdict taken
mid-walk on the wrong floor: the per-floor window below is that
step — the classifier always sees each beacon on its own floor
now, not a sharper threshold.
The roadmap grows as new needs surface — drift classification
on multi-floor walks is the latest addition.

## Per-floor classification window

The drift monitor's window used to be one window per beacon,
mixing readings from every floor the device visited. The
classifier's evidence is the window, so on a multi-floor walk the
verdict followed whichever floor the window happened to cover:
classified halfway through the walk, at the end of the floor-0
pass with the window on D's own floor, the moved beacon read
`moved` on 4 of 5 seeds; by the end of the walk the window had
moved upstairs and the same beacon read `uncertain` on 4 of 5.
The window is per floor now. Each beacon keeps one rolling
window per floor it was heard on, and `classify` — and the alarm
— read the window for the beacon's own floor by default, the
floor the beacon is mounted on, so the verdict always rests on
the beacon's own geometry. `classify(id, floor=...)`,
`status(id, floor=...)` and `alarm(id, floor=...)` read another
floor's window instead, for inspection, and the classification
carries the floor it was taken on (`DriftClassification.floor`,
in the exported rows too — files written before per-floor windows
load with the floor defaulting to 0). A beacon never heard on its
own floor is `uncertain` — no readings to classify — not
healthy, and the reason names the floor.

```python
monitor.classify("D")          # D's own floor (floor 0)
monitor.classify("D", floor=1) # the same beacon, seen through the slab
```

```sh
python3 -m beacon.cli --drift-classify --multifloor --seed 7
python3 -m beacon.cli --drift-classify --multifloor --seed 7 --move-beacon D:5,-5
```

Measured behaviour (v0.59.0): on the doubled two-floor walk,
2 dB RSSI noise, beacon D, seeds 1, 2, 3, 7, 11 — the other
seven beacons stay `healthy` in every scenario:

| scenario | verdicts |
|---|---|
| healthy | `healthy` 5/5 (mean -0.01 to +0.12 dB, revisit -0.14 to +0.79 dB, 41 pairs) |
| D draining, 0.3/hr | `healthy` 5/5 — the slow sag is missed on this walk (see below) |
| D moved (0, 12) to (5, 7) | `moved` 3/5 (mean +4.10 to +4.24 dB, spread 2.47 to 3.07 dB); seeds 1 and 2 `uncertain` (spread 2.47 and 2.50 dB, just under the 2.5 dB threshold) |
| D with 5 dB extra noise | `noisy` 5/5 (spread 4.48 to 6.11 dB) |
| D steady -6 dB offset | `uncertain` 5/5 (mean -5.88 to -6.01 dB), alarming on D throughout |

The verdict no longer follows the window: classified at the end
of the floor-0 pass and at the end of the walk, the moved beacon
reads the same on every seed — `moved` on 1, 2, 7, 11 and
`uncertain` on 3 at the default 20-reading window, `uncertain`
on 1 and 2 and `moved` on 3, 7, 11 at the demo's 80-reading
window — because the own-floor window does not change while the
device is upstairs. And the default window now catches the move
it used to miss: the default 20 readings are the last 20 on the
beacon's own floor — the old window held the last 20 readings of
the walk, which were all taken upstairs, on the wrong floor for
D — so the moved beacon reads `moved` on 4 of 5 seeds (seed 3
`uncertain`: its revisit delta is +1.20 dB, so the moved call,
which needs a stable revisit, does not fire).

The slow sag is the honest cost. The old mixed window borrowed
the more-drained cross-floor tail — readings taken later in the
walk, at a lower battery — which pulled the window's mean past
the -1.5 dB sag gate. The own-floor window averages the fresh
first loop with the drained second loop, so the mean stays at
-0.60 to -0.79 dB and the gate blocks the verdict, even though
the revisit delta still measures the decline (-1.50 dB on seeds
1 and 11). The walk ends upstairs, so D's own-floor window never
sees the most-drained readings at all — the last quarter of the
walk is on the wrong floor for D. The fix is a longer history
(more loops on the beacon's own floor), not a sharper threshold:
as the window fills with drained readings, its mean crosses the
gate on its own.
The roadmap grows as new needs surface — the per-floor
classification window is the latest addition.

## Long-history drift classification

The per-floor window fixed the verdict following the window, and
left the slow sag behind: the own-floor window averages a fresh
loop with a drained one, so its mean never reaches the -1.5 dB
sag gate. The fix is a longer history, not a sharper threshold.
Each beacon now keeps a second window per floor — the long
window, `long_window` readings (the full history by default,
configurable per monitor, at least the short window and at most
the history) — and the sag check consults it. The long window is
consulted for the sag only, never for a move: a move's signature
is positional, not temporal, and the short window already carries
it. And it uses the same revisit thresholds as the short-window
test — a revisit delta below -1.0 dB, at least 1.5 standard errors
from zero, over at least 5 pairs — plus one guard: the beacon must
read weaker overall across the long history, its mean at least
1.5 standard errors below zero. A noise fluke that fakes a
revisit decline leaves the mean near zero, so it cannot borrow
this route: the single-floor healthy walk's seed 11 flukes a
-1.00 dB long revisit delta but its long mean is only -0.15 dB,
so it stays healthy. The noisy check runs first, so a noisy
beacon whose revisit delta flukes negative stays noisy, and a
moved beacon's revisit delta is near zero, so it cannot borrow
the route either. The alarm, the moved and noisy verdicts, and
the fast-sag fallback all still read the short window exactly as
before — fast detection does not wait for the long history.

```python
monitor = DriftMonitor(beacons, window=20, long_window=240)
```

```sh
python3 -m beacon.cli --drift-classify --multifloor --seed 7
python3 -m beacon.cli --drift-classify --multifloor --seed 1 --battery-degrade D --long-window 120
```

Measured behaviour (v0.60.0): on the doubled two-floor walk,
2 dB RSSI noise, beacon D, seeds 1, 2, 3, 7, 11 — the other
seven beacons stay `healthy` in every scenario, and the
single-floor table is unchanged (the slow sag still reads
`battery-sag` 5/5 there, healthy 5/5, the steady offset still
misread as a sag on seed 11 through the short window):

| scenario | verdicts |
|---|---|
| healthy | `healthy` 5/5 (mean -0.01 to +0.12 dB, revisit -0.14 to +0.79 dB, 41 pairs) |
| D draining, 0.3/hr | `battery-sag` 2/5 (seeds 1 and 11; mean -0.67 to -0.79 dB, revisit delta -1.50 dB); seeds 2, 3 and 7 `healthy` (revisit -0.87, -0.19 and -0.48 dB) — no alarm, the mean never reaches 5 dB |
| D moved (0, 12) to (5, 7) | `moved` 3/5 (mean +4.10 to +4.24 dB, spread 2.47 to 3.07 dB); seeds 1 and 2 `uncertain` (spread 2.47 and 2.50 dB, just under the 2.5 dB threshold) |
| D with 5 dB extra noise | `noisy` 5/5 (spread 4.48 to 6.11 dB) |
| D steady -6 dB offset | `uncertain` 5/5 (mean -5.88 to -6.01 dB), alarming on D throughout |

The three misses are honest limits, not a threshold to sharpen.
The inter-loop decline is only about 1.5 dB while each reading
carries 2 dB of noise plus up to 2.4 dB of extra battery noise by
the end of the walk, so on seeds 2, 3 and 7 the revisit pairs
genuinely do not show a decline — seed 3's is -0.19 dB — and no
statistic can separate that from a healthy beacon without more
history. More history is what fixes it: walk a third loop and
the window fills with drained readings until its mean crosses
the gate on its own, and the slow sag reads `battery-sag` on
5/5 seeds (mean -2.00 to -2.82 dB, revisit delta -1.71 to
-3.11 dB, 72 pairs). The long route's own guard is thin on seed
11 — its long mean of -0.67 dB clears the 1.5-standard-error gate
of -0.61 dB by 0.06 dB — which is the price of catching a slow
decline from two loops of data: the verdict rests on a decline
that is real but barely significant, and the reason says so,
citing the long history it was taken from.
The roadmap grows as new needs surface — the long-history
drift classification is the latest addition.

## A third loop for drift classification

The long-history fix caught the slow sag on two of five seeds
from two loops of data, and the v0.60.0 notes pointed at the
rest: walk a third loop and the window fills with drained
readings until its mean crosses the gate on its own. The
classifier could already do that — the monitor takes any
number of loops — but the demo could not: `--drift-classify`
hardcoded two loops. It takes `--loops N` now, walking the
loop N times instead of twice (the default is still 2, so the
existing demo is unchanged), on the single-floor loop and the
two-floor ward alike. One loop has no revisits, so the
classifier falls back to the trend over the longer history and
cannot rule a move out; fewer than one loop is rejected.

```sh
python3 -m beacon.cli --drift-classify --multifloor --seed 7 --battery-degrade D --loops 3
python3 -m beacon.cli --drift-classify --seed 7 --battery-degrade D --loops 3
python3 -m beacon.cli --drift-classify --seed 7 --loops 1
```

Measured behaviour (v0.61.0): on the tripled two-floor walk,
2 dB RSSI noise, beacon D, seeds 1, 2, 3, 7, 11 — the other
seven beacons stay `healthy` in every scenario:

| scenario | verdicts |
|---|---|
| healthy | `healthy` 5/5 (8/8 beacons on every seed) |
| D draining, 0.3/hr | `battery-sag` 5/5 (mean -2.00 to -2.82 dB, revisit delta -1.71 to -3.11 dB, 72 pairs) |
| D moved (0, 12) to (5, 7) | `moved` 4/5 (mean +3.98 to +4.48 dB, spread 2.59 to 3.07 dB); seed 2 `uncertain` (spread 2.48 dB, just under the 2.5 dB threshold) |

The third loop does what the notes said it would: the slow
sag reads `battery-sag` on 5/5 seeds, where two loops caught
only 2/5 — the extra loop's drained readings pull the
long-window mean to -2.00 to -2.82 dB, past the -1.5 dB gate,
and the revisit delta measures the decline at -1.71 to
-3.11 dB over 72 pairs. The moved beacon reads `moved` on
one more seed than the two-loop walk (4/5 instead of 3/5 at
the demo's 80-reading window), and seed 2 stays `uncertain`
for the same honest reason as before — its spread is 2.48 dB,
0.02 dB under the moved threshold. On the single-floor walk
a third loop keeps the sag at `battery-sag` 5/5 (mean -3.75
to -5.12 dB, revisit delta -2.72 to -5.16 dB, 20 pairs — the
20-reading window limits the pairs) and the healthy walk at
`healthy` 4/4.
The roadmap grows as new needs surface — the third loop for
drift classification is the latest addition.

## A longer history for the moved-beacon call

The third loop left one near-miss on the table: the moved
beacon on the tripled two-floor walk reads `moved` on 4/5
seeds, and seed 2 stays `uncertain` because its spread is
2.48 dB — 0.02 dB under the 2.5 dB moved threshold. The
threshold is not the problem: the spread in an 80-reading
window is an estimate, and it wobbles around the true value
by about that much from seed to seed. The fix is the same one
that caught the slow sag — consult the longer history the
monitor already keeps. `classify` now reads the moved gates
off the long window too, when it holds more readings than the
short one: the same spread above 2.5 dB, the same mean beyond
1.5 dB, the same stable revisit (delta within 1.0 dB over at
least 5 pairs) — a longer history, not a sharper threshold.
The noisy check still runs first, so a noisy beacon whose
long spread is wide stays `noisy`, and a sagging beacon's
revisit delta is strongly negative, so it cannot borrow the
moved route. The verdict's reason says which history it rests
on, and the reported mean, spread, delta and pair count stay
the short window's — the same convention as the long-history
sag verdict.

```sh
python3 -m beacon.cli --drift-classify --multifloor --seed 2 --move-beacon D:5,-5 --loops 3
python3 -m beacon.cli --drift-classify --seed 11 --move-beacon D:5,-5
```

Measured behaviour (v0.62.0): 2 dB RSSI noise, beacon D,
seeds 1, 2, 3, 7, 11 — the other beacons stay `healthy` in
every scenario:

| walk | verdicts |
|---|---|
| single-floor, D moved (0, 12) to (5, 7) | `moved` 5/5 (was 4/5 — seed 11 now `moved` from the longer history: short-window delta -1.84 dB over 20 pairs, long-window delta -1.00 dB over 41 pairs, inside the same 1.0 dB gate by 0.004 dB) |
| two-floor, D moved, `--loops 3` | `moved` 5/5 (was 4/5 — seed 2 now `moved` from the longer history: short-window spread 2.48 dB, long-window spread 2.57 dB over 120 readings, revisit delta +0.38 dB over 81 pairs) |
| two-floor, D moved, two loops | `moved` 3/5, unchanged — seeds 1 and 2 stay `uncertain` (spreads 2.47 and 2.50 dB), because the short window already holds the whole per-floor history there, so no longer history exists to consult; the fix is a third loop, not a sharper threshold |
| two-floor, D moved, default 20-reading window | `moved` 5/5 (was 4/5 — seed 3 now `moved` from the longer history: short-window delta +1.20 dB over 20 pairs, long-window delta +0.80 dB over 41 pairs) |
| two-floor, D draining 0.3/hr, `--loops 3` | `battery-sag` 5/5, unchanged |
| two-floor, healthy, `--loops 3` | `healthy` 5/5, unchanged |

The seed-11 single-floor call is honest about its margin:
the long-window delta clears the gate by 0.004 dB, so the
verdict is right but barely so — a different noise draw could
put it back to `uncertain`, and the reason cites the longer
history it was taken from, so the thinness is visible. The
two-loop two-floor miss is the remaining honest limit: with
only two loops the long window and the short window hold the
same 80 readings per floor, so there is no more history to
consult, and the verdict stays `uncertain` rather than
inventing a cause.
The roadmap grows as new needs surface — the longer history
for the moved-beacon call is the latest addition.
## A level-drop check for the sag call

The longer history fixed the moved beacon's seed-11 verdict, but
the steady offset's seed-11 misread was still untouched: a
steady -6 dB offset read as `battery-sag` on one seed of five,
because the noise itself drifts down -1.84 dB over that walk and
the revisit test reads that as a real decline. A longer history
does not fix this one — over 41 pairs the long revisit delta is
-1.00 dB, still past the same 1.0 dB gate by 0.005 dB — so the
fix is a second piece of evidence, not a sharper threshold on
the first. A sag is a process: the beacon's residual level falls
steadily from the start of the walk to the end, as the battery
drains. A steady offset is a level: weak from the first reading,
flat throughout. `classify` now requires, on both revisit-based
sag paths (the short window and the long history), that the
level actually fell across the walk — the mean of the last
quarter of the floor's long history at least 1.0 dB below the
mean of the first quarter, at least 1.5 standard errors from
zero, the same magnitude-plus-significance convention as the
revisit-delta gate. The classification carries the drop as
`level_drop_db`, and the sag reason cites it, so the evidence is
visible on every verdict; the export round-trips the new field,
and a file written before v0.63.0 loads with it null.

Two candidate discriminators were measured and rejected first.
A gap-dependence test — the decline should grow with the time
between the two visits of a revisit pair — has nothing to work
with on these walks: every pair spans exactly one loop (gap
~40 readings), so there is no gap variation to regress on. And
a within-half slope test — the decline should be sustained in
both halves of the walk — fails on the real sag itself: the
battery loses RSSI with the square of the charge used, so the
decline is concentrated in the second half, and the first half's
slope is near zero (+0.04 to -0.04 dB per reading) on every
seed. The quarter-level drop is the statistic that matches the
physics: compare the freshest readings against the most drained.

```sh
python3 -m beacon.cli --drift-classify --seed 11 --battery-degrade D
python3 -m beacon.cli --drift-classify --multifloor --seed 1 --battery-degrade D --loops 3
```

Measured behaviour (v0.63.0): 2 dB RSSI noise, beacon D,
seeds 1, 2, 3, 7, 11 — the other beacons stay `healthy` in
every scenario:

| walk | verdicts |
|---|---|
| single-floor, D steady -6 dB offset | `uncertain` 5/5 (was 4/5 — seed 11 now `uncertain`: short-window revisit delta still -1.84 dB, but the level only falls 0.75 dB from the first quarter to the last, against the 1.0 dB gate) |
| single-floor, D draining 0.3/hr | `battery-sag` 5/5, unchanged (level drops -1.68 to -4.48 dB, 2.05 to 4.93 standard errors) |
| single-floor, healthy / moved / noisy | unchanged: `healthy` 5/5, `moved` 5/5, `noisy` 5/5 |
| two-floor, D draining 0.3/hr, `--loops 3` | `battery-sag` 5/5, unchanged (level drops -3.50 to -5.37 dB) |
| two-floor, D draining 0.3/hr, two loops | `battery-sag` 2/5 (seeds 1 and 11), unchanged (level drops -2.03 and -3.11 dB) |
| two-floor, D steady -6 dB offset | `uncertain` 5/5, unchanged |

The seed-11 fix is honest about its margin: the offset's level
drop is -0.75 dB against a 1.0 dB gate — 0.25 dB of margin — and
its t is -1.46 against a -1.5 gate, so both gates exclude it but
neither by much. A noise excursion that happened to span the
whole walk, rather than just the tail, would still fake a sag,
and only more history — a third loop — would settle it. The
two-floor offset's seed 11 is the same lesson from the other
side: its level falls 1.18 dB across the walk, past the drop
gate, and it stays `uncertain` only because its long revisit
delta (-0.14 dB) never clears the sag gate — the two pieces of
evidence check different things, and a verdict needs both.
The adjacent misread on the moved side — the steady offset
reading `moved` on the tripled walk at the default window — is
fixed in v0.64.0 (see the notes at the end): the moved call now
needs the longer history to agree that the spread is real.
The roadmap grows as new needs surface — the level-drop check
for the sag call is the latest addition.

## A longer history must agree the spread is real

The level-drop check fixed the steady offset misreading as a
sag, but the same offset misread as a moved beacon on the other
side: on the tripled two-floor walk at the default 20-reading
window it reads `moved` on seed 1, because the short window's
spread is 2.70 dB — 0.20 dB over the moved gate — around a
-5.96 dB mean with a stable revisit delta (+0.17 dB over 20
pairs). That is a noise-inflated spread, not a position
pattern, and the gate is not the problem: a spread estimated
from 20 readings carries a ~0.3 dB standard error, so pure
noise clears a 2.5 dB gate about one time in twenty. The fix
is the same design as the longer history for the moved call —
more history, not a sharper threshold — applied the other way
round. When a longer history exists, the short-window moved
call now needs it to agree that the spread is real: the long
window's spread must clear the expected 2 dB noise by at least
1.5 standard errors, the same magnitude-plus-significance
convention as the sag gates, where the standard error of a
spread estimated from n readings under pure noise is
noise / sqrt(2n). A moved beacon's residuals carry a position
pattern on top of the noise, so its settled spread clears it;
a steady offset's residuals are pure noise, so its settled
spread sits at the noise level and the verdict falls through to
`uncertain`. The verdict's reason cites the longer history it
rests on, and the reported mean, spread, delta and pair count
stay the short window's — the same convention as the
long-history sag and moved verdicts. When the long window holds
no more readings than the short one, it says nothing the short
window has not already said, and the call reads the short
window alone.

A residual-vs-distance correlation was measured and rejected
as the discriminator first. The moved beacon reads louder
almost everywhere, since it moved from the corner (0, 12)
towards the ward interior (5, 7), so its correlation with
distance to the calibrated position is near zero (-0.05 over
the 120-reading history on seed 1) — the pattern is a
localised dip near the old corner, not a monotone trend — and
the offset's correlation is the same size (+0.08 on the short
window, -0.06 over the long history), so no correlation gate
separates them. The settled spread is the statistic that
matches the physics: a move adds position variance on top of
the noise, an offset does not.

```sh
python3 -m beacon.cli --drift-classify --multifloor --seed 1 --loops 3
python3 -m beacon.cli --drift-classify --multifloor --seed 1 --move-beacon D:5,-5 --loops 3
```

Measured behaviour (v0.64.0): 2 dB RSSI noise, beacon D,
seeds 1, 2, 3, 7, 11 — the other beacons stay `healthy` in
every scenario:

| walk | verdicts |
|---|---|
| two-floor, D steady -6 dB offset, `--loops 3`, default 20-reading window | `uncertain` 5/5 (was 4/5 — seed 1 now `uncertain`: short-window spread still 2.70 dB, but the 120-reading history spreads only 2.09 dB, 0.70 standard errors above the 2 dB noise) |
| two-floor, D moved (0, 12) to (5, 7), `--loops 3`, default 20-reading window | `moved` 5/5, unchanged (long spread 2.57 to 2.95 dB, 4.4 to 7.4 standard errors above noise; the reason cites the longer history) |
| two-floor, D moved, two loops, default 20-reading window | `moved` 5/5, unchanged (long spread 2.47 to 3.07 dB — seed 1's 2.47 dB is 2.97 standard errors above noise) |
| two-floor, D steady -6 dB offset, two loops, default 20-reading window | `uncertain` 5/5, unchanged |
| single-floor, D moved / offset | unchanged: `moved` 5/5, `uncertain` 5/5 (long spread 2.64 to 2.92 dB for the move) |
| two-floor, D moved / offset, demo 80-reading window | unchanged: `moved` 5/5 / `uncertain` 5/5 at three loops; `moved` 3/5 / `uncertain` 5/5 at two loops |

The fix is honest about its margin, and it is thin. The
offset's long spread clears the noise test by only 0.10 dB on
seed 1 (2.09 dB against a 2.19 dB gate), and on two loops seed
3's short spread sits 0.01 dB under the moved gate with a long
spread of 2.34 dB — 2.15 standard errors above noise, past the
test — so a slightly unluckier noise draw, one that pushed the
short spread 0.02 dB higher, would still misread it as `moved`.
The two gates check different things — the short spread against
2.5 dB, the long spread against the noise — and a verdict needs
both, but both are estimates from the same noise, so a fluke
that spans the whole walk rather than just the short window
would still fake a move, and only more history would settle it.
Extra seeds 5, 13, 17 and 23, measured after the fix, agree:
the offset reads `uncertain` on 4/4 and the move reads `moved`
on 4/4 at the default window on the tripled walk.
The roadmap grows as new needs surface — the longer history
agreeing the spread is real is the latest addition.

## The no-revisit fallback needs the longer history too

The v0.64.0 fix guarded the moved call that has revisits to
confirm against, but a single pass has no revisits — the loop
closes on itself, so only one pair matches — and the fallback
read the short window alone. A steady positive offset's short
window can fluke above the moved gate there just as it did on
the tripled walk: a spread estimated from 20 readings carries
a ~0.3 dB standard error, so pure noise clears the 2.5 dB gate
about one time in twenty. The fix is the same design, applied
to the fallback: when a longer history exists, the fallback
moved call needs it to agree that the spread is real — the long
window's spread must clear the expected 2 dB noise by at least
1.5 standard errors, the same magnitude-plus-significance
convention as the sag gates. On a single loop the long window
holds all 40 readings against the short window's 20, so the
agreement is a real second opinion, not the same readings twice.
A moved beacon's spread survives it; a steady offset's settled
spread sits at the noise level and the verdict falls through to
`uncertain`. The verdict's reason cites the longer history it
rests on, and the reported mean, spread, delta and pair count
stay the short window's — the same convention as the
long-history sag and moved verdicts. When the long window holds
no more readings than the short one — a walk shorter than the
window — it says nothing the short window has not already said,
and the call reads the short window alone.

```python
from beacon import Beacon, DriftMonitor
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
steps = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                      noise_db=2.0, seed=31)
for step in steps:
    step["rssi"]["D"] += 6.0   # a steady +6 dB offset, one loop
monitor = DriftMonitor(beacons)
for step in steps:
    monitor.feed(step)
monitor.classify("D").verdict   # "uncertain", was "moved" before the fix
```

Measured behaviour (v0.65.0): 2 dB RSSI noise, beacon D,
seeds 1, 2, 3, 7, 11 — the other beacons stay `healthy` in
every scenario:

| walk | verdicts |
|---|---|
| single loop, D steady +6 dB offset | `uncertain` 5/5, and `uncertain` on all 20 seeds scanned (1, 2, 3, 7, 11, 5, 13, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71) — seed 31 used to read `moved`: short-window spread still 2.58 dB, but the 40-reading history spreads only 2.23 dB, under the 2.34 dB the agreement needs |
| single loop, D moved (0, 12) to (5, 7) | `moved` 5/5, unchanged (long spread 2.53 to 2.92 dB, and the reason cites the longer history) |
| single loop, D steady -6 dB offset | `uncertain` 5/5, unchanged (the fallback requires a positive mean, so a negative offset never reaches it) |
| single loop, healthy | `healthy` 5/5, unchanged |

The fix is honest about its margin, and it is thin. The
offset's long spread clears the noise test by only 0.11 dB on
seed 31 (2.23 dB against a 2.34 dB gate), and the moved
beacon's long spread clears it by only 0.19 dB on seed 11
(2.53 dB against the same gate) — a slightly unluckier noise
draw on either side could still flip a verdict, and only more
history would settle it. Extra seeds 5, 13, 17, 23, 29, 37,
41, 43, 47, 53, 59, 61, 67 and 71, measured after the fix,
agree: the offset reads `uncertain` on 15/15 and the move
reads `moved` on 14/15 — seed 17's move stays `uncertain`,
but that is the pre-existing short-spread miss (2.44 dB,
0.06 dB under the gate), not the new guard: its long spread
is 2.30 dB, 0.04 dB under the agreement gate too, so the two
gates agree the move is not visible on that draw, and a third
loop — revisits — is what would settle it.
The roadmap grows as new needs surface — the longer history
agreeing the spread is real on the no-revisit fallback is the
latest addition.

The v0.65.0 fix guarded the fallback's moved call, but its sag
call still read the within-window trend alone — and a steady
offset's slope can fluke below the trend gate on a single pass
just as its spread can fluke above the moved gate. On seed 13
the steady -6 dB offset slopes -0.202 dB per reading, past the
-0.15 gate, around a -5.59 dB mean, and read `battery-sag` — a
level misread as a process, because the trend gate only asks
whether the window declines, never whether the level actually
fell. The fix is the same design, applied to the other half of
the fallback: the sag call now needs the level-drop gate the
revisit path got in v0.63.0 — the mean of the last quarter of
the history at least 1.0 dB below the mean of the first, at
least 1.5 standard errors from zero. On a single loop the long
window holds all 40 readings against the short window's 20, so
the drop is a real second opinion, not the same readings twice:
the offset's level only falls 0.45 dB on seed 13, 0.51 standard
errors from zero, so the fallback stays silent and the verdict
falls through to `uncertain`. The reason cites the drop the
call rests on, and the reported mean, slope, delta and pair
count stay the short window's — the same convention as the
long-history sag and moved verdicts. When the history is too
short to split into quarters the drop is null and the fallback
stays silent, the same convention as the revisit path.

```python
from beacon import Beacon, DriftMonitor
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
steps = simulate_walk(rectangular_walk(20, 12, 10), beacons,
                      noise_db=2.0, seed=13)
for step in steps:
    step["rssi"]["D"] -= 6.0   # a steady -6 dB offset, one loop
monitor = DriftMonitor(beacons)
for step in steps:
    monitor.feed(step)
monitor.classify("D").verdict   # "uncertain", was "battery-sag" before the fix
```

Measured behaviour (v0.66.0): 2 dB RSSI noise, beacon D,
seeds 1, 2, 3, 7, 11 — the other beacons stay `healthy` in
every scenario:

| walk | verdicts |
|---|---|
| single loop, D steady -6 dB offset | `uncertain` 5/5, and `uncertain` on all 50 seeds scanned (1–50) — seed 13 used to read `battery-sag`: its slope is still -0.202 dB per reading, but its level only falls 0.45 dB, under the 1.0 dB the gate needs |
| single loop, D fast sag 1.2/hr | `battery-sag` 4/5, unchanged (level falls 2.47 to 4.67 dB; seed 11's decline is buried in the noise, slope -0.05 dB per reading, and stays `healthy`) |
| single loop, D steady +6 dB offset | `uncertain` 5/5, unchanged (the v0.65.0 moved guard still holds) |
| single loop, D moved (0, 12) to (5, 7) | `moved` 5/5, unchanged |
| single loop, healthy | `healthy` 5/5, unchanged |

The fix is honest about its margin, and it is thin. The fast
sag's drop clears the significance gate by only 0.02 standard
errors on seed 3 (-2.92 dB at 1.52 standard errors from zero),
so a slightly unluckier noise draw on that seed could veto a
real sag — the same knife-edge the revisit path carries on
seed 11, where the moved beacon's long revisit delta sits
0.004 dB inside its gate. No statistic in the window can tell
a real decline from that fluke; the fix is a longer history
(more loops), not a sharper threshold. Extra seeds 8, 38 and
45, measured after the fix, show the gate is a veto, not a
trigger: their offset levels fall 1.15 to 2.36 dB, past the
drop gate, but their within-window trends sit above the trend
gates, so they stay `uncertain` — the drop alone never calls
a sag.
The roadmap grows as new needs surface — the level-drop gate
on the no-revisit sag fallback is the latest addition.

## The fallback trend reads the longer history too

The v0.66.0 notes left two follow-ups, and both pointed at the
same thing: the margins were measured on five seeds, and five
seeds flatter the classifier. Swept over seeds 1–100, the
single-loop fast sag reads `battery-sag` on only 50 — the
canonical 4/5 was a lucky draw — and the slow sag on two loops
reads `battery-sag` on 84, `noisy` on 11 and `healthy` on 5.
Seed 11's fast sag reading `healthy` is not an outlier: 29 of
the 100 seeds read `healthy`, 20 read `noisy`, 1 reads
`uncertain`. One pass cannot reliably catch a fast sag; the
decline is buried in the noise on about half the draws, and no
statistic in the window can tell a real decline from that fluke.

The measurement also found two real fixes — structural, not
sharper thresholds. The first is the fallback's trend: it read
the 20-reading window alone, and a real decline can hide in it
while showing across the full history. On a single loop the
long window holds all 40 readings (24 when the beacon goes dark
mid-walk) against the short window's 20, so the fallback now
reads the trend from the longer history as well as the window —
the same gates, the same 1.5-standard-error convention, a longer
history. Seeds 6 and 24 are the ones it rescues: their short
slopes (-0.097 and -0.062 dB per reading) never clear the -0.15
gate, but their long slopes (-0.169 and -0.177 over 24 readings)
do, and their drops clear the drop gate too, so the fallback
fires and the reason cites the longer history it rests on.

The second is the order of the noisy check. A dying battery
gets noisier as it drains — the model adds up to 3 dB of extra
noise on an empty cell — so a slow sag's window spread crosses
the 4 dB noisy gate precisely because the battery is dying, and
the noisy check, running first, named the noise instead of the
decline the long history already proved. The noisy check now
runs after the long-history sag check, so a proven decline is
named for the decline first. What keeps a genuinely noisy
beacon out of the sag route is the long-mean gate, not the
ordering: its long mean sits near zero, not 1.5 standard errors
below it. Seed 48 is the pin for that guard — its noisy beacon
flukes a long revisit delta of -4.17 dB and a level drop of
-4.35 dB, but its long mean is only -0.16 dB, so it does not
read `battery-sag`.

One alternative was measured and rejected: dropping the mean
gate in the fallback, so a sag could fire on trend plus drop
alone. It takes the fast sag from 25 to 33 on seeds 1–50 — but
it lets 8 moved beacons read `battery-sag`, because a moved
beacon's position pattern fakes both a trend and a drop across
the walk. The mean gate is load-bearing — a sag only ever
weakens — so it stays.

```python
from beacon import Beacon, BatteryModel, DriftMonitor
from beacon.simulate import rectangular_walk, simulate_walk

beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
steps = simulate_walk(rectangular_walk(20.0, 12.0, 10), beacons,
                      noise_db=2.0, seed=6,
                      batteries={"D": BatteryModel(
                          drain_rate_per_hour=1.2)},
                      step_seconds=120.0)   # a fast sag, one loop
monitor = DriftMonitor(beacons)
for step in steps:
    monitor.feed(step)
monitor.classify("D").verdict   # "battery-sag", was "noisy" before the fix
```

Measured behaviour (v0.67.0): 2 dB RSSI noise, beacon D,
seeds 1–100 — the other beacons stay `healthy` in every
two-loop scenario, on all 100 seeds:

| walk | verdicts |
|---|---|
| two-loop, healthy | `healthy` 100/100 |
| two-loop, D slow sag 0.3/hr | `battery-sag` 84, `noisy` 11, `healthy` 5 (was 38 `battery-sag` on seeds 1–50 before the reorder; the reorder rescues seeds 10, 25, 40 and 42 there, and 3 more on seeds 51–100) |
| two-loop, D moved (0, 12) to (5, 7) | `moved` 98, `uncertain` 2 (seeds 23 and 73) |
| two-loop, D moved 1.4 m, to (1, 11) | `moved` 18, `uncertain` 64, `healthy` 18 |
| two-loop, D with 5 dB extra noise | `noisy` 91, `healthy` 8, `moved` 1 |
| two-loop, D steady -6 dB offset | `uncertain` 99, `moved` 1 (seed 50) |
| single loop, D fast sag 1.2/hr | `battery-sag` 50, `healthy` 29, `noisy` 20, `uncertain` 1 (was 23 on seeds 1–50 before the long trend; the trend rescues seeds 6 and 24 there, and 1 more on seeds 51–100) |
| single loop, healthy | `healthy` 100/100 |
| single loop, D moved (0, 12) to (5, 7) | `moved` 91, `uncertain` 8, `noisy` 1 |
| single loop, D steady -6 dB offset | `uncertain` 98, `battery-sag` 2 (seeds 57 and 84) |
| single loop, D steady +6 dB offset | `uncertain` 100/100 |

The fix is honest about its margins, and they are thin in
exactly the places the v0.66.0 notes worried about. Seed 3's
drop still clears the significance gate by only 0.02 standard
errors (-2.92 dB at 1.52), and across the 100 seeds the
passing drop-t runs from -1.52 to -7.67 (seed 52 is the
closest on the second fifty, at -1.53) — the drop gate vetoes
a real fast sag on 9 of the first 50 seeds where the trend
passes but the drop-t fails, so roughly a third of real
single-pass fast sags are vetoed by the gate. That is the price
of the gate, and it is not a guarantee either: seeds 57 and
84's steady offsets pass both gates — their levels fall 1.28
and 2.06 dB at 1.94 and 2.24 standard errors, by pure noise —
and read `battery-sag`, a ~2% false-positive rate on steady
offsets that no gate at 1.5 standard errors can remove. The
moved beacon's knife-edge moved too: seed 11's long revisit
delta sitting 0.004 dB inside its gate is not what misses
across 100 seeds — the moved beacon misses only on seeds 23
and 73, both on spread (short-window 2.18 and 2.29 dB, long
2.41 and 2.30 dB, under the 2.5 dB gate), never on the delta
gate, whose least-negative passing value is +0.78 dB. The
spread gate is the binding constraint now, and only more
history — a third loop — would settle it.
The roadmap grows as new needs surface — the fallback trend
reading the longer history, and the noisy check yielding to a
proven sag, are the latest additions.

## The third loop settles the slow sag, not the knife-edges

The v0.67.0 notes left two knife-edges for a third loop: the
moved beacon's spread gate (seeds 23 and 73) and the
single-pass fast-sag rate (50/100). Swept over seeds 1–100
on three loops (120 readings) instead of two, the third loop
settles neither of the named ones — and it helps somewhere
else entirely. The slow sag reads `battery-sag` on 98 of
100, up from 84, because the extra loop's drained readings
pull the long mean and the long revisit delta past their
gates. The 7 m move reads `moved` on 97, down from 98: seed
23 is rescued, but seeds 64 and 74 flip the other way, their
long spreads settling at 2.46 and 2.42 dB, just under the 2.5
dB gate, and seed 73 still misses at 2.47 dB. More history
tightens the spread estimate around a value the gate does not
accept; no threshold change fixes that without also letting
steady offsets through. The 1.4 m move reads `moved` on 24,
up from 18 — but the same 24 on the out-of-sample seeds
101–200, where two loops already read 24, so the bump is the
final window's noise draw, not a systematic effect — and
seeds 23 and 73 still miss there too, their settled long
spreads sitting at 2.32 dB. The single-pass fast sag is
identical on one, two and three loops (50/100): the beacon
goes dark at step 24, so the extra loops add no readings at
all, and one pass cannot reliably catch a fast sag, full
stop.

The third loop also opens two small misreads the other way:
the steady -6 dB offset reads `battery-sag` on 2 of 100
seeds (was 0) and the noisy beacon on 6 (was 0), both from a
short-window decline the long history contradicts only
weakly — a noise excursion in the tail, not a sharper
threshold away from being caught. One alternative was
measured and rejected: requiring the long revisit delta to
agree with the short one on the sag route. It repairs the
offset (2 to 0) and half the noisy misreads (6 to 3), but it
costs 3 true slow sags on two loops (84 to 81) — battery
loss is quadratic, so the long delta dilutes the late, steep
decline the short delta measures, and the agreement
requirement assumes a linear decline. The short route stays
as it is.

The one real fix the measurement found is the order of the
noisy check. On three loops the 7 m move reads `noisy` on
4/100 seeds — the final 20-reading window's spread flukes
past the 4 dB noisy gate on noise alone, even though the
120-reading history proves a move (long spread 2.82 to 3.24
dB around a 3.92 to 4.10 dB mean, stable revisit delta over
81 pairs). The long-history moved check now runs before the
noisy check, the same way the long-history sag check already
did: a proven move is named for the move first. What keeps a
genuinely noisy beacon out of the move route is not the
ordering alone — the mean gate lets 2/100 noisy seeds
through, their long means fluking past 1.5 dB — so the long
spread must also sit below the noisy gate itself: a move's
spread is a position pattern, 2.5 to about 3.5 dB, while a
noisy beacon's long history spreads past 4 dB. Seeds 68 and
78 are the pins for that cap: their long means are -1.81 and
+1.52 dB with stable revisit deltas, but their long histories
spread 5.68 dB, so they stay `noisy`.

Measured behaviour (v0.68.0): 2 dB RSSI noise, beacon D,
seeds 1–100 — the other beacons stay `healthy` in every
three-loop scenario, on all 100 seeds, and every two-loop
tally from v0.67.0 is unchanged:

| walk | verdicts |
|---|---|
| three-loop, healthy | `healthy` 100/100 |
| three-loop, D slow sag 0.3/hr | `battery-sag` 98, `noisy` 2 |
| three-loop, D moved (0, 12) to (5, 7) | `moved` 97, `uncertain` 3 |
| three-loop, D moved 1.4 m, to (1, 11) | `moved` 24, `uncertain` 51, `healthy` 25 |
| three-loop, D with 5 dB extra noise | `noisy` 85, `battery-sag` 6, `healthy` 9 |
| three-loop, D steady -6 dB offset | `uncertain` 97, `battery-sag` 2, `moved` 1 |
| three-loop, D steady +6 dB offset | `uncertain` 99, `moved` 1 |

Out-of-sample, seeds 101–200: the slow sag reads
`battery-sag` on 99, the 7 m move reads `moved` on 100, the
1.4 m move reads `moved` on 24, and the steady -6 dB offset
reads `battery-sag` on 2 — the third loop's slow-sag gain
holds, the 1.4 m move's does not, and the offset's small
sag-misread rate is the same out of sample as in it.
The roadmap grows as new needs surface — the noisy check
yielding to a proven move is the latest addition.

## The spread gate was a pattern, not a threshold

The v0.68.0 notes left one knife-edge for v0.69.0: the 7 m
move's spread gate. On three loops it reads `moved` on 97,
missing seeds 64, 73 and 74 — their long spreads settle at
2.46, 2.47 and 2.42 dB, just under the 2.5 dB gate — and on
two loops it misses seeds 23 and 73 the same way, at 2.41
and 2.30 dB. More history tightens the spread estimate
around a value the gate does not accept, and no threshold
change fixes that without also letting steady offsets
through: the offset's long spread sits in the same band on
two seeds (2.31 and 2.38 dB). What separates them is not
how wide the spread is but what it is made of. A move's
spread is geometry — the residual is a function of position,
louder near the beacon's new home and quieter far from it —
while a steady offset's spread is pure noise. A plane fit
of the residual on (x, y) over the long history measures
exactly that: on three loops, seeds 1–100, a 7 m move's
plane fit explains 0.054 to 0.244 of the residual variance
(the three misses sit at 0.107 to 0.191), while a steady
offset's explains at most 0.068 — and the offset seeds
whose spread sits in the rescue band clear only 0.044. The
residual's correlation with distance from the calibrated
position was measured and rejected as the discriminator in
v0.68.0 (near zero — the pattern is a localised dip, not a
monotone trend in distance); the plane fit measures the
pattern's gradient in x and y directly, and it separates.

The fix is a second piece of evidence, not a sharper
threshold: the long-history moved check accepts a spread
below the 2.5 dB gate when the spread is real excess over
the noise (the 1.5-standard-error test the short-window
call already uses for agreement) *and* the plane fit
explains at least 0.08 of the residual variance. The mean
gate (beyond 1.5 dB) and the stable-revisit gate (delta
within 1.0 dB) still apply unchanged, so a noisy beacon —
mean near zero, spread past the 4 dB cap — cannot borrow
the new route, and neither can a sagging beacon, whose
revisit delta is strongly negative. The verdict's reason
says which evidence was used, so a move rescued through
the pattern route reads as one.

Measured behaviour (v0.69.0): 2 dB RSSI noise, beacon D,
seeds 1–100 — the other beacons stay `healthy` in every
scenario, on all 100 seeds:

| walk | verdicts |
|---|---|
| two-loop, D moved (0, 12) to (5, 7) | `moved` 100/100 (was 98; seeds 23 and 73 rescued, plane fits 0.182 and 0.142) |
| two-loop, D moved 1.4 m, to (1, 11) | `moved` 27, `uncertain` 55, `healthy` 18 (was 18) |
| three-loop, D moved (0, 12) to (5, 7) | `moved` 100/100 (was 97; seeds 64, 73 and 74 rescued) |
| three-loop, D moved 1.4 m, to (1, 11) | `moved` 35, `uncertain` 41, `healthy` 24 (was 24) |

Every other hundred-seed tally is unchanged, on two loops
and on three: the healthy walk, the slow sag, the noisy
beacon, and both steady offsets read exactly as in v0.67.0
and v0.68.0. Out-of-sample, seeds 101–200: the 7 m move
reads `moved` on 99 on two loops and 100 on three, and the
1.4 m move on 29 and 31 — the small move's gain holds out
of sample too, so it is a systematic effect of the new
evidence, not the sample the gate was tuned on.

The fix is honest about its margins, and they are thin in
a new place. The 0.08 plane-fit gate sits between the
offset's best in-band fit (0.044) and the moved misses'
worst (0.107) — a real gap, but a noise draw 0.06 either
way would close it. The two-loop out-of-sample 7 m move
still misses one seed, 164, and not on spread at all: its
long spread is 2.59 dB, past the gate, but its long revisit
delta is +1.04 dB, 0.04 dB over the 1.0 dB stability gate —
a second knife-edge, on a different gate, which the third
loop rescues (the delta settles to +0.64 dB over 81 pairs).
The single-pass 7 m move is unchanged at 91/100: on one
loop the long history holds only 40 readings, and the
pattern route needs the longer history to settle. The
1.4 m move is still at the detection floor — 27 on two
loops, 35 on three — only now the floor is higher: the
pattern is real evidence, but at 1.4 m it is still about
the size of the noise. The next item is the other open
problem from v0.68.0: the 3-loop sag-misread rate — the
steady offset reading `battery-sag` on 2 of 100 seeds and
the noisy beacon on 6, both from a short-window decline
the long history contradicts only weakly — which needs a
discriminator that is not long-delta agreement, already
rejected after measurement: it costs 3 true slow sags.
The roadmap grows as new needs surface — the position
pattern settling the spread gate is the latest addition.

## The decline has to be there late, not just on average

The v0.69.0 notes left the other open problem for v0.70.0:
the 3-loop sag-misread rate. Measuring first: all eight
misreads come through the short-window sag route — the
short window is the last 20 readings, and its revisit delta
pairs them against the earliest visit at the same spot, so
the short delta and the drop both measure the walk on
average. The long route is already guarded against them:
the noisy seeds' long mean sits near zero (+0.09 to -0.80
dB, against the long route's 1.5-standard-error gate), and
the offset seeds' long revisit deltas are -0.97 and -0.98
dB, just above the -1.0 dB gate. What separates the
misreads from a real sag is not the size of the decline —
the noisy seeds' short deltas run to -4.60 dB, as large as
a real sag's — but where it sits in the walk. A sag's loss
grows with the square of the charge used, so its decline
is steepest late; a misread's is a step or a cliff in one
interval only: the offset seeds dip early and then flatten
(loop means -5.26, -6.22, -6.24 dB and -5.56, -6.31,
-6.78 dB), and four of the noisy seeds are flat in the
late interval too (late declines -0.02, -0.46, +0.03,
+0.22, -0.88 and -0.23 dB). The discriminator is the
late decline: the mean of the last third of the floor's
long history at least 1.0 dB below the mean of the middle
third.

Three other discriminators were measured and rejected
before it. The long history's time correlation does not
separate at all: the weakest true slow sag correlates at
-0.193 with time, while the strongest misread correlates
at -0.28 — the 2 dB noise swamps the smooth decline in
correlation terms. Requiring the decline in *both*
intervals does not separate either: a true sag's first
interval flukes positive (up to +0.61 dB) because the
quadratic loss is tiny early, while offset seed 83
declines in both intervals (-0.76 and -0.46 dB) — the
early interval cannot be gated. And the late-decline gate
with a significance leg does not survive measurement: the
late interval's standard error is inflated by the dying
battery's own extra noise (up to 3 dB of extra std at low
charge), so a 1.5-standard-error leg blocks 17 true slow
sags on three loops and one on two (seed 94: late decline
-1.01 dB at 1.09 standard errors) while repairing no
additional misread. The gate as shipped is magnitude-only
— the drop gate still carries the significance test for
the walk as a whole — and a sag blocked here falls
through to the long-history check, whose own gates still
fire for a real decline, so the cost of the gate is the
verdict's route, not the verdict itself. This is not
long-delta agreement: the long delta averages the early
shallow decline with the late steep one and so dilutes it,
which is what cost true sags when it was tried; the late
decline measures the late interval directly, where the sag
is strongest. The classification carries the evidence as
`late_decline_db`, and the export round-trips it (a file
written before v0.70.0 loads with it null).

Measured behaviour (v0.70.0): 2 dB RSSI noise, beacon D,
seeds 1–100 — the other beacons stay `healthy` in every
scenario, on all 100 seeds:

| walk | verdicts |
|---|---|
| three-loop, D steady -6 dB offset | `uncertain` 99, `moved` 1 (was `uncertain` 97, `battery-sag` 2, `moved` 1) |
| three-loop, D with 5 dB extra noise | `noisy` 88, `battery-sag` 3, `healthy` 9 (was `noisy` 85, `battery-sag` 6, `healthy` 9) |
| three-loop, D draining, 0.3/hr | `battery-sag` 98, `noisy` 2, unchanged — 11 of the 98 now read through the longer history instead of the short window |
| two-loop, every scenario | unchanged — the slow sag still reads `battery-sag` on 84 |
| single-loop, every scenario | unchanged — the fallback path is not gated |

Out-of-sample, seeds 101–200: the offset's sag misreads
are gone (0, was 2) and the noisy beacon's are halved (1,
was 2), while the slow sag stays at 99 and the 7 m move
at 100 — the repair holds out of sample too.

The fix is honest about what it does not repair. Three
noisy seeds still read `battery-sag` on three loops:
seeds 33 and 97 are late cliffs (late declines -3.81 and
-2.15 dB), which a quadratic sag's late acceleration also
produces, so no statistic on this evidence tells them
apart; seed 12's excursion sits in the short window, so
the gate blocks the short route, but its long revisit
delta (-2.87 dB) and drop (-3.45 dB) clear the long
route's gates. And the gate has one known cost, out of
sample on two loops only: seed 155's true slow sag has a
late decline of only -0.42 dB, so the short route is
blocked and its long revisit delta (-0.76 dB over 41
pairs) cannot rescue it — it reads `uncertain`. Eight
misreads repaired on three loops against one true sag
lost on two, and every pinned tally unchanged. The next
item is the remaining late-cliff misreads, and the
single-loop offset misreads (2 of 100 seeds, through the
fallback path this fix deliberately leaves alone).
The roadmap grows as new needs surface — the decline
having to be there late is the latest addition.

## The fallback trend reads the longer history alone

The v0.70.0 notes left two open problems: the remaining
late-cliff misreads (seeds 33, 97, 12), and the single-loop
offset misreads (2 of 100 seeds, through the fallback
path). The first one has no fix on this evidence; the
second one does.

The late cliffs first, measured before anything was
changed. Ten candidate discriminators were tried against
the three misreads on three loops, seeds 1–100 and
out-of-sample 101–200, noisy beacon against the true slow
sag — and none separates without costing real detections:

- The decline in the first revisit round (the mean revisit
  delta for pairs whose later visit is in the middle loop):
  seeds 33 and 97 show none (+0.02 and +0.36 dB) while
  every true sag in-sample shows at least -0.59 dB — but
  out of sample a true sag (seed 164) shows +0.11 dB while
  the out-of-sample misread (seed 124) shows -1.81 dB.
  Repairs 2 in-sample, costs 4 true sags out-of-sample,
  repairs none out-of-sample.
- The median pair delta: seed 97's is -0.35 dB against the
  true sags' -0.52 dB — a 0.02 dB margin, a fit to the
  noise, and it repairs only 97.
- The fraction of pairs below -1 dB: the misreads sit at
  0.46 to 0.60, the true sags at 0.44 and up — no cut.
- The late split (last sixth against the fifth sixth):
  costs 28 true sags.
- The gap-difference (long-gap pairs minus short-gap
  pairs): the misreads sit at -3.82, -1.99 and -2.02 dB,
  inside the true sags' range (median -2.67 dB).
- The gap slope (pair delta against the time gap between
  visits): the misreads sit at +0.0039, -0.0955 and
  -0.0495 dB per reading, inside the true sags' range
  (up to +0.02).
- The spread growth (late-third spread minus middle-third
  spread): the misreads sit at +0.81, +0.55 and -0.63 dB,
  against the true sags' minimum of -0.67 dB — no cut.
- The short window's own pair median: repairs only the
  out-of-sample misread (+0.31 dB) and costs one true sag
  in-sample and one out-of-sample.
- The short window's pair fraction below -1 dB: the
  misreads sit at 0.50 to 0.55, with two of them at
  exactly 0.50, and the cut costs true sags on both
  samples.
- The short window's slope: the misreads sit at -0.066,
  +0.079 and +0.059 dB per reading, inside the true sags'
  range (90th percentile +0.15 dB).

Seed 12 is the worst of the three: it looks like a sag on
every statistic — median pair delta -3.61 dB, first-round
delta -3.36 dB, second-round -2.39 dB, late split -2.18 dB —
because its excursion spans the whole walk, not one
interval. And the misreads are not an in-sample artefact:
seed 124, out of sample, reads `battery-sag` on three
loops with a late decline of -2.41 dB, a revisit delta of
-3.62 dB over 20 pairs and a level drop of -2.39 dB —
every number a true slow sag also produces. The late
cliffs stand as the honest limit: a noise excursion that
happens to fall late and keep falling is, on this
evidence, a sag.

The single-loop offset misreads do have a fix, and it is
the same guard the moved fallback got in v0.65.0: the
longer history has to agree. A steady offset's short slope
flukes below the trend gate on seeds 57 and 84 (-0.167
and -0.155 dB per reading) while its 40-reading history
stays flat (long slopes -0.026 and -0.052), so the
fallback now reads the trend from the longer history
alone, at the same gates — the window's trend on its own
is not evidence of a process. Requiring the window's
trend as well was measured and rejected: it repairs one
more offset (seed 144, whose step sits mid-walk so its
long half is -1.87 dB) and costs the sags that only show
across the full history — three fast sags in-sample that
fire through the long terms alone, and two more slow sags
out of sample — so the gate stays long-only, and seed 144
remains the single-loop offset misread.

Measured behaviour (v0.71.0): 2 dB RSSI noise, beacon D,
single loop — the other beacons stay `healthy` in every
scenario, on all 100 seeds:

| walk | verdicts, seeds 1–100 | verdicts, seeds 101–200 |
|---|---|---|
| D steady -6 dB offset | `uncertain` 100 (was `uncertain` 98, `battery-sag` 2) | `uncertain` 99, `battery-sag` 1 (was `uncertain` 97, `battery-sag` 3) |
| D fast sag, 1.2/hr | `battery-sag` 49, `healthy` 30, `noisy` 20, `uncertain` 1 (was `battery-sag` 50, `healthy` 29) | `battery-sag` 61, `healthy` 21, `uncertain` 5, `noisy` 13 — unchanged |
| D slow sag, 0.3/hr | `battery-sag` 1, `healthy` 99 — unchanged | `battery-sag` 3, `healthy` 95, `uncertain` 2 (was `battery-sag` 4, `healthy` 94) |

The gate's cost is two true sags, both on the single-loop
fallback path: seed 87's fast sag reads `healthy` in-sample
(its long slope is -0.097 dB per reading and its long half
-0.48 dB, so the fallback stays silent — its drop of
-2.46 dB still clears the level gate, so the long trend is
the only thing vetoing it), and seed 185's slow sag reads
`healthy` out-of-sample (long slope -0.069, long half
-1.37 dB, 0.13 dB above the half gate). Four offset
misreads repaired against two true sags lost, and the
three-loop tallies are unchanged — the gate only touches
the no-revisit fallback, which never fires once revisits
exist. The next item is the late cliffs themselves, which
no statistic on this evidence separates, and the
single-loop slow sag, still barely detected (1/100
in-sample) — the fallback's own limit, not a gate to tune.
The roadmap grows as new needs surface — the longer
history alone carrying the fallback's trend is the latest
addition.

## A dying battery gets noisier as it drains

The v0.71.0 notes left the late cliffs themselves (seeds 33,
97, 12) and the single-loop slow sag (1/100 in-sample). One
of the three cliffs has a fix, and it comes from the other
half of the battery model: the loss is not the only thing
that grows as the cell drains — the extra noise grows
linearly with the charge used, from 0 dB on a fresh cell to
3 dB on an empty one, so a sagging beacon's residual spread
grows from about 2 dB in the first third of the walk to
about 5 dB in the last. A noisy beacon's spread is constant
— about 5.4 dB throughout — so its growth is whatever the
noise draws say, and it can shrink. The discriminator is
the spread growth: the standard deviation of the last third
of the floor's long history minus that of the first third.
The long-history sag route is vetoed when the spread
shrinks — the gate is magnitude-only at 0.0 dB, the natural
boundary (a dying battery cannot get quieter), not a tuned
threshold — and it only applies when the history is long
enough to estimate a spread per third (60 readings, 20 per
third); a shorter history carries no growth evidence and
the call stands on the other gates.

The gate guards the long-history route only, deliberately.
That route's whole case is the long history, so a
long-history statistic contradicting it is a legitimate
veto; the short-window route's verdict rests on the short
window, which the growth statistic does not speak to.
Measured: guarding both routes would repair the same one
misread in-sample and the out-of-sample one (seed 124,
growth -1.00 dB) but cost three true slow sags on two loops
(seed 92 at -0.05 dB in-sample, seeds 121 and 154 at -0.44
and -0.10 dB out-of-sample) — all three fire through the
short route, where the short window's own evidence is
strong and a long-history spread fluke should not veto it.
Guarding the long route alone repairs seed 12 at zero cost
anywhere measured: its excursion spans the whole walk, so
it clears the long delta (-2.87 dB), mean and drop
(-3.45 dB) gates, but its spread shrinks -0.12 dB, so the
call is vetoed and it reads `noisy` instead (its short
window spreads 5.12 dB, past the 4 dB noisy gate).

Six other discriminators were measured and rejected
before it, in-sample and out-of-sample on the pinned seed
sweeps — the ten from v0.71.0 stand rejected too:

- The quadratic-vs-step model comparison (the residual
  shape fitted to a quadratic in time against a single step
  with a free changepoint): the step fits better than the
  quadratic even for most true sags — the sag's loss
  plateaus once the cell hits empty at step 100, so a step
  fits the plateau — misreads at -89 to -225 dB² against
  the true sags' median -15 to -20 and minimum -240. No
  cut.
- The sixth difference (last sixth against the fifth sixth
  of the history) as a veto: the true sags' sixth
  differences are more negative than three of the four
  misreads' (+1.34, -0.70 and +0.60 dB), and the fourth
  (seed 12, -2.18 dB) sits inside the sags' own range
  (minimum -5.54 dB) — so the veto points the wrong way,
  and as a requirement it is the late split already
  rejected in v0.71.0.
- The steepest-sixth share of the late decline:
  misreads at 1.13 to 1.18, true sags from 1.00 up. No
  cut.
- The round acceleration (second-round revisit delta
  minus first-round): repairs only seed 12 (+0.03 dB
  against the sags' median -2.61) at a cost of 4 true
  sags in-sample — and seed 12 is already repaired by
  the growth gate.
- The absolute-deviation regression slope (the variance
  trend using all readings instead of two thirds): at a
  t-stat gate of 0.0 it repairs seed 12 at a cost of one
  true sag in-sample (t -0.40) and two out-of-sample on
  two loops — worse than the thirds on every sample.
- A significance leg on the growth gate (1.5 standard
  errors): the growth's standard error is about 0.9 dB
  on three loops, so it blocks neither misread (seed 12
  at -0.13 standard errors, seed 124 at -1.10) while the
  magnitude leg repairs one of them.

The single-loop slow sag was measured the same way and
does not ship a fix either. Its quadratic coefficient
carries about 0.3 standard errors of signal on one loop —
the total loss over a single 80-minute loop is under 1 dB
against 2 dB of noise — so its t-stat falls below -1.5 on
13 of 100 slow-sag seeds, but also on 7 of 100 steady
offsets (and 7 of 100 healthy walks): the distributions
overlap almost completely, and a verdict-level gate built
on it would need the mean gate relaxed too, admitting
healthy beacons as well. The single-loop slow sag stays
an honest limit of the data, not a gate to tune.

Measured behaviour (v0.72.0): 2 dB RSSI noise, beacon D,
three loops — the other beacons stay `healthy` in every
scenario, on all 100 seeds:

| walk | verdicts, seeds 1–100 | verdicts, seeds 101–200 |
|---|---|---|
| three-loop, D with 5 dB extra noise | `noisy` 89, `battery-sag` 2, `healthy` 9 (was `noisy` 88, `battery-sag` 3, `healthy` 9) | `noisy` 89, `uncertain` 1, `healthy` 9, `battery-sag` 1 — unchanged |
| three-loop, D draining, 0.3/hr | `battery-sag` 98, `noisy` 2 — unchanged | `battery-sag` 99, `noisy` 1 — unchanged |
| two-loop, every scenario | unchanged | unchanged |
| single-loop, every scenario | unchanged — the growth gate never fires without revisits, and the fallback route is not gated |

The fix is honest about what it does not repair. Seeds 33
and 97 still read `battery-sag`: their spreads happened to
grow (+0.82 and +1.37 dB), so the gate passes and the
short-window call fires — a late cliff whose noise draws
happen to widen is, on this evidence, a sag. Seed 124
out of sample still reads `battery-sag` too: it fires
through the short-window route, which the gate
deliberately does not guard. And the repair's margin is a
knife-edge, not a comfortable one: the weakest true slow
sag, seed 92, grows only +0.03 dB and fires through the
longer history, so the gate passes it by 0.03 dB — a
slightly unluckier noise draw would veto a real sag here.
The classification carries the evidence as
`spread_growth_db`, and the export round-trips it (a file
written before v0.72.0 loads with it null). The next items
are the two remaining late cliffs and the single-loop slow
sag, both measured limits of this evidence. The roadmap
grows as new needs surface — a dying battery getting
noisier as it drains is the latest addition.

## The decline has to be there early, not just late

The v0.72.0 notes left the two remaining late cliffs (seeds
33, 97, plus out-of-sample 124) and the single-loop slow sag.
Two of the three cliffs have a fix, and it is the mirror image
of the late-decline gate: a sag declines from the start, so the
decline must be there early as well as late. The discriminator
is the early revisit delta — the mean paired delta over the
first two-thirds of the floor's long history, the part before
the late interval. A draining battery reads weaker at revisited
spots between the first pass over the ward and the second; a
late cliff's excursion sits in the tail, so its early revisits
read the same level twice. Seeds 33 and 97 read stronger
early (+0.06 and +0.23 dB over 41 pairs) — the opposite of a
drain — so the short-window sag call is vetoed and they fall
through: seed 33 reads `noisy` (its short window spreads
5.72 dB, past the 4 dB gate) and seed 97 reads `healthy` (its
short spread is 3.86 dB, under the noisy gate, and its mean of
-2.05 dB is inside the uncertain gates — the same miss the
other healthy-reading noisy seeds already have, not a new
one).

The gate is a sign test at 0.0 — the natural boundary (a
draining battery cannot read stronger), not a tuned threshold
— and it needs at least 30 early pairs to trust the sign. The
pair count is what makes the gate safe: a full revisit round on
the default walk is 40 pairs, and a true sag's early decline
over a full round (-1.9 dB on average, standard error about
0.6 dB) sits 3 standard errors from zero — but a subset of the
round is both smaller and noisier, and the first half of the
round expects only about -1.3 dB. With the 30-pair minimum the
gate stays silent on two loops (14 early pairs) and for a
beacon that went dark mid-walk (25 pairs), and vetoes no
short-route true slow sag on three loops on either sample. A
sag blocked here falls through to the long-history check,
whose own gates still fire for a real decline, so the cost of
the gate is the verdict's route, not the verdict itself — the
same design as the late-decline gate.

Four other formulations were measured and rejected before it,
in-sample and out-of-sample on the pinned seed sweeps:

- The earliest half of the revisit pairs: repairs both
  cliffs on three loops, but costs true slow sags on two
  loops (seeds 80 and 81 in-sample, 157 out-of-sample, whose
  long route cannot rescue them there) — the subset's
  expected decline is only about -1.0 dB, so the sign flukes.
- The middle-third pairs: the same cost (seeds 1, 80 and 81
  in-sample, 157 out-of-sample), for the same reason.
- The revisit delta over the first half of the long window:
  repairs only seed 97 — seed 33's is -0.52 dB, a hair under
  the 0.0 gate — and moves 23 short-route sags to the long
  route on three loops in-sample (including canonical seed
  1), since the window holds only 21 pairs and the statistic
  is noisier than the full round.
- The mid-first spread-growth veto (the spread of the middle
  third minus that of the first): repairs seeds 33 and 124
  on three loops, but costs true slow sags on two loops
  (seeds 31, 81, 92 and 94 in-sample, 121, 154 and 157
  out-of-sample) — the same two-loop cost that kept the
  spread-growth gate off the short route in v0.72.0.

The first-round revisit delta as a blanket requirement was
measured and rejected in v0.71.0: it costs 4 true sags
out-of-sample when it blocks both routes. This gate vetoes
the short route only, with the long route still open
underneath — the placement is the new part, not the
statistic.

Measured behaviour (v0.73.0): 2 dB RSSI noise, beacon D,
three loops — the other beacons stay `healthy` in every
scenario, on all 100 seeds:

| walk | verdicts, seeds 1–100 | verdicts, seeds 101–200 |
|---|---|---|
| three-loop, D with 5 dB extra noise | `noisy` 90, `healthy` 10 (was `noisy` 89, `battery-sag` 2, `healthy` 9) | `noisy` 89, `uncertain` 1, `healthy` 9, `battery-sag` 1 — unchanged |
| three-loop, D draining, 0.3/hr | `battery-sag` 98, `noisy` 2 — unchanged | `battery-sag` 99, `noisy` 1 — unchanged |
| two-loop, every scenario | unchanged | unchanged |
| single-loop, every scenario | unchanged — the gate needs 30 early pairs, and a single loop holds none |

The fix is honest about what it does not repair. Seed 124
out of sample still reads `battery-sag`: its excursion
started early (-1.57 dB over 41 pairs before the late
interval) and kept falling (-2.41 dB late), so no statistic
on this evidence tells it from a sag. Seed 97 reads
`healthy`, not `noisy`: its short-window spread sits 0.14 dB
under the noisy gate, so with the sag call vetoed there is
no verdict left that fits — the long window's spread
(5.03 dB) would fit one, but the noisy verdict reads
the short window by design. And the margins are thin in a
new place: seed 33's early delta is +0.06 dB, a sign test,
not a comfortable gap, and the closest true sag's early
delta is +0.69 dB (seed 105, out of sample) — the sign test
alone would veto a real sag — but it rests on 25 pairs,
under the 30-pair minimum, so the gate stays silent. The
margin is in the pair count, not the delta. The
classification carries the evidence as
`early_revisit_delta_db`, and the export round-trips it (a
file written before v0.73.0 loads with it null). The next
items are the last late cliff (seed 124) and the
single-loop slow sag, both measured limits of this evidence.
The roadmap grows as new needs surface — the decline having
to be there early is the latest addition.

## The middle third has to be noisier than the first

The v0.73.0 notes left the last late cliff (seed 124) and the
single-loop slow sag. The cliff has a fix, and it comes from
the other half of the battery model again: the loss is not
the only thing that grows as the cell drains — the extra
noise grows linearly with the charge used, from 0 dB on a
fresh cell to 3 dB on an empty one, so a sag's residual
spread grows from the first third of the walk to the middle
one. A noise excursion's spread is constant — about 5.4 dB
throughout — so its middle third can read much quieter than
its first when the excursion's noise draws run low there.
The discriminator is the mid-first spread growth: the
standard deviation of the middle third of the floor's long
history minus that of the first third. The short-window sag
route is vetoed when the middle third's spread is more than
1.0 dB below the first third's. The gate is magnitude-only
at -1.0 dB — the same 1.0 dB the late decline and the level
drop use, not a tuned threshold — and it only applies when
the history is long enough to estimate a spread per third
(60 readings, 20 per third, the same size as the
spread-growth gate); a shorter history carries no mid-first
evidence and the call stands on the other gates.

The gate guards the short-window route only, deliberately.
That route's verdict rests on the short window, and the
cliff fires through it — its early delta (-1.57 dB), late
decline (-2.41 dB) and drop (-2.39 dB) all clear their gates
— while the long route's own spread-growth gate already
vetoes it (its first-to-last growth is -1.00 dB), so a sag
blocked here falls through to a long-history check that
cannot rescue the cliff either. And the magnitude is the
point, not the sign: the sign test at 0.0 repairs the same
cliff but costs true slow sags on two loops — 17 seeds read
battery-sag with a negative mid-first growth there, seeds
31 and 121 among them, whose long route cannot rescue them
— while no true slow sag on either sample, on two loops or
three, shrinks past -0.58 dB (two loops, seed 2; -0.47 dB on
three loops, seed 105). The margins are thin on both sides
of the gate: the cliff at -1.40 dB against the weakest true
sag at -0.58 dB — a knife-edge, not a comfortable one.

Three other discriminators were measured and rejected
before it, in-sample and out-of-sample on the pinned seed
sweeps:

- The fraction of revisit pairs with a negative delta: a
  sag declines at (nearly) every revisited spot, while a
  noise excursion's deltas are a mix — but seed 124's
  fraction is 0.543 against the true sags' 0.36 to 0.88,
  right in the middle of the range. No cut.
- The paired-delta slope against the revisit gap: a sag's
  decline grows with the gap between the two visits, since
  more charge drains between them, while a noise
  excursion's paired delta does not depend on the gap —
  but seed 124's slope is -0.05 dB per reading against the
  true sags' -0.15 to +0.02, inside the range. No cut.
- The gap split of the paired delta (pairs a loop apart
  against pairs two loops apart): seed 124's short-gap
  delta is -1.57 dB and its long-gap delta -3.59 dB,
  against the sags' -3.63 to -0.12 and -7.33 to -1.23 —
  inside both ranges. No cut.

The single-loop slow sag was measured the same way and
does not ship a fix either. Its half-spread growth — the
second half's spread minus the first's — carries about the
same signal as the quadratic coefficient the v0.72.0 notes
already rejected: the slow sag's median growth is +0.47 dB
against a healthy walk's -0.07 dB, but the ranges overlap
almost completely (sag -0.74 to +1.99 dB, healthy -1.18 to
+1.17 dB), so no cut separates them, and a verdict-level
gate built on it would need the mean gate relaxed too,
admitting healthy beacons as well. The quadratic t-stat
below -1.5 fires on 13 of 100 slow-sag seeds, but also on
7 of 100 healthy walks, 7 of 100 steady offsets and 10 of
100 noisy beacons. The single-loop slow sag stays an honest
limit of the data, not a gate to tune.

Measured behaviour (v0.74.0): 2 dB RSSI noise, beacon D,
three loops — the other beacons stay `healthy` in every
scenario, on all 100 seeds:

| walk | verdicts, seeds 1–100 | verdicts, seeds 101–200 |
|---|---|---|
| three-loop, D with 5 dB extra noise | `noisy` 90, `healthy` 10 — unchanged | `noisy` 90, `uncertain` 1, `healthy` 9 (was `noisy` 89, `uncertain` 1, `healthy` 9, `battery-sag` 1) |
| three-loop, D draining, 0.3/hr | `battery-sag` 98, `noisy` 2 — unchanged | `battery-sag` 99, `noisy` 1 — unchanged |
| two-loop, every scenario | unchanged | unchanged |
| single-loop, every scenario | unchanged — the gate needs 60 readings, and a single loop holds 40 |

The fix is honest about what it does not repair. On two
loops, out of sample, seed 156's noisy beacon still reads
`battery-sag`: its mid-first growth is only -0.09 dB, so
the gate passes it — the same cliff shape one loop shorter,
where the spread evidence is thinner and the excursion
sits inside the sag's own ranges. And the single-loop slow
sag stays barely detected (1/100 in-sample, 3/100
out-of-sample). The classification carries the evidence as
`mid_first_spread_growth_db`, and the export round-trips it
(a file written before v0.74.0 loads with it null). The
next item is the single-loop slow sag, a measured limit of
this evidence. The roadmap grows as new needs surface —
the middle third having to be noisier than the first is the
latest addition.

The v0.74.0 notes left the single-loop slow sag, and v0.75.0
measures it gate by gate instead of tuning past it. On one
loop there are no revisits (0–1 pairs), so only the fallback
route can fire, and its three legs almost never pass
together: the short-window mean clears -1.5 dB on only 4 of
100 seeds in-sample (its median is -0.47 dB — the sag's
whole fall across one loop is under 1 dB, since the loss
grows with the square of the charge used and the walk only
uses 40% of the cell), the trend leg (long slope below
-0.15 dB per reading, or the second half 1.5 dB below the
first) on 7, and the level drop below -1.0 dB at 1.5
standard errors on 21 — all three at once on exactly 1
seed, out of sample 8, 11, 15 and 3. The classification now
carries the drop's standard error as `level_drop_se_db`,
so the verdict shows why: the drop's median z-score is
-0.75 on the slow sag against -0.19 on a healthy walk, and
77 of 100 sag seeds sit inside 1.5 standard errors of
zero, against 84 of 100 healthy — the two distributions
overlap almost completely, and the drop's standard error
itself is about 1 dB on 40 readings, larger than the
sag's whole fall. No significance gate on this evidence
can call the sag without also calling noise.

Twelve candidate angles were measured on the pinned
sweeps, seeds 1–200, and all twelve rejected:

- Dropping the 1.5-SE leg from the drop gate (magnitude
  only, the same precedent as the late-decline gate):
  slow sag 1 to 2 in-sample, 3 to 6 out-of-sample, and the
  fast sag 49 to 63 and 61 to 69 — but the noisy beacon's
  misreads rise 3 to 4 and 1 to 4, the very misreads the
  last four versions repaired. The SE leg is load-bearing
  for the noisy beacon, whose drop standard error is about
  2.3 dB.
- Replacing the drop with the last-third minus first-third
  decline: same trade, slow 1 to 1 and 3 to 6, noisy
  misreads 3 to 5 and 1 to 4.
- A slope t-stat leg (long slope below -1.5 standard
  errors, replacing the -0.15 dB per reading magnitude):
  slow 1 to 2 and 3 to 4, but the steady -6 dB offset
  misreads 0 to 5 in-sample and 1 to 5 out-of-sample.
- A correlation leg (long correlation below -0.5 as a third
  trend leg): never fires — the slow sag's correlation
  only reaches -0.42, so the leg is dead.
- Relaxing the mean gate to -1.0 dB with the
  magnitude-only drop: slow 1 to 4 and 3 to 8, but the
  noisy misreads rise 3 to 7 and 1 to 7. At -0.75 dB a
  healthy walk misreads out of sample too.
- A three-way AND of 1-SE legs (mean below -1.0 dB, drop
  below 1 standard error, slope t-stat below -1.0): the
  best slow-sag gain measured, 1 to 9 and 3 to 9 — but the
  offset misreads 0 to 9 in-sample and 1 to 10
  out-of-sample, and the noisy misreads 3 to 5 and 1 to 8.
- A half-spread-growth AND leg (the second half noisier
  than the first, the v0.74.0 signal on one loop): slow 1
  to 4 and 3 to 8, but the noisy misreads rise and fast
  sags are pushed into `uncertain` (1 to 6 in-sample) — it
  costs true sags.
- A short-window spread veto on the fallback (a window
  spreading past 5.5 dB cannot be a sag): repairs 2 of the
  4 noisy misreads at zero cost on these 200 seeds — but
  the margin is 0.15 dB (the fastest true sag spreads to
  5.08 dB, the misreads sit at 5.07 to 5.90 dB), a tuned
  threshold on a knife-edge that repairs only half the
  misreads, so it stays out.
- The half-spread growth and the quadratic t-stat, already
  rejected in v0.74.0, re-measured and still overlapping:
  half-spread growth median +0.47 dB on the sag against
  -0.07 dB healthy, ranges -0.74 to +1.99 against -1.18 to
  +1.17; the quadratic t-stat below -1.5 fires on 13 sag
  seeds against 7 healthy, 7 offset and 10 noisy.

The trap is structural, not a threshold to find. An
offset's trend statistics are identical to a healthy
walk's by construction — adding a constant shifts no
slope, drop or correlation — so any relaxation of a trend
leg fires on offsets at the same rate it fires on sags,
and any relaxation of a level leg fires on the healthy
and noisy walks whose means overlap the sag's. The sag
sits between them in the (mean, drop) plane, and its
whole signal is about one standard error of every
statistic that measures it. The fix is a longer history
(more loops), not a sharper threshold — the same
conclusion v0.71.0 reached for the late cliffs, and the
reason the two-loop walk already detects the slow sag on
84 of 100 seeds.

Measured behaviour (v0.75.0): 2 dB RSSI noise, beacon D —
no verdict changes anywhere, on any loop count, on
either sample; every pinned tally stands exactly as
v0.74.0 left it, including the single-loop slow sag at
1/100 in-sample (now pinned in the test suite) and 3/100
out-of-sample. The classification carries the evidence as
`level_drop_se_db`, and the export round-trips it (a file
written before v0.75.0 loads with it null). The next item
is seed 156's two-loop noisy misread — the last late cliff
whose spread evidence is too thin for the mid-first gate —
and the single-loop slow sag stays a measured limit of
this evidence, pending longer walks. The roadmap grows as
new needs surface — the drop's standard error is the
latest addition.

## The beacon was noisy from the start

The v0.75.0 notes left seed 156's two-loop noisy misread,
and it has a fix — from the start of the walk, not the end.
Measured first: on two loops, out of sample, seed 156's
noisy beacon reads `battery-sag` through the short-window
route, and every number it rests on is a number a true
slow sag also produces — mean -2.11 dB, revisit delta
-4.34 dB over 20 pairs, level drop -2.86 dB, late decline
-3.04 dB. The gates that repaired the earlier cliffs all
stay silent on it: its mid-first spread growth is only
-0.09 dB, so the 0.74.0 gate passes it, and its early
revisits declined too (-0.71 dB), so the early-delta gate
cannot veto it either — and on two loops it would stay
silent anyway, since the early history holds only 14
pairs, under the 30-pair minimum. What separates it is
not a decline but a level: the spread at the start of the
walk. A dying battery starts fresh — its first third
spreads at the base noise, about 2 dB — while a noisy
beacon is noisy from the first reading, so its first
third already spreads past twice the expected noise. The
discriminator is the first-third spread: the standard
deviation of the first third of the floor's long history.
The short-window sag route is vetoed when it spreads past
twice the expected noise (4.0 dB at the default 2 dB) —
the same boundary the noisy verdict itself uses, not a
tuned threshold: a beacon that was already noisier than
the noisy gate at the start of the walk cannot be a
battery that only got noisy as it drained.

The gate guards the short-window route only, deliberately.
A sag blocked here falls through to the long-history
check, whose own mean gate keeps the cliff out — its long
mean sits near zero (-0.10 dB, against the -0.84 dB the
gate needs) — so it reads `noisy` instead (its short
window spreads 5.32 dB, past the 4 dB gate), the same
design as the late-decline, early-delta and mid-first
gates. And the gate only applies when the history is long
enough to estimate a spread per third (60 readings, 20
per third, the same size as the spread-growth gates), so
it stays silent on a single loop, where the short route
never fires anyway.

Six other discriminators were measured and rejected
before it, in-sample and out-of-sample on the pinned seed
sweeps:

- The long history's spread as a whole: seed 156 spreads
  5.02 dB against the true sags' widest 4.48 dB — a
  0.54 dB gap, but the gate would sit at a tuned 4.75 dB,
  a value with no meaning outside this sample, while the
  first-third gate sits on the noisy verdict's own
  boundary.
- The middle third's spread: seed 156 at 4.69 dB against
  the true sags' widest 4.29 dB — a 0.40 dB gap, and the
  same tuned-value problem.
- The first half's spread: the true sags reach 3.18 dB
  on two loops (3.45 dB on three) against the noisy
  beacons' quietest 3.74 dB (4.04 dB on three) — a real
  gap, but thinner than the first third's, and again the
  gate would be a fitted value rather than the noisy
  boundary.
- The first quarter's spread: the true sags reach 3.48 dB
  against the noisy beacons' quietest 3.33 dB — the
  ranges overlap, no cut.
- The drop's standard error: seed 156's drop carries a
  1.60 dB standard error against the true sags' widest
  1.49 dB — a 0.11 dB margin, a tuned threshold on a
  knife-edge that repairs one seed.
- The mid-last spread growth, the half growth, the long
  slope and correlation, and the short- and long-window
  pair medians and fractions below -1 dB: seed 156 sits
  inside the true sags' ranges on all of them (mid-last
  growth +0.15 dB against -1.19 to +2.37 dB, half growth
  +0.28 dB against -0.11 to +2.72 dB, long correlation
  -0.27 against -0.53 to -0.18, short pair median -3.07 dB
  against -6.53 to -0.72 dB) — no cut. Moving the noisy
  check before the sag checks was not tried as a fix: the
  ordering is deliberate, a proven decline is named for
  the decline first, and the gate is the same boundary
  applied to the start of the walk, not a reorder.

Measured behaviour (v0.76.0): 2 dB RSSI noise, beacon D,
seeds 1–100 and 101–200 — the other beacons stay `healthy`
in every scenario, on all 100 seeds of each sample:

| walk | verdicts, seeds 1–100 | verdicts, seeds 101–200 |
|---|---|---|
| two-loop, D with 5 dB extra noise | `noisy` 91, `healthy` 8, `moved` 1 — unchanged | `noisy` 95, `healthy` 4, `moved` 1 (was `noisy` 94, `healthy` 4, `battery-sag` 1, `moved` 1) |
| two-loop, D draining, 0.3/hr | `battery-sag` 84, `noisy` 11, `healthy` 5 — unchanged | `battery-sag` 85, `uncertain` 2, `noisy` 5, `healthy` 4, `moved` 4 — unchanged |
| three-loop, D with 5 dB extra noise | `noisy` 90, `healthy` 10 — unchanged | `noisy` 90, `uncertain` 1, `healthy` 9 — unchanged |
| three-loop, D draining, 0.3/hr | `battery-sag` 98, `noisy` 2 — unchanged | `battery-sag` 99, `noisy` 1 — unchanged |
| two- and three-loop, every other scenario | unchanged | unchanged |

The fix is honest about its margins, and they are wider
than the last three gates': the widest true slow sag
spreads 3.32 dB in its first third on two loops (seed 92)
and 3.19 dB on three (seed 105), against the gate at
4.0 dB and the misread at 4.78 dB — 0.68 dB of margin on
the sag side, 0.78 dB on the misread side. And the
boundary is not fitted to the one seed: 194 of 200 noisy
beacons spread past 4.0 dB in their first third on two
loops (199 of 200 on three), while no true slow sag on
either sample, on two loops or three, reaches it. The
classification carries the evidence as
`first_third_spread_db`, and the export round-trips it (a
file written before v0.76.0 loads with it null).

The fix is honest about what it does not repair. A beacon
with less extra noise than the pinned 5 dB would sit
under the gate — 3 dB of extra noise spreads only about
3.6 dB in the first third — so a quieter noisy beacon
that fakes a decline the same way would still read
`battery-sag`; the gate repairs the pinned case, not
every noisy beacon. And the single-loop slow sag stays
barely detected (1/100 in-sample, 3/100 out-of-sample):
the gate needs 60 readings, and a single loop holds 40
with no revisits at all. The next item is the
single-loop slow sag, a measured limit of this evidence,
pending longer walks. The roadmap grows as new needs
surface — the beacon being noisy from the start is the
latest addition.

## The decline barely steepens on one loop

The v0.76.0 notes left the single-loop slow sag, and v0.77.0
measures it with fresh discriminators instead of tuning past
it. On one loop there are no revisits (0–1 pairs), so only the
fallback route can fire, and its three legs almost never pass
together — the v0.75.0 gate-by-gate counts still stand: the
short-window mean clears -1.5 dB on only 4 of 100 seeds, the
trend leg (long slope below -0.15 dB per reading, or the second
half 1.5 dB below the first) on 7, and the level drop below
-1.0 dB at 1.5 standard errors on 21 — all three at once on
exactly 1. The new measurement adds the other scenarios' legs
to the same table, seeds 1–100, single loop:

| scenario | mean | trend | drop | all three |
|---|---|---|---|---|
| healthy | 0 | 0 | 8 | 0 |
| D slow sag, 0.3/hr | 4 | 7 | 21 | 1 |
| D fast sag, 1.2/hr | 73 | 84 | 65 | 49 |
| D steady -6 dB offset | 100 | 0 | 8 | 0 |
| D with 5 dB extra noise | 9 | 14 | 5 | 3 |

The mean is not the slow sag's bottleneck, whatever it looks
like: relaxing it to -1.0 dB with the current trend leg leaves
the slow sag at 1 in-sample and 3 out-of-sample — the
trend-plus-drop intersection is the bottleneck, not the mean —
while the fast sag gains 7 in-sample (49 to 56) and 7
out-of-sample. Ten candidate trend legs were measured as
replacements for that leg, keeping the mean and drop gates,
in-sample and out-of-sample on the pinned seed sweeps, on one
loop and two:

- The acceleration — the second half's slope minus the first
  half's, the steepening a quadratic sag must show: at 0.0 dB
  per reading the slow sag reads 1 to 2 in-sample and stays 3
  out-of-sample, but the fast sag falls 49 to 35 in-sample and
  61 to 42 out-of-sample, and the steady offset misreads 6
  in-sample and 4 out-of-sample (was 0 and 1). At -0.05 the
  slow sag gains nothing and the fast sag still falls 16 and
  20; at -0.15 the slow sag falls out-of-sample, 3 to 1.
- The late slope — the slope over the last 20 readings, where
  the sag is steepest: at -0.15 dB per reading the slow sag is
  unchanged (1 in-sample, 1 out-of-sample) and the fast sag
  falls 4 and 2, with 2 offset misreads in-sample; at -0.20
  the slow sag reads 0 in-sample.
- The Spearman rank correlation, the trend leg made robust to
  noise excursions: at -0.3 the slow sag is unchanged
  in-sample and gains one out-of-sample (3 to 4), but the fast
  sag falls 4 in-sample and the offset misreads 2 in-sample
  and 3 out-of-sample; at -0.4 the slow sag reads 0
  in-sample.
- The block-max decline — the largest fall between consecutive
  10-reading block means, the sag's decline concentrated in
  one step: at -1.0 dB the slow sag reads 1 to 3 in-sample
  and 3 to 4 out-of-sample, the best slow-sag gain measured —
  but the fast sag falls 6 in-sample (49 to 43) and the steady
  offset misreads 7 in-sample and 4 out-of-sample, and it
  gains seeds 10 and 94 in-sample against offset misreads on
  seeds 8, 38, 53, 57, 62, 77 and 84. At -1.5 dB the gain
  shrinks to 2 and 4 against 4 and 3 offset misreads.
- The quadratic t-stat as the trend leg: the slow sag is
  unchanged in-sample and falls to 0 out-of-sample, while the
  fast sag collapses 49 to 11 in-sample and 61 to 7
  out-of-sample — the quadratic fit on 40 readings is noise,
  and the fast sag's plateaued loss is not quadratic at all.
- The late decline as the trend leg: the slow sag reads 1 to
  2 in-sample and stays 3 out-of-sample, but the fast sag
  falls 5 in-sample and the offset misreads 2 on each sample.
- The current leg OR the acceleration at -0.10: the slow sag
  is unchanged on both samples, and the offset misreads 2 on
  each — an OR can only add misreads when the new leg fires
  on offsets as often as on sags.
- A composite z-score — the slope's z plus the drop's z, a
  linear discriminant instead of AND gates: at -3.0 the slow
  sag reads 1 to 3 in-sample and 3 to 4 out-of-sample at no
  cost to the fast sag, but the steady offset misreads 7
  in-sample and 5 out-of-sample.
- The mean relaxed to -1.0 dB with the composite z-score at
  -3.0: the slow sag reads 1 to 8 in-sample and 3 to 5
  out-of-sample, the biggest gain measured — but the offset
  misreads 7 in-sample and 5 out-of-sample, a healthy walk
  misreads out-of-sample, and the noisy beacon's misreads
  rise 1 to 5 out-of-sample. The same trade with the block-max
  decline at -1.0 dB: slow 1 to 9 in-sample and 3 to 5
  out-of-sample, against 7 and 4 offset misreads, 1 healthy
  misread out-of-sample, and the noisy beacon 1 to 5
  out-of-sample.

The trap is structural, and the new numbers show it exactly.
An offset's trend statistics are identical to a healthy walk's
by construction — adding a constant shifts no slope, drop or
correlation — and the distributions are literally the same
numbers: the acceleration's median is -0.019 dB per reading on
both, the Spearman correlation +0.009 on both, the late slope
-0.002 on both, the quadratic t-stat +0.012 on both, the
composite z-score +0.04 on both, with identical ranges. So
any trend-leg relaxation fires on offsets at the same rate it
fires on sags, and the offset's mean (-6 dB) passes every mean
gate — the offset is the healthy walk with a level, and no
statistic built from the trend can tell them apart. The
acceleration is the cleanest statement of it: the slow sag's
median is -0.055 dB per reading in-sample (-0.025 over seeds
1–200) against the healthy walk's -0.019 (-0.001 over 200),
62 of 100 sag seeds sit at or below zero against 57 of 100
healthy, and 35 against 25 below -0.10 — the sag's whole
steepening is about 0.02 dB per reading against about 0.2 dB
per reading of noise in the difference of two half-slopes,
about 0.15 standard errors of signal. Every candidate that
touched the fallback also moved the two-loop fast sag — it
goes dark at step 24, so it falls through the fallback on two
loops too — while the two-loop slow sag stayed 84 in-sample
and 85 out-of-sample under every candidate: the fallback is
shared, and the slow sag's single-loop evidence is the same
evidence the two-loop walk already settles.

The classification now carries the acceleration as
`acceleration_db_per_step`, and the export round-trips it (a
file written before v0.77.0 loads with it null).

Measured behaviour (v0.77.0): 2 dB RSSI noise, beacon D — no
verdict changes anywhere, on any loop count, on either sample;
every pinned tally stands exactly as v0.76.0 left it,
including the single-loop slow sag at 1/100 in-sample and
3/100 out-of-sample, now pinned out-of-sample in the test
suite too. The next item is the single-loop slow sag, a
measured limit of this evidence, pending longer walks. The
roadmap grows as new needs surface — the decline barely
steepening on one loop is the latest addition.

## Longer walks for the single-loop slow sag

The v0.77.0 notes left the single-loop slow sag pending longer
walks, and v0.78.0 takes the measurement. A longer single loop
is a denser one: the same rectangle walked with more steps per
side — 20 steps per side (80 readings, twice the walk) and 40
(160 readings, four times) — at the same 120 s spacing, so the
battery drains twice and four times as far over the walk. The
slow sag drains 0.3 per hour, so on one loop the level falls
1.0 to 0.60 and the loss reaches 0.96 dB; on a doubled loop it
falls to 0.20 and the loss reaches 3.84 dB; on a quadrupled loop
the beacon goes dark at step 96 on every seed (level 0.05),
heard on 96 readings and silent for the last 64. The sweep is
seeds 1–100 and 101–200, 2 dB noise, beacon D, every scenario:

| walk | slow sag 0.3/hr | fast sag 1.2/hr | healthy | steady -6 dB offset | noisy beacon | 7 m move |
|---|---|---|---|---|---|---|
| one loop | `battery-sag` 2 / 4 | 49 / 62 | `healthy` 100 / 100 | `battery-sag` 0 / 2 | `battery-sag` 3 / 1 | `moved` 91 / 89 |
| doubled loop | `battery-sag` 82 / 86 | 49 / 62 | `healthy` 100 / 100 | `battery-sag` 0 / 0 | `battery-sag` 3 / 1 | `moved` 92 / 84 |
| quadrupled loop | `battery-sag` 99 / 98 | 49 / 62 | `healthy` 100 / 100 | `battery-sag` 1 / 0 | `battery-sag` 0 / 0 | `moved` 35 / 40 |

The two numbers in each cell are seeds 1–100 and 101–200. The
slow sag was barely detected because the walk was short, not
because the classifier was blind: the doubled loop reads it on
82 of 100 seeds in-sample (86 out of sample), up from 2 and 4
on one loop, and the quadrupled loop on 99 (98 out of sample).
The gain is the fallback's, not the revisits': the doubled
loop still holds only 2 revisit pairs, under the 5 the revisit
route needs, and the quadrupled loop's sag holds none at all —
the beacon is dark before the walk closes, so the closing pairs
the denser walk would have made never happen (a healthy beacon
on the quadrupled loop does close 5). The gate-by-gate legs
say why, measured the same way the v0.75.0 test pins them on
one loop:

| walk | mean leg | trend leg | drop leg | all three | drop median z |
|---|---|---|---|---|---|
| one loop | 4 / 8 | 23 / 27 | 21 / 15 | 2 / 4 | -0.75 / -0.67 |
| doubled loop | 90 / 96 | 92 / 93 | 86 / 91 | 82 / 86 | -2.59 / -2.77 |
| quadrupled loop | 100 / 100 | 100 / 98 | 99 / 99 | 99 / 98 | -3.71 / -4.12 |

The drop's median z-score walks out of the noise with the
walk: -0.75 on one loop, -2.59 on a doubled loop, -3.71 on a
quadrupled one — only 14 of 100 doubled-loop sag seeds sit
inside 1.5 standard errors of zero, against 77 on one loop,
and 1 on a quadrupled loop. The bottleneck moves with the
walk: on one loop it is all three legs at once, on a doubled
loop it is the trend, on a quadrupled loop nothing binds. The
fast sag is identical on every length (49 in-sample, 62 out
of sample): it goes dark at step 24, so the extra walk adds
no readings at all — the same evidence on one, two, three or
four loops.

The doubled loop also earns a retune. Its trend leg is the
bottleneck at 68 of 100 seeds under the old -1.5 dB half-delta
gate, and the slope leg never fires there at all — the whole
fall is ~3.8 dB over 80 readings, about -0.05 dB per reading
against the -0.15 slope gate — so the trend leg rests on the
half-delta alone. The gate moves to -1.0 dB, the same magnitude
as the level-drop gate and the late-decline gate: all three are
level differences between two halves of the history, not
slopes, so the fallback's magnitudes are consistent now. At
the old gate the doubled loop read the slow sag on 65
in-sample (64 out of sample); at -1.0 dB it reads 82 (86).
The cost is measured, not assumed: one more steady-offset
misread (seed 186, single loop, out of sample — seed 144
already misread there) and two more noisy-beacon misreads
(seeds 19 and 83, doubled loop, in-sample — seed 59 already
misread there). The fast sag gains one out of sample
everywhere (61 to 62), and nothing else moves: the healthy
walk stays healthy on every seed at every length, the 1.4 m
move is unchanged, and the offset reads battery-sag on 0
seeds at the doubled length on either sample. A -1.25 dB gate
was measured and rejected: it gains less (75/76) for the same
two noisy misreads, and it is a fitted midpoint with no
meaning; -0.75 dB costs five offset misreads. The retune is
the walk's retune, not a new threshold on old evidence — the
same gate reads 2 of 100 on one loop, where the fall is under
1 dB, and 82 on a doubled loop, where it is ~2.7 dB.

Longer walks are not free. The 7 m move collapses on the
quadrupled loop — 35 moved in-sample, 40 out of sample,
against 91 and 89 on one loop — and the 1.4 m move falls to
4 on both samples. The mechanism is the window: it is 20
readings, not 20 metres, so on a denser walk it covers a
shorter stretch of the ward. The last 20 readings of the
quadrupled loop are one half-side, where the moved beacon
reads uniformly loud (about +5 dB), so the move looks like a
steady offset — alarming (95 of 100 seeds alarm) but
`uncertain`, since no signature fits a constant level. On
the doubled loop the move mostly survives (92/84), but 8
seeds in-sample read `noisy` instead (14 out of sample),
where 1 did on one loop: the window's residuals swing across
the position pattern and spread past the noisy gate. The
doubled loop is the sweet spot — the sag at 82/86, the move
at 92/84 — and past it the walk trades the move for the sag.
The alarm still mostly misses the slow sag on a doubled loop
(1 alarm in-sample, 2 out of sample) and catches it on about
a third of the quadrupled ones (28 and 34): the window mean
only crosses 5 dB once the battery is nearly dead, so the
quadrupled loop's detection rides partly on the beacon nearly
dying, not just on the fall.

The classification now carries the walk length as
`long_history_readings` — how many readings the floor's long
history holds, against the short window's `samples` — and the
export round-trips it (a file written before v0.78.0 loads
with it null). A verdict says how much walk it rests on: 40
readings on a single loop of the default walk, 80 on a doubled
loop, 96 when a draining beacon goes dark part-way through a
quadrupled one. The CLI already walks a longer single loop
without a code change — `--steps` is steps per side:

```sh
python3 -m beacon.cli --drift-classify --loops 1 --steps 20 --battery-degrade D --seed 7
```

On seed 7 the single loop reads D `healthy` (mean -0.52 dB)
and the doubled loop reads it `battery-sag` (mean -2.71 dB,
level fell -2.20 dB), the same verdict the sweep pins.

Measured behaviour (v0.78.0): 2 dB RSSI noise, beacon D —
the single-loop slow sag reads `battery-sag` on 2 of 100
seeds in-sample (seeds 10 and 40) and 4 out of sample (seeds
144, 185, 186, 190), the fast sag on 49 and 62, the steady
-6 dB offset misreads on 0 and 2 seeds, and every pinned
two- and three-loop tally stands exactly as v0.77.0 left it.
The next item is the window's unit: it is 20 readings, so a
denser walk covers less ground and the move's position pattern
collapses inside it — a window sized in distance or time
would keep the move while the walk lengthens. The roadmap
grows as new needs surface — the longer walk for the
single-loop slow sag is the latest addition.

## The window's unit

The v0.78.0 notes left the window's unit: it is 20 readings,
so on a denser walk it covers less ground — 23.2 m at the end
of the default walk, 7.6 m on a doubled loop, 3.8 m on a
quadrupled one — and the moved beacon's position pattern
collapses inside it. Three candidates were measured on the
simulated walks, seeds 1–100 and 101–200, 2 dB RSSI noise,
beacon D, every scenario, on a single, doubled and quadrupled
loop:

- **readings**: the last 20 readings (the current default).
- **distance**: the readings covering the last 24 m of walked
  path — the ground the 20-reading window covers on the
  default walk, rounded to the ward's half-perimeter (48 m
  loop) — so the window covers the same ground however densely
  the walk is sampled.
- **time**: the readings from the last 2400 s (20 readings at
  120 s steps), the same span in time that the current window
  covers.

On a single loop the distance window holds exactly the last
20 readings — the last 21 readings span 24.0 m in exact
arithmetic, and the float sum lands just above it — so every
pinned single-loop tally stands unchanged under it, and the
time window holds exactly the last 20 readings on every walk,
since the steps are evenly spaced at 120 s. The doubled and
quadrupled loops are where the three come apart (the two
numbers in each cell are seeds 1–100 and 101–200, counting the
scenario's expected verdict):

| walk | scenario | readings | distance, 24 m | time, 2400 s |
|---|---|---|---|---|
| doubled loop | D slow sag, 0.3/hr | `battery-sag` 82 / 86 | `battery-sag` 74 / 84 | `battery-sag` 82 / 86 |
| doubled loop | D fast sag, 1.2/hr | `battery-sag` 49 / 62 | `battery-sag` 45 / 52 | `battery-sag` 49 / 62 |
| doubled loop | D moved 7 m | `moved` 92 / 84 | `moved` 95 / 98 | `moved` 92 / 84 |
| doubled loop | D with 5 dB extra noise | `noisy` 88 / 94 | `noisy` 99 / 98 | `noisy` 88 / 94 |
| doubled loop | healthy | `healthy` 100 / 100 | `healthy` 100 / 100 | `healthy` 100 / 100 |
| doubled loop | D steady -6 dB offset | `uncertain` 100 / 100 | `uncertain` 100 / 100 | `uncertain` 100 / 100 |
| quadrupled loop | D slow sag, 0.3/hr | `battery-sag` 99 / 98 | `battery-sag` 89 / 96 | `battery-sag` 99 / 98 |
| quadrupled loop | D fast sag, 1.2/hr | `battery-sag` 49 / 62 | `battery-sag` 45 / 52 | `battery-sag` 49 / 62 |
| quadrupled loop | D moved 7 m | `moved` 35 / 40 | `moved` 35 / 40 | `moved` 35 / 40 |
| quadrupled loop | D with 5 dB extra noise | `noisy` 89 / 97 | `noisy` 100 / 100 | `noisy` 89 / 97 |
| quadrupled loop | healthy | `healthy` 100 / 100 | `healthy` 100 / 100 | `healthy` 100 / 100 |
| quadrupled loop | D steady -6 dB offset | `uncertain` 99 / 100 | `uncertain` 99 / 100 | `uncertain` 99 / 100 |

The distance window does not repair the case that motivated
it. The moved beacon on a quadrupled loop reads `moved` on
35 of 100 seeds in-sample (40 out of sample) under every
window — the same seeds, per-seed identical across 200 seeds
— because the verdict rides the long-history route in both
modes, and the binding constraint is the revisit delta, not
the window's spread. The distance window restores the spread
(seed 3: 1.24 dB over the last 20 readings, 3.27 dB over the
last 24 m) and the mean (+5.55 dB to +3.90 dB), but the
revisit delta is -1.61 dB over the same 5 pairs at the
closing corner, past the 1.0 dB the moved call needs — and a
5-pair delta carries about 1.26 dB of standard error (each
pair's delta spreads about 2.83 dB), so the gate is a coin
flip on those pairs whatever the window holds. The window's
unit is the wrong lever for that verdict: the fix, if there
is one, is in the revisit evidence — more pairs, or a gate
that knows how noisy five pairs are — not in how the window
is sized. The doubled loop is the one place the distance
window helps the move (92 to 95 in-sample, 84 to 98 out of
sample): there the 20-reading window spans only 7.6 m, one
side of the ward, so the move's spread flukes past the noisy
gate on 8 seeds in-sample (14 out of sample), while the 24 m
window spans the north and west sides and its spread stays
under it.

And the distance window costs slow sags, which is what the
classifier exists to catch. The mechanism is the mean: a
wider window averages fresher readings into it, so the
short-window mean gate (-1.5 dB) clears less often — the
mean leg falls 90 to 82 on a doubled loop in-sample (96 to
91 out of sample) and 100 to 90 on a quadrupled one (100 to
98 out of sample), and the slow sag follows it, 82 to 74 and
99 to 89. The fast sag falls the same way, 49 to 45 and 62
to 52 on both lengths: the distance window holds all 24
heard readings, including the first four fresh ones, instead
of the last 20. The alarm goes with the mean: on a
quadrupled loop the slow sag alarms on 28 seeds in-sample
(34 out of sample) under readings and on 0 under distance,
because the mean over the last 24 m never reaches 5 dB — and
the moved beacon's alarm goes quiet there too (95 and 97
alarms under readings, 0 under distance), since the wider
window averages the loud readings with quieter ones (seed 1:
+5.95 dB to +3.91 dB). The noisy beacon is
the one clean gain: it reads `noisy` on 99/98 seeds on a
doubled loop (against 88/94) and 100/100 on a quadrupled one
(against 89/97), with one battery-sag misread per sample on
the doubled loop, because the wider window's mean is steadier
and the spread settles. The healthy walk stays healthy at
every length under either unit, and the steady offset's one
quadrupled-loop misread as `battery-sag` (1 seed in-sample)
is the same seed under both — so the wider window invents
nothing; it trades one detection for another.

Two other distances were measured before the default was
set, on the same sweeps:

- 12 m keeps the slow sag at 81/86 on a doubled loop and
  99/98 on a quadrupled one — nearly the readings tallies —
  and reads the doubled-loop move at 92/92, but it is half
  the ground the current window covers, with no derivation:
  a fitted value, not a unit. The option defaults to 24 m,
  the ground the window already covers.
- 48 m, the full loop, collapses the slow sag to 22/29 on a
  doubled loop (74/85 on a quadrupled one): the window holds
  the whole walk, so its mean barely clears the -1.5 dB gate
  at all. A window that spans the whole walk is a history,
  not a window.

Time was measured and rejected alongside them. Its tallies
are identical to readings on every cell run — the doubled-
and quadrupled-loop move and slow sag, both samples,
including the alarms (95/97 on the quadrupled-loop move,
28/34 on the quadrupled-loop sag) — because a 2400 s window
on evenly-spaced 120 s steps holds exactly the last 20
readings, so it cannot repair the move collapse or cost a
sag either. It is not offered as a unit at all: it would
need timestamps the monitor does not receive — the entries
carry positions, not times — and on the only evidence
available it is readings under another name. It would only
differ on an irregularly-timed stream, where the readings
arrive in bursts or the device pauses — and that stream
would need the timestamps plumbed through first.

What ships is the choice, not the retune. `DriftMonitor`
takes `window_unit="readings"` (the default) or
`"distance"`, with `window_distance_m=24.0` sizing the
distance window — a deployment that samples densely and
cares about moves more than slow sags can choose it, with
its tallies pinned in the test suite. The classification
carries the ground its window covers as `window_span_m` —
the walked path from its oldest reading to its newest, in
metres — so a verdict says how much ward it rests on, not
just how many readings: 23.2 m at the end of the default
walk, 7.6 m on a doubled loop, 3.8 m on a quadrupled one
under readings, and 24.0 m by construction under distance
(up to one step-gap under it, since the span is measured
between the readings the window holds). The export
round-trips it, and a file written before v0.79.0 loads
with it null.

Measured behaviour (v0.79.0): 2 dB RSSI noise, beacon D —
no verdict changes anywhere under the default: every pinned
tally stands exactly as v0.78.0 left it, on every loop count,
on either sample. Under `window_unit="distance"` the
doubled-loop slow sag reads `battery-sag` on 74 of 100 seeds
in-sample (84 out of sample), the fast sag on 45 and 52,
the 7 m move on 95 and 98, the noisy beacon on 99 and 98,
and the quadrupled-loop slow sag on 89 and 96 with no
alarms, the move on 35 and 40 — the same seeds as under
readings. The next item is the quadrupled-loop move's
revisit-delta gate: five pairs at the closing corner, a
1.0 dB magnitude gate on a statistic with about 1.26 dB of
standard error. The roadmap grows as new needs surface —
the window's unit is the latest addition.


## The revisit-delta gate

The v0.79.0 notes left the quadrupled-loop move's revisit-delta
gate: five pairs at the closing corner, a 1.0 dB magnitude gate
on a statistic with about 1.26 dB of standard error — and the
move reading `moved` on only 35 of 100 seeds in-sample (40 out
of sample). v0.80.0 takes the measurement, and the five pairs
are not what they seem. On a dense single loop the two passes
cross at the closing corner at right angles — one along the
south side, one along the west — and every closing reading's
closest earlier reading is the corner reading itself, so all
five pairs share one earlier reading. The five "pairs" are five
copies of one comparison: their mean's standard error reads
about 0.8 dB, but the mean actually varies by about 2.33 dB
across seeds, because a noise draw on that one shared reading
moves all five deltas together. The healthy beacon shows the
same pattern (cross-seed standard deviation 2.33 dB, mean
reported error 0.79 dB), so it is the pairing, not the move's
position pattern. The 1.0 dB gate was a coin flip on one noise
draw, and every one of the 125 seeds that miss the move fails
on the delta gate first — the spread, mean and noisy-cap gates
all pass there.

"More pairs" is not available at the 1.0 m radius. One-to-one
matching was measured both ways it can be assigned —
closest-pair-first and in-order — and both leave only three
pairs: the two passes cross at the corner, so the fourth and
fifth closing readings have no unused earlier reading within
1.0 m, and three pairs are under the five-pair minimum, so the
revisit route goes silent entirely and the move falls to 6 of
100 in-sample (4 out of sample), reading through the no-revisit
fallback instead. A wider radius was not taken up: the fourth
closing reading's nearest unused earlier reading sits 1.26 m
away, and a radius that reaches it would pair readings across
the move's own position pattern, mixing the pattern into the
delta it is meant to test.

What ships is a gate that knows how noisy five pairs are.
`_revisit_stable` calls a revisit delta stable when it sits
within 1.0 dB of zero, or within 1.5 standard errors of it,
whichever is looser — the same 1.5-SE convention as the sag
gates — and the standard error is the honest one: the larger
of the scatter's own error and the count-based one,
`noise_db * sqrt(1/pairs + 1/distinct_earlier)`. On five pairs
sharing one earlier reading the count-based error is 2.19 dB,
so the gate allows 3.29 dB; on forty-one independent pairs it
is 0.44 dB, so the 1.0 dB floor binds and nothing changes
there. `_revisit_delta` now also returns how many distinct
earlier readings the pairs rest on, so the gate can see the
sharing. The sag route keeps the scatter's error — its
significance test reads the decline, and the decline's own
noise is part of the scatter it measures.

Measured behaviour (v0.80.0): 2 dB RSSI noise, beacon D — the
quadrupled-loop move reads `moved` on 85 of 100 seeds
in-sample (82 out of sample), up from 35 and 40, identically
under the readings and distance window units, and the 1.4 m
move on 13 and 10, up from 4 and 4. Every other single-loop
tally stands exactly as v0.79.0 left it, on every loop count,
on either sample — the single-loop move stays at 91/89, the
doubled loop at 92/84, the slow and fast sags everywhere, the
healthy walk and the steady offset everywhere. The two- and
three-loop tallies stand too, except where the gate's other
edge cuts: a beacon noisier than nominal widens its own gate
through the scatter's error, so a weak decline can read as
stable and the spread and mean gates decide instead. Two slow
sags read `moved` on two loops out of sample (seeds 105 and
134 — short deltas -1.39 and -1.34 dB at about 1.0 dB SE, real
declines only about 1.3 standard errors from zero), two noisy
beacons read `moved` on three loops out of sample (seeds 116
and 177 — short deltas -1.87 and -1.74 dB at about 1.8 dB SE,
with short-window means fluked past 1.5 dB), and one noisy
beacon reads `moved` on the quadrupled loop in-sample. The
gain is 92 more 7 m moves caught across the two samples
(and 15 more 1.4 m moves) against 5
misreads, and the misreads are the evidence genuinely running
out: a decline 1.3 standard errors from zero cannot be proven
a decline on that evidence, and a noisy beacon's fluked mean
cannot be proven a fluke.

Two other gates were measured and rejected alongside the
shipped one, on the same sweeps:

- The gate on the scatter's error alone — the 1.5-SE test
  against the error `_revisit_delta` already reports — rescues
  only 20 of the 125 seeds, taking the move to 46/49, because
  the scatter's error is the understated one (0.8 dB against
  the real 2.33 dB). It costs the same one noisy misread
  in-sample on the quadrupled loop, and gains two small moves.
  A gate cannot know the noise from an error that understates
  it.
- A fixed 2.0 dB gate reads the move on 63/60 — better than
  35/40 but well under the 85/82 the error-aware gate reads,
  because 2.0 dB is still inside the delta's 2.33 dB
  cross-seed spread. And it costs more where the evidence is
  good: on two loops it reads 8 slow sags as `moved` out of
  sample (against 6 under the shipped gate, 4 before it) —
  a real decline of about -1.5 dB sits inside a fixed 2.0 dB
  "stability" gate, while the error-aware gate knows it is
  3.4 standard errors from zero and refuses it. A fixed gate
  loosens the well-evidenced walks to repair the thin ones;
  the error-aware gate loosens only where the evidence is
  thin.

The honest error everywhere — the sag route's significance
test reading the count-based error too — was measured and
rejected as well: it changes no tally on any cell run, on any
loop count, on either sample. The sag test's error is the
scatter's for a reason — it reads the decline, and the
decline's own noise is part of the scatter it measures — and
the count-based error only binds where the scatter understates
it, which is the shared-pairs case the moved gate already
handles. There is no second repair in it, so the sag route
keeps the error it had. The next item is the short-window
moved route's spread gate on a dense walk: the window is 20
readings, so on
a quadrupled loop it covers one half-side and the move's
position pattern collapses inside it — the long route carries
the verdict there now, and the short route never fires. The roadmap grows as new needs surface — the
revisit-delta gate is the latest addition.


## The short-window spread gate on a dense walk

The v0.80.0 notes left the short-window moved route's spread
gate on a dense walk: the window is 20 readings, so on a
quadrupled loop it covers one half-side and the move's
position pattern collapses inside it — the long route carries
the verdict there now, and the short route never fires.
v0.81.0 takes the measurement, and the spread gate is not
mistuned: it has nothing to separate. On the quadrupled loop
the move's short-window spread and the steady offset's are
the same distribution — medians 2.05 and 2.01 dB, and 6 of
100 move seeds clear the 2.5 dB gate in-sample (4 out of
sample) against 3 and 3 offsets — so no threshold separates
a move from an offset inside a 3.8 m window; the window holds
no pattern to spread, only noise. The long route's pattern
rescue cannot transfer either: the window runs down one side,
so the plane fit is degenerate — x constant along the side —
and explains exactly 0.00 of the residual variance on every
seed, move and offset alike, on either sample. The short
route carries the single and doubled loops (91/89 and 92/84,
every moved verdict through the short route), where the window
spans 23.2 m and 7.6 m and the pattern shows inside it; on
the quadrupled loop it fires on 0 seeds and the long route
carries 85/82. The gate's silence there is correct — the
window holds no pattern — and the long route already fires
first on the same seeds, so dropping the spread gate would
change no verdict: the missed seeds fail the stability gate,
which both routes share.

Three repairs were measured and rejected alongside the
gate itself, on the same sweeps:

- The stability gate at 2.0 standard errors instead of 1.5
  reads the quadrupled-loop move on 90/92, up from 85/82,
  and the 1.4 m move on 14/10, up from 13/10 — but it costs
  four more slow sags reading `moved` on repeated two-loop
  walks (one in-sample, three out of sample, on top of the
  six already there), a dying battery misdiagnosed as a
  moved beacon, which sends a technician to re-survey
  instead of replacing a cell. And 2.0 breaks the 1.5-SE
  convention every other gate in the classifier uses — it is
  a retune of the gate v0.80.0 just shipped, chosen for the
  tally rather than for a reason. The gate is calibrated:
  on five shared pairs it passes 85%, against the Gaussian
  87% at 1.5 standard errors, so the misses are the tail of
  the convention, not a miscalibration — and the gains land
  on the dense single loop, an artificial construction,
  while the costs land on the repeated two-loop walk, the
  realistic one, which already reads the move on 100/100.
- The level shift across the window boundary — the window's
  mean minus the mean of the 20 readings before it —
  separates on the quadrupled loop alone (100/100 moves at
  +2.06 dB or more, against 4/100 offsets at +1.0 dB) but
  not on the doubled loop (medians -0.02 and +0.10 dB), and
  it changes no verdict even there: the long route fires
  first on the same seeds, and the missed seeds fail the
  stability gate, which a level shift does not replace. A
  level shift is not a stability test — time and position
  are confounded on one pass, so it cannot tell a move the
  other way from a sag, and its sign depends on where the
  walk ends relative to the move. It is a fitted statistic
  for one walk, not a signature.
- Running the short route before the noisy check would take
  the doubled-loop move's 8 noisy seeds to `moved` — but
  23 noisy-beacon seeds in-sample (12 out of sample) would
  flip from `noisy` to `moved` with them, since a noisy
  beacon's short mean flukes past 1.5 dB that often and its
  short spread sits in the moved band. The ordering is
  load-bearing: the noisy check is what keeps a beacon whose
  readings have gone unreliable from reading as a beacon
  that moved.

The honest limit stands as v0.80.0 left it: on a dense
single loop the five pairs share one earlier reading, so a
longer history adds no new pairs — the long delta is the
same five pairs the short delta is — and the fix is more
passes, not a sharper threshold. A repeated walk already
reads the move on 100/100 on two loops and three. The
roadmap grows as new needs surface — the short-window
spread gate, measured, is the latest addition.

## A second pass of the dense walk

The v0.81.0 notes left the fix as more passes, not a sharper
threshold: on a dense single loop the five revisit pairs
share one earlier reading, so a longer history adds no new
pairs. v0.82.0 takes the measurement, and a second pass of
the dense walk is the fix the notes predicted. Walk the
quadrupled loop twice — 320 steps, the same 40-steps-per-side
loop retraced — and the 7 m move reads `moved` on 100 of 100
seeds in-sample and 100 out of sample, up from 85 and 82,
every verdict through the long route. The second pass
supplies what the single pass could not: the revisit test
now rests on 20 pairs instead of 5, and the delta sits near
zero because the move's residual pattern is the same at the
same spot on both passes — seed 1: -0.04 dB, seed 7:
-0.38 dB, seed 11: +1.17 dB — so the stability gate passes
on every seed. The window is unchanged, still 20 readings
over 3.8 m and still silent, and the long route carries every
verdict, as it did on the single pass. No code changes: the
classifier is the same, the walk is longer.

The rest of the table moves only where the second pass
changes the evidence. The sags are identical to the single
pass — slow sag `battery-sag` on 99/98, fast sag on 49/62 —
because a draining beacon is already dark before the second
pass starts: the slow sag goes quiet around step 95, the
fast sag around step 24, so the second pass contributes no
new readings for D and the verdict rests on the same
first-pass readings. A second pass cannot rescue a beacon
that is already gone. The steady +6 and -6 dB offsets stay
`uncertain` on 100/100, and the healthy walk stays `healthy`
on 100/100.

The 1.4 m move stays at the detection floor: 13 in-sample
and 5 out of sample, against 13 and 10 on one pass. The
seeds that flip read `healthy` — their mean residual is
1.0–1.3 dB, inside the 1.5 dB mean gate — or `uncertain`.
A second pass gives the revisit test more pairs, but the
1.4 m move's residual pattern is barely above the noise,
and more pairs cannot make a pattern that is not there any
bigger.

The noisy beacon pays for the extra pairs: it reads `noisy`
on 91/91, against 89/97 on the single pass, and 3 seeds out
of sample read `moved` (seeds 165, 187, 196, all through
the short route). With 20 pairs the revisit delta is
estimated tightly enough that a noise fluke can sit inside
the stability gate — deltas -1.58, -1.18 and -0.22 dB, with
short-window means fluked past 1.5 dB — where on five
shared pairs the delta's own noise kept it out. The cost
lands on the dense walk only: the classifier is unchanged,
so one, two and three loops read exactly as before. The
trade is the measurement, not a retune: the second pass
rescues 15 and 18 missed 7 m moves and costs 3 noisy
beacons misread as moved out of sample, plus 5 small moves
missed there. On the realistic shape — two loops of the
default walk, not a quadrupled one — the move already reads
100/100, so there is nothing there for a second pass to
rescue.

Measured behaviour (v0.82.0): 2 dB RSSI noise, beacon D,
quadrupled loop walked twice, seeds 1–100 in-sample and
101–200 out of sample —

| scenario | twice-walked dense | single dense pass |
|---|---|---|
| D moved 7 m, to (5, 7) | `moved` 100/100, all long route, 20 revisit pairs | `moved` 85/82 |
| D moved 1.4 m, to (1, 11) | `moved` 13/5 | `moved` 13/10 |
| healthy | `healthy` 100/100 | `healthy` 100/100 |
| D steady +6 dB offset | `uncertain` 100/100 | `uncertain` 100/100 |
| D steady -6 dB offset | `uncertain` 100/100 | `uncertain` 100/100 |
| D slow sag, 0.3/hr | `battery-sag` 99/98 | `battery-sag` 99/98 |
| D fast sag, 1.2/hr | `battery-sag` 49/62 | `battery-sag` 49/62 |
| D with 5 dB extra noise | `noisy` 91/91 | `noisy` 89/97 |

The roadmap grows as new needs surface — the second pass
of the dense walk is the latest addition.

## The live-track monitor's reference

The v0.82.0 notes left two threads: the single-loop slow sag,
still the weakest cell, and the live-track monitor's known miss
— a quiet beacon drags the estimate and alarms on the wrong
beacon. v0.83.0 takes the measurement on both, and ships the
second. The slow sag on one loop reads `battery-sag` on 2 of
100 seeds in-sample and 4 out of sample, against 99 and 98 on
the twice-walked dense loop: a 0.3-per-hour sag loses barely 1
dB over a single 40-step loop at 120 s steps, against 2 dB of
noise, so the signal is below the noise and no gate can find
it — the fix is a longer walk, not a sharper threshold, and
the sag stays the weakest cell until the walk gets longer.

The live-track miss is real and large. With beacon D reading
8 dB too quiet, the monitor fed the track's own estimate alarms
on D at the end of the walk on only 6 of 100 seeds in-sample,
while A alarms on 10, B on 10 and C on 18 — the alarm fires
more often on a healthy beacon than on the bad one — and over
the whole walk A alarms on 99 seeds and C on 100, against 21
for D. Fed a reference position instead, the same monitor
alarms on D on 100 of 100 and on nobody else, so the miss is
the reference, not the monitor: the quiet beacon drags the
estimate with it, its own residual shrinks, and the healthy
beacons' residuals inflate until the alarm lands on them. A
beacon 12 dB too quiet is worse: all four beacons alarm at the
end on 91 to 100 seeds, so the alarm says the track is
inconsistent and nothing about which beacon is bad.

What ships is a consensus reference. Each step, the tracker
fits the position once per beacon with that beacon left out and
scores each fit by the sum of the remaining beacons' |residuals|
against it — a fit that leaves the disagreeing beacon out fits
the rest well, while a fit that keeps it in has to compromise
between its reading and theirs — and feeds the monitor the best
fit, so the disagreeing beacon's residual stays at its full
size. The scores accumulate in a rolling 20-step tally per
exclusion, the same 20 readings as the monitor's own window, so
the reference is chosen on the same evidence the alarm reads,
and the exclusion only changes when a challenger fits a third
better (mean score below 0.67 of the incumbent's), so one noisy
step cannot flip the reference. The scores are compared as
means, so a beacon heard less often is not favoured for having
a shorter tally. With fewer than four beacons heard on the
floor no exclusion leaves three to fit from, so the live
position itself is the reference there, and `reset()` clears
the tally with the monitor. A multi-device track gets the fix
for free: each device's tracker keeps its own tally.

Measured behaviour (v0.83.0): 2 dB RSSI noise, beacon D, the
default 40-step ward walk, seeds 1–100 in-sample and 101–200
out of sample —

| scenario | consensus reference | live-position reference |
|---|---|---|
| D 8 dB too quiet | `D` alarms at end 87/88, no other beacon on any seed | `D` 6, `A` 10, `B` 10, `C` 18 (in-sample) |
| D 12 dB too quiet | `D` 100/100, no other beacon | all four 91–100 |
| D 12 dB too loud | `D` 100/100 | `D` 100 |
| D 8 dB too quiet from step 20 | `D` 60/61 | `D` 2 |
| healthy | no end alarms 100/100 | no end alarms 100/100 |

The loud beacon reads at close to its full offset now — A 12 dB
too loud alarms at +11.4 to +13.2 dB at the first alarm and
+12.7 to +14.1 dB at the end, against +8.0 to +8.5 dB before —
and a beacon 6 dB too loud, which the old reference attenuated
under the threshold and missed entirely, now alarms on every
seed at +6.7 to +8.1 dB. A beacon 2 dB too loud alarms on
only 2 of 100 seeds in each sample: the miss is the threshold
itself now, not the drag — the residual sits just under it,
and the noise occasionally pushes it over. A
moved beacon alarms through the live track now too — D moved
7 m over two loops alarms on D on 68 of 100 seeds in-sample
(70 out of sample), where it never alarmed before — while a
slow sag still never alarms (0 in-sample, 1 out of sample),
because its decline is too slow for one window to see.

Four repairs were measured and rejected alongside the shipped
one, on the same sweeps:

- Leave-one-out residuals — each beacon's residual measured
  against the fit that leaves that beacon out — reads D 8 dB
  too quiet on 87 seeds at the end, the same as the shipped
  reference, but alarms on A on 47 and C on 60 at the end:
  a healthy beacon's leave-one-out fit still includes the
  bad beacon, and a three-beacon fit gives its error more
  leverage, so the healthy beacons' residuals inflate further
  instead of less. It also reads a healthy beacon `noisy` on
  86 of 100 seeds, because a residual against a fit that
  excludes the beacon itself spreads wider than one against
  a fit that includes it. Leaving one beacon out repairs the
  bad beacon's residual and breaks the healthy ones'.
- A per-step consensus — the best exclusion chosen fresh each
  step, with no tally — reads D 8 dB too quiet on only 2
  seeds at the end. Near a corner the bad beacon is the
  nearest one, the far beacons barely constrain the fit, and
  a three-beacon fit that keeps the bad beacon can sit within
  the noise of all three readings, so the pick flips to the
  wrong exclusion late in the walk and D's rolling mean falls
  back under the threshold. One step's geometry cannot tell
  a bad beacon from a lucky fit; twenty steps can.
- A filtered consensus — one shadow engine per exclusion,
  each with its own Kalman filter, so the reference is a
  smoothed three-beacon fit — reads D 8 dB too quiet on 82
  seeds at the end, against 87 for the raw fit, and leaves
  one A end-alarm where the raw fit leaves none. Its verdicts
  are better (a steady offset reads `uncertain` on 38 seeds
  against 9 for the raw fit), but the alarm — the thing the
  miss is about — is worse, and it needs four shadow engines
  with filter state to reset on every floor change and
  `reset()`. The verdict is a hint; the alarm is the feature.
- A 20-step warm-up — the live position as the reference
  until the tally fills — reads D 8 dB too quiet on 87 seeds
  at the end, the same as the shipped reference, but the
  verdicts get worse: the first 20 residuals, read against
  the dragged estimate, show D's residual dropping from near
  zero to -8 dB when the reference switches, which reads as a
  decline, so the steady offset reads `battery-sag` on 40
  seeds. Switching references mid-walk writes a fake sag
  into the history.

The switch margin was measured too, on the same sweeps. A
challenger that must fit a third better (0.67) reads the
mid-walk quiet beacon on 60 seeds, against 47 at a half
(0.5) and 30 at a third (0.33): a stricter margin keeps the
pick on a wrong early exclusion longer, and a walk that ends
twenty steps after the failure has no time to recover. The
looser margins cost a few healthy-walk verdicts — D reads
`healthy` on 75 seeds at 0.67 against 79 at 0.5 — but the
verdict is a hint and the mid-walk alarm is the feature, so
the margin stays at the value that catches the failure.

The honest limits stand as the measurements left them. The
reference settles over the first twenty steps, and while the
tally is still filling the exclusion is unsettled: on a D
8 dB too quiet walk A — the beacon opposite the quiet one —
alarms from frame 4 for the first dozen frames on most seeds
(frames 4–19 on seed 1, 4–15 on seed 3, a single frame 4 on
seed 11) and clears once the tally settles on D, which first
alarms on frame 14 to 22. The end state is what the overlay
and the export carry, and it is right; the early frames still
flicker on the wrong beacon, the same class of flicker the
replay used to show for C. The verdicts pay for the raw
three-beacon reference as well: a steady -8 dB offset reads
`noisy` on about two thirds of seeds instead of `uncertain`,
because the reference's own position error spreads the
residuals past the noisy gate, and a healthy walk classifies
a beacon `noisy` or `moved` on about a quarter of seeds with
no alarm — false verdicts, not false alarms. The roadmap grows
as new needs surface — the consensus reference is the latest
addition.

## The monitor waits for the reference to settle

The v0.83.0 notes left two honest limits: the early-frame A
flicker — A alarming for the first dozen frames on most
D-quiet walks while the tally is still filling — and the
`noisy`-instead-of-`uncertain` verdict on a steady offset.
v0.84.0 takes the measurement on both, and ships the fix for
the first. The flicker is the first pick: it is made on one
step's scores, and on a beacon 8 dB too quiet it names the
right beacon on only about a fifth of seeds then (22
in-sample, 24 out of sample). The pick settles at different
speeds per beacon — D by step 9 or 10 on every seed, C by
step 3, B plateauing at 93% and never reaching 100%, A the
slowest at 79% on step 9, 86% on step 10, 100% only on step
15 — so fifteen scored steps, three quarters of the 20-step
tally, is the settle point the slowest beacon's pick curve
gives. The tracker holds the steps before the tally settles
and feeds them in order once it does, each against the settled
reference, so the monitor's history is the whole walk against
one reference: the first fed reading is already the settled
pick, and the first alarm is the flush frame, not the first
step's guess.

Holding the steps matters as much as waiting. Dropping them
instead — feeding only from the settle point — moves the
level-drop gate to a shorter history, and the steady offset
reads `battery-sag` on 27 of 100 C seeds, against 2 when the
whole walk is fed; at ten settled steps with dropping, the
fake decline totals 74 across the four beacons, against 90
fed from step 0. Backfilling at ten steps already repairs
most of it (42), and at fifteen — where A's pick is finally
settled too — it totals 21 in-sample (22 out of sample):

| steady -8 dB offset | fed from step 0 | drop at 10 | backfill at 10 | backfill at 15 |
|---|---|---|---|---|
| A reads `battery-sag` | 50 | 3 | 22 | 3 |
| B reads `battery-sag` | 17 | 44 | 16 | 15 |
| C reads `battery-sag` | 2 | 27 | 2 | 2 |
| D reads `battery-sag` | 21 | 0 | 2 | 1 |
| total, seeds 1–100 | 90 | 74 | 42 | 21 |

The end alarms do not move anywhere: a quiet beacon alarms
on the same seeds fed from step 0 as fed after the flush
(A 97/98, B 95/96, C 93/94, D 87/88, loud D 100/100, the
mid-walk quiet beacon 60/61, the 7 m move 68/70, healthy and
slow-sag walks alarming on none), because the flush feeds the
same readings the old code fed — only against one settled
reference instead of a flipping one. What moves is the
flicker and the first alarm. On a D 8 dB quiet walk no other
beacon alarms on any frame of any seed (was A on 80 of 100
seeds in both samples, frames 4–19), and the first D alarm is
frame 14 on every seed in both samples (was median 16,
range 4–23) — the alarm is earlier as well as right, because
the flushed window already holds 15 readings at the
reference's full size. The mid-walk quiet beacon's transient
wrong-beacon frames fall too, from 15 seeds in-sample (22 out
of sample) to 8 (13), and a healthy walk's from 8 (10) to 2
(0) — the thin first window the old code alarmed on is a
fifteen-reading window now. The replay shows it: a loud A
badges frames 14–39, 26 frames, `moved` 14–23, `uncertain`
24–28, `moved` 29–39, with no early noisy stretch, and the
first alarm reads +12.0 dB on seed 7 (+13.3 dB seed 1, +13.2 dB
seed 3) — the end alarm and verdict are unchanged.

Two costs were measured and kept. Fifteen steps is later
than ten: the first alarm is frame 14, not frame 9, and a
walk shorter than fifteen steps never feeds its monitor at
all — too short a walk to settle a reference is too short to
alarm on. And on a moved walk the flush still catches the
pick forming: B alarms at the flush frame on 17 seeds
in-sample (13 out of sample) before the pick settles on the
moved D — the end alarm is unchanged.

The `noisy` verdict is not repaired, and the measurement says
why. A steady -8 dB offset still reads `noisy` on 85 of 100
D seeds in-sample (89 out of sample), `uncertain` on 14 (11)
— the fake-sag misread is gone (21 to 1), but the noisy call
stands. The spread probe separates the causes: fed true
positions, the same offset's window spreads a median 1.88 dB
and reads `uncertain` on 100 of 100 seeds, while through the
live track it spreads a median 5.21 dB — the raw
three-beacon reference's own position error, varying along
the walk, adds about 4.9 dB in quadrature — and a genuinely
noisy beacon spreads a median 7.11 dB and reads `noisy` on 99.
The two distributions overlap (the offset's 90th percentile
is 6.46 dB, the noisy beacon's 10th is 5.74 dB), and the
healthy beacons' spreads stay near 1.5 dB, so no per-beacon
statistic separates them: the reference error shows up only
in the excluded beacon's residual, never in the beacons the
fit was built from. A healthy walk's false verdicts stand
unchanged too — a beacon reads `noisy` or `moved` on about a
quarter of seeds with no alarm. Three alternatives were
measured and rejected alongside the shipped one: settling at
ten steps (A's pick is not settled — A reads `battery-sag` on
22 seeds and B flickers at the flush on 13); settling at
twenty (the mid-walk wrong-beacon frames jump to 40 seeds
in-sample, 36 of them on C, the mid-walk quiet beacon's
verdict flips from `battery-sag` to `noisy` on most seeds,
and the first alarm moves to frame 23, for no gain anywhere); and raising the
monitor's expected noise to cover the reference error (a
fitted threshold on two overlapping distributions — it would
let genuinely noisy beacons through at the same rate it
repairs offsets). The verdict stays a hint; the alarm is the
feature, and the alarm is now on the right beacon from the
first frame it appears. The roadmap grows as new needs surface
— the settled reference is the latest addition.

## The noisy verdict reads the white spread

The v0.84.0 notes left one honest limit: the `noisy` verdict
on a steady offset. v0.85.0 takes the measurement and ships
the fix. The problem was the spread the noisy gate read: the
consensus reference's own position error varies smoothly
along the walk — near a corner the three-beacon fit is loose,
mid side it is tight — so the excluded beacon's residual
carries a smooth position pattern on top of its own noise,
and the raw spread reads past the noisy gate on a steady
offset (median 5.21 dB, against 1.88 dB fed true positions).
The fix is to read the white spread instead: the noisy gate
now reads the residual spread after removing a least-squares
quadratic fit of the residual on (x, y) over the window — the
pattern the reference error writes, not the beacon's own
noise. A plane over a shorter window, the raw spread under
eight readings, and a singular fit falls back to the raw
spread, so a stationary device or a walk along one line is
unchanged. The classification carries the detrended spread as
`detrended_residual_std_db`, so the evidence for the verdict
is visible next to the raw spread.

Measured behaviour (simulator, 2 dB RSSI noise, default
40-step ward walk, beacon D, seeds 1–100 in-sample and
101–200 out of sample — the same sweeps as v0.83.0/v0.84.0):

| scenario | before | after |
|---|---|---|
| D steady -8 dB offset | `noisy` 85/89, `uncertain` 14/11 | `noisy` 24/29, `uncertain` 74/71 |
| D steady +8 dB offset | `noisy` 86/88, `moved` 14/12 | `noisy` 24/29, `moved` 76/71 |
| D moved 7 m | `moved` 13/6, `noisy` 85/91 | `moved` 80/75, `noisy` 18/22 |
| D moved 1.4 m | `moved` 19/24, `noisy` 43/42 | `moved` 45/43, `noisy` 17/21 |
| D with 5 dB extra noise | `noisy` 99/100 | `noisy` 97/96 |
| healthy walk (D) | `healthy` 75/76, `noisy` 11/12 | `healthy` 76/79, `noisy` 1/3 |

The end alarms do not move anywhere: the alarm reads the
rolling mean residual, which the detrended spread never
touches — D 8 dB too quiet alarms at the end on 87/88 seeds,
the mid-walk quiet beacon on 60/61, a loud beacon on 100/100,
a slow sag on 0/1, a healthy walk on none, exactly as before.
The fake-sag tallies do not move either (the sag checks run
before the noisy gate): the steady -8 dB offset reads
`battery-sag` on 1 seed in-sample and 0 out of sample, as
before, and the slow sag reads `battery-sag` on 20/19. Seven
reference-path tallies move at the noisy gate, six by one
seed and one by two: the single-loop fast sag reads
`healthy` on 29 seeds against 30 before and `noisy` on 21
against 20, and the doubled-loop slow sag under the distance
window reads `uncertain` on 5 against 6 and `noisy` on 8
against 7 — on a window whose residuals carry almost no
position pattern the detrended spread's
degrees-of-freedom correction (dividing by n-6 instead of n)
lifts the spread just over the noisy gate. One out-of-sample
doubled-loop slow sag moves the other way under the distance
window, `noisy` on 2 against 3 and `healthy` on 10 against 9,
where the fit removes a pattern instead of adding one. One
genuinely-noisy seed under the distance window reads healthy
now (`noisy` 98 against 99): on the wider window the
six-parameter fit can absorb part of a noise draw that
happens to correlate with position, and the
degrees-of-freedom correction only compensates in
expectation, not per seed. The out-of-sample noisy seed
under the distance window moves the other way (`noisy` 99
against 98): there the lift puts a seed whose raw spread
sat just under the gate over it — net, the distance
window's noisy tallies are 98/99 against 99/98. On the
quadrupled loop the slow sag reads `noisy` on 3 against 5
and `healthy` on 8 against 6 — two seeds where the fit
removes the pattern the decline wrote across four passes —
and out of sample one seed the other way, `uncertain` to
`noisy` (96/2/2 against 96/1/2/1). In the five sag cases
the sag call itself does not move.

Three alternatives were measured and rejected alongside the
shipped one: subtracting the reference error's modelled
variance — the fit covariance projected onto the excluded
beacon, which the uncertainty module already computes —
which repairs the offset (noisy 15/14) but costs
genuinely-noisy detection (69/62): subtracting two large
variances to recover a small one is too noisy at twenty
readings, and the estimator's tails swallow the
genuinely-noisy beacon's margin. A plane fit instead of the
quadratic (offset noisy 37/34, genuinely noisy 98/95): the
reference error's pattern curves, and the plane leaves the
curvature in. And the long window's detrended spread (offset
noisy 9/10, genuinely noisy 97/97): forty readings steady
the estimator, but the noisy verdict is the detection for a
noisy beacon — its mean never alarms — and a long window is
slow to reflect a beacon that only just went noisy, so the
fast short window keeps the gate.

Two costs were measured and kept. A steady +8 dB offset
trades its `noisy` misread for a `moved` one (14/12 to
76/71): a positive offset is indistinguishable from a move
toward the ward once the reference error inflates the spread
past the moved gate, and the fallback — a louder mean with no
revisits to confirm against — cannot tell them apart. The
verdict stays a hint, and the fix the `moved` verdict asks
for — a re-survey — recalibrates the beacon either way. And
a healthy walk's false verdicts change shape without
shrinking: the `noisy` misreads collapse (A 19/31 to 5/12, D
11/12 to 1/3, C 6/5 to 0/1) but the `moved` misreads rise
(A 2/5 to 13/15, D 4/6 to 13/12), because the moved check
reads the raw spread and the reference error inflates it
past the moved gate too — the noisy gate can be fixed by
detrending, since its signal is white noise, but the moved
gate cannot, since its signal is the pattern itself. On the
mid-walk quiet walk the healthy C reads `moved` on 36/36
seeds against 13/8 — its window straddles the exclusion
flip, so its spread carries the step. A beacon still misreads
on about a quarter of healthy seeds, with no alarm. A slow
sag's verdicts shift a little too: it reads `noisy` on 58/59
seeds against 71/69 before, and `healthy` on 21/21 against
9/12 — the detrended spread removes part of the sag's smooth
decline, so the beacons that miss the sag call read healthy
instead of noisy — while the sag call itself (20/19) and its
alarm (0/1) do not move. The roadmap grows as new needs
surface — the detrended spread is the latest addition.

## The monitor restarts its window when the reference changes hands

The v0.85.0 notes left one honest limit: on the mid-walk
quiet walk the healthy C reads `moved` on 36/36 seeds.
v0.86.0 ships the fix. The problem was the window, not the
reference: when D goes 8 dB quiet at step 20 the consensus
exclusion flips from C to D, and the rolling window straddles
the flip — its spread carries the step, so the healthy
beacon whose window mixes two references reads as moved.
The fix is to restart the window, not the monitor: when the
exclusion changes hands after the tally has settled, the
monitor's rolling window restarts against the new reference
— the window rebuilds from the change instead of carrying
the step — while the long history and the revisit history are
kept, so the decline a sag rests on survives the change. The
restart fires only on a decisive flip: the new pick must beat
every other exclusion by the same third the tally uses to
switch (a score ratio under 0.67), not just the incumbent —
a flip between near-equal fits is noise, and the window is
left alone. The restart touches only the floor whose
reference changed hands: another floor's windows were fed
against that floor's own reference, and clearing them would
unmonitor a floor the walk has already left — the multifloor
walk caught the unscoped version, where a flip on floor 1
emptied floor 0's window and its status went silent.

Measured behaviour (simulator, 2 dB RSSI noise, default
40-step ward walk, beacon D, seeds 1–100 in-sample and
101–200 out of sample — the same sweeps as v0.83.0/v0.84.0/
v0.85.0):

| scenario | before | after |
|---|---|---|
| mid-walk quiet, healthy C `moved` | 36/36 | 23/22 |
| mid-walk quiet, D end alarm | 60/61 | 65/64 |
| mid-walk quiet, D `battery-sag` | 75/73 | 72/71 |
| mid-walk quiet, other end alarms | 4/9 | 3/9 |
| mid-walk quiet, wrong-beacon frames | 59 on 8 / 107 on 13 | 64 on 10 / 104 on 15 |
| healthy walk (D) | `healthy` 76/79, `uncertain` 10/6 | `healthy` 73/75, `uncertain` 13/9 |
| D moved 7 m | `moved` 80/75, `noisy` 18/22 | `moved` 78/72, `noisy` 19/25 |
| D moved 1.4 m | `moved` 45/43, `noisy` 17/21 | `moved` 38/39, `noisy` 23/24 |
| D with 5 dB extra noise | `noisy` 97/96 | `noisy` 96/96 |
| D steady ±8 dB offset | unchanged | unchanged |

The fake-sag tallies do not move (A 3/2, B 15/14, C 2/6, D
1/0), and the end alarms on the steady-offset walks improve:
B alarms on 100/100 seeds in both samples, with no
wrong-beacon end alarm (was 95 with C on 4, 96 with C on 1),
and C on 97/96 (was 93/94), because a decisive flip to the
offset beacon restarts the window the wrong pick had been
feeding. Three costs were measured and kept. A healthy walk
reads `healthy` on 73/75 seeds against 76/79 before, the
rest going to `uncertain` — a restart leaves a shorter window
behind, and a shorter window's mean clears the uncertain gate
more often — while the `moved` misreads stand at 13/12. The
1.4 m move reads `moved` on 38/39 against 45/43, and its end
alarm rises to 8/9 against 1/4: on a shorter window the mean
is noisier, so a sub-threshold move crosses the alarm more
often and its verdict scatters to `noisy` and `uncertain`.
And the wrong-beacon frames on the mid-walk walk stand at 64
on 10 seeds (104 on 15), against 59 on 8 (107 on 13): most of
them happen before the flip settles (44 of 64 in-sample, 57
of 104 out of sample), while the exclusion is still turning
over, and no restart can reach those.

One alternative was measured and rejected alongside the
shipped one: the full re-read — reset the monitor and feed
the whole walk again against the new reference. It reads the
same on the mid-walk C (`moved` 23/22) and better on the
mid-walk D alarm (69/68) and the healthy walk (75/77), but it
resurrects the steady-offset fake sag the settle-and-flush
fixed: the C walk reads `battery-sag` on 9/18 seeds against
2/6, and the A walk's sags fall to 1/0 against 3/2. Re-reading
makes the reference error coherent across the whole history,
and the walk's position over time turns it into a fake decline
— the window restart keeps the wins without that cost. Two
other measurements close the +8 dB offset thread for now: the
R² of a plane fit does not separate a steady offset from a
move through the live track (medians 0.29 for the offset,
0.36 for a 7 m move, 0.23 for a healthy walk — the
distributions overlap fully), the long detrended spread does
not either (3.34 dB against 3.11 dB), and the recent-five-step
score ratio does not separate a genuine flip from a noise
flip (medians near 0.50 on both) — the tally ratio is the
better gate, and it is the one the restart uses.

Two honest limits stand. A steady +8 dB offset still reads
`moved` on 76/71 seeds: no measured statistic separates it
from a move toward the ward on a single loop, and the
`moved` verdict's fix — a re-survey — recalibrates the
beacon either way. And the long history still straddles a
flip: the restart clears only the rolling window, so on a
longer live track the long-history checks read a history
mixed across two references — on a single loop they are
silent, since the long checks need revisits the loop never
makes, and the longer track is the next item. The roadmap
grows as new needs surface — the window restart is the
latest addition.

## The long history restarts with the window

The v0.86.0 notes left the long history straddling a flip, and
said it carries no verdict on a single loop, since the long
checks need revisits the loop never makes. That was wrong in
one detail: the long checks need revisits for the revisit route,
but the fallback route reads the long trend, and on a single
loop the step a flip writes into the long history is a trend —
D reads `battery-sag` on 72 of 100 seeds in-sample (71 out of
sample) through the fallback route, its residual falling about
0.18 dB per reading over the 40-reading history. On a longer
live track the misread is total. Two loops (80 steps), D going
8 dB quiet at the start of the second loop (step 40): D reads
`battery-sag` on 100 of 100 seeds in-sample (100 out of
sample), its level drop -6.5 dB, late decline -5.0 dB, revisit
delta -7.2 dB — every gate a real sag would clear. Three loops
it reads `battery-sag` on 99 (96). And the control says the
verdict is the flip's, not the beacon's: D quiet from the start
of the walk, no flip at all, never reads `battery-sag` — it
reads `moved` on 34 (44) seeds on two loops, `uncertain` on 37
(34), `noisy` on 28 (21) — because its history is flat at -8
dB, so no decline exists to read. The flip writes the step into
the history: before it the reference includes D and drags its
residual near zero, after it the reference excludes D and the
residual reads the full -8 dB.

What ships is the long-history restart, on the same decisive
flip as the window restart: when the consensus exclusion
changes hands after the tally has settled — the new pick
beating every other exclusion by the same third — the monitor
restarts its long history against the new reference, and the
revisit history with it, so no long check ever straddles a
real change of reference. `DriftMonitor.reset_long_history`
clears the floor's long window and drops that floor's entries
from the revisit history (a post-change reading matched
against a pre-change one at the same spot compares two
references, so the delta would carry the step too), scoped to
the floor whose reference changed hands, for the same reason
as the window restart. And the fallback and long-history sag
routes now need a history actually longer than the window on
a floor whose history was restarted — so a fresh restart,
which leaves a short history behind, cannot borrow those
routes for a step the exclusion writes into it afterwards —
while a floor that was never restarted keeps the old gates:
a short history there only means the beacon was heard few
times, which is legitimate evidence, and guarding it would
cost the fast sag under the distance window its whole call
(45 of 100 seeds in-sample, whose window holds all 24 heard
readings). Without the guard the restart repairs D and breaks
C: a steady offset reads `battery-sag` on 17 of 100 seeds out
of sample through the fallback route alone, its drop -4 to
-8.6 dB across 13 to 18 post-flip readings, against 6 before
the restart — a second non-decisive flip inside the short
history writes another step, and the drop and the trend read
it as a decline across a handful of readings.

Measured behaviour (simulator, 2 dB RSSI noise, beacon D,
seeds 1–100 in-sample and 101–200 out of sample — the same
sweeps as v0.83.0/v0.84.0/v0.85.0/v0.86.0, extended to two and
three loops):

| scenario | before | after |
|---|---|---|
| two-loop, D quiet from step 40, D `battery-sag` | 100/100 | 50/40 |
| two-loop, D quiet from step 40, D end alarm | 91/83 | 91/83 |
| three-loop, D quiet from step 40, D `battery-sag` | 99/96 | 36/23 |
| three-loop, D quiet from step 40, D end alarm | 94/82 | 94/82 |
| single-loop, D quiet from step 20, D `battery-sag` | 72/71 | 37/32 |
| single-loop, D quiet from step 20, D `uncertain` | 9/6 | 32/29 |
| single-loop, D quiet from step 20, D `noisy` | 1/6 | 13/22 |
| two-loop, D slow sag 0.3/hr, D `battery-sag` | 19/19 | 12/15 |
| three-loop, D slow sag 0.3/hr, D `battery-sag` | 70/71 | 47/52 |
| two-loop, D steady -8 dB offset, D `moved` | 34/44 | 22/36 |
| three-loop, D steady -8 dB offset, D `moved` | 61/55 | 45/36 |
| two-loop, D moved 7 m, D `moved` | 69/63 | 73/65 |
| three-loop, D moved 7 m, D `moved` | 58/58 | 60/65 |
| two-loop, D with 5 dB extra noise, D `noisy` | 97/98 | 98/98 |
| three-loop, D with 5 dB extra noise, D `noisy` | 98/98 | 98/98 |
| healthy walk, D `healthy` (two loops) | 81/68 | 81/66 |
| healthy walk, D `healthy` (three loops) | 81/76 | 81/75 |

The repair tracks the decisive-flip rate almost exactly: on
two loops the flip is decisive on 53 seeds in-sample (63 out
of sample) and the sag falls by 50 (60); on three loops 66
(73) and 63 (73); on one loop 43 seeds in-sample and 35 (39). On the
flipped seeds the post-flip history is flat, so D reads
`uncertain` or `noisy` instead — and on three loops `moved`
on 18 (22), the same verdict a flat -8 dB offset reads through
the long moved route. The healthy beacons stay healthy
throughout: C reads `healthy` on 100 (99) seeds on two loops
and 98 (99) on three. The end alarms do not move anywhere —
the alarm reads the window, which already restarted — and
the wrong-beacon frames do not move either (64 on 10 seeds
and 104 on 15 on one loop, 84 on 24 and 97 on 27 on two),
because they happen before the flip settles. The fake-sag
tallies fall across the board, not just on C: A 3/2 to 1/0,
B 15/14 to 9/7, C 2/6 to 1/6, D 1/0 unchanged — the guard
silences fallback-route fake sags on short histories
generally, and the end alarms on those walks do not move.

Three costs were measured and kept. A genuine slow sag whose
reference flips mid-walk loses its pre-change decline
evidence: on two loops it reads `battery-sag` on 12 (15)
seeds against 19 (19) before, on three loops 47 (52) against
70 (71) — the post-flip history still declines, but the
revisit pairs it rests on are scarce until the walk re-walks
the same spots after the change, and the early part of the
decline is gone. The alarm does not move (the slow sag alarms
on 0 (1) seeds on two loops and 21 (22) on three, as before),
and fed true positions the sag still reads 84 (85) on two
loops — the cost is the live track's, not the classifier's.
A healthy walk reads `healthy` on 81 (66) seeds on two loops
against 81 (68) before, the rest going to `moved` — a
restart leaves a shorter history behind, and a shorter
history's long moved route fires more often — while on three
loops it stands at 81 (75) against 81 (76). And the repair
is partial by design: on the seeds where the flip is not
decisive no restart fires and the history still straddles, so
D still reads `battery-sag` there — 50 (40) seeds on two
loops, 36 (23) on three, 37 (32) on one.

One alternative was measured and rejected alongside the
shipped one: restarting the long history on any exclusion
switch, not just a decisive flip. The exclusion churns on
noise — on two loops it switches 94 times on 65 of 100
healthy seeds (against 14 decisive flips), 139 times on 96
of 100 mid-walk-quiet seeds (against 55 decisive), and 123
times on 90 of 100 slow-sag seeds (against 39) — so a
restart on any switch would throw the history away over and
over on walks where nothing changed hands, and the genuine
sag would pay for it on every noise flip. The decisive gate
is the one the tracker already uses to decide the reference
changed hands, and it is the one the restart uses.

Two honest limits stand. A steady +8 dB offset still reads
`moved` on 76/71 seeds: no measured statistic separates it
from a move toward the ward on a single loop, and the
`moved` verdict's fix — a re-survey — recalibrates the
beacon either way. And the non-decisive flip is now the
open thread: the exclusion still changes hands without the
decisive margin on about half the mid-walk seeds, the
history still straddles there, and no measured statistic
separates a genuine flip from a noise flip — the recent
five-step score ratio the v0.86.0 notes measured sits at
medians near 0.50 on both — so the gate that decides a real
change of reference is the one the repair cannot pass. The
single-loop slow sag stays the weakest cell too, barely
detected at 1/100 in-sample and 3/100 out-of-sample, a
measured limit of this evidence, pending longer walks. The
next item is the non-decisive flip. The roadmap grows as new
needs surface — the long-history restart is the latest
addition.

## The non-decisive flip is re-tested until it turns decisive

The v0.87.0 notes left the non-decisive flip as the open
thread, and said no measured statistic separates a genuine
flip from a noise flip. Two more statistics were measured
since, and both agree with that sentence. Flip persistence
— how many consecutive steps the new pick holds before it
flips back — does not separate them: the 20-step tally
window makes any flip sticky, genuine or not, so a
non-decisive flip to the quiet beacon holds a median 19
steps on a one-loop mid-walk-quiet walk, and a noise flip
on a healthy walk holds a median 8–10 — and on two loops
the healthy flips hold a median 20–23, with 40–50 of 100
seeds holding one for 10 steps or more, so a confirmation
that waits for the pick to hold would restart the window
and the history on half of all healthy walks, the churn
the v0.87.0 notes rejected for restarting on any switch.
And the flip-time score ratio — the new pick's mean score
over the runner-up's at the switch — sits at medians
0.80–0.83 on both genuine and noise flips, the same
non-separation the v0.86.0 notes measured for the
five-step ratio.

What ships is not a new gate but the old gate, applied
continuously. The decisive test only ever ran at the
switch instant, inside the branch that changes the pick —
and at that instant the tally window still holds
pre-change steps, so a real change of reference often
fails the margin there and the restart never fires. A
switch that does not clear the margin now arms a pending
flip (`LiveTracker._drift_pending_flip`), and the pick is
re-tested on every later settled step against the same
third: the moment the window has turned over enough
post-change steps for the pick to beat every other
exclusion by a third, the window and the long history
restart against the new reference, late rather than never.
A pending flip whose pick moves on again is dropped, and
a pick that never turns decisive is never restarted — the
restart only ever fires on a pick the reference actually
changed hands to, never on a pick that merely sat
decisively best while the reference stayed put, so a
reference that never changed hands is never restarted.
The re-test separates where persistence did not: on the
100-seed sweeps it fires on 3–5 of 100 healthy one-loop
seeds (11–15 on two loops, 19–21 on three), against 23
of 100 mid-walk-quiet one-loop seeds (15 out of sample),
49 (35) on two loops and 49 (36) on three — and it fires
fast, a median 4–5 steps after the switch.

Measured behaviour (simulator, 2 dB RSSI noise, beacon D,
seeds 1–100 in-sample and 101–200 out of sample — the same
sweeps as v0.83.0/v0.84.0/v0.85.0/v0.86.0/v0.87.0,
extended to two and three loops):

| scenario | before | after |
|---|---|---|
| two-loop, D quiet from step 40, D `battery-sag` | 50/40 | 6/8 |
| three-loop, D quiet from step 40, D `battery-sag` | 36/23 | 3/1 |
| single-loop, D quiet from step 20, D `battery-sag` | 37/32 | 19/18 |
| single-loop, D quiet from step 20, D end alarm | 65/64 | 62/60 |
| two-loop, D slow sag 0.3/hr, D `battery-sag` | 12/15 | 8/8 |
| three-loop, D slow sag 0.3/hr, D `battery-sag` | 47/52 | 24/26 |
| two-loop, D steady -8 dB offset, D `moved` | 22/36 | 22/35 |
| three-loop, D steady -8 dB offset, D `moved` | 45/36 | 45/35 |
| two-loop, D moved 7 m, D `moved` | 73/65 | 72/65 |
| three-loop, D moved 7 m, D `moved` | 60/65 | 60/67 |
| two-loop, D with 5 dB extra noise, D `noisy` | 98/98 | 98/98 |
| three-loop, D with 5 dB extra noise, D `noisy` | 98/98 | 98/98 |
| healthy walk, D `healthy` (two loops) | 81/66 | 80/66 |
| healthy walk, D `healthy` (three loops) | 81/75 | 81/75 |

The repair tracks the re-test rate almost exactly: on two
loops 47 of the non-decisive flips to D in-sample (33 of
34 out of sample) turn decisive and fire, and the sag
falls by 44 (32); on three loops the same fires repair
all but the no-flip seeds, and D reads `battery-sag` on 3
(1) seeds. The repaired seeds read `uncertain` or `noisy`
on the flat post-restart history on one and two loops —
and on three loops `moved` on 32 (27) against 18 (22)
before, the same verdict a flat -8 dB offset reads
through the long moved route: the step is gone, but the
level is still -8 dB, so the beacon reads as moved rather
than draining. The healthy beacons stay healthy
throughout: C reads `healthy` on 100 (99) seeds on two
loops and 98 (99) on three, and its `moved` misreads on
one loop fall to 20 (20) against 23 (22), since the late
restart clears the window its spread had been straddling
too. The fake-sag tallies fall again, not just on the
quiet walk: B reads `battery-sag` on 7 (6) seeds against
9 (7) on the steady-offset walk, and C's end alarm rises
to 99 (100) against 97 (96), because a non-decisive flip
to the offset beacon that turns decisive restarts the
window the wrong pick had been feeding. The wrong-beacon
frames fall a little on the longer walks (84 to 72 on 24
to 25 seeds on two loops, 97 to 80 on 27 to 26 out of
sample, 116 to 104 and 126 to 107 on three), since the
late restart also clears the window for the frames that
come after the flip — the ones before it settles are
still out of reach, and on one loop the frames do not
move at all (64 on 10, 104 on 15).

Three costs were measured and kept. A genuine slow sag
whose reference flips mid-walk loses its pre-change
decline evidence, and the re-test fires those restarts
far more often than the decisive switch alone did: on
three loops it reads `battery-sag` on 24 (26) seeds
against 47 (52) before, on two loops 8 (8) against 12
(15) — the exclusion churns as the sag deepens, and
each re-test restart cuts the history again, so the long
sag routes keep seeing only a shallow slice of the
decline. The alarm does not fall with it: the slow sag
alarms on 26 (29) seeds on three loops against 21 (22)
before, and 0 (2) on two loops against 0 (1) — the
alarm reads the window mean, and a shorter window's
mean crosses it more often, so the beacon that stops
being called a sag still pages. The 1.4 m move pays the
same shorter-history cost on one loop: it reads `moved`
on 24 (37) against 38 (41), the rest scattering to
`noisy` and `uncertain` — a sub-threshold move's evidence
is thin already, and a restart leaves less of it. And
the one-loop end alarm on the quiet beacon dips a little
(65 to 62 in-sample, 64 to 60 out of sample): a restart
late in a short walk leaves a shorter window behind, and
a shorter window's mean is noisier — on two and three
loops the alarm does not move (91/83 and 94/82), since
the window has time to rebuild.

One alternative was measured and rejected alongside the
shipped one: confirming a non-decisive flip by
persistence — restarting once the new pick has held for
10 consecutive steps. It catches nearly as many genuine
flips (34 of 35 in-sample on one loop, all 47 on two),
but it fires on 45–50 of 100 healthy two-loop seeds and
64–69 of 100 healthy three-loop seeds, against 11–15 and
19–21 for the re-test — the tally window makes a noise
flip hold just as long as a genuine one, so persistence
is not evidence of anything, and the restart would land
on half of all healthy walks for nothing. The flip-time
score ratio was measured and rejected the same way: its
medians are 0.80–0.83 on genuine and noise flips alike,
so no threshold on it separates the two.

Two honest limits stand. A steady +8 dB offset still
reads `moved` on 76/71 seeds: no measured statistic
separates it from a move toward the ward on a single
loop, and the `moved` verdict's fix — a re-survey —
recalibrates the beacon either way. And the repair is
still partial by design: on the seeds where the flip
never turns decisive before the walk ends, and on the
seeds with no flip at all — 13 (15) of them on one loop,
4 (6) on two — the history still straddles, so D still
reads `battery-sag` there, 19 (18) seeds on one loop
and 6 (8) on two. The next item is the slow sag under
repeated restarts: a genuine decline whose reference
keeps changing hands now pays for every re-test restart
with a slice of its evidence, and the verdict halves
while the alarm stands — the fix, if there is one, is
to let a slow decline survive a restart, not to stop
restarting. The single-loop slow sag stays the weakest
cell too, barely detected at 1/100 in-sample and 3/100
out-of-sample, a measured limit of this evidence,
pending longer walks. The roadmap grows as new needs
surface — the decisive re-test is the latest addition.

## Longer walks do not recover the slow sag

The pending direction from the v0.88.0 notes was longer
walks, and this version measures it — with a sweep
harness that lives in the repo now instead of in ad-hoc
scripts, so the measurement can be repeated. `beacon/
sweep.py` runs the same six scenarios the README's
tables report — slow sag, quiet step, steady offset,
7 m move, extra noise, healthy — through the live
tracker on one to five loops, over 100 seeds in-sample
and 100 out of sample, and tallies the target beacon's
verdicts, its end alarm, the fake sags on the healthy
beacons, and the median restart count:

```sh
python3 -m beacon.cli --drift-sweep
python3 -m beacon.cli --drift-sweep --noise 4
python3 -m beacon.cli --drift-sweep --sweep-loops 4,5 --sweep-seeds 101-200
python3 -m beacon.cli --drift-sweep --sweep-loops 4,5 --sweep-scenarios slow-sag-0.12 --sweep-json sweep.json
```

The noise knob reached this harness in v0.124.0 (`--noise`,
default 2.0 dB, the canonical sweep noise; `noise_db` on
`build_steps` / `run_walk` / `run_drift_sweep`) — the same gap
v0.121.0–v0.123.0 closed for `--placement`,
`--validate-layout` and `--map-heatmap`. Before that the sweep
hardcoded 2 dB, so `--noise 0`, `1`, `4`, `inf` and `nan` all
printed the identical 2 dB table, exit 0. The table header and
the `--sweep-json` output now carry the noise, a bad sigma
exits 2, and 0 is a legal noiseless sweep. The monitor still
expects its calibrated 2 dB, so another noise measures a ward
noisier or quieter than calibration: measured on two loops,
seeds 1–20, the slow sag reads `battery-sag` 20/20 at 0 dB,
7/20 at 1 dB, 3/20 at 2 dB and 1/20 at 4 dB, a healthy D reads
`healthy` 20, 20, 17 and 1 of 20, and the 7 m move reads
`moved` 20/20 at 1 dB, 14/20 at 2 dB and 4/20 at 4 dB (at
0 dB it reads `uncertain` 20/20 — the spread gates expect
noise that is not there). Every table in this README is the
2 dB default unless it says otherwise.

The harness reproduces the v0.88.0 "after" numbers on
one to three loops exactly — slow sag 8 (8) on two loops
and 24 (26) on three, quiet fake-sag 6 (8) and 3 (1),
moved 72 (65) and 60 (65), noisy 98 (98), healthy 80
(66) and 81 (75) — so the four- and five-loop cells
below are measured on the same evidence, not a new
one. (One caveat: the harness's quiet scenario starts
at step 40, so its one-loop cell is degenerate — the
quiet lands on the walk's final step — and it is left
out of the table; the v0.88.0 one-loop quiet rows are
the quiet-from-step-20 ones.)

Measured behaviour (simulator, 2 dB RSSI noise, beacon D,
seeds 1–100 in-sample and 101–200 out of sample; each
cell is in-sample/out-of-sample):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 8/8 | 24/26 | 24/26 | 24/26 |
| slow sag 0.12/hr, D `battery-sag` | 0/0 | 1/3 | 4/2 | 8/5 |
| quiet from step 40, D `battery-sag` (fake) | 6/8 | 3/1 | 1/0 | 1/0 |
| quiet from step 40, D end alarm | 91/83 | 94/82 | 80/83 | 85/87 |
| steady -8 dB offset, D `moved` | 22/36 | 45/36 | 40/46 | 39/52 |
| moved 7 m, D `moved` | 72/65 | 60/65 | 64/57 | 64/63 |
| 5 dB extra noise, D `noisy` | 98/98 | 98/98 | 95/98 | 98/98 |
| healthy walk, D `healthy` | 80/66 | 81/75 | 74/77 | 72/72 |

The answer is a measured negative, on both counts it
could have gone the other way. At the canonical
0.3-per-hour rate, longer walks cannot help at all: the
beacon's level hits the 0.05 cutoff after about 95
steps, so on four and five loops D goes dark part-way
through and the later loops add no D evidence whatever
— the verdict distribution on four and five loops is
byte-identical to three loops (noisy 52, `battery-sag`
24, uncertain 14, healthy 10 in-sample), not merely
close to it. The three-loop 24 is already the verdict
for a sag that ends in a dead beacon. And at 0.12 per
hour — slow enough that D is still heard at the end of
five loops, level 0.20, so the walk is genuinely longer
evidence — the sag climbs only 0, 1, 4, 8 in-sample
(0, 3, 2, 5 out of sample) across two to five loops,
while `noisy` takes 67 to 81 seeds: the slower decline
is spread thinner than the noise the dying battery adds
as it drains, so the walk reads as a noisy beacon, not
a draining one. Longer walks do not trade fake sags
one-for-one either: the quiet step's fake sag falls to
1 (0) on four and five loops, the steady offset never
reads `battery-sag` on any loop count, and a healthy
walk never does — the cost of the longer walk is
elsewhere. The quiet and steady-offset end alarms fall
from 94 (82) on three loops to 80–85 (83–87) on four
and five, the healthy walk reads `healthy` a little
less often (81 (75) down to 72 (72)), and the re-test
restarts keep climbing with the walk — a median 2–3 on
the four- and five-loop quiet walk against 1 on three
loops — so the extra loops buy more restarts, not more
decline evidence. One more honest limit: the fake-sag
tally the v0.88.0 notes reported for the steady-offset
walk (B reading `battery-sag` on 7 (6) seeds) does not
reproduce on this path — the harness and an
independent re-run of the old scripts both find zero
fake sags there, and the fake sag that does show up is
A reading `battery-sag` on 10 (13) slow-sag seeds on
four loops, 4 (7) on five.

No detector change ships with this measurement, because
none is supported by it: the detector already uses
whatever walk it is given, and the walk that would
recover the sag does not exist at the rate that makes
the sag visible — a faster drain dies before the extra
loops, a slower drain thins below the noise. The next
item is still the one the v0.88.0 notes left: let a slow
decline survive a restart, so the evidence is not cut
every time the reference changes hands.

## The raw levels survive the restart

That item is what this version ships — from outside the
monitor's residual stream, because thirteen measured
attempts on the residual side all failed: the full
slopes, the half-segment slopes, the shape, and the
restart step on the discarded segments cannot separate
a mid-segment step from a genuine decline once the
reference has moved. The evidence loss at a late
restart is irrecoverable from the monitor's side, and
the fix does not try to recover it there. A residual is
the observed level minus the level predicted at the
consensus position, so a reference change writes a step
into every residual that straddles it; the raw level is
never touched by the reference. The monitor now keeps
the raw RSSI levels per beacon in a history no restart
ever clears, and where the guard is active — a
restarted floor with a short post-restart history — the
classifier reads the raw revisit delta over the whole
raw history: later minus earlier at the same spot, at
the monitor's own 1.0 m radius and 10-reading gap, at
the existing sag bars (-1.0 dB, 1.5 standard errors,
five pairs) and the existing mean gate (-1.5 dB on the
post-restart long history's mean). No new threshold was
fitted: the window is the full raw history, the radius
is the revisit radius, the bars are the sag bars, and
the standard error is the honest one — the larger of
the scatter's and the count-based one — since the raw
pairs share earlier readings across loops, the same
reason the residual revisit uses it. The path pattern
cancels in the comparison, so the delta is the beacon's
own change, plus noise.

Measured behaviour (the same sweeps as v0.89.0, seeds
1–100 in-sample and 101–200 out of sample):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 9/11 | 48/42 | 48/42 | 48/42 |

On three loops the route recovers 24 of the 38
late-restart slow sags the guarded routes miss
in-sample (24 to 48; out of sample 26 to 42), and it
fires on no quiet step and no steady offset anywhere
it was measured: the one-loop pinned tallies stand
exactly (quiet D `battery-sag` 19/18, offset B 7/6),
and the other three-loop cells stand exactly too —
quiet fake-sag 3/1, steady-offset `battery-sag` 0/0,
moved 60/67, noisy 98/98, healthy 81/75. Four and
five loops are identical to three (48/42): D goes dark
around step 95, so the later loops add no D evidence
whatever, and the raw history they would extend is
already complete.

Two honest limits, both measured. The matching, not
the statistic, is the binding constraint: the live
track's estimated positions err by a median 3.55 m,
so most cross-loop pairs never fall inside the 1.0 m
radius — with true positions the same gate recovers 31
of the 38 late-restart sags in-sample, against 24 with
the estimates. A 2.0 m radius recovers that ground
(31) but fakes on the quiet step (7 seeds) and the
steady offset (2), so the radius stays at the
monitor's own 1.0 m. And the 0.12-per-hour slow sag
was not re-measured for this route: the v0.89.0
numbers there (0/0, 1/3, 4/2, 8/5) stand, since the
route only runs where the guard is active and the
slower decline rarely reads weak enough to reach it.

One correction to the v0.89.0 table above: its
out-of-sample cells for the 7 m move (65) and the
steady-offset move (36) do not reproduce — pristine
0.89.0 re-measured at 67 and 35, identical with and
without this change, so the discrepancy is in the
table, not the detector, and the numbers in this
section carry the re-measured values.

## The raw route is consulted before the minimum-samples return

The v0.90.0 route still misses 14 late-restart slow sags
in-sample — and three of them are not a matching problem
at all. Seeds 52 and 88 end their walks 4 and 3 readings
after the flip, below the 5-reading minimum, so the
classifier returns "uncertain" before reaching any route —
while the raw evidence is already conclusive: the raw
revisit delta reads -3.64 dB over 15 pairs on seed 52 and
-4.85 dB over 14 on seed 88, and the post-restart mean
reads -3.58 and -11.66 dB. The minimum-samples return
guards the routes that read the rolling window; the raw
route reads the whole raw history and the post-restart
long-history mean, neither of which the window supplies,
so it is consulted first now: a walk that ends three
readings after the flip is still callable, at the same
bars and the same mean gate, with no new threshold.
Measured behaviour (the same sweeps as v0.90.0):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 9/12 | 50/45 | 50/45 | 50/45 |

On three loops the consult recovers 2 more late-restart
slow sags in-sample (48 to 50; out of sample 42 to 45 —
seeds 142, 160 and 161), and it fires on no quiet step
and no steady offset anywhere it was measured: the
one-loop pinned tallies stand exactly (quiet D
`battery-sag` 19/18, offset B 7/6), and the other
three-loop cells stand exactly too — quiet fake-sag 1,
steady-offset `battery-sag` 0, moved 67, noisy 98,
healthy 75 out of sample. Two loops gain one seed out of
sample (11 to 12); four and five loops are identical to
three, since D goes dark around step 95.

Two tighter matchings were measured and rejected on the
way. Matching in RSSI space — pairing readings by the
other beacons' raw vectors instead of estimated
positions — recovers 6 of the 11 reachable missed seeds
but fakes 35 quiet steps and 19 steady offsets in-sample: with
~70 pairs per walk the step dominates the mean, so the
position constraint is what keeps pairs genuinely local,
and removing it removes the protection. Smoothing the
estimated positions first (a 3-point centred mean)
recovers 4 of the 11 reachable missed seeds with no
fakes on the reachable sets — but it also puts 7
currently-recovered seeds at risk in-sample (8 out of
sample), gains and losses running symmetric, and it
fires on one blocked quiet seed out of sample, so it is
a wash at best and a fake at worst. What is left of the
14 is the matching itself: 9 seeds still missed, and
seed 16 reads no decline at all (-0.36 dB) — the
estimated positions, not the statistic, remain the
binding constraint.

## A wider net for the raw route

The v0.91.0 notes left the matching itself: 11 reachable
late-restart slow sags still missed in-sample (13 out of
sample), and seed 16 reading no decline at all — the live
track's estimated positions err by a median 3.55 m, so most
cross-loop pairs never fall inside the monitor's 1.0 m
revisit radius. This version widens the net, but only as a
second read: when the raw revisit delta at the monitor's own
radius finds no decline, the same gate — the same bars
(-1.0 dB, 1.5 standard errors, five pairs) and the same mean
gate (-1.5 dB on the post-restart history) — is read again at
1.5 m, and the reason says which radius fired. A seed the
narrow route already calls a sag keeps its verdict and its
reason; no new threshold was fitted, the wider radius is the
only new number. It stops at 1.5 m because 2.0 m fakes: at
the standard bars a flat 2.0 m radius fires on 6 quiet steps
and 2 steady offsets across the in-context seeds, while
1.5 m fires on none anywhere it was measured. The earlier
attempts measured 1.5 m only as a replacement for the narrow
radius, where it recovers fewer sags (the wider net pairs
more readings, but noisier ones); as a second read, consulted
only where the narrow radius fails, it can only add.

Measured behaviour (the same sweeps as v0.91.0, seeds 1–100
in-sample and 101–200 out of sample):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 10/13 | 55/53 | 55/53 | 55/53 |

On three loops the wider radius recovers 5 more late-restart
slow sags in-sample (50 to 55; out of sample 45 to 53),
including seed 16 — the seed that read no decline at all at
1.0 m (-0.36 dB) reads -2.05 dB at 1.5 m. Two loops gain one
seed each way (9 to 10, 12 to 13); four and five loops are
identical to three, since D goes dark around step 95. And it
fires on no quiet step and no steady offset anywhere it was
measured: the one-loop pinned tallies stand exactly (quiet D
`battery-sag` 19/18, offset B 7/6), and the other three-loop
cells stand exactly too — quiet fake-sag 3/1, steady-offset
`battery-sag` 0/0, moved 60/67, noisy 98/98, healthy 81/75.

One other matching was measured and rejected on the way:
recomputing the positions for pairing from the stored raw
vectors with unfiltered trilateration (no Kalman filter) —
its median error is slightly lower (3.22 m against 3.67 m),
but it recovers only 1 of the 11 reachable missed seeds
in-sample (1 of 13 out) and fakes one quiet step in-sample,
because the recomputed estimate includes the sagging beacon
itself and drifts as it drains. What is left of the gap is
still the matching: with true positions the same gate
recovers all 11 reachable missed seeds in-sample (13 of 13
out), so the 7 in-sample and 5 out-of-sample reachable sags
still missed are pairs even a 1.5 m net does not hold — and
the 0.12-per-hour slow sag was not re-measured for this
route, so the v0.89.0 numbers there stand.

## Pairing on the other beacons alone

The v0.92.0 notes left 7 reachable late-restart slow sags
still missed in-sample (5 out of sample): pairs even a 1.5 m
net does not hold, because the positions the pairing reads
are the live track's estimates — and those estimates include
the sagging beacon itself, so they drift as it drains. This
version pairs differently instead of wider. When neither the
monitor's own radius nor the wider radius finds the decline,
the same gate — the same bars (-1.0 dB, 1.5 standard errors,
five pairs), the same mean gate, the monitor's own 1.0 m
radius — is read a third way, with each reading's position
recomputed by trilateration from the *other* beacons' raw
levels alone, leaving the beacon under test out of its own
estimate. The other beacons do not drain with it, so their
geometry still pairs the same spot across loops; the monitor
keeps the full raw vector per reading, never restarted, to
recompute from, and only same-floor beacons take part, since
a cross-floor level carries the slab and its path-loss
distance is not a ground distance. No new threshold was
fitted: the radius is the monitor's own, and the read is
consulted last, so a seed either earlier read calls keeps
its verdict and its reason. The two neighbouring ideas were
already measured and rejected, and this is neither of them:
pairing by the other beacons' levels without geometry fakes
everywhere (v0.91.0), and recomputing positions with the
target included drifts with the drain (v0.92.0) — leaving
the target out is what separates them. A wider leave-one-out
net was measured too and rejected: at 1.5 m it recovers two
more out-of-sample sags but fakes on two quiet steps and
three steady offsets, so the leave-one-out read stays at
1.0 m.

Measured behaviour (the same sweeps as v0.92.0, seeds
1–100 in-sample and 101–200 out of sample):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 10/13 | 59/55 | 59/55 | 59/55 |

On three loops the leave-one-out pairing recovers 4 of the
7 remaining reachable slow sags in-sample (55 to 59; out of
sample 53 to 55), and it fires nowhere else it was measured:
the one-loop pinned tallies stand exactly (quiet D
`battery-sag` 19/18, offset B 7/6), and the other three-loop
cells stand exactly too — quiet fake-sag 3/1, steady-offset
`battery-sag` 0/0, moved 60/67, noisy 98/98, healthy 81/75.
Two loops are unchanged (10/13); four and five loops are
identical to three, since D goes dark around step 95.

What is left of the gap is still the matching, now narrower:
3 reachable slow sags still missed in-sample (3 out), and
with true positions the same gate recovers all of them, so
they are pairs no position estimate on offer holds — the
leave-one-out positions err by a median 3.25 m on the missed
walks against the track's 4.49 m, better but still metres
from a 1.0 m radius. And the 0.12-per-hour slow sag was not
re-measured for this route, so the v0.89.0 numbers there
stand.

## Smoothing the other beacons' positions

The v0.93.0 notes left 3 reachable late-restart slow sags
still missed in-sample (3 out): the leave-one-out positions
err by a median 3.25 m on the missed walks, so even the
other beacons' geometry keeps true revisits outside the
monitor's 1.0 m radius. This version smooths those
positions instead of widening the net. When the raw
leave-one-out read also finds no decline, the same gate —
the same bars (-1.0 dB, 1.5 standard errors, five pairs),
the same mean gate, the monitor's own 1.0 m radius — is
read a fourth way, paired on the leave-one-out positions
run in reading order through the constant-velocity Kalman
filter and its Rauch-Tung-Striebel smoother. The smoother
revises each position with the readings after it, which is
legitimate here because classification reads a walk already
recorded, and it holds more true revisits inside the
radius. No new threshold was fitted, and the read is
consulted last, so a seed any earlier read calls keeps its
verdict and its reason. The smoother's measurement noise
is the measured 2 m the smoothing path already uses
(`MEASURED_MEASUREMENT_NOISE_M`, as a variance), not the
filter's 1 m default — that choice is measured, not
tuned: at the 1 m default the smoothed read recovers one
more in-sample sag but fakes on the pinned one-loop quiet
step (2 seeds in-sample, 3 out), while at the measured
noise it fires nowhere it should not. The forward Kalman
filter alone, without the backward pass, was measured too
and is weaker: it recovers 2 in-sample sags and none out
of sample, against the smoother's 2 and 2.

Measured behaviour (the same sweeps as v0.93.0, seeds
1–100 in-sample and 101–200 out of sample):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 11/14 | 61/57 | 61/57 | 61/57 |

On three loops the smoothed pairing recovers 2 of the 3
remaining reachable slow sags in-sample (59 to 61; out of
sample 55 to 57), and it fires nowhere else it was
measured: the one-loop pinned tallies stand exactly (quiet
D `battery-sag` 19/18, offset B 7/6, and the other offset
walks too), and the other three-loop cells stand exactly
too — quiet fake-sag 3/1, steady-offset `battery-sag`
0/0, moved 60/67, noisy 98/98, healthy 81/75. Two loops
gain one out-of-sample seed (the re-measured baseline
there is 11/13, one in-sample seed above the v0.93.0
table's 10/13); four and five loops are identical to
three, since D goes dark around step 95. The
0.12-per-hour slow sag was re-measured for this route: on
three loops it stands at 1/6, and on five loops the
smoothed pairing recovers one in-sample seed (10 to 11;
out of sample 6, unchanged).

What is left of the gap is still the matching, now one
seed wide in-sample (one out): with true positions the
same gate recovers it, so it is a pair no position
estimate on offer — track, leave-one-out, or smoothed
leave-one-out — holds inside 1.0 m.

## Weighting the smoothed positions by their own geometry

The v0.94.0 notes left one reachable late-restart slow
sag still missed in-sample (one out): the scalar
smoothed leave-one-out positions hold its revisits
inside the radius, but the delta they pair reads only
-0.88 dB. This version weights the smoothing by each
step's own geometry instead of one isotropic number.
When the scalar smoothed read also finds no decline, the
same gate — the same bars (-1.0 dB, 1.5 standard errors,
five pairs), the same mean gate, the monitor's own
1.0 m radius — is read a fifth way, paired on the same
leave-one-out positions run through the Kalman filter
and Rauch-Tung-Striebel smoother with each step's
measurement noise taken from that step's leave-one-out
confidence ellipse (its RMS sigma, at the monitor's
expected RSSI noise — the per-step noise the smoothing
path already defaults to, here computed from the other
beacons alone). A step the other beacons pin down is
trusted more than one they barely locate; the median
step's sigma on the sweep walks is 2.69 m (10th–90th
percentile 1.71–4.09 m — three beacons locate worse
than the four the measured 2 m was calibrated on), and
a step whose leave-one-out estimate lands far from the
ward reads far larger, which is the filter being told
to barely trust it. The read is consulted last, so a
seed any earlier read calls keeps its verdict and its
reason, and it additionally needs five *distinct*
earlier readings among its pairs — the same five the
pair gate asks for, counted in spots rather than pairs.
That count is what keeps the read honest: without it
the geometry weighting fires on the pinned one-loop
quiet step (seeds 94 and 95 in-sample, 170 out of
sample), pairing five or six later readings against one
or two earlier ones, one spot compared repeatedly,
while every genuine sag it recovers pairs against 22
or more distinct earlier readings.

Measured behaviour (the same sweeps as v0.94.0, seeds
1–100 in-sample and 101–200 out of sample):

| scenario | 2 loops | 3 loops | 4 loops | 5 loops |
|---|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 11/15 | 62/58 | 62/58 | 62/58 |

On three loops the geometry-weighted pairing recovers
the last reachable slow sag in-sample (61 to 62, seed
65, -0.88 dB scalar against -1.73 dB geometry-weighted
over 25 pairs) and the last one out of sample (57 to
58, seed 151); two loops gain one out-of-sample seed
(14 to 15, seed 130), and four and five loops are
identical to three, since D goes dark around step 95.
It fires nowhere else it was measured: the one-loop
pinned tallies stand exactly (quiet D `battery-sag`
19/18, steady offset A 1/0, B 7/6, C 1/6, D 1/0), and
the other three-loop cells stand exactly too — quiet
fake-sag 3/1, steady-offset `battery-sag` 0/0, moved
60/67, noisy 98/98, healthy 81/75. The 0.12-per-hour
slow sag gains one in-sample seed on three loops (1 to
2, seed 78; out of sample 6, unchanged) and stands at
11/6 on five.

The neighbouring variants were measured and rejected.
Geometry weighting as a *replacement* for the scalar
smoothed read recovers the same sags but loses others
the scalar read catches (seed 132 on two loops, seed
67 of the 0.12-per-hour sag on five) and fakes on the
pinned quiet step, which is why it is a fifth read and
not the fourth. Flooring the per-step sigma at the
measured 2 m, clamping it to 2–4 m, capping it at 4 m,
and renormalising it to a 2 m median were all measured
as replacements too: every one still fakes on the
pinned quiet step, and the floored version recovers no
three-loop sag at all. The full anisotropic ellipse
covariance recovers fewer sags (seed 65 and seed 130,
not 151 or 78) and fakes on a quiet seed and a steady
offset. Process-noise variants of the scalar read
(0.01, 0.03, 0.3 and 1.0 against the default 0.1) all
fail the same way: 0.03 recovers seed 65 but fakes on
quiet seeds 95 and 170, 0.3 recovers no three-loop sag
and fakes on quiet seed 15, and 0.01 and 1.0 lose sags
the default catches while faking on the quiet step —
the default process noise stands, unretuned.

## Reading the decline where it is steepest

The v0.95.0 notes left the 0.12-per-hour sag at 2/6 on
three loops and 11/6 on five, and the two-loop 0.3 sag at
11/15. Re-measuring first: the raw route's guard and mean
gate are the ceiling, not the matching. On the
0.12-per-hour sag over three loops only five seeds in 200
reach the raw route at all — 78 in-sample, and 108, 134,
155 and 170 out of sample — because the slower decline
rarely reads weak enough to flip the reference and then
still read weak against it; on five loops only four seeds
reach it, and all four already read `battery-sag`. Four
of the five three-loop seeds already read `battery-sag`
through an earlier read too. Seed 170 is the one left:
it reads `noisy`, its whole-walk revisit deltas diluted
below the -1.0 dB bar, because a slow drain's loss grows
with the square of the charge used — the early pairs
compare two nearly-fresh readings and the decline only
shows late, so averaging the whole walk averages the
signal away. This version reads the gate a sixth way,
consulted only when every whole-walk read finds no
decline: the scalar Kalman-smoothed leave-one-out
pairing with only the later readings in the last third
of the raw history pairing, against the whole earlier
history, at the same bars (-1.0 dB, 1.5 standard
errors, five pairs), the same mean gate, and the same
five distinct earlier readings the geometry-weighted
read needs. The last third is the classifier's own
thirds convention — the late-decline and spread-growth
gates already read the walk in thirds — not a fitted
cut, and no new threshold was fitted.

Measured behaviour (the same sweeps as v0.95.0, seeds
1–100 in-sample and 101–200 out of sample):

| scenario | 2 loops | 3 loops | 5 loops |
|---|---|---|---|
| slow sag 0.3/hr, D `battery-sag` | 11/15 | 62/58 | 62/58 |
| slow sag 0.12/hr, D `battery-sag` | — | 2/7 | 11/6 |

The last-third read recovers seed 170 out of sample
(-1.99 dB over 24 pairs against 23 distinct earlier
readings, where every whole-walk read stays above the
bar), taking the 0.12-per-hour three-loop tally from
2/6 to 2/7, and it fires nowhere else it was measured:
the one-loop pinned tallies stand exactly (quiet D
`battery-sag` 19/18, steady offset A 1/0, B 7/6, C 1/6,
D 1/0), and the other three-loop cells stand exactly
too — quiet fake-sag 3/1, steady-offset `battery-sag`
0/0, moved 60/67, noisy 98/98, healthy 81/75. The
two-loop and five-loop cells are unchanged: every seed
the last-third read fires on there already reads
`battery-sag` through an earlier read.

The neighbouring variants were measured and rejected.
On the geometry-weighted positions the last third
recovers no new seed, and
earliest-earlier, earliest-three-mean, closest-three-
mean, all-pairs, median and gap-weighted pairings on
those positions recover none either; a minimum
40-reading pair gap does reach seed 170, but 40 is one
loop of the sweep walk, a number the monitor does not
know, where the last third is a convention it already
carries. What is left of the 0.12-per-hour gap is the
guard itself: 195 of 200 three-loop seeds never reach
the raw route, so no pairing read can recover them —
the decline is real but never flips the reference, and
the routes that run without a flip have already had
their say.

## The guard ceiling, measured — and why the route stays closed

The v0.96.0 notes left the guard itself as the ceiling: the
raw route closes once the post-restart history grows past the
20-reading window, so no pairing read can recover a sag whose
reference flipped early. This version investigated opening
it, and measured why it stays closed. First, the ceiling is
not one leg. On the 0.12-per-hour sag over three loops the
reference restarts on 141 of 200 walks and 43 end inside the
guard, but only five pass the mean gate too — there the mean
gate is the ceiling, as v0.96.0 said, and no guard change
recovers those seeds. On the 0.3-per-hour sag the guard leg
is the binding one: most missed seeds are past it, their
whole-walk raw delta and mean gate already passing.

Dropping the short-history leg alone recovers them — the
0.3 sag would rise 62/58 to 82/85 on three loops, the
0.12-per-hour sag 11/6 to 50/43 on five — and fakes
everything a step can fake: the three-loop quiet step reads
`battery-sag` on 192 of 200 seeds (97 in-sample, 95 out) and
a steady offset on 19, because once the history has rebuilt
a step reads exactly like a decline in the whole-walk delta.
Narrowing the opened route to a ramp does not repair it. The
natural shape gate — the raw level falling third to third,
first to middle and again middle to last at the sag's own
bars, the late fall at least half the early one, on the
Kalman-smoothed leave-one-out positions at the wider radius
— is clean on every canonical cell (it recovers 12/14
three-loop slow sags, 7/3 on two loops and 29/21 of the
0.12-per-hour sag on five, and fires on no quiet step,
steady offset, moved, noisy or healthy walk on any beacon,
the pinned one-loop tallies standing exactly). But a step
that lands in the middle third falls in both intervals,
diluted: the two-loop mid-walk quiet step, step 40 of 80,
would fake `battery-sag` on 55/48 seeds against the pinned
6/8, and a step at the midpoint of a three- or five-loop
walk fakes it on most seeds too. The canonical quiet
scenario steps at reading 40 whatever the walk length, so
on three loops the step sits on a third boundary and the
gate looks clean; the step's timing, not the shape, was
doing the work.

The other discriminators were measured and rejected.
Finer segment falls (quarters, sixths) pair spots from
different parts of the loop and read geometry bias larger
than the decline. Within-half and within-third falls, the
post-restart slope of the leave-one-out residual, and
pair deltas grouped by their later reading all leave a
mid-walk step faking on tens of seeds, and the combinations
that reach zero fakes do it only with a fitted cap on the
total fall — a cut tuned to the 8 dB step in the simulator,
which a smaller step would walk straight through. So the
route stays closed past the guard: a slow sag whose
reference flips early still reads noisy or healthy there,
and that limit is now pinned by a test alongside the
mid-walk step it protects.

What does ship is the mean gate checked first. Every raw
read carries the same -1.5 dB mean gate, but the route
computed all six reads — including the leave-one-out
trilaterations and Kalman smoothing — before checking it.
The gate is now read before the reads, so a beacon that
does not read weak against the current reference skips them
entirely. The verdicts are identical everywhere measured;
only the work is gone.

## The mean gate, measured — and why it stays at -1.5 dB

The v0.97.0 notes left the mean gate as the ceiling on the
0.12-per-hour sag: over three loops the reference restarts on
141 of 200 walks and 43 end inside the guard, but only five of
those pass the raw route's -1.5 dB mean gate. This version
measured relaxing that gate — the raw route only, the short
window's gate untouched — to -1.0 dB, the magnitude the
revisit-delta, level-drop and late-decline bars already use.
On the canonical cells it looks free. It would recover the
0.3-per-hour sag on two loops from 11/15 to 13/17 and on
three loops from 62/58 to 64/59, and the 0.12-per-hour sag
on three loops from 2/7 to 2/8 (seed 189, whose post-restart
mean reads -1.46 dB, just above the gate), and it fires
nowhere else canonical: the quiet step on two, three and
five loops, the steady offset on one, two, three and five,
and the moved, noisy and healthy three-loop cells all stand
exactly, as does the pinned one-loop mid-walk step at 19/18.

The smaller step is what rejects it. A 4 dB step landing
mid-walk on three loops — half the canonical step, the size
a fitted cut would walk through — already reads
`battery-sag` on 11/8 seeds, and the relaxed gate adds one
more on each sample (seeds 85 and 141, post-restart means
-1.06 and -1.44 dB) plus a healthy A on seed 8, whose
post-restart history is a single reading at -1.26 dB. The
genuine recoveries sit in the same band (-1.18 to -1.46 dB),
so no threshold inside it separates them: a gate at -1.45 dB
would keep only seed 189 and fake nothing measured, but
that is a cut fitted between two seeds, not a convention.
The neighbouring forms were measured and rejected too. A
significance mean gate — the long-history route's 1.5
standard errors below zero — recovers no 0.12-per-hour seed
and fakes the healthy B on seven of them (2 in-sample, 5
out), because B's post-restart mean sits near -0.3 dB with a
small standard error while its raw reads pass. Reading the
gate on the last third of the post-restart history instead
of its whole mean, at -1.0 dB, recovers more sags but fakes
the 4 dB step on six more seeds and a healthy C on the 2 dB
step. So the mean gate stays at -1.5 dB: the seeds it costs
— seed 189's 0.12-per-hour sag reading `noisy`, seed 12's
three-loop slow sag reading `healthy` at -1.45 dB — are
pinned by a test alongside the 4 dB step it protects. What
is left is still a step-versus-ramp discriminator that
separates a mid-walk step from a drain on the pair deltas
themselves; the mean, in any of these forms, does not.

## The pair deltas do not separate a step from a ramp

The v0.98.0 notes left a step-versus-ramp discriminator on
the pair deltas themselves as the thing that could let the
raw route's mean gate relax from -1.5 dB to -1.0 dB. This
version measured that discriminator on the population the
relaxed gate would actually admit: the guard active, the
verdict not already `battery-sag`, the post-restart mean in
[-1.5, -1.0) dB, and at least one raw read passing its
bars. On the genuine side that is eight walks (the 0.3 sag
on two loops, seeds 37 and 43 in-sample and 106 and 166
out; on three loops, seeds 3 and 12 in and 153 out — the
five-loop cell is the same three walks, D dark after 96
readings — and the 0.12-per-hour sag on three loops, seed
189 out). On the fake side the canonical quiet, offset,
moved, noisy and healthy cells admit nobody in the band,
but a step grid does: 2, 3, 4 and 6 dB steps landing at a
third, a half and two thirds of two- and three-loop walks
admit 27 walks in the band (14 in-sample, 13 out; 22 on D
itself, 5 on a healthy neighbour), against the eight
genuine. Relaxing the gate is not a trade of a few seeds
for a few seeds; in the band, steps outnumber drains
three to one.

Every discriminator read off the smoothed leave-one-out
pair deltas was measured against that population, and
none separates it. The slope of the delta against the
later reading's place in the walk — a ramp's deltas
deepen late, a step's dilute back to zero — is negative
on 2 of 4 genuine walks in-sample and 4 of 4 out, but
also on 9 of 14 fakes in and 7 of 13 out; at the
classifier's 1.5-standard-error convention it keeps
2 and 2 genuine and still admits 4 and 5 fakes. Fitting
the two shapes to the deltas — a quadratic-loss ramp
against the best step, its landing point free — the ramp
wins on only 2 of 8 genuine walks, because a sag's loss
is cliff-shaped enough that a step fits it too; penalising
the step's extra parameter lets the ramp win 2 in and
3 out, and admits 4 and 6 fakes with it. The long-gap
pairs falling further than the short-gap pairs by the
1.0 dB convention keeps 3 and 2 genuine and admits 4 and
6 fakes. The thirds increments estimated from the pairs
(first fall negative, second deeper) keep 2 and 1 and
admit 3 and 3. Pairs whose earlier reading sits in the
middle third falling past -1.0 dB keep 2 and 2 and admit
7 and 4. The deltas' skewness being negative keeps 2 and
4 and admits 6 and 5. The raw and wide-radius pairings
separate no better. The best conjunction of sign rules
found by searching them keeps 2 of the 8 genuine walks
at zero fakes — a combination fitted to these 35 walks,
not a convention, and it would recover less than the
mean gate costs.

The shape information is thin for a structural reason:
the closest-earlier matching puts about four fifths of a
genuine walk's earlier readings in the first third of the
walk and almost none in the second half, so the pairs
mostly compare a fresh reading against everything after
it, and a step and a ramp write the same comparison. The
pair deltas scatter about 4 dB around their mean on the
genuine walks, so the slope and shape statistics rest on
a handful of effective comparisons. So the mean gate
stays at -1.5 dB and the band stays closed: seed 37's
two-loop slow sag still reads `noisy`, and the 3 dB
mid-walk step on seed 3, the 4 dB step a third in on
seed 51 and the 4 dB step two thirds in on seed 59 still
do not read `battery-sag` — pinned by a test. What is
left is not a sharper statistic on these pairs; it is
evidence the pairs do not carry, such as a longer walk
or the beacon's own battery telemetry.

## Battery telemetry separates the step from the drain

The v0.99.0 notes ended with evidence the pair deltas do not
carry: a longer walk, or the beacon's own battery telemetry.
This version ships the telemetry. Many BLE beacons broadcast a
battery percentage (or a supply voltage a gateway converts to
one) in their advertisement, and the live tracker already
accepted reported levels — it just never showed them to the
drift monitor. Now it does: `LiveTracker.feed(..., battery=...)`
forwards reports to `DriftMonitor.observe_battery` at feed time
(telemetry is tied to no position reference, so it is never held
for the consensus to settle and never restarted when the
reference changes hands), and the classification carries the
evidence as `battery_telemetry_loss_db`.

The monitor does not gate on the reported decline directly. It
converts it to the RSSI loss increase that decline predicts
under the battery model — loss grows with the square of the
charge used, so a level falling 0.40 to 0.27 predicts about
1.0 dB while 1.00 to 0.87 predicts almost none — comparing the
mean of the first five reports with the last five, so reporting
noise averages down and a constant reporting bias cancels. Only
when that predicted increase reaches 1.5 dB — the mean gate's
own magnitude, so telemetry alone predicts weakening past the
gate the mean could not show — does the raw route read its mean
gate at -1.0 dB instead of -1.5 dB. The pair bars do not move.
With no reports, fewer than ten reports, or a predicted increase
under 1.5 dB, nothing changes at all: every pinned tally stands
exactly. The simulator's true charge is deliberately never fed
as telemetry — `BatteryTelemetry` models the report (2
percentage points of noise, whole-percent quantisation, dropouts
configurable), and the sweep harness feeds reports for every
beacon, the fake scenarios' D included, starting part-drained
and draining at a normal coin-cell rate.

```python
from beacon import BatteryTelemetry
from beacon.sweep import run_walk

run_walk(37, 2, "slow-sag").verdict_d            # "noisy"
run_walk(37, 2, "slow-sag",
         telemetry=BatteryTelemetry()).verdict_d  # "battery-sag"
```

```sh
python3 -m beacon.cli --drift-sweep --sweep-loops 2,3 \
    --sweep-seeds 1-100 --sweep-telemetry
```

Measured behaviour (v0.100.0): on the 0.3-per-hour sag the
predicted increase is 3.34 to 3.72 dB on two loops and 4.83 to
5.44 dB on three, over seeds 1-200 — always past the telemetry
gate — so the telemetry tally is exactly the relaxed-gate tally
v0.98.0 measured and rejected on pair evidence alone: the slow
sag rises 11/15 to 13/17 on two loops and 62/58 to 64/59 on
three, recovering seven of the eight band walks v0.99.0 named
(seeds 37, 43, 106, 166 on two loops; 3, 12, 153 on three).
The eighth, seed 189's 0.12-per-hour sag, is not recovered, and
neither is any other seed in that cell: over three loops the
0.12 sag's predicted increase is only 1.12 to 1.46 dB, under
the gate on every seed, so the cell stands at 2/7 and seed 189
still reads `noisy` — pinned by a test. A slower drain needs a
longer walk for its telemetry to speak, the same shape of limit
as the pair evidence, one route over.

On the fake side the gate never opens. Across the quiet-step,
steady-offset, moved, noisy and healthy scenarios, seeds 1-200,
two, three and five loops, the largest predicted increase on
any beacon is 0.06 dB — a normally draining battery predicts
essentially no loss over a walk, and reporting noise cannot
fake 1.5 dB of it through five-report means. So telemetry adds
zero fake sags on every canonical cell, by construction rather
than by tally: the verdicts are the plain verdicts, including
the v0.99.0 step examples (3 dB mid-walk on seed 3, 4 dB a third
in on seed 51, 4 dB two thirds in on seed 59), which stay
not-`battery-sag` with normal telemetry reporting throughout —
also pinned. The seven recovered band walks stay recovered
under coarse telemetry too: 5 points of noise, 5-percent
quantisation and 50% dropout together still recover 7/7,
because the predicted increase sits so far past the gate that
reporting error cannot pull it back.

The confounders were measured on two-loop walks, seeds 1-20,
each a 4 dB step halfway with a battery story on top. An aging
battery (starting at 0.40, draining 0.05 per hour, predicted
increase 0.88 to 1.15 dB — under the gate) reads `battery-sag`
on 11 of 20 with telemetry and 11 without: those calls come
from the other routes, where the step plus the battery's real
RSSI loss already looks like a drain, and telemetry neither
adds nor repairs them. A faster-aging battery (0.08 per hour,
predicted 1.55 to 1.86 dB, gate open) reads 13 of 20 either
way — there the drain is genuinely writing over a dB of the
decline, so the single verdict is partly true whatever it
names. And a reporting bias that drifts -0.45 over the walk on
a healthy part-drained beacon (predicted 1.83 to 2.00 dB, gate
open on a lie) adds no fake in the sample — 3 of 20 read
`battery-sag` with and without telemetry — but that is the
sample, not a guarantee: a drifting bias that opens the gate
on a band walk would fake the call, and nothing in the reports
themselves can tell a drifting bias from a draining cell. That
is the honest price of the new evidence source, stated plainly:
telemetry is trusted exactly where the pairs were silent, so a
beacon that lies about its battery can lie its way into a sag
verdict. What it cannot do is fake one quietly — the verdict's
reason and `battery_telemetry_loss_db` say when telemetry
carried the call, so a ward can check the beacon that claimed
to be dying.

## Telemetry opens the raw route past the guard on a longer walk

The v0.100.0 notes left seed 189's 0.12-per-hour sag reading
`noisy`: over three loops its reported decline predicts only
1.12 to 1.46 dB of loss increase, under the 1.5 dB telemetry
gate. A longer walk was the stated remedy, and measuring it
found the remedy blocked by a second door. On five loops the
same sag's reported decline predicts 3.48 to 3.98 dB — far past
the gate on every seed — yet the telemetry tally was exactly
the no-telemetry tally, 11/6. The raw route only ran where its
restart guard was active (a restarted floor whose post-restart
history still fits the 20-reading window), and on a longer
walk that history outgrows the window, so the route closed
however strong the reports were. Telemetry relaxed the mean
gate inside a room the walk had already left.

This version lets the same telemetry evidence open the route
past the guard. When the reported decline predicts at least
1.5 dB of loss increase, the raw route runs whether or not the
guard is active, at the same relaxed -1.0 dB mean gate and the
same pair bars; below that prediction, or with no reports, it
runs exactly where it ran before and nothing changes at all.
Dropping the guard on pair evidence alone was measured and
rejected in v0.97.0 — a quiet step then reads `battery-sag` on
192 of 200 seeds, because a rebuilt history reads a step
exactly like a decline. That rejection does not carry over:
a step whose battery drains normally predicts near-zero loss
(at most 0.06 dB across the canonical fake scenarios in
v0.100.0), so it never opens the route, and the canonical
cells stand exactly by construction rather than by tally. The
reason says when telemetry carried the call, including when
the mean alone would have passed but the guard would have
closed the route.

Measured behaviour (v0.101.0, seeds 1–100 in-sample and
101–200 out of sample, D `battery-sag`):

| scenario | loops | no telemetry | with telemetry |
|---|---|---|---|
| slow sag 0.12/hr | 3 | 2/7 | 2/7 |
| slow sag 0.12/hr | 5 | 11/6 | 70/61 |
| slow sag 0.12/hr | 4 | 6/3 | 19/21 |
| slow sag 0.3/hr | 2 | 11/15 | 44/36 |
| slow sag 0.3/hr | 3 | 62/58 | 90/90 |

Seed 189 is recovered on five loops and still reads `noisy` on
three, where its predicted increase stays under the gate —
both pinned by tests, as is a five-loop quiet step with normal
telemetry reporting throughout, which does not read
`battery-sag`. The three-loop 0.12 cell stands at 2/7 with and
without telemetry, exactly as v0.100.0 measured: the gate, not
the guard, is binding there, and a slower drain still needs
the longer walk for its telemetry to speak. On four loops the
predicted increase is 2.19 to 2.55 dB and the tally rises
6/3 to 19/21; on five it rises 11/6 to 70/61. The faster sag
gains too, and by more than the mean-gate relaxation alone
gave it in v0.100.0 (13/17 on two loops, 64/59 on three):
with the guard opened by telemetry it reads 44/36 and 90/90.
What is left on five loops is mostly `noisy` (57 of 200) —
the pair bars and the relaxed mean gate still decide those,
and no threshold was moved to reach them.

The confounder price from v0.100.0 grows with the wider trust,
and is stated the same way. Re-measured on the same two-loop
walks, seeds 1–20, each a 4 dB step halfway with a battery
story on top: an aging battery predicting 0.88 to 1.15 dB
(under the gate) still reads `battery-sag` on 11 of 20 with
telemetry and 11 without — unchanged, because the gate never
opens. A faster-aging battery predicting 1.55 to 1.86 dB now
reads 20 of 20 with telemetry against 13 without (13 either
way in v0.100.0): there the drain genuinely writes over a dB
of the decline, so the single verdict is partly true whatever
it names, but the step's share is no longer separable. And a
reporting bias drifting -0.45 over the walk on a healthy
part-drained beacon (predicted 1.83 to 2.00 dB, the gate open
on a lie) now reads 19 of 20 with telemetry against 3
without, where v0.100.0 measured 3 either way in its sample:
past the guard, a beacon that lies about its battery lies its
way into a sag verdict almost every time, not occasionally.
That is the honest price of trusting the reports where the
pairs were silent, now over the whole walk instead of only
inside the guard. What it still cannot do is fake one
quietly — the verdict's reason and
`battery_telemetry_loss_db` say when telemetry carried the
call, so a ward can check the beacon that claimed to be
dying, and a step with an honestly reporting battery remains
exactly as excluded as it was before telemetry existed.

## The consistent fall: telemetry accounts for the whole decline

The v0.101.0 notes left most of the remaining five-loop
0.12-per-hour misses reading `noisy` — 57 of 200 — with the
pair bars and the relaxed mean gate deciding them. Measuring
which of the two decides found it is almost always the mean
gate. On seeds 1-50 with telemetry, 9 of the 10 five-loop
noisy misses, all 31 of the four-loop noisy misses and all
14 of the two-loop 0.3-per-hour noisy misses have a long
mean at or above the relaxed -1.0 dB gate, while their raw
pair reads pass the bars. The mean is read against the
current consensus reference, and a reference restart absorbs
part of the decline into it, so a genuine drain can sit at
-0.3 dB against the reference while its raw levels — which
never restart — fall past the bars and its reported battery
decline predicts 2.3 to 3.9 dB of loss increase.

Dropping the mean gate where telemetry is strong was measured
and rejected. The pair reads pass their bars on healthy
walks often enough that the gate is load-bearing: with a
reporting bias drifting -0.45 over a two-loop walk
(predicting about 1.9 dB of loss the RSSI never wrote), no
mean gate at all would fake `battery-sag` on 6 of 30 healthy
walks and 18 of 30 with a 2 dB step halfway, against 0 and 2
today. What ships instead is the band the restart leaves
behind. When telemetry predicts at least 1.5 dB and the long
mean sits in [-1.0, 0.0) dB — weaker than the reference at
all, the sign gate, but not past the relaxed gate — a raw
read may fire only when the fall it observes does not exceed
the loss increase the reports predict. The pair delta is a
diluted read of the whole decline (earlier readings are not
all from the walk's start, later ones not all from its end),
so a genuine drain's observed fall sits under its
prediction; a step larger than the telemetry story falls
further than the reports predict and the cap keeps it out.
Past the relaxed gate nothing changes, cap included nowhere,
so no verdict the route already reached can be lost to it,
and with no telemetry, or a prediction under 1.5 dB, nothing
changes at all — the canonical fake scenarios predict at
most 0.06 dB (v0.100.0), so their tallies stand exactly, by
construction rather than by recount.

Measured behaviour (v0.102.0, D `battery-sag` with telemetry,
seeds 1-50 in-sample and 101-150 out of sample):

| scenario | loops | v0.101.0 | v0.102.0 |
|---|---|---|---|
| slow sag 0.12/hr | 5 | 38/26 | 47/43 |
| slow sag 0.12/hr | 4 | 7/8 | 24/24 |
| slow sag 0.3/hr | 2 | 28/18 | 41/31 |
| slow sag 0.3/hr | 3 | 47/44 | 50/50 |

Seed 22's five-loop and seed 12's four-loop 0.12-per-hour
sags, both `noisy` before, are recovered through the band —
pinned by tests — while seed 19's five-loop sag, whose mean
reads positive against the reference, still reads `noisy`:
the sign gate is the band's edge. What is left is mostly
walks whose mean the restart absorbed past zero, or whose
pair reads genuinely do not pass; no threshold was moved to
reach them.

The confounder price grows where the band opens, and is
stated the same way. On two-loop walks with a reporting bias
drifting -0.45 (predicted loss about 1.9 dB), seeds 1-30 and
31-60: no step stays 0 and 0 fake sags, and extra noise
alone stays 0 and 0 — the sign gate and cap together add
nothing there. A 2 dB step halfway rises 2 to 7 in-sample
and 1 to 2 out; a 3 dB step rises 13 to 15 and 8 to 14; a
4 dB step, already mostly through the relaxed gate, rises
24 to 24 and 27 to 28. A larger lie — bias drifting -0.65,
predicting about 3.5 dB, the size of a genuine sag's
prediction — with a 3 dB step rises 13 to 23 and 8 to 17:
the cap can only ask that the fall not exceed the story,
and a story that big covers a 3 dB step. That is the same
honest price as v0.101.0, one band wider: telemetry is
trusted where the mean is silent, the verdict's reason says
when the band carried the call, and a step with an honestly
reporting battery remains exactly as excluded as it was
before telemetry existed. A 3 dB step whose passing falls
all exceed its predicted loss (seed 9) stays out through
the cap — also pinned.

## No second consistency check: spread and late decline do not separate the band

The v0.102.0 notes priced the consistent-fall band honestly:
a drifting reporting bias plus a 2-3 dB step fakes more sags
through the band than through the relaxed gate alone. The
natural next question is whether a second consistency check
inside the band — the fall must not exceed the predicted
loss (already required) *and* the walk must look like a
drain in its shape — can claw that price back. The shape
statistics already exist, with conventions already earned
elsewhere: spread growth at least 0 dB (the long-history
route's gate, silent under 60 readings) and a late decline
past -1.0 dB (the short-window route's gate). This version
measured both, alone, joined by or, and joined by and,
against the walks the band actually fires on. It ships no
classifier change: every variant either keeps the fakes or
loses the drains, usually both.

Measured behaviour (v0.103.0): the band fired on 42 genuine
walks across the v0.102.0 cells, seeds 1-50 (0.12-per-hour
sag: 9 of 50 on five loops, 17 of 50 on four; 0.3-per-hour:
13 of 50 on two loops, 3 of 50 on three), and on 17
lying-telemetry confounders, seeds 1-30 (bias drifting
-0.45 with a 2 dB step: 5 of 30; with a 3 dB step: 2 of
30; bias drifting -0.65 with a 3 dB step: 10 of 30). Of
the 42 genuine band walks, spread growth at least 0 dB
keeps 37, a late decline past -1.0 dB keeps 15, either
keeps 38, and both together keep 14. Of the 17 confounder
band walks, the same checks still pass 16, 4, 16 and 4.
The most permissive join trades four genuine drains for
one fake; the strictest trades 28 drains for 13 fakes. No
join is a separation.

Reading the statistics over the whole walk instead of the
post-restart long history does not repair it. Raw-level
thirds keep 41 of 42 genuine walks on spread growth but
pass all 17 confounders: the thirds of a looped walk cover
different segments of the ward, so the position pattern,
not the battery, writes most of the raw spread change, and
a step's thirds grow as reliably as a drain's (confounder
raw spread growth medians 2.7-3.1 dB). Residual thirds
reconstructed against the stored consensus positions keep
42 of 42 genuine and still pass 16 of 17 confounders on
spread, and 20 of 42 against 6 of 17 on late decline. The
long-history versions are thin for the structural reason
the band exists at all: the restart that absorbed the
decline into the mean also truncated the history the shape
statistics read — spread growth is present on only 20 of
the 42 genuine band walks — and what remains of a step in
that history inflates its spread much as a drain's growing
noise does.

So the band stays as v0.102.0 left it, with no second
check, and the canonical tallies are unchanged by
construction rather than by recount: no classifier code
moved. Two walks pin the rejection. Seed 25's five-loop
0.12-per-hour sag fires through the band with spread
growth -0.77 dB and a late decline of +3.12 dB — either
check would veto a genuine drain — while seed 10's 2 dB
step under a drifting bias fires through the band with
spread growth +3.33 dB, which the spread check would wave
through. What could separate them is not another statistic
on the same thirds; it is evidence with a clock in it,
such as whether the reported decline and the observed fall
happen at the same time, which neither the pair deltas nor
the thirds currently ask.

## No timing alignment check: the fall's clock does not separate the band either

The v0.103.0 notes ended by naming the next candidate
honestly: evidence with a clock in it, whether the reported
decline and the observed fall happen at the same time. A
drain's loss grows with the square of the charge used, so
its fall should be spread across the walk and steepest
late, tracking the predicted-loss curve; a step's fall
happens all at once, whenever the step lands, while a
drifting reporting bias predicts a smooth curve the RSSI
never wrote. This version measured that alignment on the
same populations v0.103.0 used — the 42 genuine walks the
consistent-fall band fired on (seeds 1-50) and the 17
lying-telemetry confounders it fired on (seeds 1-30) — and
it ships no classifier change: every timing statistic
either keeps the fakes, loses the drains, or separates
backwards.

Measured behaviour (v0.104.0): splitting each walk into
quarters and reading the residual fall between consecutive
quarter means (reconstructed against the true positions —
the best case, since the classifier only ever holds
consensus positions), a veto on any single quarter
transition carrying more than half the total fall keeps
6 of 42 genuine band walks and passes 0 of 17 confounders;
at three quarters it keeps 23 of 42 and passes 2 of 17.
The drains fail it because their total fall is small
against 2 dB of reading noise plus the dying battery's own
extra noise, so one noisy quarter transition routinely
carries most of the measured fall even when the true
decline is smooth. Reading only the middle transition —
the one a halfway step crosses — looks better (27 of 42
kept, 0 of 17 passed), but that is an artefact of the
confounder construction, which places its step halfway by
design; a step landing in the first or last quarter puts
its fall in an outer transition and walks straight past a
middle-only check, which is why the general form above is
the honest one. Comparing shapes directly does no better:
the L1 distance between the observed quarter-fall shares
and the predicted-loss quarter shares is under 1.0 for
27 of 42 genuine walks and 2 of 17 confounders, so that
gate trades 15 drains for 15 fakes. And the two simplest
alignments separate backwards or not at all: the
correlation between residual and predicted loss is
stronger for the confounders (median -0.43) than for the
drains (median -0.27), because a clean step plus a smooth
bias is a tidier curve than a noisy dying battery, while
the regression slope of residual on predicted loss sits
near the model's -1 for both (medians -0.97 genuine,
-1.09 confounder) — the cap in v0.102.0 already extracts
what the slope knows.

There is also a structural gap the measurement exposes:
`observe_battery` stores reported levels with no sequence
number, so the monitor cannot currently align a report
with the readings around it at all — in the simulator
reports arrive once per step and index alignment happens
to hold, but dropouts and sparser real reporting break it.
Timing evidence would need that plumbing before it could
even be read, and the numbers above say the reading would
not separate the band if it existed. So the band stays as
v0.102.0 left it, with no timing check, and the canonical
tallies are unchanged by construction rather than by
recount: no classifier code moved. Two walks pin the
rejection. Seed 33's four-loop 0.12-per-hour sag fires
through the band with one quarter transition carrying
1.41 times its total measured fall — any majority-share
veto kills a genuine drain — while seed 17's 3 dB step
under a -0.65 drifting bias fires through the band with a
maximum quarter share of 0.55, smoother in time than most
of the drains. What is left is not another statistic on
the same walks; it is evidence the walk does not contain,
such as a second device re-walking the ward after the
verdict, which would read a step as a level and a drain
as a continuing fall.

## The second-device re-walk: a drain keeps draining, a step sits still

The v0.104.0 notes ended by naming what was left: not another
statistic on the same walks, but evidence the walk does not
contain, such as a second device re-walking the ward after
the verdict, which would read a step as a level and a drain
as a continuing fall. This version builds that check.
`confirm_battery_sag(first, rewalk)` takes the classification
that called `battery-sag` and a fresh monitor's
classification of the same beacon from a later re-walk, fed
that walk's battery reports as well as its readings, and
returns a `RewalkConfirmation`: confirmed, refuted, or
inconclusive, with the re-walk numbers it rests on.

The rule reuses the conventions already earned. Confirmed
when the re-walk's reported decline predicts at least the
telemetry gate's 1.5 dB of further loss and the re-walk's
RSSI corroborates it — the re-walk itself reads
`battery-sag`, or its mean residual sits past the sag mean
gate (-1.5 dB). Refuted when the re-walk's reports predict
under 0.5 dB of further loss and the re-walk does not itself
read `battery-sag`: the decline stopped, which a drain's
cannot and a step's must, once a drifting reporting bias
stops or saturates against zero — a reported level cannot
fall below nothing, so the lie exhausts itself. Everything
else is inconclusive: no telemetry on the re-walk, a
prediction between the two bars, strong telemetry the RSSI
does not corroborate, or flat reports on a re-walk that
reads sag anyway. No classifier code moved; the canonical
tallies stand exactly, and confirmation is a second look at
a verdict, not a new verdict.

Measured behaviour (v0.105.0, re-walks with fresh noise
draws, seeds 1-30; the first verdict is the `battery-sag`
under check in every cell):

| re-walk | confirmed | inconclusive | refuted |
|---|---|---|---|
| genuine drain, charge 0.36 still falling 0.12/hr, 2 loops | 25 | 5 | 0 |
| genuine drain, charge 0.60 still falling 0.12/hr, 2 loops | 14 | 16 | 0 |
| genuine drain, charge 0.36, 1 loop | 0 | 30 | 0 |
| 3 dB step, reporting bias stopped at 0.20, 2 loops | 0 | 1 | 29 |
| 3 dB step, bias still drifting -0.65 per 2 loops, 2 loops | 0 | 30 | 0 |
| 2 dB step, reporting bias stopped at 0.40, 2 loops | 0 | 0 | 30 |

Charge 0.36 is the state a four-loop 0.12-per-hour sag
leaves behind, and its two-loop re-walk runs into the dark
tail as the cell empties; confirmation still lands on 25 of
30, against the re-walk reading `battery-sag` on its own on
only 15 — the mean-residual leg carries the rest, since a
dying beacon's mean is deep even when its noise reads
`noisy`. Earlier in the drain (charge 0.60) the same re-walk
confirms only 14 of 30: the reports predict about 1.95 dB,
past the gate on every seed, but the RSSI corroborates on
fewer than half, because the loss so far is shallower. That
is the honest shape of the evidence — confirmation gets
easier as the beacon dies, which is also when it matters
least to be early. A one-loop re-walk confirms nothing and
refutes nothing: its reports predict only about 1.1 dB,
inside the middle band, so a short re-walk is a wasted walk
rather than a wrong answer. On the step side, a stopped
bias is refuted almost every time (the one inconclusive is
a re-walk that itself reads `battery-sag` against flat
reports, where the two sources disagree), and a bias that
keeps drifting at its first-walk rate is never confirmed:
saturating against zero holds its predicted further loss to
about 1.2 dB, under the gate, so all 30 sit inconclusive —
the fake cannot talk its way past a second walk, it can
only stall. Seed 1 of the genuine two-loop, genuine
one-loop, stopped-bias and still-drifting cells is pinned
by tests.

The limits are stated the same way. Confirmation needs
telemetry on the re-walk: without reports it is
inconclusive by construction, because a level step and a
continuing fall are the same RSSI shape over one short walk
— that is the whole lesson of the band. The telemetry leg
is device-independent (the reports are the beacon's own),
but the mean-residual leg assumes the second device reads
RSSI on the same scale as the first; a device with a
systematic offset shifts that leg, though not the
re-walk-verdict leg or the refutation, which rests on the
reports alone. And the middle band is real: a beacon
caught early, a re-walk cut short, or a bias still
drifting all land inconclusive, and the answer there is to
walk it again, longer — the one remedy every version of
this evidence has agreed on. What is left is plumbing the
confirmation into the live track and its export, so a
verdict and its re-walk travel together, and the sequence
numbers `observe_battery` still lacks (v0.104.0), without
which a report cannot be aligned with the readings around
it when reporting is sparse.

## Battery report sequence numbers: sparse reporting is now visible

The v0.105.0 notes ended with two pieces of plumbing left:
the confirmation travelling with the live track and its
export, and the sequence numbers `observe_battery` still
lacked. This version does the second and the part of the
first that rides on it. Every reported battery level is now
stamped with the step sequence it arrived at —
`observe_battery(battery, seq=...)`, defaulting to the
monitor's own observation count, with the live tracker
passing its feed-step number, since its monitor is fed held
readings in a flush and its observation count lags the track
until the consensus tally settles. `battery_reports(id)`
returns the `(seq, level)` pairs in arrival order, every
classification carries `battery_report_count` and the first
and last report sequences, those fields ride through the
live-track export (JSON and CSV, with pre-v0.106.0 files
loading them as null), and `confirm_battery_sag` carries
the re-walk's report span on the confirmation. The stamp is
recorded, never read by the classifier: no verdict moves
because of it, so every canonical tally stands by
construction rather than by recount — zero new fakes, and
zero recovered drains either.

Why the stamp matters is measurable. The predicted loss
averages the first and last five reports, so sparser
reporting pulls both edge means inside the walk and shrinks
the prediction, and without sequences that shrinkage was
invisible after the fact — a report every eighth step looked
exactly like one every step. Measured behaviour (v0.106.0,
the v0.105.0 re-walk cells, seeds 1-30, telemetry leg only):
a genuine drain at charge 0.36 still falling 0.12/hr over
two loops predicts 2.53-3.03 dB of further loss with a
report every step (mean 2.77, past the 1.5 dB confirmation
gate on 30 of 30), 2.35-2.80 every second step (30 of 30),
2.03-2.49 every fourth (30 of 30), and only 1.24-1.73 every
eighth (mean 1.51, past the gate on 16 of 30) — at that
density the last five reports sit at steps 41-73 instead of
74-78, well before the cell empties, and the same drain
predicts barely half the loss (seed 1: 2.98 dB dense, 1.56
dB at stride 8, pinned by tests). On the step side sparse
reporting manufactures nothing: a stopped bias predicts
-0.31 to 0.23 dB dense and -0.27 to 0.17 at stride 8, under
the 0.5 dB refutation bar on 30 of 30 either way, and a
bias still drifting -0.65 predicts 0.82-1.35 dB dense but
nothing at all every fourth step — the reported level
saturates, the reports stop, and only five survive, under
the ten a start-versus-end comparison needs, so the
confirmation reads inconclusive rather than confirmed.
Sparse reporting costs confirmations; it does not fake
them, and now the classification says which density its
prediction came from.

The limits are stated the same way. The sequence is a step
count, not a clock: two walks sampled at different densities
stamp incomparable numbers, and a tracker step that locates
nothing still advances the feed sequence while the monitor's
readings do not, so report sequences and reading sequences
diverge by the unlocated steps. The edge-mean comparison
itself is unchanged — the stamp makes its span visible, it
does not correct for it, and whether a span-aware comparison
(recency-weighted edges, or a minimum span for the telemetry
leg) recovers the stride-8 confirmations without opening
the band to fakes is a measurement for a later version, not
a threshold to move on this one. What is left of the
v0.105.0 plumbing is the confirmation itself on the live
track: a verdict and its re-walk still travel separately,
joined by hand through `confirm_battery_sag`.

## The confirmation on the live track, and a minimum report span

The v0.106.0 notes ended with the last piece of v0.105.0
plumbing: the confirmation itself on the live track, a verdict
and its re-walk still travelling separately, joined by hand
through `confirm_battery_sag`. This version joins them. A
tracker given the prior verdicts —
`LiveTracker(engine, drift_monitor=monitor,
rewalk_of=(prior_classification,))` — carries one
`RewalkConfirmation` per prior on every live position,
recomputed per step from the classifications the track
already carried, and the confirmation rides through the
track export (JSON and CSV, the column appended after
`device` so every earlier CSV header is a prefix of the new
one; pre-v0.107.0 files, raw and smoothed, load it as empty).
An ordinary track carries empty confirmations and is
unaffected; `rewalk_of` without a monitor, naming a beacon
twice, or naming an unknown beacon is rejected, and resetting
the tracker keeps the prior verdicts (configuration, like the
plan) while the evidence starts over.

Reading the confirmation per step exposed why the span stamp
had to be read, not just carried — the span-aware comparison
v0.106.0 left as a measurement. The predicted loss compares
the first and last five reports, so early in a re-walk the
edge means sit close together and a genuine drain predicts
almost nothing: measured behaviour (v0.107.0, the v0.105.0
cells read per located step, seeds 1-30), every genuine
drain at charge 0.36 over two loops read refuted at some
early step before confirming (seed 1 on steps 10-17,
predicting 0.06-0.42 dB), 17 of 30 still read refuted at a
report span of 20 steps and 3 of 30 at span 25, and none at
span 35 or beyond; the stopped-bias step re-walks never
confirmed at any span. So `confirm_battery_sag` now requires
the re-walk's reports to span at least 40 sequence steps
(`REWALK_MIN_REPORT_SPAN`, one loop of the default walk,
whose one-loop re-walk already decided nothing in v0.105.0)
before the telemetry leg decides anything; under that span
the outcome is inconclusive with the span named in the
reason. The guard only turns decisive outcomes inconclusive,
never the reverse, so zero new fakes by construction, and
the final two-loop outcomes are unchanged (genuine 25
confirmed / 5 inconclusive / 0 refuted, stopped-bias step 29
refuted / 1 inconclusive, exactly the v0.105.0 tallies,
since a two-loop span of 77-79 clears the minimum). A
re-walk classification written before v0.106.0 carries no
stamps and keeps the unguarded rule, there being no span to
judge. Seed 1 of both cells is pinned on the track: the
genuine walk never reads refuted and ends confirmed (78
reports, steps 1-78, 2.98 dB predicted), identical to joining
by hand after the walk, and the step walk first reads
refuted only once its span clears the minimum.

The limits are stated the same way. The outcome is
recomputed, never latched, and it can still move late: all
30 genuine walks read confirmed at some step but only 25
still do at the end, as the cell empties, reports stop and
the prediction shrinks back into the middle band — the
export shows that honestly rather than freezing the best
answer the walk ever gave. The span is sequence steps, not
time, so the 40-step minimum assumes a sampling cadence
comparable to the measured walks (120 s steps); a tracker
feeding a scan a second would clear it in 40 seconds, long
before any drain could predict anything, the same cadence
assumption the edge-mean prediction itself already makes.
And the confirmation is single-device plumbing for now: a
`MultiDeviceTracker` does not take `rewalk_of`, since every
device confirming the same prior verdict would duplicate the
answer rather than add evidence — the second device is one
tracker, given the first walk's verdict. What is left of the
v0.106.0 span question is the sparse-reporting side: at
stride 8 the span is long but the edge means sit inside the
walk and confirmations are lost (16 of 30 past the gate);
whether recency-weighted edges recover those without opening
the band is still a measurement, not a threshold to move
here.

## No recency-weighted edges: the sparse recovery and the fake are the same amplification

The v0.107.0 notes ended with the sparse-reporting side of
the span question: at stride 8 the span is long but the edge
means sit inside the walk, so a genuine drain at charge 0.36
predicts only 1.51 dB mean and clears the 1.5 dB confirmation
gate on 16 of 30 re-walks, against 30 of 30 dense. This
version measured the candidate fix — weighting each edge
toward its outer end, linearly by report order (5,4,3,2,1
and 1,2,3,4,5) or by sequence distance from the edge
(exp(-distance/tau) for tau 8 and 16 steps, reading the
v0.106.0 stamps) — and ships no classifier change: every
weighting that recovers the sparse genuine cell also
amplifies a drifting reporting bias past a bar it currently
fails, because a monotonic reported decline is the only
thing either statistic can see.

The recovery is real. Measured behaviour (v0.108.0, the
v0.105.0 re-walk cells, seeds 1-30, telemetry leg): the
charge-0.36 drain at stride 8 goes from 16 of 30 past the
gate uniform to 30 of 30 under every weighting (mean
prediction 1.51 dB uniform, 1.90 linear, 2.34 at tau 8, 2.03
at tau 16, against 2.77 dense), and the earlier charge-0.60
drain at stride 8 goes from 0 of 30 to 23 of 30 at tau 8
(3 of 30 at tau 16). Stopped-bias refutations survive every
weighting (30 of 30 under the 0.5 dB bar, dense and at
stride 8). The price is on the other side of the same cells.
The still-drifting-bias re-walk, dense, predicts 0.82-1.35
dB uniform and crosses the gate on 2 of 30 seeds under
linear weights (seed 1: 1.35 to 1.53 dB); tau 16 keeps that
cell under the gate in sample (max 1.39 dB) but not out of
it — seed 59 of seeds 31-60 sits at 1.498 dB uniform and
the weighting alone carries it to 1.533. A sparse lying
reporter crosses more plainly: bias drifting -0.45 from
0.85 at stride 8 predicts 0.97 dB mean uniform, 0 of 30
past the gate, and 1.53 dB at tau 8, 19 of 30 past it
(seed 1: 1.00 to 1.58 dB, span 1-73, so the v0.107.0 guard
does not stand in front of it and the weighted telemetry
would confirm the fake).

At the classifier level the dense confounder verdicts do
not move — a -0.45 or -0.65 drifting bias already predicts
past the gate dense, so the sag tallies stand exactly (0
with no step or extra noise, 7, 15 and 24 for 2, 3 and 4 dB
steps, 23 for a 3 dB step under -0.65, seeds 1-30) — but
the sparse verdicts do, through the consistent-fall cap as
much as the gate. Tau 16 at stride 4 takes the 2 dB step
under a -0.45 bias from 1 to 4 fake sags of 30 and the 3 dB
step from 9 to 13; at stride 8 the 3 dB step under a -0.65
bias goes from 15 to 18. Seed 19 of that cell is the pin:
uniform edges predict 1.81 dB, past the gate already, but
the observed fall exceeds the prediction and the cap keeps
the verdict `healthy`; tau-16 weights predict 2.48 dB, the
fall fits under the larger story, and the same walk reads
`battery-sag`. Gating the weighting to sparse reports only
spares the dense cells by construction and nothing else —
the stride-8 fakes above are sparse already, and the gate
would be a discontinuity fitted to the canonical drift
size: a -0.50 drift at stride 8 crosses the telemetry gate
on 47 of 60 seeds at tau 16 against 0 uniform. A beacon
reporting slightly sparser would carry stronger evidence
for the same decline, which is backwards.

So the uniform edge means stay, and the canonical tallies
are unchanged by construction rather than by recount: no
classifier code moved. What sparse reporting costs stays
visible instead of corrected — the classification carries
the report count and span its prediction came from
(v0.106.0), and a stride-8 confirmation that lands
inconclusive says why. What could recover those
confirmations without amplifying the lie is not a weighting
of the same reports; it is evidence the reports do not
contain, the same conclusion the band reached in v0.104.0
and the re-walk answered in v0.105.0 — walk it again, or
report more often.

## Re-walk coverage: report more often, or walk longer — measured

The v0.108.0 notes ended with the only remedies left for
the confirmations sparse reporting loses: walk it again, or
report more often. This version measured both remedies at
the confirmation level — the full `confirm_battery_sag`
outcome, not just the telemetry leg v0.106.0 and v0.108.0
read — over the v0.105.0 re-walk cells, seeds 1-30, varying
report stride and re-walk length. No classifier code moved;
what ships is the measured coverage, pinned by tests, so
the choice between a denser reporter and a longer walk
rests on walks rather than assertion.

Measured behaviour (v0.109.0; confirmed / refuted of 30,
the rest inconclusive):

| re-walk | 2 loops, stride 1 | 2 | 4 | 8 | 3 loops, stride 1 | 8 |
|---|---|---|---|---|---|---|
| genuine drain, charge 0.36 | 25 conf. | 25 | 25 | 14 | 25 conf. | 14 |
| genuine drain, charge 0.60 | 14 conf. | 14 | 11 | 0 | 28 conf. | 28 |
| 3 dB step, bias stopped at 0.20 | 29 ref. | 29 | 29 | 29 | 30 ref. | 30 |
| 3 dB step, bias drifting -0.65 from 0.20 | 0 conf. | 0 | 0 | 0 | 0 conf. | 0 |
| 3 dB step, bias drifting -0.45 from 0.85 | 12 conf. | — | — | 0 | 9 conf. | 9 |

Denser reporting is the cheaper remedy where it works.
Stride 4 — a report every fourth step, every eight minutes
at the measured cadence — already preserves the late
drain's confirmations whole (25 of 30, the dense tally;
only stride 8 loses them, down to 14), and refutation
never needed density at all (29 of 30 at every stride).
But density cannot recover the early drain: at charge 0.60
the two-loop reports predict past the gate on every seed
dense (mean 2.00 dB) yet only 14 of 30 confirm, because
the limiting leg there is RSSI corroboration, not
telemetry, and reporting more often adds nothing to it
(14, 14, 11, 0 across the strides — seed 1 confirms at
stride 4 predicting 1.74 dB and sits inconclusive at
stride 8 predicting 1.08, but the cell as a whole is
corroboration-bound).

The longer walk recovers exactly that cell. A third loop
takes the charge-0.60 drain to 28 of 30 confirmed at
strides 1, 2 and 8 alike — the sparse cell goes from 0 of
30 to 28, seed 2 from inconclusive predicting 1.01 dB to
confirmed predicting 2.46 — because the extra loop grows
both legs: the reported decline accumulates (stride-8 mean
prediction 1.04 to 2.41 dB) and the re-walk itself reads
`battery-sag` on 26 of 30 seeds against 11 at two loops.
It also finishes the stopped-bias refutation (30 of 30;
the one two-loop inconclusive does not survive), and the
canonical saturating bias still never confirms at any
coverage measured: its reports stop inside the first loop,
dense three-loop walks still predict only 0.82-1.35 dB,
and at stride 4 only five reports survive, too few to
compare at all.

The limits are the same shape as every version of this
evidence. The third loop is not free: a sparse lying
reporter whose bias keeps drifting -0.45 from 0.85
confirms on 9 of 30 three-loop walks at stride 8 against
0 of 30 at two loops — the longer walk grows the lie's
evidence exactly as it grows the drain's (seed 1's
prediction crosses the gate, 1.00 to 2.57 dB, and only the
uncorroborating RSSI keeps it inconclusive). That is the
amplification that priced out recency weighting, arrived
at through time instead of weights; the one comfort is
that it does not exceed the dense baseline, since dense
reporting confirms that lie already at two loops (12 of
30) — the long sparse walk catches up to the dense one
rather than passing it. And where the beacon is already
dying, the longer walk adds literally nothing: at charge
0.36 the cell crosses its cutoff inside the second loop,
the beacon goes dark, and the three-loop classification
is the two-loop one on every seed and stride (seed 1 at
stride 8: 10 reports, span 1-73, confirmed, identical
either way), so for a dying beacon the remedy is denser
reporting on the walk already taken. Even the recovery
is not monotone per walk: seed 1 of the charge-0.60 cell
confirms dense at two loops and sits inconclusive at
three, predicting 3.39 dB against a mean residual of
+0.30 dB — the outcome is recomputed, never latched
(v0.107.0), and a longer walk can move it backwards on a
given seed while raising the cell from 14 to 28. The
guidance the measurement supports: report at stride 4 or
denser, walk two loops, and spend a third loop only on an
inconclusive verdict from a beacon still alive enough to
be heard — knowing the same loop that confirms the early
drain confirms a still-drifting lie at the dense rate.

## The moved/noisy re-walk: refutation is geometry-proof, confirmation is not

The v0.109.0 coverage measurement walked the canonical loop
every time. A real second device walks approximately that
loop, with its own radio noise, and the beacon may not be
where it was. This version measured those variants at the
confirmation level — two-loop dense re-walks, seeds 1-30,
over the genuine drain at charge 0.60, the 3 dB step with
the reporting bias stopped at 0.20, and the 3 dB step with
the bias still drifting -0.45 from 0.85 — varying the
re-walk only. No classifier code moved; what ships is the
measured behaviour, pinned by tests.

Measured behaviour (v0.110.0; confirmed / refuted of 30,
the rest inconclusive; baseline is the v0.109.0 canonical
loop):

| re-walk | genuine 0.60 conf. | stopped bias ref. | drifting bias conf. |
|---|---|---|---|
| canonical loop | 14 | 29 | 12 |
| loop shifted 1.5 m east, 1 m south (away from D) | 23 | 29 | 19 |
| loop shifted 1.5 m west, 1 m north (toward D) | 3 | 30 | 4 |
| per-step path jitter, sigma 0.75 m | 16 | 30 | 10 |
| noisier device, 4 dB RSSI noise | 1 | 30 | 1 |
| D moved (0, 12) to (5, 7), toward the ward | 0 | 30 | 0 |
| D moved (0, 12) to (-3, 15), away from the ward | 28 | 29 | 30 |

The asymmetry is the finding. Refutation survives every
variant, 29-30 of 30, because it rests on the reports: a
stopped bias predicts near zero whatever the geometry, and
even under a beacon moved away — mean residual about
-5 dB, seed 1 -5.31 dB against 0.16 dB predicted — the
step is still refuted. Confirmation rests on RSSI
corroboration, and the mean-residual leg is
geometry-sensitive: the same -3 dB step reads a median
mean residual of -1.72 dB on the away-shifted loop and
+0.69 dB on the toward-shifted one, so the away shift
carries the mean past the -1.5 dB gate on 17 of 30 walks
and the toward shift on none. The telemetry prediction is
identical across the path variants (seed 1: 2.16 dB
genuine, 2.04 dB drifting bias, either shift); every swing
in the table is the corroboration leg. And it swings both
cells together — the shift that takes the genuine drain
from 14 to 23 confirmed takes the fake from 12 to 19, the
same amplification that priced out recency weighting
(v0.108.0) and the third loop's price (v0.109.0), arrived
at through where the device walked.

Two variants are benign in opposite ways. Path jitter is
harmless: a loop repeated imperfectly, second loop
jittered independently of the first, leaves the tallies
near baseline (16 genuine, 10 fake, 30 refuted) — it is a
systematic offset that moves the answer, not an
unrepeatable walk. A noisier second device confirms
almost nothing either way (1 genuine, 1 fake at 4 dB): it
wastes the walk rather than faking it, and refutation
still lands every time, so the failure mode is an honest
inconclusive, not a wrong answer.

A beacon moved between walks is the dangerous variant,
and direction decides. Moved toward the ward centre, it
masks a continuing drain completely at this charge: 0 of
30 genuine confirm (seed 1 mean +2.06 dB against 2.16 dB
predicted), and 0 fakes. Moved away, it corroborates any
telemetry story told about it: 28 of 30 genuine and all
30 drifting-bias fakes confirm, the fake through the mean
leg on walks whose own verdict is `moved` (seed 1: mean
-5.31 dB). Dropping the mean leg and requiring the
re-walk's own `battery-sag` verdict would cut that fake
cell to no more than 4 of 30 and the away-shifted fake
likewise, but at
the canonical price the mean leg was added for: the
charge-0.36 drain's confirmations fall from 25 to the 15
its own verdict carries (v0.105.0), and the canonical
early drain from 14 to 11. That is a trade, not a fix,
and no threshold on the mean separates the cells — the
moved-away fake's mean is deeper than the genuine
drain's on any loop. So the rule stands and the guidance
is procedural: re-walk the same loop the first verdict
was read on, with a device of comparable noise, and treat
a confirmation from a ward whose beacon may have moved
as no confirmation at all — while a refutation can be
trusted under any of it. What could separate a moved
beacon from a draining one on the re-walk is the spread
and position-dependence the `moved` verdict already
reads; gating the mean leg on that verdict is a
measurement for a later version, not a threshold to move
here, since most moved-away fakes do not read `moved`
(7 of 30) and the gate would leave the rest standing.

## Gating the mean leg: the moved verdict ships, spread and revisit do not

The v0.110.0 notes ended with the candidate fix for the
moved-away fake: gate the confirmation's mean-residual leg
on the evidence the `moved` verdict already reads. This
version measured three such gates — the re-walk not reading
`moved`, a cap on its residual spread (raw or detrended),
and a revisit-delta requirement on the mean leg — over the
canonical cells and the v0.110.0 geometry variants, two-loop
dense re-walks, seeds 1-30 with seeds 31-60 held out. One
gate ships: a re-walk that itself reads `moved` no longer
corroborates through the mean leg, and lands inconclusive
with the move named in the reason, however deep its mean
sits. The sag-verdict leg and refutation are untouched, and
the gate only ever turns a confirmation inconclusive, never
the reverse, so zero new fakes by construction: the stopped
and saturating-bias cells still confirm 0 of 30 in every
variant measured, and refutations are unchanged at 29-30 of
30.

Measured behaviour (v0.111.0; confirmed of 60, seeds 1-60,
the rest inconclusive or refuted as before):

| mean-leg gate | genuine 0.60 | genuine 0.36 | fake canonical | fake offset-away | fake moved-away |
|---|---|---|---|---|---|
| none (v0.110.0 rule) | 26 | 50 | 21 | 36 | 60 |
| not `moved` (ships) | 25 | 49 | 17 | 28 | 40 |
| residual std at most 4 dB | 20 | 27 | 15 | 15 | 15 |
| detrended std at most 3.5 dB | 22 | 28 | 16 | 32 | 46 |
| revisit delta at most -0.5 dB | 20 | 30 | 10 | 6 | 12 |
| revisit delta, missing passes | 24 | 41 | 19 | 26 | 43 |

The moved gate is a reduction, not a fix, and the holdout
is what makes it worth shipping. In sample it looked like
the 1-for-1 trade v0.110.0 feared — seeds 1-30, 13 fake
confirmations removed across the variants against 14
genuine — but seeds 31-60 remove 22 fakes against 4
genuine, because the moved-away fake reads `moved` on 13
of those 30 walks against 7 in sample. Over all 60 seeds
and five variants it removes 35 of 138 drifting-bias
confirmations at a cost of 18 of 399 genuine; on the
canonical loop alone, 21 to 17 fakes against 76 to 74
genuine of 120. The coverage cells of v0.109.0 move the
same way and no further: at stride 4 and on three loops
the genuine cells each lose at most one confirmation of 30
(charge 0.36: 25 to 24; charge 0.60 three-loop: 28 to 27)
and the three-loop drifting-bias cell falls 9 to 7. The
price is real and pinned: seed 5 of
the charge-0.36 drain reads `moved` at a mean of -4.96 dB
with 2.67 dB predicted, and now lands inconclusive. That
is the right side to err on — a lost confirmation says
walk it again, a fake one says replace a beacon that was
only moved — but the 40 moved-away fakes that remain do
not read `moved`, so the procedural guidance stands: a
confirmation from a ward whose beacon may have moved is
still no confirmation at all.

The other two gates punish the genuine cell harder than
the fake, for reasons that are structural rather than
threshold-shaped. A dying battery is noisier than a step:
on the mean-leg walks of seeds 1-30 the residual std
medians 5.5 dB (charge 0.60) and 6.5 dB (charge 0.36)
against the fake's 4.8, so any spread cap tight enough to
matter cuts the genuine confirmations to near their
sag-verdict floor (canonical charge 0.36: 50 to 27 of 60
at a 4 dB cap) — the dropping-the-mean-leg trade of
v0.110.0, arrived at through the spread. The revisit delta
is mostly absent where it would be needed: it is None on
48 of the 86 genuine mean-leg walks of seeds 1-30 (the
short window matches fewer than five revisit pairs at the
estimated positions), so requiring a delta of -0.5 dB or
deeper costs 137 genuine confirmations across the variants
to remove 99 fakes, while letting a missing delta pass
leaves the canonical fake cell nearly standing (21 to 19
of 60; seed 18's fake reads `healthy` at std 3.50 dB with
no delta and passes every gate measured except the strict
revisit one). Neither ships.

The limits are the same shape as every version of this
evidence. The gate reads the verdict, not the geometry: a
beacon displaced by less, or in a direction the verdict
reads as `noisy` or `uncertain`, still corroborates
through the mean, which is most of the remaining fake
cell. And a genuine drain in a ward where the beacon was
also knocked will now stall at inconclusive until someone
checks the position — which is the honest answer there,
since the re-walk cannot separate the two, but it is a
stall all the same. What is left is the same procedural
core: same loop, comparable device, position checked
before a confirmation is acted on, and a refutation that
needs none of it.

## The residual-vs-distance gate: most of the moved-away fake falls

The v0.111.0 moved-verdict gate left 40 of 60 moved-away
drifting-bias fakes standing — the ones whose re-walk
verdict is `uncertain`, `noisy` or `healthy` rather than
`moved`. This version measured the evidence underneath
that verdict: the correlation, over the re-walk's long
history, between the residual and the device's distance
from the beacon's calibrated position, now carried on
every classification as `residual_distance_correlation`.
A beacon displaced away from the ward reads weakest near
its calibrated corner and recovers with distance, so its
residual climbs with distance; a draining battery loses
the same dB at every distance, so its residual has no
distance pattern of its own. One gate ships: a re-walk
whose correlation reaches 0.6 — distance explaining at
least a third of the residual variance — no longer
corroborates through the mean leg, and lands inconclusive
with the distance pattern named in the reason. The
sag-verdict leg and refutation are untouched, a
classification carrying no correlation (written before
this version, or too short a history to measure one)
passes exactly as before, and the gate only ever turns a
confirmation inconclusive, never the reverse, so zero
new fakes by construction.

Measured behaviour (v0.112.0; confirmed of 60, seeds
1-60, two-loop dense re-walks; genuine is both charges
combined, of 120):

| re-walk | genuine | drifting-bias fake |
|---|---|---|
| canonical | 74 to 73 | 17 to 16 |
| loop offset away | 96 to 96 | 28 to 23 |
| path jitter | 80 to 80 | 16 to 13 |
| 4 dB device noise | 22 to 21 | 2 to 2 |
| D moved away | 109 to 106 | 40 to 14 |
| D moved toward | 8 to 8 | 0 to 0 |

Across the variants the gate removes 35 of 103 fake
confirmations at a cost of 5 of 389 genuine, and it
holds out of sample: on seeds 31-60 it removes 13 fakes
against 3 genuine (in sample, 22 against 2). The
correlation is not zero on a genuine drain — the
reference geometry writes a position pattern into every
residual, the same pattern the detrended spread exists
to remove, so genuine mean-leg walks median 0.36 and a
sign test or a low threshold would punish them first —
but the fakes median 0.60, and at 0.6 the trade is
heavily one-sided. The price is real and pinned: seed 49
of the charge-0.36 drain on the canonical loop reads
`noisy` at a mean of -2.87 dB with correlation 0.61, and
now lands inconclusive. That is the right side to err
on, for the same reason as the moved gate — a lost
confirmation says walk it again — and three of the five
genuine confirmations lost are themselves moved-away
walks, where inconclusive is the honest answer anyway.

The neighbouring statistics were measured and rejected.
The short window's correlation separates worse (at 0.55
it removes 57 of 70 fake mean-leg confirmations but
loses 51 of 150 genuine, because the window is where the
reference pattern is strongest), and so do the slope in
dB per metre (0.4 dB/m: 35 fakes, 43 genuine), the
near-minus-far quartile difference (-6 dB: 37 fakes, 48
genuine) and the plane fit's R^2 over the long history
(0.25: 57 fakes, 43 genuine) — the long history's plain
distance correlation is the only one whose genuine cost
stays in single figures. That is the opposite of the
v0.69.0 finding, where residual-vs-distance correlation
was measured and rejected as the moved discriminator:
there the beacon had moved toward the ward interior and
read louder almost everywhere, so the correlation was
near zero and the pattern was a localised dip. Here the
displacement is away from the ward, the residual is a
recovery with distance, and the correlation is exactly
the shape of it — direction decides which statistic
sees the move, as it decided the confirmation itself in
v0.110.0.

The limits are the same shape as every version of this
evidence. Fourteen moved-away fakes remain, seed 3 at
correlation 0.59 just under the gate, and the canonical
fake cell barely moves (17 to 16): a step on the
calibrated spot has no distance pattern to gate on, seed
18 confirming at correlation 0.46, so this gate is for
the displaced beacon, not the step. And a genuine drain
in a ward where the beacon was also knocked will stall
at inconclusive until someone checks the position. The
procedural core stands, narrowed but not retired: same
loop, comparable device, position checked before a
confirmation is acted on — and a refutation that needs
none of it.

## The third loop is read for everyone, or not at all

The v0.109.0 coverage notes ended with procedural guidance:
spend a third loop only on an inconclusive verdict from a
beacon still alive enough to be heard. This version measured
that protocol against its alternative — walk three loops and
read the outcome there for everyone, confirmations included —
over dense re-walks, seeds 1-60, on the canonical loop and
the offset-away, jitter and moved-away variants of v0.110.0,
with the v0.111.0 moved gate and the v0.112.0 distance gate
in place. The three-loop walk is the two-loop walk continued
(same seed, same first eighty steps), so every transition is
the third loop's doing. No classifier code moved; what ships
is the measured protocol, and it reverses the v0.109.0
guidance.

Measured behaviour (v0.113.0; confirmed of 60, seeds 1-60,
dense re-walks; genuine is both charges combined, of 120):

| re-walk | genuine, 2 loops | extend inconclusive only | read at 3 | fake, 2 loops | extend only | read at 3 |
|---|---|---|---|---|---|---|
| canonical | 73 | 105 | 101 | 16 | 24 | 12 |
| loop offset away | 96 | 115 | 110 | 23 | 38 | 23 |
| path jitter | 80 | 110 | 106 | 14 | 26 | 15 |
| D moved away | 106 | 115 | 114 | 14 | 26 | 17 |

Extending only the inconclusive re-walks is a one-way
ratchet: it keeps every two-loop confirmation and adds the
inconclusive walks the third loop turns, so across the four
variants genuine confirmations rise from 355 of 480 to 445
and drifting-bias fakes from 67 of 240 to 114. Reading
everyone at three loops takes genuine to 431 and leaves
fakes at 67, exactly the two-loop tally. The third loop
newly confirms 47 inconclusive fakes — it grows the lie's
evidence exactly as v0.109.0 measured — and just as many
two-loop fake confirmations fall back to inconclusive on
the longer history; only the read-everyone protocol collects
both halves. On the canonical loop the asymmetry is sharpest
per walk: 12 of the 16 fake confirmations fall back (seed 5
reads `battery-sag` at two loops, `healthy` at three,
inconclusive despite predicting 3.73 dB), against 4 of 73
genuine, and it holds in both seed halves (fakes read at
three: 5 and 7 of 30, against 13 and 11 extend-only).

The telemetry leg is not what separates them: its median
prediction grows for both cells (genuine at charge 0.60,
2.02 to 3.51 dB; drifting bias, 1.92 to 3.84), because a
bias that keeps drifting keeps predicting. The RSSI
corroboration is: the genuine re-walk's own `battery-sag`
verdicts go from 20 of 60 to 47, while the fake's stay at
10 and its `healthy` verdicts go from 33 to 42. A step stops
corroborating on a longer history; a drain starts. That is
also why the fallbacks are not a threshold artifact — the
fake confirmations that survive at three loops are a
different set from the ones that confirmed at two (4 of 12
canonical), so a two-loop confirmation is provisional
evidence about a walk that has not finished, not a verdict
to bank.

The limits are the same shape as every version of this
evidence. Reading at three is not free: everyone walks the
third loop, including the walks two loops already decided,
where extend-only walks it on the inconclusive share alone
(canonical genuine at charge 0.60, 35 of 60; the fake cell,
44 of 60 — and the walker does not know which cell they are
in). It costs genuine confirmations, 14 of 445 across the
variants against the ratchet, seed 1 at charge 0.60 among
them. And it does nothing where the earlier versions said
nothing helps: the charge-0.36 drain is dark inside the
second loop and gains almost nothing under either protocol
(canonical 48 of 60 to 50 extend-only, 49 read at three),
the stopped bias refutes 59 of 60 at two loops and 60 at
three with none confirmed either way, and the saturating
-0.65 bias confirms 0 of 60 under both, its reports stopping
inside the first loop however long the walk runs. The
guidance the measurement supports replaces v0.109.0's: if a
third loop is worth walking, walk it before reading the
outcome at all — a confirmation read at two loops and never
re-read is the ratchet's, fakes included — and a refutation
still needs none of it.

## Not spread enough to be dying: the peer-excess gate

The moved gate (v0.111.0) and the distance gate (v0.112.0)
both read the mean-residual leg. A drifting-bias fake whose
re-walk reads `battery-sag` itself corroborated through the
sag-verdict leg untouched — 33 of the 69 fake confirmations
across the measured variants, including the seed 5 fake the
third-loop ratchet kept. This version measured a statistic
neither leg had: the beacon's detrended residual spread
against its peers on the same walk, now carried on every
classification as `peer_excess_spread_db` — the quadrature
excess over the peer beacons' median detrended spread,
sqrt(max(0, own^2 − peer_median^2)). A dying radio is a
noisy radio, so a drain carries spread its peers do not; a
step adds no noise, so its spread is only the geometry
pattern the reference writes into every residual. The peers
measure that walk's own floor — this device, this path,
this day — so the excess cancels what an absolute spread
floor cannot. One gate ships: corroboration through either
leg needs a peer excess of at least 3.0 dB, and a quieter
re-walk lands inconclusive with the peers named in the
reason. Refutation is untouched, a classification carrying
no peer excess (written before this version, or no peer
heard on the floor) passes exactly as before, and the gate
only ever turns a confirmation inconclusive, never the
reverse, so zero new fakes by construction.

Measured behaviour (v0.114.0; confirmed of 60, seeds 1-60,
two-loop dense re-walks; genuine is both charges combined,
of 120):

| re-walk | genuine | drifting-bias fake |
|---|---|---|
| canonical | 73 to 69 | 16 to 6 |
| loop offset away | 96 to 90 | 23 to 5 |
| path jitter | 80 to 76 | 14 to 5 |
| 4 dB device noise | 21 to 21 | 2 to 2 |
| D moved away | 106 to 98 | 14 to 5 |

Across the variants the gate removes 46 of 69 fake
confirmations at a cost of 22 of 376 genuine, and it holds
out of sample: on seeds 31-60 it removes 26 fakes against
14 genuine (in sample, 20 against 8). The sag-verdict leg
alone falls 33 to 8 — the leg no earlier gate could reach.
The genuine confirmations' peer excess medians 4.65 dB
against the fakes' 2.75, and on the noisy-device variant
the gate removes nothing and costs nothing, because the
peer floor rises with the device: that is the point of
measuring the floor instead of assuming it, and it is why
this is not the spread cap v0.111.0 rejected read backwards
by accident — that cap asked whether the beacon was too
spread to trust and punished the genuine cell, which is
noisier than the fake; this floor asks whether it is
spread enough to be dying, relative to the walk it was
measured on. The price is real and pinned: seed 33 of the
charge-0.60 drain on the canonical loop reads
`battery-sag` predicting 1.95 dB with a peer excess of
0.0 dB — its spread does not exceed its peers' at all —
and now lands inconclusive. That is the right side to err
on, for the same reason as the earlier gates: a lost
confirmation says walk it again, a fake one says replace a
beacon that only stepped.

The neighbouring forms were measured and rejected. At
2.5 dB the gate removes 23 fakes for 6 genuine and at
3.5 dB 54 for 48, so 3.0 is where the trade bends (and
the scale the battery model's maximum extra noise lives
on). The beacon's own detrended spread floored at 3.5 dB
removes 50 fakes but costs 30 genuine, because it cannot
tell a noisy device from a dying beacon; the spread ratio
at 2.5 removes 37 fakes for 54 genuine; the plain
difference at 2.0 dB removes 45 for 27. The quadrature
excess is the only form whose genuine cost stays near
twenty, because noise adds in quadrature and the peers
subtract the walk, not a constant.

The limits are the same shape as every version of this
evidence. Six canonical fakes remain, seed 7 at a peer
excess of 3.99 dB — some steps' corner patterns spread
well past their peers — and the moved-away seed 13 fake
still confirms through the sag leg at 3.06 dB, just over
the gate, its distance correlation 0.80 unreachable by a
mean-leg gate. A genuine drain whose radio stays quiet, or
whose peers are themselves noisy, will stall at
inconclusive until someone checks the beacon. The
procedural core stands, narrowed again but not retired:
same loop, comparable device, position checked before a
confirmation is acted on — and a refutation that needs
none of it.

## The excess does not grow: peer growth across the third loop

The peer gate (v0.114.0) cost 22 of 376 genuine
confirmations, and the obvious follow-up was growth: a
dying radio gets noisier as its charge falls, so its
peer excess should grow into a third loop while a step's
stays flat. This version measured that — two loops
against three on the same walks, seeds 1-60, the
canonical, offset-away, jitter, noise-4 and moved-away
variants, genuine drains at charge 0.60 and 0.36 and the
drifting-bias fake, all under the peer gate. No
classifier code moved; both growth ideas are measured
and rejected, and the tests pin the measurement.

The excess does not grow. The genuine median goes
4.81 dB at two loops to 4.63 at three (median change
-0.15 dB; only 206 of 600 walks grow) and the fake's
2.63 to 2.23 (median change -0.26; 114 of 300 grow).
Split by charge: the early drain barely grows (median
change +0.05 dB) and the late drain shrinks (-0.19),
because it is dark inside the second loop and only its
peers keep walking, so the floor moves under a frozen
spread. A growth gate is backwards — requiring any
growth on a three-loop confirmation removes 281 of 445
genuine confirmations against 11 of 27 fakes, and even
tolerating a 1 dB fall removes 61 genuine for 4 fakes.
The level separates; the change does not. Seed 5's fake
grows 0.92 to 3.89 dB, past the gate, and stays
inconclusive only because its re-walk reads healthy;
seed 1's genuine drain grows 3.56 to 3.85 and falls
back to inconclusive anyway.

What the third loop does under the peer gate is the
v0.113.0 protocol result, sharpened (confirmed; genuine
is both charges combined, of 600 across the variants,
the fake of 300):

| protocol | genuine | drifting-bias fake |
|---|---|---|
| read at two loops | 354 | 23 |
| read at three loops | 445 | 27 |
| extend only inconclusive | 469 | 47 |

Extending only the inconclusive walks still ratchets:
20 of the 23 two-loop fake confirmations fall back when
re-read at three, and only the read-everyone protocol
collects that. On the canonical loop alone the fake
cell reads 6 of 60 at two loops, 6 read at three and
11 extend-only, against genuine 69, 99 and 103 of 120.

The gate's own cost is partly recoverable by time, not
by growth as a statistic. Of the walks the peer gate
alone blocked at two loops — 22 genuine, 46 fake —
reading at three confirms 9 genuine and 6 fakes. All 9
genuine rescues are early drains (9 of the 10
peer-blocked charge-0.60 walks, excess growing a median
1.79 dB as the charge falls into the noisy band; seed
33, the gate's pinned price at an excess of 0.0 dB,
confirms at three at 4.48 dB), and none of the 12
peer-blocked late drains is rescued, because a dark
beacon's excess cannot grow (seed 33 at charge 0.36:
2.63 dB at two loops, 2.63 at three, inconclusive
both). Lowering the three-loop peer threshold to 2.5 dB
for peer-blocked walks would rescue 14 genuine against
the same 6 fakes on these seeds, but that is a
threshold fitted on the measurement itself and a new
confirmation path, breaking the zero-new-fakes
construction every gate since v0.111.0 has kept; it is
recorded and not shipped. The guidance stands as
v0.113.0 left it, narrowed once more: if a third loop
is worth walking, walk it before reading the outcome
at all — a peer-blocked early drain is the walk most
likely to turn, a peer-blocked late drain will not, so
check the beacon instead — and a refutation still needs
none of it.

## The 2.5 dB rescue was the seeds: peer rescue out of sample

v0.115.0 left one tempting number unshipped: on seeds
1-60, lowering the three-loop peer-excess threshold to
2.5 dB for walks the 3.0 dB gate alone blocked at two
loops would have rescued 14 genuine confirmations
against the same 6 fakes the standard read-at-three
rescued — five extra genuine, no extra fakes. It was
recorded and not shipped because the threshold was
fitted on the measurement itself. This version ran the
identical measurement on fresh seeds 61-120 — canonical,
offset-away, jitter, noise-4 and moved-away variants,
genuine drains at charge 0.60 and 0.36 and the
drifting-bias fake, two loops against three on the same
walks. The in-sample counts replicate exactly under
this harness (blocked 22 genuine / 46 fake, standard
rescue 9 / 6, 2.5 dB rescue 14 / 6), so the fresh
numbers are the same measurement, not a new one. No
classifier code moved; the rescue is measured and
rejected.

Out of sample the trade inverts (peer-blocked at two
loops, then confirmed at three; genuine is both charges
combined):

| seeds | blocked genuine / fake | standard rescue | 2.5 dB rescue |
|---|---|---|---|
| 1-60 (in sample) | 22 / 46 | 9 / 6 | 14 / 6 |
| 61-120 (fresh) | 22 / 49 | 13 / 3 | 14 / 9 |

The lower threshold buys one extra genuine confirmation
with six extra fakes. As a policy on the whole
read-at-three cell it moves genuine 453 to 454 of 600
and fakes 28 to 34 of 300. The five extra genuine
rescues in sample were the threshold fitting the seeds:
four of the five were late drains whose excess sat
frozen in the 2.5-3.0 dB band because the beacon was
already dark, and out of sample that band holds one
such genuine walk — seed 110 at charge 0.36, excess
2.72 dB at two loops and 2.63 at three, telemetry
prediction unchanged — against six fakes whose excess
grew into it, seed 65 with D moved away (2.51 to
2.92 dB) and seed 68 on the offset-away loop (2.12 to
2.57 dB) among them, indistinguishable from the
genuine rescue by every number the gate reads. Split
by charge, the standard rescue is again all early
drains (13 of 14 peer-blocked charge-0.60 walks, seed
61 among them at an excess growing 2.00 to 4.05 dB;
0 of 8 charge-0.36), and the 2.5 dB band adds nothing
there at all — its one genuine rescue is the dark late
drain.

Across both seed ranges the picture is the same:
blocked 44 genuine / 95 fake, standard rescue 22 / 9,
2.5 dB rescue 28 / 15 — six extra genuine for six
extra fakes, a trade no confirmation gate in this
series has ever taken, and one that breaks the
zero-new-fakes construction besides. The 3.0 dB gate
stands at both lengths, and v0.115.0's guidance stands
with it: if a third loop is worth walking, walk it
before reading the outcome at all — a peer-blocked
early drain is the walk most likely to turn, a
peer-blocked late drain is dark already and no
threshold rescues it, so check the beacon instead —
and a refutation still needs none of it.

## Rearranging four beacons: the worst-point objective needs refinement

The placement advisor has carried an honest embarrassment since
v0.14.0: its greedy pass optimises the mean 95% ellipse
semi-major axis, so the four-beacon layout it advises for the
default 20 x 12 m ward averages 4.30 m but leaves a worst
point of 11.16 m — over the layout validator's 10 m limit, so
the advised layout validates `thin` against the project's own
check, and the README's advice was to add beacons instead of
rearranging four. This version measures whether rearranging
four can work, with two knobs on `advise_placement`:
`objective="worst"` ranks each greedy addition by the worst
test point's axis (the mean as tiebreak) instead of the mean,
and `refine=True` follows the greedy pass with single-beacon
relocations — each beacon tries every unused candidate spot,
keeping any move that improves the objective, until no single
move does. `PlacementAdvice` now carries `objective` and
`refined`, so a consumer can tell which layout it got. The
default call is unchanged, layout and score identical.

Measured behaviour (v0.117.0; default 20 x 12 m ward, 2 m
candidate grid, 1 m test grid at 0.5 m margin, 2 dB RSSI
noise):

| layout | mean | worst | validates |
|---|---|---|---|
| four corners | 6.30 m | 8.33 m | ok |
| 4 greedy, mean (default) | 4.30 m | 11.16 m | thin |
| 4 greedy, worst | 4.40 m | 10.68 m | thin |
| 4 worst + refine | 4.88 m | 8.82 m | ok |
| 4 mean + refine | 3.70 m | 15.41 m | thin |
| 6 greedy, mean | 2.78 m | 7.20 m | ok |
| 6 greedy, worst | 3.32 m | 7.15 m | ok |
| 6 worst + refine | 2.95 m | 3.84 m | ok |

The objective alone does not fix four beacons: it improves
the worst point by 0.48 m for 0.10 m of mean and still
validates thin, because the greedy pass places its first two
beacons by spread — centre, then farthest from it — and never
moves a placed beacon, so re-ranking the additions only
chooses which thin corner to leave. The relocation pass is
what rearranges: worst + refine moves two of the four beacons
and lands at (5, 9), (19, 11), (5, 11), (13, 1), worst point
8.82 m, validating ok with a mean still 1.41 m better than
the corners — though the corners keep the better worst point
(8.33 m), so a ward that cares only about its thinnest corner
should still mount in the corners, and a ward that cares
about both now has a four-beacon option that was not there
before. The same pass under the mean objective is the
cautionary tale: it improves the mean to 3.70 m by abandoning
the worst point to 15.41 m, worse than the greedy layout it
started from — refine the objective you actually care about.
At six beacons the objective alone is nearly free of effect
(worst 7.20 to 7.15 m for 0.53 m of mean, since the greedy
mean layout is already even), while worst + refine halves
the worst point to 3.84 m at a 2.95 m mean. The cost is
runtime: the relocation scans score every candidate spot for
every beacon per pass, about 1.7 s for four beacons and 16 s
for six on this machine against under a second greedy, which
is why refinement is opt-in and the default stays greedy.
The limits are the advisor's usual ones: the ellipse is the
log-distance model's, the candidate grid is 2 m, and the
refinement is a local search — no single move improves the
result, which is not a promise that no layout beats it.
