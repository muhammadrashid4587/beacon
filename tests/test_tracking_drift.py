"""Tests for drift flags on the live track (beacon 0.33.0).

``LiveTracker`` takes an optional ``DriftMonitor`` and feeds it each
located step's fresh readings together with a consensus reference
position — the position the other beacons agree on, with the most
disagreeing beacon left out — so the position carries the beacons
currently alarming plus a plain-language alert per alarming beacon.

The reference is the track's own estimate with its worst beacon
excluded, not ground truth, and the tests assert the measured
consequences of that, including the ones that are limits rather
than features: a beacon reading too loud alarms on the right
beacon at close to its full offset, a beacon reading too quiet
alarms on the right beacon too — the consensus reference is what
repairs the old miss, where the dragged estimate blamed a healthy
beacon instead — and a drift under the alarm threshold is missed
entirely.
"""

import io
import json
import random
import unittest
from contextlib import redirect_stderr

from beacon import (Beacon, DriftAlarm, DriftMonitor, LiveTracker,
                    PositioningEngine, drift_alerts)
from beacon.simulate import (rectangular_walk, simulate_multifloor_walk,
                             simulate_walk, two_floor_walk)
from beacon.sweep import build_steps
from beacon.tracking import format_output, main

# Four corner beacons in a 20 x 12 m ward, matching the CLI defaults.
BEACONS = [
    Beacon("A", 0.0, 0.0),
    Beacon("B", 20.0, 0.0),
    Beacon("C", 20.0, 12.0),
    Beacon("D", 0.0, 12.0),
]


def _walk(seed=7, modify=None):
    steps = simulate_walk(rectangular_walk(20.0, 12.0, 10), BEACONS,
                          noise_db=2.0, seed=seed)
    if modify is not None:
        for step in steps:
            modify(step)
    return steps


def _run(steps, monitor=None):
    """Feed a walk through a tracker with a monitor, return both."""
    monitor = monitor if monitor is not None else DriftMonitor(BEACONS)
    tracker = LiveTracker(PositioningEngine(BEACONS),
                          drift_monitor=monitor)
    positions = [tracker.feed(step["rssi"], float(i))
                 for i, step in enumerate(steps)]
    return tracker, positions


class DriftAlertsTest(unittest.TestCase):
    def test_alert_wording(self):
        self.assertEqual(
            drift_alerts((DriftAlarm("A", 8.53, 20),)),
            ("A: RSSI +8.5 dB off calibration",))
        self.assertEqual(
            drift_alerts((DriftAlarm("C", -6.93, 20),)),
            ("C: RSSI -6.9 dB off calibration",))
        self.assertEqual(drift_alerts(()), ())

    def test_alarm_is_json_friendly(self):
        alarm = DriftAlarm("A", 8.53, 20)
        self.assertEqual(alarm.to_dict(), {
            "id": "A", "mean_residual_db": 8.53, "samples": 20})


class LiveTrackerDriftTest(unittest.TestCase):
    def test_no_monitor_means_no_drift_fields(self):
        tracker = LiveTracker(PositioningEngine(BEACONS))
        live = tracker.feed(_walk()[0]["rssi"], 0.0)
        self.assertEqual(live.drift_alarms, ())
        self.assertEqual(live.drift_alerts, ())
        self.assertEqual(tracker.drift_alarms, ())
        self.assertEqual(tracker.drift_alerts, ())
        self.assertEqual(tracker.drift_classifications(), ())
        self.assertIsNone(tracker.drift_monitor)
        # The fields are still in the JSON form, empty.
        self.assertEqual(live.to_dict()["drift_alarms"], [])
        self.assertEqual(live.to_dict()["drift_alerts"], [])

    def test_healthy_walk_raises_no_drift_alarm(self):
        for seed in (1, 2, 3, 7, 11):
            tracker, positions = _run(_walk(seed))
            self.assertEqual(tracker.drift_alarms, (),
                             f"seed {seed} alarmed on a healthy walk")
            for position in positions:
                if position is not None:
                    self.assertEqual(position.drift_alarms, ())

    def test_loud_beacon_alarms_on_the_right_beacon(self):
        # A reads 12 dB too loud: the consensus reference leaves
        # A out of the fit, so its residual is not attenuated by
        # the pull on the estimate the way it was against the live
        # position — it reads near the full +12 dB, and only A
        # alarms. Seeds 1, 3, 7 read +14.1, +12.7 and +13.2 dB:
        # the fit the reference comes from is a raw three-beacon
        # fit, so its own position error moves the mean a little
        # past the offset on some seeds.
        for seed in (1, 3, 7):
            tracker, positions = _run(_walk(
                seed, lambda s: s["rssi"].__setitem__(
                    "A", s["rssi"]["A"] + 12.0)))
            alarms = tracker.drift_alarms
            self.assertEqual([a.id for a in alarms], ["A"],
                             f"seed {seed}")
            self.assertGreater(alarms[0].mean_residual_db, 12.0)
            self.assertLess(alarms[0].mean_residual_db, 15.0)
            self.assertEqual(alarms[0].samples, 20)
            last = positions[-1]
            self.assertEqual(last.drift_alarms, alarms)
            self.assertEqual(len(last.drift_alerts), 1)
            self.assertTrue(
                last.drift_alerts[0].startswith("A: RSSI +"))
            self.assertIn("off calibration", last.drift_alerts[0])
            # The alarm is JSON-friendly, for the stream output.
            json.dumps(last.to_dict())
            self.assertEqual(
                last.to_dict()["drift_alarms"][0]["id"], "A")
            # The tracker exposes the same alarms without a
            # position in hand.
            self.assertEqual(tracker.drift_alarms, last.drift_alarms)
            self.assertEqual(tracker.drift_alerts, last.drift_alerts)

    def test_loud_beacon_below_threshold_is_missed(self):
        # A reads 2 dB too loud — a real drift, but under the 5 dB
        # alarm threshold, so nothing alarms on these seeds. The
        # consensus reference no longer attenuates the residual,
        # so the miss is the threshold itself now, not the drag:
        # the rolling mean reads +1.0 to +4.7 dB across seeds 1,
        # 3, 7, 11 and 13, all under the threshold — though on
        # 100-seed sweeps the noise pushes it over on 2 seeds in
        # each sample, so the miss is a near-threshold one, not
        # a clean one.
        for seed in (1, 3, 7, 11, 13):
            tracker, _ = _run(_walk(
                seed, lambda s: s["rssi"].__setitem__(
                    "A", s["rssi"]["A"] + 2.0)))
            self.assertEqual(tracker.drift_alarms, (),
                             f"seed {seed}")

    def test_loud_beacon_just_above_threshold_alarms(self):
        # A reads 6 dB too loud — just past the 5 dB threshold —
        # and alarms on A on every seed: the consensus reference
        # reads the offset at close to full size (seeds 1, 3, 7
        # read +8.1, +6.7 and +7.2 dB), where the old
        # self-referenced monitor attenuated it under the
        # threshold and missed it entirely.
        for seed in (1, 3, 7):
            tracker, _ = _run(_walk(
                seed, lambda s: s["rssi"].__setitem__(
                    "A", s["rssi"]["A"] + 6.0)))
            alarms = tracker.drift_alarms
            self.assertEqual([a.id for a in alarms], ["A"],
                             f"seed {seed}")
            self.assertGreater(alarms[0].mean_residual_db, 5.0)
            self.assertLess(alarms[0].mean_residual_db, 9.0)

    def test_quiet_beacon_alarms_on_the_right_beacon(self):
        # C reads 8 dB too quiet — the battery-sag direction.
        # The consensus reference leaves the disagreeing beacon
        # out of the fit, so the estimate is no longer dragged
        # towards it and the monitor alarms on C itself, not on a
        # healthy beacon: the old miss, where the same walk
        # alarmed on D. Seeds 1, 3, 7 read -8.1, -7.5 and -6.9 dB
        # on C, which the classifier calls uncertain — a steady
        # offset, not a sag — while the other three stay healthy.
        for seed in (1, 3, 7):
            tracker, _ = _run(_walk(
                seed, lambda s: s["rssi"].__setitem__(
                    "C", s["rssi"]["C"] - 8.0)))
            alarms = tracker.drift_alarms
            self.assertEqual([a.id for a in alarms], ["C"],
                             f"seed {seed}")
            self.assertLess(alarms[0].mean_residual_db, -5.0)
            self.assertGreater(alarms[0].mean_residual_db, -9.0)
            verdicts = {c.id: c.verdict
                        for c in tracker.drift_classifications()}
            self.assertEqual(verdicts, {
                "A": "healthy", "B": "healthy",
                "C": "uncertain", "D": "healthy"})

    def test_quiet_beacon_sweep_alarms_on_the_right_beacon(self):
        # D reads 8 dB too quiet on 100-seed sweeps, in-sample
        # and out of sample: the alarm lands on D on 87 and 88
        # seeds, and on no other beacon on any seed. The seeds
        # that miss read D healthy or uncertain — a quiet beacon
        # whose residual sits near the threshold on that noise
        # draw — never a wrong-beacon alarm.
        for seeds in (range(1, 101), range(101, 201)):
            end = {beacon_id: 0 for beacon_id in "ABCD"}
            for seed in seeds:
                tracker, _ = _run(_walk(
                    seed, lambda s: s["rssi"].__setitem__(
                        "D", s["rssi"]["D"] - 8.0)))
                for alarm in tracker.drift_alarms:
                    end[alarm.id] += 1
            self.assertGreaterEqual(end["D"], 80,
                                    f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual({b: n for b, n in end.items()
                              if b != "D" and n},
                             {}, f"seeds {seeds.start}-{seeds.stop - 1}")

    def test_monitor_held_back_until_the_tally_settles(self):
        # D reads 8 dB too quiet, seed 7: the tally needs 15
        # scored steps before it settles, so the first fourteen
        # positions carry no drift data at all — the monitor has
        # not been fed, its classifications read zero samples —
        # and the alarm lands on D at the flush, frame 14, not
        # on A at frame 4 while the pick is still flipping.
        steps = _walk(7, lambda s: s["rssi"].__setitem__(
            "D", s["rssi"]["D"] - 8.0))
        monitor = DriftMonitor(BEACONS)
        tracker = LiveTracker(PositioningEngine(BEACONS),
                              drift_monitor=monitor)
        for i, step in enumerate(steps[:14]):
            position = tracker.feed(step["rssi"], float(i))
            self.assertEqual(position.drift_alarms, ())
            self.assertIsNone(monitor.status("D"))
        self.assertEqual(
            [c.samples for c in tracker.drift_classifications()],
            [0, 0, 0, 0])
        position = tracker.feed(steps[14]["rssi"], 14.0)
        self.assertEqual([a.id for a in position.drift_alarms], ["D"])
        self.assertEqual([a.id for a in tracker.drift_alarms], ["D"])

    def test_no_wrong_beacon_alarm_frame_on_a_quiet_walk(self):
        # D reads 8 dB too quiet on 100-seed sweeps, in-sample
        # and out of sample: no other beacon alarms on any frame
        # of any seed — the early-frame A flicker is gone, since
        # the monitor is only fed once the tally settles and the
        # held steps flush against the settled reference — and
        # the first D alarm is frame 14 on every seed, the flush
        # frame, where the monitor already holds 15 readings.
        for seeds in (range(1, 101), range(101, 201)):
            wrong = 0
            for seed in seeds:
                _, positions = _run(_walk(
                    seed, lambda s: s["rssi"].__setitem__(
                        "D", s["rssi"]["D"] - 8.0)))
                for position in positions:
                    if position is None:
                        continue
                    for alarm in position.drift_alarms:
                        if alarm.id != "D":
                            wrong += 1
                d_frames = [i for i, position in enumerate(positions)
                            if position is not None
                            and any(a.id == "D"
                                    for a in position.drift_alarms)]
                self.assertEqual(d_frames[0], 14, f"seed {seed}")
            self.assertEqual(wrong, 0,
                             f"seeds {seeds.start}-{seeds.stop - 1}")

    def test_steady_offset_fake_sag_tallies(self):
        # A steady -8 dB offset is a level, not a decline — but
        # the consensus reference's own position error varies
        # along the walk, so the fed history can still read as a
        # fall. Feeding the whole walk against one settled
        # reference keeps that misread small: across all four
        # beacons the offset reads battery-sag on 21 of 100
        # seeds in-sample (22 out of sample), against 90 before
        # the settle-and-flush, with the end alarms unchanged.
        # The window restart (v0.86.0) leaves the sag tallies
        # exactly where they were — the long history keeps the
        # decline evidence, so a restart costs no sag call — and
        # repairs the end alarms on the B and C walks: B alarms
        # on 100 of 100 seeds in both samples, with no
        # wrong-beacon end alarm (was 95 with C on 4, 96 with C
        # on 1), and C on 97 and 96 (was 93 and 94), because a
        # decisive flip to the offset beacon restarts the window
        # the wrong pick had been feeding.
        #
        # The long-history restart (v0.87.0) does move the sag
        # tallies, and the longer-history guard with it: the
        # fallback and long-history sag routes now need a history
        # longer than the window, so a fresh restart leaves them
        # silent until the post-change history grows past it —
        # which also silences fallback-route fake sags that read
        # a step the exclusion writes into a short history. The
        # tallies fall across the board (A 3/2 to 1/0, B 15/14
        # to 9/7, C 2/6 to 1/6, D 1/0 unchanged) — the restart
        # itself would have pushed C's fake sag up (2 to 8
        # in-sample, 6 to 17 out of sample, its drop -4 to
        # -8.6 dB across 13 to 18 readings) and the guard is
        # what holds it down. The end alarms do not move: the
        # alarm reads the mean, which neither the restart nor
        # the guard touches.
        #
        # The decisive re-test (v0.88.0) moves two cells: B's
        # fake sag falls again (9 to 7 in-sample, 7 to 6 out of
        # sample) — a non-decisive flip to the offset beacon
        # that turns decisive a few steps later now restarts the
        # history too, instead of leaving the step in it — and
        # C's end alarm rises (97 to 99 in-sample, 96 to 100
        # out of sample), because the same late restart clears
        # the window the wrong pick had been feeding. The other
        # tallies stand: the guard still holds C's fake sag at
        # 1 (6), and the A and D walks do not move at all.
        expected = {
            "A": ({"A": 97}, {"A": 98}, 1, 0),
            "B": ({"B": 100}, {"B": 100}, 7, 6),
            "C": ({"C": 99}, {"C": 100}, 1, 6),
            "D": ({"D": 87}, {"D": 88}, 1, 0),
        }
        for target, (end_in, end_out, sag_in, sag_out) in (
                (t, expected[t]) for t in "ABCD"):
            for seeds, end, sag in (
                    (range(1, 101), end_in, sag_in),
                    (range(101, 201), end_out, sag_out)):
                alarms: dict[str, int] = {}
                sags = 0
                for seed in seeds:
                    tracker, _ = _run(_walk(
                        seed, lambda s, t=target: s["rssi"].__setitem__(
                            t, s["rssi"][t] - 8.0)))
                    for alarm in tracker.drift_alarms:
                        alarms[alarm.id] = alarms.get(alarm.id, 0) + 1
                    for c in tracker.drift_classifications():
                        if c.id == target and c.verdict == "battery-sag":
                            sags += 1
                self.assertEqual(alarms, end,
                                 f"{target} seeds "
                                 f"{seeds.start}-{seeds.stop - 1}")
                self.assertEqual(sags, sag,
                                 f"{target} seeds "
                                 f"{seeds.start}-{seeds.stop - 1}")

    def test_live_track_verdicts_pin_noisy_gate_repair(self):
        # The noisy gate reads the detrended spread — the residual
        # after removing its position pattern — so the consensus
        # reference's own smooth position error no longer reads
        # as noise. A steady -8 dB offset on D reads uncertain on
        # 74 of 100 seeds in-sample (71 out of sample), against
        # noisy on 85 (89) before, and a beacon moved 7 m reads
        # moved on 78 (72), against 13 (6) before — it escapes
        # the noisy gate now and the moved check reads its raw
        # spread. A genuinely noisy beacon still reads noisy on
        # 96 (96), against 99 (100): its extra noise is white and
        # no pattern fit removes it. The one lateral shift is a
        # steady +8 dB offset, which reads moved on 76 (71)
        # against noisy on 86 (88) before: a positive offset is
        # indistinguishable from a move toward the ward once the
        # reference error inflates the spread past the moved
        # gate, and the fallback (a louder mean, no revisits)
        # cannot tell them apart — the verdict stays a hint, and
        # a re-survey the moved verdict asks for recalibrates the
        # beacon either way. The window restart (v0.86.0) moves
        # the tallies a little: a healthy walk reads healthy on
        # 73 (75) against 76 (79) before, the rest going to
        # uncertain — a restart leaves a shorter window behind,
        # and a shorter window's mean clears the uncertain gate
        # more often — while the moved misreads stand at 13
        # (12); the 1.4 m move reads moved on 38 (39) against
        # 45 (43), the rest going to noisy and uncertain on a
        # shorter window; and the 7 m move reads moved on 78
        # (72) against 80 (75). The long-history restart (v0.87.0)
        # moves one cell: the 1.4 m move out of sample reads
        # moved on 41 against 39, healthy on 13 against 15 — a
        # restart leaves a shorter history behind, and a shorter
        # history's long moved route fires more often — and
        # nothing else moves anywhere in this test. The end alarms
        # are pinned by the tests above and do not move: the alarm
        # reads the mean, which the detrended spread never touches.
        #
        # The decisive re-test (v0.88.0) moves three cells. A
        # healthy walk reads healthy on 74 (75) seeds against 73
        # (75), its moved misreads falling to 11 (10) against 13
        # (12) — a non-decisive flip that turns decisive now
        # restarts the window it had been straddling, so the
        # healthy beacon it blamed reads healthy instead. The 7 m
        # move out of sample reads moved on 71 against 72, the
        # seed going to uncertain. And the 1.4 m move pays the
        # real cost: it reads moved on 24 (37) against 38 (41),
        # the rest scattering to noisy and uncertain — a restart
        # leaves a shorter history behind, and a shorter history
        # carries less of the sub-threshold move's evidence, so
        # the verdict that was already at the detection floor
        # falls further toward it. The noisy beacon, the steady
        # offsets and the 7 m move in-sample do not move.
        moved = [Beacon(b.id, b.x, b.y) for b in BEACONS]
        moved[3] = Beacon("D", 5.0, 7.0)
        moved_small = [Beacon(b.id, b.x, b.y) for b in BEACONS]
        moved_small[3] = Beacon("D", 1.0, 11.0)

        def verdicts(seed, beacons=None, modify=None):
            steps = simulate_walk(rectangular_walk(20.0, 12.0, 10),
                                  beacons or BEACONS,
                                  noise_db=2.0, seed=seed)
            if modify is not None:
                for step in steps:
                    modify(step)
            tracker, _ = _run(steps)
            counts: dict[str, int] = {}
            for c in tracker.drift_classifications():
                if c.id == "D":
                    counts[c.verdict] = counts.get(c.verdict, 0) + 1
            return counts

        def noisy_modify(seed):
            rng = random.Random(seed + 1000)

            def modify(step):
                step["rssi"]["D"] += rng.gauss(0.0, 5.0)
            return modify

        scenarios = (
            ("healthy", {},
             {"healthy": 74, "moved": 11, "noisy": 2, "uncertain": 13},
             {"healthy": 75, "moved": 10, "noisy": 3, "uncertain": 12}),
            ("offset -8", {"modify": lambda s: s["rssi"].__setitem__(
                "D", s["rssi"]["D"] - 8.0)},
             {"battery-sag": 1, "healthy": 1, "noisy": 24,
              "uncertain": 74},
             {"noisy": 29, "uncertain": 71}),
            ("offset +8", {"modify": lambda s: s["rssi"].__setitem__(
                "D", s["rssi"]["D"] + 8.0)},
             {"moved": 76, "noisy": 24},
             {"moved": 71, "noisy": 29}),
            ("moved 7m", {"beacons": moved},
             {"moved": 78, "noisy": 19, "uncertain": 3},
             {"moved": 71, "noisy": 25, "uncertain": 4}),
            ("moved 1.4m", {"beacons": moved_small},
             {"healthy": 20, "moved": 24, "noisy": 32,
              "uncertain": 24},
             {"healthy": 13, "moved": 37, "noisy": 23,
              "uncertain": 27}),
        )
        for name, kwargs, want_in, want_out in scenarios:
            for seeds, want in ((range(1, 101), want_in),
                                (range(101, 201), want_out)):
                counts: dict[str, int] = {}
                for seed in seeds:
                    for verdict, n in verdicts(
                            seed, **kwargs).items():
                        counts[verdict] = counts.get(verdict, 0) + n
                self.assertEqual(counts, want,
                                 f"{name} seeds "
                                 f"{seeds.start}-{seeds.stop - 1}")
        for seeds, want in ((range(1, 101),
                             {"healthy": 3, "moved": 1, "noisy": 96}),
                            (range(101, 201),
                             {"healthy": 4, "noisy": 96})):
            counts = {}
            for seed in seeds:
                for verdict, n in verdicts(
                        seed, modify=noisy_modify(seed)).items():
                    counts[verdict] = counts.get(verdict, 0) + n
            self.assertEqual(counts, want,
                             f"noisy seeds {seeds.start}-"
                             f"{seeds.stop - 1}")

    def test_quiet_beacon_mid_walk_sweep(self):
        # D goes 8 dB quiet halfway through the walk (step 20 of
        # 40): the consensus has one window of readings to work
        # with, and still lands the alarm on D on 65 of 100 seeds
        # in-sample (64 out of sample), against 60 (61) before
        # the window restart (v0.86.0) and 2 under the old
        # live-position reference. A handful of seeds alarm on A
        # or C instead — the exclusion is still settling when the
        # walk ends — but the miss rate is the short walk, not a
        # wrong reference.
        for seeds, floor in ((range(1, 101), 50),
                             (range(101, 201), 50)):
            end = {beacon_id: 0 for beacon_id in "ABCD"}
            for seed in seeds:
                steps = _walk(seed)
                for step in steps[20:]:
                    step["rssi"]["D"] -= 8.0
                tracker, _ = _run(steps)
                for alarm in tracker.drift_alarms:
                    end[alarm.id] += 1
            self.assertGreaterEqual(end["D"], floor,
                                    f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertLessEqual(sum(n for b, n in end.items()
                                     if b != "D"), 10,
                                 f"seeds {seeds.start}-{seeds.stop - 1}")

    def test_mid_walk_quiet_verdicts_pin_window_restart(self):
        # The same mid-walk failure, verdict by verdict: when D
        # goes quiet at step 20 the rolling window straddles the
        # exclusion flip, and its spread carries the step — the
        # healthy C read moved on 36 of 100 seeds in-sample (36
        # out of sample) before the restart. Restarting the
        # window against the new reference drops that to 23 (22),
        # against 23 (22) under the full re-read too — the
        # gate, not the restart, decides the verdict — while D
        # still reads battery-sag on 72 (71) seeds, against 75
        # (73) before. The restart is a window fix, not a
        # history rewrite, so the long evidence the sag rests on
        # survives it: re-reading the whole walk against the new
        # reference instead reads a steady offset as a decline on
        # 9 (18) seeds of the C walk, pinned by the fake-sag
        # test, which the restart leaves at 2 (6). The
        # wrong-beacon frames — a live alarm on A, B or C while D
        # is the failing beacon — stand at 64 frames on 10 seeds
        # (104 on 15), against 59 on 8 (107 on 13) before: most
        # of them happen before the flip settles (44 of 64
        # in-sample, 57 of 104 out of sample), while the
        # exclusion is still turning over, and no restart can
        # reach those.
        #
        # The long-history restart (v0.87.0) repairs D's sag
        # where the window restart could not: the long history
        # straddled the flip too, and its level drop (-6.5 dB),
        # late decline (-5.0 dB) and revisit delta (-7.2 dB)
        # read the step as a decline. On the 43 seeds where the
        # flip is decisive the long history restarts with the
        # window, the post-flip history is flat, and D reads
        # uncertain or noisy instead — battery-sag 72 to 37
        # in-sample (71 to 32 out of sample). The rest of the
        # tallies stand exactly: C's moved stays 23 (22) because
        # it lives on the seeds where the flip is not decisive
        # and no restart fires at all, the end alarms are the
        # window's and do not move, and the wrong-beacon frames
        # happen before the flip settles. The longer-history
        # guard (the fallback and long-history sag routes need
        # a history longer than the window) costs nothing here:
        # on the seeds without a flip the history is the whole
        # 40-reading walk.
        #
        # The decisive re-test (v0.88.0) repairs the
        # non-decisive seeds the same way: a flip that does not
        # clear the margin at the switch is re-tested on every
        # later settled step, and the restart fires the moment
        # the tally window has turned over enough post-change
        # steps for the pick to turn decisive — 22 of the 35
        # non-decisive flips to D in-sample (15 of 28 out of
        # sample) fire before the walk ends, at a median 5 (4)
        # steps after the switch. D's battery-sag falls to 19
        # (18) from 37 (32), the repaired seeds reading
        # uncertain or noisy on the flat post-restart history,
        # and C's moved falls to 20 (20) from 23 (22), since
        # the late restart clears the window C's spread had
        # been straddling too. The repair is still partial by
        # design: on the seeds where the flip never turns
        # decisive before the walk ends, and on the 13 (15)
        # seeds with no flip at all, the history still
        # straddles, so D still reads battery-sag there. The
        # end alarm on D dips a little (65 to 62 in-sample, 64
        # to 60 out of sample): a restart late in a short walk
        # leaves a shorter window behind, and a shorter window's
        # mean is noisier. The wrong-beacon frames do not move
        # (64 on 10, 104 on 15): they happen before the flip
        # settles, and no restart — decisive or re-tested —
        # can reach those.
        expected = (
            ({"battery-sag": 19, "healthy": 18, "uncertain": 44,
              "noisy": 19},
             {"healthy": 71, "moved": 20, "uncertain": 8, "noisy": 1},
             62, 3, 64, 10),
            ({"battery-sag": 18, "healthy": 19, "uncertain": 40,
              "noisy": 23},
             {"healthy": 72, "moved": 20, "uncertain": 7, "noisy": 1},
             60, 9, 104, 15),
        )
        for seeds, want in ((range(1, 101), expected[0]),
                            (range(101, 201), expected[1])):
            verdicts_d: dict[str, int] = {}
            verdicts_c: dict[str, int] = {}
            end_d = 0
            end_other = 0
            wrong_frames = 0
            wrong_seeds = 0
            for seed in seeds:
                steps = _walk(seed)
                for step in steps[20:]:
                    step["rssi"]["D"] -= 8.0
                tracker, positions = _run(steps)
                seed_wrong = 0
                for position in positions:
                    if position is None:
                        continue
                    for alarm in position.drift_alarms:
                        if alarm.id != "D":
                            seed_wrong += 1
                wrong_frames += seed_wrong
                if seed_wrong:
                    wrong_seeds += 1
                for c in tracker.drift_classifications():
                    if c.id == "D":
                        verdicts_d[c.verdict] = verdicts_d.get(
                            c.verdict, 0) + 1
                    elif c.id == "C":
                        verdicts_c[c.verdict] = verdicts_c.get(
                            c.verdict, 0) + 1
                for alarm in tracker.drift_alarms:
                    if alarm.id == "D":
                        end_d += 1
                    else:
                        end_other += 1
            (want_d, want_c, want_end_d, want_end_other,
             want_frames, want_seeds) = want
            self.assertEqual(verdicts_d, want_d,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(verdicts_c, want_c,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(end_d, want_end_d,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(end_other, want_end_other,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(wrong_frames, want_frames,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(wrong_seeds, want_seeds,
                             f"seeds {seeds.start}-{seeds.stop - 1}")

    def test_two_loop_mid_walk_quiet_verdicts_pin_long_history_restart(
            self):
        # The same mid-walk failure on a longer live track: two
        # loops (80 steps), D going 8 dB quiet at the start of
        # the second loop (step 40). Before the long-history
        # restart (v0.87.0) the long history straddled the flip
        # and read the step as a decline on every seed — D read
        # battery-sag on 100 of 100 seeds in-sample (100 out of
        # sample), its level drop -6.5 dB, late decline -5.0 dB,
        # revisit delta -7.2 dB — while D quiet from the start
        # of the walk never reads battery-sag at all, so the
        # verdict was the flip's, not the beacon's. Restarting
        # the long history with the window on a decisive flip
        # repairs it on the flipped seeds: the post-flip history
        # is flat, so D reads uncertain or noisy instead —
        # battery-sag 100 to 50 in-sample (100 to 40 out of
        # sample), tracking the decisive-flip rate (53 and 63
        # seeds). The rest stands: the healthy beacons stay
        # healthy (C 100 and 99), the end alarm stays on D
        # (91 and 83, the alarm reads the window, which already
        # restarted), and the wrong-beacon frames are unchanged
        # (84 on 24 seeds, 97 on 27) — they happen before the
        # flip settles. The repair is partial by design: on the
        # seeds where the flip is not decisive no restart fires
        # and the history still straddles, so D still reads
        # battery-sag there.
        #
        # The decisive re-test (v0.88.0) closes the
        # non-decisive remainder on the longer walk: with 40
        # post-change steps the tally window has room to turn
        # over, so all 47 of the non-decisive flips to D
        # in-sample (33 of 34 out of sample) turn decisive and
        # fire the restart, at a median 4 (5) steps after the
        # switch — D's battery-sag falls to 6 (8) from 50 (40),
        # the seeds that remain being the ones with no flip at
        # all (4 and 6 seeds, where D reads battery-sag on 4
        # and 6 of them) and the one out-of-sample seed whose
        # flip never turns decisive. The repaired seeds read
        # uncertain (64 and 70) or noisy (29 and 19) on the
        # flat post-restart history. The end alarm does not move
        # (91 and 83): on the longer walk the restarted window
        # has time to rebuild. The wrong-beacon frames fall a
        # little (84 to 72 in-sample, 97 to 80 out of sample),
        # on 25 (26) seeds against 24 (27): the late restart
        # also clears the window for the frames that come after
        # the flip, while the ones before it settles are still
        # out of reach.
        expected = (
            ({"battery-sag": 6, "uncertain": 64, "noisy": 29,
              "healthy": 1},
             {"healthy": 100},
             91, 0, 72, 25),
            ({"uncertain": 70, "battery-sag": 8, "noisy": 19,
              "healthy": 3},
             {"healthy": 99, "uncertain": 1},
             83, 0, 80, 26),
        )
        for seeds, want in ((range(1, 101), expected[0]),
                            (range(101, 201), expected[1])):
            verdicts_d: dict[str, int] = {}
            verdicts_c: dict[str, int] = {}
            end_d = 0
            end_other = 0
            wrong_frames = 0
            wrong_seeds = 0
            for seed in seeds:
                path = rectangular_walk(20.0, 12.0, 10) * 2
                steps = simulate_walk(path, BEACONS, noise_db=2.0,
                                      seed=seed)
                for step in steps[40:]:
                    step["rssi"]["D"] -= 8.0
                tracker, positions = _run(steps)
                seed_wrong = 0
                for position in positions:
                    if position is None:
                        continue
                    for alarm in position.drift_alarms:
                        if alarm.id != "D":
                            seed_wrong += 1
                wrong_frames += seed_wrong
                if seed_wrong:
                    wrong_seeds += 1
                for c in tracker.drift_classifications():
                    if c.id == "D":
                        verdicts_d[c.verdict] = verdicts_d.get(
                            c.verdict, 0) + 1
                    elif c.id == "C":
                        verdicts_c[c.verdict] = verdicts_c.get(
                            c.verdict, 0) + 1
                for alarm in tracker.drift_alarms:
                    if alarm.id == "D":
                        end_d += 1
                    else:
                        end_other += 1
            (want_d, want_c, want_end_d, want_end_other,
             want_frames, want_seeds) = want
            self.assertEqual(verdicts_d, want_d,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(verdicts_c, want_c,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(end_d, want_end_d,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(end_other, want_end_other,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(wrong_frames, want_frames,
                             f"seeds {seeds.start}-{seeds.stop - 1}")
            self.assertEqual(wrong_seeds, want_seeds,
                             f"seeds {seeds.start}-{seeds.stop - 1}")

    def test_non_decisive_flip_retested_until_decisive(self):
        # Seed 1, one loop, D going 8 dB quiet at step 20: the
        # exclusion switches to D at step 21 without clearing
        # the decisive margin — no restart fires at the switch
        # — and the pick turns decisive three steps later, at
        # step 24, when the tally window has turned over enough
        # post-change steps. The re-test fires the restart
        # then: D's long history holds only the 16 post-restart
        # readings, and D reads noisy on the flat history
        # instead of battery-sag on the straddled one.
        steps = _walk(1)
        for step in steps[20:]:
            step["rssi"]["D"] -= 8.0
        monitor = DriftMonitor(BEACONS)
        tracker = LiveTracker(PositioningEngine(BEACONS),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i))
        self.assertEqual(
            monitor.classify("D").long_history_readings, 16)
        self.assertEqual(
            {c.id: c.verdict
             for c in tracker.drift_classifications()}["D"],
            "noisy")

    def test_non_decisive_flip_that_flips_back_never_restarts(self):
        # Seed 8, two healthy loops: the exclusion switches to
        # B at step 21 without clearing the decisive margin,
        # and flips back to A at step 40 before the pick ever
        # turns decisive — a flip that does not hold is noise,
        # and the pending flip is dropped when the pick moves
        # on. No restart fires anywhere on the walk: D's long
        # history holds the whole 80 readings, and D reads
        # healthy.
        steps = simulate_walk(rectangular_walk(20.0, 12.0, 10) * 2,
                              BEACONS, noise_db=2.0, seed=8)
        monitor = DriftMonitor(BEACONS)
        tracker = LiveTracker(PositioningEngine(BEACONS),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i))
        self.assertEqual(
            monitor.classify("D").long_history_readings, 80)
        self.assertEqual(
            {c.id: c.verdict
             for c in tracker.drift_classifications()}["D"],
            "healthy")

    def test_fewer_than_four_beacons_falls_back(self):
        # Only three beacons heard: no exclusion leaves three to
        # fit from, so the reference is the live position itself
        # — the old behaviour — and the monitor is still fed
        # rather than skipped. A reads 12 dB too loud with D
        # unheard throughout, and alarms on A, attenuated by the
        # pull the way it was before the consensus reference.
        steps = _walk(7)
        for step in steps:
            del step["rssi"]["D"]
            step["rssi"]["A"] += 12.0
        tracker, _ = _run(steps)
        alarms = tracker.drift_alarms
        self.assertEqual([a.id for a in alarms], ["A"])
        self.assertGreater(alarms[0].mean_residual_db, 5.0)
        self.assertLess(alarms[0].mean_residual_db, 12.0)

    def test_reset_clears_the_consensus_state(self):
        # A drifted walk picks D as the exclusion; resetting
        # forgets the pick along with the monitor, so a second
        # drifted walk after the reset alarms on D again instead
        # of trusting a stale exclusion — and a healthy walk after
        # the reset stays quiet.
        tracker = LiveTracker(PositioningEngine(BEACONS),
                              drift_monitor=DriftMonitor(BEACONS))

        def feed(steps):
            for i, step in enumerate(steps):
                tracker.feed(step["rssi"], float(i))

        feed(_walk(7, lambda s: s["rssi"].__setitem__(
            "D", s["rssi"]["D"] - 8.0)))
        self.assertEqual([a.id for a in tracker.drift_alarms], ["D"])
        tracker.reset()
        feed(_walk(7, lambda s: s["rssi"].__setitem__(
            "D", s["rssi"]["D"] - 8.0)))
        self.assertEqual([a.id for a in tracker.drift_alarms], ["D"])
        tracker.reset()
        feed(_walk(7))
        self.assertEqual(tracker.drift_alarms, ())

    def test_alarm_appears_only_after_enough_readings(self):
        # A beacon needs 5 readings in its window before it can
        # alarm, so the first steps of a drifted walk are quiet.
        tracker, positions = _run(_walk(
            7, lambda s: s["rssi"].__setitem__(
                "A", s["rssi"]["A"] + 12.0)))
        self.assertEqual(positions[0].drift_alarms, ())
        self.assertEqual(positions[3].drift_alarms, ())
        self.assertEqual([a.id for a in positions[-1].drift_alarms],
                         ["A"])

    def test_reset_clears_the_monitor(self):
        tracker, _ = _run(_walk(
            7, lambda s: s["rssi"].__setitem__(
                "A", s["rssi"]["A"] + 12.0)))
        self.assertEqual([a.id for a in tracker.drift_alarms], ["A"])
        tracker.reset()
        self.assertEqual(tracker.drift_alarms, ())
        self.assertEqual(tracker.drift_classifications()[0].samples, 0)
        # A fresh healthy walk after the reset stays quiet.
        steps = _walk(7)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i))
        self.assertEqual(tracker.drift_alarms, ())

    def test_monitor_reset_forgets_everything(self):
        monitor = DriftMonitor(BEACONS)
        for step in _walk(7):
            monitor.feed(step)
        self.assertIsNotNone(monitor.status("A"))
        monitor.reset()
        self.assertIsNone(monitor.status("A"))
        self.assertEqual(monitor.alarms(), [])

    def test_long_history_restart_is_scoped_to_one_floor(self):
        # The long-history restart clears the long history and
        # the revisit history on the floor whose reference
        # changed hands, and nothing else: the other floor's
        # long history survives, and the rolling windows on
        # both floors are untouched (reset_windows owns those).
        beacons = [Beacon("A", 0, 0, floor=0), Beacon("B", 20, 0, floor=0),
                   Beacon("C", 20, 12, floor=0),
                   Beacon("D", 0, 12, floor=0),
                   Beacon("E", 0, 0, floor=1), Beacon("F", 20, 0, floor=1),
                   Beacon("G", 20, 12, floor=1),
                   Beacon("H", 0, 12, floor=1)]
        steps = simulate_multifloor_walk(
            two_floor_walk(20, 12, 10), beacons, noise_db=2.0, seed=7)
        monitor = DriftMonitor(beacons)
        for step in steps:
            monitor.feed(step)
        self.assertGreater(
            monitor.classify("A").long_history_readings, 0)
        self.assertGreater(
            monitor.classify("E").long_history_readings, 0)
        monitor.reset_long_history(0)
        self.assertEqual(
            monitor.classify("A").long_history_readings, 0)
        self.assertEqual(monitor.classify("A").samples, 20)
        self.assertGreater(
            monitor.classify("E").long_history_readings, 0)
        self.assertEqual(monitor.classify("E").samples, 20)
        # A fresh reading on floor 0 after the restart rebuilds
        # the long history from the change, not from the walk.
        monitor.observe((2.0, 2.0, 0), {"A": -60.0, "B": -70.0,
                                        "C": -68.0, "D": -62.0})
        self.assertEqual(
            monitor.classify("A").long_history_readings, 1)

    def test_null_line_still_carries_drift_alarms(self):
        # A reading too thin to locate has no position, but the
        # dashboard still needs to see the beacon going bad. The
        # reading arrives long after the walk, so the other
        # beacons have aged out of the merged set and only two
        # fresh beacons remain.
        tracker, _ = _run(_walk(
            7, lambda s: s["rssi"].__setitem__(
                "A", s["rssi"]["A"] + 12.0)))
        self.assertEqual([a.id for a in tracker.drift_alarms], ["A"])
        position = tracker.feed({"A": -62.1, "B": -71.4}, 100.0)
        self.assertIsNone(position)
        line = format_output(100.0, position, tracker.heard,
                             tracker.excluded,
                             drift_alarms=tracker.drift_alarms,
                             drift_alerts=tracker.drift_alerts)
        self.assertIsNone(line["position"])
        self.assertEqual([a["id"] for a in line["drift_alarms"]], ["A"])
        self.assertTrue(line["drift_alerts"][0].startswith("A: RSSI +"))

    def test_multifloor_walk_feeds_only_the_current_floor(self):
        # A healthy two-floor walk must not alarm: a beacon heard
        # through the slab would read as drift, so only the
        # current floor's beacons reach the monitor.
        beacons = [Beacon("A", 0, 0, floor=0), Beacon("B", 20, 0, floor=0),
                   Beacon("C", 20, 12, floor=0),
                   Beacon("D", 0, 12, floor=0),
                   Beacon("E", 0, 0, floor=1), Beacon("F", 20, 0, floor=1),
                   Beacon("G", 20, 12, floor=1),
                   Beacon("H", 0, 12, floor=1)]
        steps = simulate_multifloor_walk(
            two_floor_walk(20, 12, 10), beacons, noise_db=2.0, seed=7)
        monitor = DriftMonitor(beacons)
        tracker = LiveTracker(PositioningEngine(beacons),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i))
        self.assertEqual(tracker.drift_alarms, ())
        # Both floors were actually monitored, not skipped.
        self.assertIsNotNone(monitor.status("A"))
        self.assertIsNotNone(monitor.status("E"))

    def test_raw_revisit_recovers_late_restart_slow_sag(self):
        # The raw-RSSI route (v0.90.0): on three loops a slow sag
        # whose reference flips mid-walk loses its pre-change
        # decline to the long-history restart, and the guarded
        # routes stay silent on the short post-restart history —
        # 38 seeds in-sample. The raw levels never restart, so
        # the revisit delta over the whole raw history still
        # measures the decline: D reads battery-sag on 62 seeds
        # in-sample (was 24), the recovered seeds reading noisy
        # (28, was 52), uncertain (3, was 14) or healthy (7, was
        # 10) before. Two of the recovered seeds (52 and 88)
        # read it through the short-window consult added in
        # v0.91.0: their walks end 4 and 3 readings after the
        # flip, below the 5-reading minimum, and the raw route's
        # evidence does not use the window at all. Five more
        # (16, 29, 30, 53, 55) read it through the wider radius
        # added in v0.92.0: their cross-loop pairs never fall
        # inside the monitor's 1.0 m radius, so the same gate is
        # read again at 1.5 m. Four more (41, 62, 64, 83) read
        # it through the leave-one-out pairing added in v0.93.0:
        # neither radius pairs their revisits on the track's
        # positions, which include the draining beacon and drift
        # with it, so the gate is read a third way on positions
        # recomputed from the other beacons alone. Two more
        # (56 and 90) read it through the Kalman-smoothed
        # leave-one-out pairing added in v0.94.0: the raw
        # leave-one-out positions still err by metres and keep
        # their revisits apart, so the gate is read a fourth
        # way on those positions run through the Kalman filter
        # and its Rauch-Tung-Striebel smoother. One more (65)
        # reads it through the geometry-weighted smoothed
        # pairing added in v0.95.0: each step's measurement
        # noise is its own leave-one-out geometry, read only
        # after the scalar smoothed read fails and only with
        # five distinct earlier readings among its pairs. The
        # other beacons never borrow the route: no quiet step
        # and no steady offset fires on it, pinned by the
        # one-loop tallies above.
        verdicts: dict[str, int] = {}
        for seed in range(1, 101):
            tracker, _ = _run(build_steps(seed, 3, "slow-sag"))
            for c in tracker.drift_classifications():
                if c.id == "D":
                    verdicts[c.verdict] = verdicts.get(c.verdict, 0) + 1
        self.assertEqual(verdicts, {
            "battery-sag": 62, "noisy": 28,
            "healthy": 7, "uncertain": 3})
        # Seed 23 is one of the recovered ones: guard-active with
        # a short post-restart history, its verdict now rests on
        # the raw levels, and the reason says so.
        tracker, _ = _run(build_steps(23, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("raw RSSI", by_id["D"].reason)

    def test_raw_history_survives_long_history_restart(self):
        # The raw history is the evidence the restart must not
        # remove: restarting the long history clears the residual
        # history on the floor but leaves every raw level in
        # place, so the revisit delta over the raw levels is
        # still computable afterwards — and reset() clears it
        # with everything else, so a new device starts clean.
        steps = build_steps(23, 3, "slow-sag")
        monitor = DriftMonitor(BEACONS)
        tracker = LiveTracker(PositioningEngine(BEACONS),
                              drift_monitor=monitor)
        for i, step in enumerate(steps):
            tracker.feed(step["rssi"], float(i))
        raw_before = len(monitor._raw_history["D"])
        self.assertGreater(raw_before, 0)
        delta, _, pairs, _ = monitor._raw_revisit_delta("D", 0)
        self.assertIsNotNone(delta)
        self.assertLess(delta, -1.0)
        self.assertGreaterEqual(pairs, 5)
        monitor.reset_long_history(0)
        self.assertEqual(len(monitor._raw_history["D"]), raw_before)
        self.assertEqual(
            list(monitor._long_observations["D"].get(0, ())), [])
        delta_after, _, _, _ = monitor._raw_revisit_delta("D", 0)
        self.assertEqual(delta_after, delta)
        monitor.reset()
        self.assertEqual(list(monitor._raw_history["D"]), [])
        self.assertEqual(list(monitor._raw_vectors), [])

    def test_raw_route_fires_with_short_window_after_late_flip(self):
        # The raw route's evidence does not use the rolling
        # window (v0.91.0): on seeds 52 and 88 the reference
        # flips so late that the walk ends 4 and 3 readings
        # after it — below the 5-reading minimum, so the
        # classifier used to return "uncertain" before reaching
        # any route — yet the whole-walk raw revisit delta still
        # measures the decline (-3.64 dB over 15 pairs, -4.85 dB
        # over 14) and the post-restart mean still reads weak,
        # so both seeds read battery-sag on the raw levels, with
        # the short window carried on the verdict for inspection.
        # A quiet step in the same position does not borrow it:
        # seed 7's one-loop walk ends 2 readings after its flip
        # with a -8 dB step behind it, and it still reads
        # uncertain — the raw route is consulted and stays silent.
        for seed, samples in ((52, 4), (88, 3)):
            tracker, _ = _run(build_steps(seed, 3, "slow-sag"))
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "battery-sag")
            self.assertEqual(by_id["D"].samples, samples)
            self.assertIn("raw RSSI", by_id["D"].reason)
        steps = simulate_walk(rectangular_walk(20.0, 12.0, 10),
                              BEACONS, noise_db=2.0, seed=7)
        for step in steps[20:]:
            step["rssi"]["D"] -= 8.0
        tracker, _ = _run(steps)
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "uncertain")
        self.assertEqual(by_id["D"].samples, 2)
        self.assertIn("only 2 readings", by_id["D"].reason)

    def test_raw_route_wider_radius_recovers_kept_apart_pairs(self):
        # The raw route's second radius (v0.92.0): when the
        # revisit delta at the monitor's own 1.0 m radius finds
        # no decline, the same gate is read again at 1.5 m — a
        # wider net for pairs the position error kept apart.
        # Seed 16 read no decline at all at 1.0 m (-0.36 dB, the
        # last missed seed of the v0.91.0 notes); at 1.5 m it
        # reads -2.05 dB and the seed calls battery-sag. Seed 29
        # read noisy at the narrow radius and calls battery-sag
        # at the wider one. Both reasons name the wider radius,
        # and a seed the narrow route already calls (23) keeps
        # the narrow reason — the wider radius is consulted only
        # when the narrow one does not fire. A quiet step does
        # not borrow it either: the pinned one-loop tallies
        # above stand exactly (quiet D 19/18, offset B 7/6).
        for seed in (16, 29):
            tracker, _ = _run(build_steps(seed, 3, "slow-sag"))
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "battery-sag")
            self.assertIn("within 1.5 m", by_id["D"].reason)
        tracker, _ = _run(build_steps(23, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("raw RSSI", by_id["D"].reason)
        self.assertNotIn("within 1.5 m", by_id["D"].reason)

    def test_raw_route_leave_one_out_pairing_recovers_drifted_pairs(self):
        # The raw route's third read (v0.93.0): when neither the
        # monitor's own radius nor the wider 1.5 m radius finds
        # the decline on the track's estimated positions — which
        # include the draining beacon itself, so they drift as
        # it drains and keep true revisits apart — the same gate
        # is read paired on positions recomputed from the other
        # beacons' raw levels alone, at the monitor's own
        # radius. Seeds 41 and 62 read noisy and seed 83
        # uncertain at both radii; paired on the other beacons
        # alone they fall -2.62, -4.69 and -4.09 dB and call
        # battery-sag, and the reason says which pairing fired.
        # A seed the narrow radius already calls (23) keeps the
        # narrow reason, and one the wider radius calls (16)
        # keeps the wider one — the leave-one-out read is
        # consulted only when both fail. A quiet step does not
        # borrow it: the pinned one-loop tallies above stand
        # exactly (quiet D 19/18, offset B 7/6).
        for seed in (41, 62, 83):
            tracker, _ = _run(build_steps(seed, 3, "slow-sag"))
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "battery-sag")
            self.assertIn("other beacons alone", by_id["D"].reason)
        for seed in (23, 16):
            tracker, _ = _run(build_steps(seed, 3, "slow-sag"))
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "battery-sag")
            self.assertNotIn("other beacons alone", by_id["D"].reason)

    def test_raw_route_kalman_smoothed_pairing_recovers_more(self):
        # The raw route's fourth read (v0.94.0): when the raw
        # leave-one-out pairing also finds no decline — its
        # positions still err by metres, so true revisits fall
        # outside the monitor's 1.0 m radius — the same gate is
        # read paired on those positions run through the
        # constant-velocity Kalman filter and its
        # Rauch-Tung-Striebel smoother, at the measured 2 m
        # measurement noise the smoothing path already uses.
        # Seeds 56 and 90 read noisy at every earlier read;
        # paired on the smoothed positions they fall -3.27 and
        # -2.14 dB over 25 pairs each and call battery-sag, and
        # the reason says which pairing fired. A seed the raw
        # leave-one-out read already calls (41) keeps that
        # reason — the smoothed read is consulted only when
        # every earlier one fails. A quiet step does not borrow
        # it: the pinned one-loop tallies above stand exactly
        # (quiet D 19/18, offset B 7/6) — at the filter's 1 m
        # default measurement noise the smoothed read would
        # fake on 2 of those quiet seeds in-sample (3 out),
        # which is why the measured noise is the one used.
        for seed in (56, 90):
            tracker, _ = _run(build_steps(seed, 3, "slow-sag"))
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "battery-sag")
            self.assertIn("Kalman-smoothed positions from the "
                          "other beacons alone", by_id["D"].reason)
        tracker, _ = _run(build_steps(41, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("other beacons alone", by_id["D"].reason)
        self.assertNotIn("Kalman-smoothed", by_id["D"].reason)

    def test_raw_route_geometry_weighted_pairing_recovers_last(self):
        # The raw route's fifth read (v0.95.0): when the scalar
        # Kalman-smoothed leave-one-out pairing also finds no
        # decline, the same gate is read on the same smoothed
        # positions with each step's measurement noise taken
        # from its own leave-one-out geometry — the RMS sigma
        # of its confidence ellipse, the per-step noise the
        # smoothing path already defaults to — and with five
        # distinct earlier readings required among the pairs.
        # Seed 65 is the last reachable late-restart slow sag
        # in-sample: the scalar smoothed read pairs it at
        # -0.88 dB, the geometry-weighted read at -1.73 dB over
        # 25 pairs against 22 distinct earlier readings, and
        # the reason says which pairing fired. A seed the
        # scalar smoothed read already calls (56) keeps that
        # reason. The distinct count is what keeps the read
        # honest on the pinned quiet step: without it the
        # geometry weighting fires on quiet seeds 94 and 95
        # in-sample (170 out of sample), pairing five or six
        # later readings against one or two earlier ones — one
        # spot compared repeatedly — and with it they stay
        # uncertain and the pinned tallies above stand exactly
        # (quiet D 19/18, offset B 7/6). As a replacement for
        # the scalar read the geometry weighting was measured
        # and rejected: it loses seed 132 on two loops and
        # seed 67 of the 0.12-per-hour sag on five, which is
        # why it is consulted only after the scalar read.
        tracker, _ = _run(build_steps(65, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("each step weighted by its own geometry",
                      by_id["D"].reason)
        tracker, _ = _run(build_steps(56, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("Kalman-smoothed", by_id["D"].reason)
        self.assertNotIn("weighted by its own geometry",
                         by_id["D"].reason)
        for seed in (94, 95, 170):
            steps = _walk(seed)
            for step in steps[20:]:
                step["rssi"]["D"] -= 8.0
            tracker, _ = _run(steps)
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "uncertain",
                             f"quiet seed {seed}")

    def test_raw_route_last_third_pairing_recovers_slow_sag(self):
        # The raw route's sixth read (v0.96.0): when the
        # geometry-weighted read also finds no decline, the
        # same gate is read on the scalar Kalman-smoothed
        # leave-one-out positions with only the later
        # readings in the last third of the raw history
        # pairing — a slow drain's loss grows with the
        # square of the charge used, so its decline is
        # steepest late and the whole-walk reads dilute it
        # with the early shallow pairs. On the
        # 0.12-per-hour sag over three loops only five seeds
        # in 200 reach the raw route's guard and mean gate
        # at all (78 in-sample; 108, 134, 155 and 170 out of
        # sample), and four already read battery-sag through
        # an earlier read; seed 170 read noisy, its
        # whole-walk deltas diluted below the bar, and the
        # last third falls -1.99 dB over 24 pairs against
        # 23 distinct earlier readings, so it calls
        # battery-sag and the reason says which read fired.
        # That takes the 0.12-per-hour three-loop tally from
        # 2/6 to 2/7; every other measured cell stands
        # exactly (the 0.3-per-hour sag at 11/15 on two
        # loops and 62/58 on three, the 0.12 sag at 11/6 on
        # five), and the read fires on no quiet step, steady
        # offset, moved, noisy or healthy walk anywhere it
        # was measured, so the pinned one-loop tallies above
        # stand exactly (quiet D 19/18, offset B 7/6). A
        # seed an earlier read already calls (65, through
        # the geometry weighting) keeps that reason — the
        # last-third read is consulted only when every
        # whole-walk read fails. The neighbouring forms were
        # measured and rejected: the last third on the
        # geometry-weighted positions recovers no new seed,
        # and earliest-earlier, closest-three-mean,
        # all-pairs, median and gap-weighted pairings on
        # the geometry-weighted positions recover none
        # either — seed 170 is the only seed any of them
        # reaches, and only in its late forms.
        tracker, _ = _run(build_steps(170, 3, "slow-sag-0.12"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("last third of the walk", by_id["D"].reason)
        tracker, _ = _run(build_steps(65, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "battery-sag")
        self.assertIn("each step weighted by its own geometry",
                      by_id["D"].reason)
        self.assertNotIn("last third", by_id["D"].reason)
        for seed in (94, 95, 170):
            steps = _walk(seed)
            for step in steps[20:]:
                step["rssi"]["D"] -= 8.0
            tracker, _ = _run(steps)
            by_id = {c.id: c for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, "uncertain",
                             f"quiet seed {seed}")


    def test_raw_route_stays_closed_past_the_guard(self):
        # The guard ceiling, measured (v0.97.0): the raw route
        # closes once the post-restart history grows past the
        # window, and most missed slow sags are past that leg —
        # seed 8's three-loop slow sag ends with a 42-reading
        # post-restart history, its whole-walk raw delta and
        # mean gate already passing, and still reads healthy.
        # Opening the route there is not clean: dropping the
        # short-history leg alone fakes the three-loop quiet
        # step on 192 of 200 seeds, and narrowing it to a
        # third-to-third ramp — the raw level falling first to
        # middle and again middle to last — still fakes a step
        # that lands in the middle third, where both falls
        # read the step diluted: the two-loop mid-walk quiet
        # step (step 40 of 80) would fake battery-sag on
        # 55/48 seeds in/out of sample, against 6/8 pinned
        # above. Post-restart slope, within-half falls and
        # finer segment falls were measured too and none
        # separates a mid-walk step from a ramp without a
        # fitted magnitude cut, so the route stays closed past
        # the guard and both seeds keep their verdicts.
        tracker, _ = _run(build_steps(8, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "healthy")
        steps = simulate_walk(rectangular_walk(20.0, 12.0, 10) * 2,
                              BEACONS, noise_db=2.0, seed=1)
        for step in steps[40:]:
            step["rssi"]["D"] -= 8.0
        tracker, _ = _run(steps)
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "uncertain")

    def test_raw_route_mean_gate_stays_at_1p5_db(self):
        # The mean gate, measured (v0.98.0): relaxing the raw
        # route's mean gate from -1.5 dB to -1.0 dB would
        # recover the 0.3-per-hour sag 11/15 to 13/17 on two
        # loops and 62/58 to 64/59 on three, and the
        # 0.12-per-hour sag 2/7 to 2/8 on three (seed 189,
        # post-restart mean -1.46 dB, reading noisy here), and
        # it fires on no canonical quiet, offset, moved, noisy
        # or healthy cell. A 4 dB step landing mid-walk on
        # three loops rejects it: the relaxed gate fakes
        # battery-sag on seeds 85 and 141 (means -1.06 and
        # -1.44 dB, inside the genuine recoveries' band) and
        # on the healthy A of seed 8, so no threshold in the
        # band separates a smaller step from a drain without
        # fitting a cut between seeds. The significance form
        # fakes the healthy B on seven 0.12-per-hour seeds and
        # the last-third form fakes the 4 dB step on six more,
        # so the gate stays at -1.5 dB and these verdicts stand.
        tracker, _ = _run(build_steps(189, 3, "slow-sag-0.12"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "noisy")
        self.assertEqual(by_id["B"].verdict, "healthy")
        tracker, _ = _run(build_steps(12, 3, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "healthy")
        for seed, want_d in ((85, "healthy"), (141, "noisy")):
            steps = simulate_walk(
                rectangular_walk(20.0, 12.0, 10) * 3,
                BEACONS, noise_db=2.0, seed=seed)
            for step in steps[len(steps) // 2:]:
                step["rssi"]["D"] -= 4.0
            tracker, _ = _run(steps)
            by_id = {c.id: c
                     for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, want_d,
                             f"4 dB step seed {seed}")
        steps = simulate_walk(rectangular_walk(20.0, 12.0, 10) * 3,
                              BEACONS, noise_db=2.0, seed=8)
        for step in steps[len(steps) // 2:]:
            step["rssi"]["D"] -= 4.0
        tracker, _ = _run(steps)
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["A"].verdict, "uncertain")

    def test_raw_route_pair_deltas_do_not_separate_step_from_ramp(self):
        # The pair-delta discriminator, measured (v0.99.0):
        # relaxing the raw route's mean gate to -1.0 dB would
        # admit eight genuine slow sags in the [-1.5, -1.0)
        # band (four in-sample, four out) and 27 step walks
        # from a 2-6 dB step grid landing a third, a half and
        # two thirds into two- and three-loop walks (14 in,
        # 13 out). No statistic read off the smoothed
        # leave-one-out pair deltas separates them: the
        # delta-versus-later-reading slope's sign admits
        # 9/14 and 7/13 fakes, the quadratic-ramp-versus-
        # best-step fit wins on only 2 of 8 genuine walks,
        # and the best conjunction of sign rules keeps 2 of
        # 8 genuine at zero fakes, a fit to those walks
        # rather than a convention. The closest-earlier
        # matching puts most earlier readings in the first
        # third, so a step and a ramp write the same
        # comparison. The gate stays at -1.5 dB and these
        # verdicts stand: seed 37's two-loop slow sag reads
        # noisy, and the band's step walks do not read
        # battery-sag.
        tracker, _ = _run(build_steps(37, 2, "slow-sag"))
        by_id = {c.id: c for c in tracker.drift_classifications()}
        self.assertEqual(by_id["D"].verdict, "noisy")
        for seed, loops, frac, db, want_d in (
                (3, 3, 0.5, 3.0, "healthy"),
                (51, 2, 0.33, 4.0, "healthy"),
                (59, 2, 0.66, 4.0, "noisy")):
            steps = simulate_walk(
                rectangular_walk(20.0, 12.0, 10) * loops,
                BEACONS, noise_db=2.0, seed=seed)
            for step in steps[int(len(steps) * frac):]:
                step["rssi"]["D"] -= db
            tracker, _ = _run(steps)
            by_id = {c.id: c
                     for c in tracker.drift_classifications()}
            self.assertEqual(by_id["D"].verdict, want_d,
                             f"step seed {seed}")


class TrackingDriftCliTest(unittest.TestCase):
    def test_demo_with_drift_has_empty_alarms(self):
        out = io.StringIO()
        self.assertEqual(main(["--demo", "--drift"], None, out), 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(lines), 40)
        for line in lines:
            self.assertEqual(line["position"]["drift_alarms"], [])
            self.assertEqual(line["position"]["drift_alerts"], [])

    def test_demo_without_drift_has_empty_fields(self):
        out = io.StringIO()
        self.assertEqual(main(["--demo"], None, out), 0)
        line = json.loads(out.getvalue().splitlines()[0])
        self.assertEqual(line["position"]["drift_alarms"], [])
        self.assertEqual(line["position"]["drift_alerts"], [])

    def test_demo_drift_beacon_alarms_on_that_beacon(self):
        out = io.StringIO()
        self.assertEqual(main(["--demo", "--drift",
                               "--drift-beacon", "A:12"], None, out), 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(lines), 40)
        # The first steps are quiet — the monitor needs 5 readings
        # before it can alarm — and the last step alarms on A.
        self.assertEqual(lines[0]["position"]["drift_alarms"], [])
        last = lines[-1]["position"]
        self.assertEqual([a["id"] for a in last["drift_alarms"]], ["A"])
        self.assertGreater(last["drift_alarms"][0]["mean_residual_db"],
                           5.0)
        self.assertEqual(len(last["drift_alerts"]), 1)
        self.assertTrue(last["drift_alerts"][0].startswith("A: RSSI +"))

    def test_stream_with_drift(self):
        # A simulated walk with A 12 dB too loud, streamed as
        # JSON lines: the last line alarms on A, and only A.
        steps = _walk(7, lambda s: s["rssi"].__setitem__(
            "A", s["rssi"]["A"] + 12.0))
        readings = "\n".join(
            json.dumps({"t": float(i), "rssi": step["rssi"]})
            for i, step in enumerate(steps))
        out = io.StringIO()
        self.assertEqual(main(["--drift"], io.StringIO(readings), out), 0)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(lines), 40)
        self.assertEqual(lines[0]["position"]["drift_alarms"], [])
        last = lines[-1]["position"]
        self.assertEqual([a["id"] for a in last["drift_alarms"]], ["A"])
        self.assertTrue(last["drift_alerts"][0].startswith("A: RSSI +"))

    def test_drift_beacon_needs_drift(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["--demo", "--drift-beacon", "A:12"],
                     None, io.StringIO())

    def test_drift_beacon_unknown_beacon_fails(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["--demo", "--drift", "--drift-beacon", "Z:12"],
                     None, io.StringIO())

    def test_drift_beacon_bad_spec_fails(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["--demo", "--drift", "--drift-beacon", "A12"],
                     None, io.StringIO())


if __name__ == "__main__":
    unittest.main()
