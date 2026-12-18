"""Library ``feed()`` input audit (0.129.0).

v0.125.0-v0.128.0 audited the CLI flags and the stream-line
parser; the library entry points behind them still took their
readings on trust. A nan ``t`` passed the backwards-timestamp
check (nan compares False to everything), returned None and set
the plan clock to nan; an inf ``t`` wedged the track so every
later reading "went backwards"; a bool fed as 1.0 (t, RSSI and
battery alike); a string crashed with TypeError after the
timestamp had already advanced; a battery level the drift
monitor rejected was stored first and rode on every later
position, with the levels before it already recorded as
telemetry; a multi-device first reading with a nan ``t``
silently created the device and recorded a null step; and the
drift monitor took nan positions/RSSI into its windows as nan
residuals, crashed with KeyError on a step missing ``"true"``,
and recorded the observation before rejecting a bad
``"battery_reports"``, so the step could not be retried without
feeding it twice.

Now every ``feed()`` validates the whole reading before any
state moves and raises ValueError: a rejected reading changes
nothing and can be corrected and fed again. Unknown beacon ids
stay ignored, values and all — the documented convention — and
an empty RSSI scan still ages the merged readings.
"""

import math
import unittest
from types import MappingProxyType

from beacon import Beacon, DriftMonitor, LiveTracker, MultiDeviceTracker
from beacon import PositioningEngine

BEACONS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
RSSI = {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}
NAN = float("nan")
INF = float("inf")


def _tracker():
    return LiveTracker(PositioningEngine(BEACONS),
                       drift_monitor=DriftMonitor(BEACONS))


class TestLiveFeedRejectsAtomically(unittest.TestCase):
    BAD = (
        ("nan t", RSSI, NAN, None),
        ("inf t", RSSI, INF, None),
        ("-inf t", RSSI, -INF, None),
        ("string t", RSSI, "0", None),
        ("bool t", RSSI, True, None),
        ("None t", RSSI, None, None),
        ("nan rssi", {**RSSI, "A": NAN}, 0.0, None),
        ("inf rssi", {**RSSI, "A": INF}, 0.0, None),
        ("string rssi", {**RSSI, "A": "-62.1"}, 0.0, None),
        ("bool rssi", {**RSSI, "A": True}, 0.0, None),
        ("None rssi value", {**RSSI, "A": None}, 0.0, None),
        ("None rssi", None, 0.0, None),
        ("list rssi", [("A", -62.1)], 0.0, None),
        ("nan battery", RSSI, 0.0, {"A": NAN}),
        ("inf battery", RSSI, 0.0, {"A": INF}),
        ("battery above 1", RSSI, 0.0, {"A": 1.5}),
        ("battery below 0", RSSI, 0.0, {"A": -0.1}),
        ("string battery", RSSI, 0.0, {"A": "0.5"}),
        ("bool battery", RSSI, 0.0, {"A": True}),
        ("list battery", RSSI, 0.0, [("A", 0.5)]),
        # The good level first: nothing of it may be recorded
        # when the second level is the bad one.
        ("partial battery", RSSI, 0.0, {"A": 0.5, "B": 9}),
    )

    def test_rejected_reading_changes_nothing(self):
        for label, rssi, t, battery in self.BAD:
            with self.subTest(label=label):
                tracker = _tracker()
                with self.assertRaises(ValueError):
                    tracker.feed(rssi, t, battery=battery)
                self.assertIsNone(tracker.last_position)
                self.assertEqual(tracker.heard, ())
                monitor = tracker._drift_monitor
                self.assertEqual(monitor.battery_reports("A"), ())
                self.assertEqual(monitor.battery_reports("B"), ())
                # Corrected and fed again at the same t: it lands
                # as the first reading, battery and all.
                live = tracker.feed(RSSI, 0.0, battery={"A": 0.5})
                self.assertIsNotNone(live)
                self.assertEqual(live.t, 0.0)
                self.assertEqual(live.battery, (("A", 0.5),))

    def test_rejected_reading_mid_track_keeps_the_track(self):
        tracker = _tracker()
        first = tracker.feed(RSSI, 5.0, battery={"A": 0.9})
        with self.assertRaises(ValueError):
            tracker.feed({**RSSI, "A": NAN}, 6.0,
                         battery={"A": 0.1})
        # The clock did not advance and the battery did not
        # move: the corrected reading at t=6 is accepted and
        # still carries the t=5 level.
        live = tracker.feed(RSSI, 6.0)
        self.assertEqual(live.battery, (("A", 0.9),))
        self.assertIsNot(first, live)

    def test_backwards_t_still_rejected_and_atomic(self):
        tracker = _tracker()
        tracker.feed(RSSI, 5.0)
        with self.assertRaises(ValueError):
            tracker.feed(RSSI, 4.0)
        self.assertIsNotNone(tracker.feed(RSSI, 5.0))

    def test_unknown_beacons_ignored_values_and_all(self):
        tracker = _tracker()
        live = tracker.feed({**RSSI, "Z": NAN, 7: "loud"}, 0.0,
                            battery={"Z": 9, "A": 0.5})
        self.assertIsNotNone(live)
        self.assertEqual(live.heard, ("A", "B", "C", "D"))
        self.assertEqual(live.battery, (("A", 0.5),))

    def test_empty_scan_ages_readings_and_returns_none(self):
        tracker = _tracker()
        self.assertIsNotNone(tracker.feed(RSSI, 0.0))
        # Heard nothing at t=6: every reading is stale, so no
        # position — but the scan itself is a valid reading.
        self.assertIsNone(tracker.feed({}, 6.0))
        self.assertIsNotNone(tracker.feed(RSSI, 7.0))

    def test_int_and_mapping_inputs_still_feed(self):
        tracker = _tracker()
        live = tracker.feed(MappingProxyType(RSSI), 0,
                            battery={"A": 1, "B": 0})
        self.assertIsNotNone(live)
        self.assertEqual(live.battery, (("A", 1), ("B", 0)))


class TestMultiDeviceFeedRejectsAtomically(unittest.TestCase):
    def test_rejected_first_reading_creates_no_device(self):
        tracker = MultiDeviceTracker(BEACONS)
        for label, rssi, t in (("nan t", RSSI, NAN),
                               ("inf rssi", {**RSSI, "A": INF}, 0.0),
                               ("None rssi", None, 0.0)):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    tracker.feed("tag-1", rssi, t)
                self.assertEqual(tracker.devices, ())
                self.assertEqual(tracker.tracks(), {})
        live = tracker.feed("tag-1", RSSI, 0.0)
        self.assertIsNotNone(live)
        self.assertEqual(tracker.devices, ("tag-1",))
        self.assertEqual(len(tracker.tracks()["tag-1"]), 1)

    def test_rejected_reading_appends_no_step(self):
        tracker = MultiDeviceTracker(BEACONS)
        tracker.feed("tag-1", RSSI, 5.0)
        with self.assertRaises(ValueError):
            tracker.feed("tag-1", RSSI, NAN)
        with self.assertRaises(ValueError):
            tracker.feed("tag-1", RSSI, 4.0)  # backwards
        self.assertEqual(len(tracker.tracks()["tag-1"]), 1)
        self.assertIsNotNone(tracker.feed("tag-1", RSSI, 6.0))
        self.assertEqual(len(tracker.tracks()["tag-1"]), 2)


class TestDriftFeedRejectsAtomically(unittest.TestCase):
    BAD = (
        ("not a mapping", [("true", (10, 6))]),
        ("None step", None),
        ("missing true", {"rssi": RSSI}),
        ("missing rssi", {"true": (10, 6)}),
        ("nan x", {"true": (NAN, 6), "rssi": RSSI}),
        ("inf y", {"true": (10, INF), "rssi": RSSI}),
        ("string x", {"true": ("10", 6), "rssi": RSSI}),
        ("bool x", {"true": (True, 6), "rssi": RSSI}),
        ("fractional floor", {"true": (10, 6, 0.5), "rssi": RSSI}),
        ("bool floor", {"true": (10, 6, True), "rssi": RSSI}),
        ("string floor", {"true": (10, 6, "1"), "rssi": RSSI}),
        ("short position", {"true": (10,), "rssi": RSSI}),
        ("None position", {"true": None, "rssi": RSSI}),
        ("nan rssi", {"true": (10, 6),
                      "rssi": {**RSSI, "A": NAN}}),
        ("string rssi", {"true": (10, 6),
                         "rssi": {**RSSI, "A": "-62.1"}}),
        ("None rssi", {"true": (10, 6), "rssi": None}),
        ("bad battery_reports",
         {"true": (10, 6), "rssi": RSSI,
          "battery_reports": {"A": 9}}),
        ("partial battery_reports",
         {"true": (10, 6), "rssi": RSSI,
          "battery_reports": {"A": 0.5, "B": NAN}}),
        ("list battery_reports",
         {"true": (10, 6), "rssi": RSSI,
          "battery_reports": [("A", 0.5)]}),
    )

    def test_rejected_step_changes_nothing(self):
        for label, step in self.BAD:
            with self.subTest(label=label):
                monitor = DriftMonitor(BEACONS)
                with self.assertRaises(ValueError):
                    monitor.feed(step)
                self.assertEqual(monitor.alarms(), [])
                self.assertEqual(monitor.battery_reports("A"), ())
                # The corrected step feeds as step 1: its battery
                # report is stamped seq 1, not 2.
                monitor.feed({"true": (10, 6), "rssi": RSSI,
                              "battery_reports": {"A": 0.5}})
                self.assertEqual(monitor.battery_reports("A"),
                                 ((1, 0.5),))

    def test_observe_and_observe_battery_validate_too(self):
        monitor = DriftMonitor(BEACONS)
        with self.assertRaises(ValueError):
            monitor.observe((NAN, 6), RSSI)
        with self.assertRaises(ValueError):
            monitor.observe_battery({"A": 0.5, "B": 9})
        self.assertEqual(monitor.battery_reports("A"), ())
        monitor.observe((10, 6), RSSI)
        monitor.observe_battery({"A": 0.5})
        self.assertEqual(monitor.battery_reports("A"), ((1, 0.5),))

    def test_unknown_beacons_and_extra_keys_stay_ignored(self):
        monitor = DriftMonitor(BEACONS)
        # The simulator's true-charge "battery" entry is not
        # telemetry, and an unknown beacon's nan is not fed.
        monitor.feed({"true": [10, 6, 0],
                      "rssi": {**RSSI, "Z": NAN},
                      "battery": {"A": 0.1},
                      "battery_reports": {"Z": 9, "A": 0.5}})
        self.assertEqual(monitor.battery_reports("A"), ((1, 0.5),))
        self.assertTrue(all(
            math.isfinite(c.mean_residual_db)
            for c in monitor.classifications()
            if c.mean_residual_db is not None))


if __name__ == "__main__":
    unittest.main()
