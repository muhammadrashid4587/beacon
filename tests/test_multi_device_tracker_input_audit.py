"""MultiDeviceTracker constructor / run_demo input audit
(beacon 0.139.0).

Each device's engine/tracker is built lazily on its first
reading, so bad configuration used to construct fine and fail
— or silently poison a track — on the first feed: a string
layout, a duplicated beacon id, a bool tunable read as 1, a
bogus filter, a nan floor-switch confidence, a string
plan/drift monitor, a plan forecasting the wrong beacons, a
monitor built from a different layout. run_demo had the same
holes plus a string/three-tuple drift_beacon, a bool offset,
return_truths="yes", and output_stream=None printing to
stdout. Both surfaces now validate the whole input first and
raise ValueError; a rejected demo writes nothing.
"""

import io
import math
import unittest

from beacon import (BatteryModel, Beacon, DriftMonitor,
                    MultiDeviceTracker, plan_deployment)
from beacon.multi_device import run_demo

BEACONS = [
    Beacon("A", 0.0, 0.0),
    Beacon("B", 20.0, 0.0),
    Beacon("C", 20.0, 12.0),
    Beacon("D", 0.0, 12.0),
]

FULL = {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}


def _plan(ids=("A", "B", "C", "D")):
    return plan_deployment(
        {beacon_id: BatteryModel(drain_rate_per_hour=0.05)
         for beacon_id in ids})


class ConstructorLayoutTest(unittest.TestCase):
    def test_bad_layouts_rejected_eagerly(self):
        for beacons in ("ABCD", None, 4, {"A": BEACONS[0]},
                        BEACONS[:2], [],
                        [BEACONS[0], BEACONS[1], "C"],
                        BEACONS + [BEACONS[0]],
                        [BEACONS[0], BEACONS[1], BEACONS[2],
                         Beacon("A", 5.0, 5.0)]):
            with self.subTest(beacons=beacons):
                with self.assertRaises(ValueError):
                    MultiDeviceTracker(beacons)

    def test_tuple_layout_and_caller_list_copy(self):
        layout = list(BEACONS)
        tracker = MultiDeviceTracker(tuple(layout))
        layout.append(Beacon("E", 10.0, 6.0))
        self.assertEqual([b.id for b in tracker.beacons],
                         ["A", "B", "C", "D"])
        self.assertIsNotNone(tracker.feed("tag-1", FULL, 0.0))


class ConstructorTunablesTest(unittest.TestCase):
    def test_bad_tunables_rejected_eagerly(self):
        for kwargs in (
                {"stale_after": True}, {"stale_after": "5"},
                {"stale_after": 0}, {"stale_after": math.nan},
                {"dark_after": False}, {"dark_after": math.inf},
                {"stale_after": 10.0, "dark_after": 5.0},
                {"readmit_after": True}, {"readmit_after": 1.5},
                {"readmit_after": "3"}, {"readmit_after": 0},
                {"sigma_rssi_db": True},
                {"sigma_rssi_db": math.nan},
                {"forecast_window_hours": True},
                {"forecast_window_hours": "24"},
                {"filter": "bogus"}, {"filter": None},
                {"filter": 1},
                {"floor_switch_confidence": math.nan},
                {"floor_switch_confidence": 0.0},
                {"floor_switch_confidence": 1.5},
                {"floor_switch_confidence": True},
                {"floor_switch_confidence": "0.6"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MultiDeviceTracker(BEACONS, **kwargs)

    def test_valid_tunables_still_track(self):
        tracker = MultiDeviceTracker(
            BEACONS, stale_after=5, dark_after=10,
            readmit_after=1, sigma_rssi_db=2,
            filter="moving_average", floor_switch_confidence=1,
            forecast_window_hours=24)
        self.assertIsNotNone(tracker.feed("tag-1", FULL, 0.0))


class ConstructorPlanAndMonitorTest(unittest.TestCase):
    def test_bad_plan_rejected_eagerly(self):
        for plan in ("x", 4, _plan(("A", "B", "C")),
                     _plan(("A", "B", "C", "D", "Z")),
                     _plan(("Z",))):
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    MultiDeviceTracker(BEACONS, plan=plan)

    def test_bad_drift_monitor_rejected_eagerly(self):
        moved = [Beacon("A", 1.0, 0.0)] + BEACONS[1:]
        for monitor in ("x", 4, DriftMonitor(BEACONS[:3]),
                        DriftMonitor(moved),
                        DriftMonitor(BEACONS
                                     + [Beacon("E", 10.0, 6.0)])):
            with self.subTest(monitor=monitor):
                with self.assertRaises(ValueError):
                    MultiDeviceTracker(BEACONS,
                                       drift_monitor=monitor)

    def test_matching_plan_and_monitor_still_track(self):
        tracker = MultiDeviceTracker(
            BEACONS, plan=_plan(),
            drift_monitor=DriftMonitor(BEACONS))
        live = tracker.feed("tag-1", FULL, 0.0)
        self.assertEqual(len(live.forecasts), 4)
        self.assertEqual(len(tracker.drift_classifications("tag-1")),
                         4)


class RunDemoInputTest(unittest.TestCase):
    def assert_demo_rejected(self, *args, **kwargs):
        out = io.StringIO()
        with self.assertRaises(ValueError):
            run_demo(*args, out, **kwargs)
        self.assertEqual(out.getvalue(), "")

    def test_bad_tunables_write_nothing(self):
        self.assert_demo_rejected(True, 10.0, 3, 2.0)
        self.assert_demo_rejected("5", 10.0, 3, 2.0)
        self.assert_demo_rejected(5.0, 10.0, 1.5, 2.0)
        self.assert_demo_rejected(5.0, 10.0, 3, math.nan)
        self.assert_demo_rejected(5.0, 10.0, 3, 2.0,
                                  forecast_window_hours=True)
        self.assert_demo_rejected(5.0, 10.0, 3, 2.0, plan="x")
        self.assert_demo_rejected(5.0, 10.0, 3, 2.0,
                                  plan=_plan(("A", "B", "C")))
        self.assert_demo_rejected(5.0, 10.0, 3, 2.0,
                                  drift_monitor="x")
        self.assert_demo_rejected(
            5.0, 10.0, 3, 2.0,
            drift_monitor=DriftMonitor(BEACONS[:3]))

    def test_bad_drift_beacon_write_nothing(self):
        for drift_beacon in ("A:12", ("A",), ("A", 1.0, 2.0),
                             ("A", True), ("A", "12"),
                             ("A", math.nan), ("Z", 12.0),
                             (1, 12.0), 12):
            with self.subTest(drift_beacon=drift_beacon):
                self.assert_demo_rejected(
                    5.0, 10.0, 3, 2.0, drift_beacon=drift_beacon)

    def test_bad_stream_and_return_truths(self):
        for stream in (None, "out", 4, object()):
            with self.subTest(stream=stream):
                with self.assertRaises(ValueError):
                    run_demo(5.0, 10.0, 3, 2.0, stream)
        self.assert_demo_rejected(5.0, 10.0, 3, 2.0,
                                  return_truths="yes")
        self.assert_demo_rejected(5.0, 10.0, 3, 2.0,
                                  return_truths=1)

    def test_valid_demo_still_runs(self):
        out = io.StringIO()
        tracker, truths = run_demo(
            5, 10, 3, 2, out, plan=_plan(),
            drift_monitor=DriftMonitor(BEACONS),
            drift_beacon=["A", 12], return_truths=True)
        self.assertEqual(len(out.getvalue().splitlines()), 80)
        self.assertEqual(set(truths), {"tag-1", "tag-2"})
        self.assertEqual(set(tracker.tracks()), {"tag-1", "tag-2"})


if __name__ == "__main__":
    unittest.main()
