"""LiveTracker constructor / run_demo input audit (beacon 0.140.0).

A string/None engine constructed fine and crashed on the first
feed, a bool tunable read as 1, a fractional readmit_after rode
along, a string plan/drift monitor crashed on the first feed —
as did a plan forecasting the wrong beacons and a monitor built
from a different layout — and rewalk_of took a string/None/
non-classification entry into an AttributeError/TypeError.
run_demo had the same holes plus a string/three-tuple
drift_beacon, a bool offset, a string drain, and
output_stream=None printing to stdout. Both surfaces now
validate the whole input first and raise ValueError; a rejected
demo writes nothing.
"""

import io
import math
import unittest

from beacon import (BatteryModel, Beacon, DriftMonitor, LiveTracker,
                    PositioningEngine, plan_deployment)
from beacon.drift import DriftClassification
from beacon.tracking import run_demo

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


def _prior(beacon_id="D", floor=0, verdict="battery-sag"):
    return DriftClassification(
        id=beacon_id, floor=floor, verdict=verdict,
        mean_residual_db=-2.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="first walk", battery_telemetry_loss_db=2.0)


def _engine():
    return PositioningEngine(list(BEACONS))


class ConstructorEngineTest(unittest.TestCase):
    def test_bad_engine_rejected_eagerly(self):
        for engine in ("x", None, 4, BEACONS, {"A": BEACONS[0]}):
            with self.subTest(engine=engine):
                with self.assertRaises(ValueError):
                    LiveTracker(engine)

    def test_tampered_layout_rejected(self):
        engine = _engine()
        engine.beacons["A"] = Beacon("Z", 0.0, 0.0)
        with self.assertRaises(ValueError):
            LiveTracker(engine)
        engine = _engine()
        del engine.beacons["D"]
        del engine.beacons["C"]
        with self.assertRaises(ValueError):
            LiveTracker(engine)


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
                {"forecast_window_hours": "24"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LiveTracker(_engine(), **kwargs)

    def test_valid_tunables_still_track(self):
        tracker = LiveTracker(
            _engine(), stale_after=5, dark_after=10,
            readmit_after=1, sigma_rssi_db=2,
            forecast_window_hours=24)
        self.assertIsNotNone(tracker.feed(FULL, 0.0))


class ConstructorPlanAndMonitorTest(unittest.TestCase):
    def test_bad_plan_rejected_eagerly(self):
        for plan in ("x", 4, _plan(("A", "B", "C")),
                     _plan(("A", "B", "C", "D", "Z")),
                     _plan(("Z",))):
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    LiveTracker(_engine(), plan=plan)

    def test_bad_drift_monitor_rejected_eagerly(self):
        moved = [Beacon("A", 1.0, 0.0)] + BEACONS[1:]
        for monitor in ("x", 4, DriftMonitor(BEACONS[:3]),
                        DriftMonitor(moved),
                        DriftMonitor(BEACONS
                                     + [Beacon("E", 10.0, 6.0)])):
            with self.subTest(monitor=monitor):
                with self.assertRaises(ValueError):
                    LiveTracker(_engine(), drift_monitor=monitor)

    def test_matching_plan_and_monitor_still_track(self):
        tracker = LiveTracker(
            _engine(), plan=_plan(),
            drift_monitor=DriftMonitor(BEACONS))
        live = tracker.feed(FULL, 0.0)
        self.assertEqual(len(live.forecasts), 4)
        self.assertEqual(len(live.drift_classifications), 4)


class ConstructorRewalkTest(unittest.TestCase):
    def test_bad_rewalk_of_rejected_eagerly(self):
        monitor = DriftMonitor(BEACONS)
        for rewalk_of in ("D", None, 4, _prior(),
                          ("D",), (None,),
                          (_prior(), _prior()),
                          (_prior(beacon_id="Z"),),
                          (_prior(floor=1),)):
            with self.subTest(rewalk_of=rewalk_of):
                with self.assertRaises(ValueError):
                    LiveTracker(_engine(), drift_monitor=monitor,
                                rewalk_of=rewalk_of)
        # A bool floor never reaches the tracker: the
        # DriftClassification constructor itself rejects it
        # since v0.156.0.
        with self.assertRaisesRegex(ValueError, "floor"):
            _prior(floor=True)
        with self.assertRaises(ValueError):
            LiveTracker(_engine(), rewalk_of=(_prior(),))

    def test_list_rewalk_of_copied_and_still_tracks(self):
        priors = [_prior(verdict="healthy")]
        tracker = LiveTracker(
            _engine(), drift_monitor=DriftMonitor(BEACONS),
            rewalk_of=priors)
        priors.append(_prior(beacon_id="A"))
        live = tracker.feed(FULL, 0.0)
        self.assertEqual(len(live.rewalk_confirmations), 1)
        # A non-sag prior has nothing to confirm, by construction.
        self.assertEqual(live.rewalk_confirmations[0].outcome,
                         "inconclusive")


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

    def test_bad_drain_and_drift_beacon_write_nothing(self):
        for drain in (True, "1", math.nan, math.inf, -1.0):
            with self.subTest(drain=drain):
                self.assert_demo_rejected(
                    5.0, 10.0, 3, 2.0,
                    battery_drain_per_hour=drain)
        for drift_beacon in ("A:12", ("A",), ("A", 1.0, 2.0),
                             ("A", True), ("A", "12"),
                             ("A", math.nan), ("Z", 12.0),
                             (1, 12.0), 12):
            with self.subTest(drift_beacon=drift_beacon):
                self.assert_demo_rejected(
                    5.0, 10.0, 3, 2.0, drift_beacon=drift_beacon)

    def test_bad_stream(self):
        for stream in (None, "out", 4, object()):
            with self.subTest(stream=stream):
                with self.assertRaises(ValueError):
                    run_demo(5.0, 10.0, 3, 2.0, stream)

    def test_valid_demo_still_runs(self):
        out = io.StringIO()
        positions = run_demo(
            5, 10, 3, 2, out, battery_drain_per_hour=1,
            plan=_plan(), drift_monitor=DriftMonitor(BEACONS),
            drift_beacon=["A", 12])
        self.assertEqual(len(positions), 40)
        self.assertEqual(len(out.getvalue().splitlines()), 40)


if __name__ == "__main__":
    unittest.main()
