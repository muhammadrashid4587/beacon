"""DriftMonitor constructor input audit (beacon 0.142.0).

A string/dict layout and a non-Beacon entry crashed with
AttributeError, a duplicated beacon id silently overwrote the
earlier beacon, a nan window/min_samples/revisit_gap/long_window
passed every comparison and constructed, a fractional or float
window/history/long_window crashed inside the first
observation's deque, a bool min_samples/revisit_gap read as 1,
and the float tunables took bools as 1.0 and nan/inf values that
never alarm or never read noisy — a nan window_distance_m rode
along unchecked under the readings unit, which never reads it.
The constructor now validates the whole input first and raises
ValueError eagerly.
"""

import math
import unittest

from beacon import Beacon, DriftMonitor

BEACONS = [
    Beacon("A", 0.0, 0.0),
    Beacon("B", 20.0, 0.0),
    Beacon("C", 20.0, 12.0),
    Beacon("D", 0.0, 12.0),
]

COUNTS = ("window", "min_samples", "history", "revisit_gap",
          "long_window")
FLOATS = ("window_distance_m", "drift_threshold_db", "noise_db",
          "revisit_radius_m", "floor_height_m",
          "floor_attenuation_db", "battery_max_rssi_loss_db")


class LayoutTest(unittest.TestCase):
    def test_bad_layout_rejected_eagerly(self):
        for beacons in ("ABCD", None, 4,
                        {b.id: b for b in BEACONS},
                        BEACONS[:3] + ["D"],
                        BEACONS[:3] + [None], []):
            with self.subTest(beacons=beacons):
                with self.assertRaises(ValueError):
                    DriftMonitor(beacons)

    def test_duplicate_id_rejected_not_overwritten(self):
        with self.assertRaises(ValueError):
            DriftMonitor(BEACONS[:3] + [Beacon("A", 1.0, 1.0)])

    def test_tuple_and_single_beacon_layout_still_observe(self):
        layout = list(BEACONS)
        monitor = DriftMonitor(tuple(layout))
        layout.clear()
        monitor.observe((10.0, 6.0), {"A": -70.0})
        self.assertEqual(monitor.status("A").samples, 1)
        single = DriftMonitor(BEACONS[:1])
        single.observe((10.0, 6.0), {"A": -70.0})
        self.assertEqual(single.status("A").samples, 1)


class CountTest(unittest.TestCase):
    def test_bad_counts_rejected_eagerly(self):
        for name in COUNTS:
            for value in (True, 1.5, 20.0, "5", math.nan,
                          math.inf, 0, -1):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        DriftMonitor(BEACONS, **{name: value})
            if name != "long_window":
                with self.subTest(name=name, value=None):
                    with self.assertRaises(ValueError):
                        DriftMonitor(BEACONS, **{name: None})

    def test_cross_field_counts_rejected(self):
        for kwargs in ({"window": 5, "min_samples": 6},
                       {"window": 20, "history": 10},
                       {"window": 20, "long_window": 10},
                       {"long_window": 501},
                       {"window": 20, "history": 100,
                        "long_window": 200}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    DriftMonitor(BEACONS, **kwargs)

    def test_bad_window_rejected_under_distance_unit(self):
        # The distance unit sizes the window by metres, but the
        # count still bounds min_samples/long_window/history.
        with self.assertRaises(ValueError):
            DriftMonitor(BEACONS, window_unit="distance",
                         window=math.nan)

    def test_boundary_counts_still_observe(self):
        monitor = DriftMonitor(
            BEACONS, window=5, min_samples=5, history=5,
            revisit_gap=1, long_window=5)
        monitor.observe((10.0, 6.0), {"A": -70.0})
        self.assertEqual(monitor.status("A").samples, 1)
        # long_window=None is the full history.
        monitor = DriftMonitor(BEACONS, history=50)
        monitor.observe((10.0, 6.0), {"A": -70.0})
        self.assertEqual(monitor.status("A").samples, 1)


class FloatTest(unittest.TestCase):
    def test_bad_floats_rejected_eagerly(self):
        for name in FLOATS:
            for value in (True, "5", math.nan, math.inf,
                          -math.inf, None, -1.0):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        DriftMonitor(BEACONS, **{name: value})
            if name != "floor_attenuation_db":
                with self.subTest(name=name, value=0.0):
                    with self.assertRaises(ValueError):
                        DriftMonitor(BEACONS, **{name: 0.0})

    def test_bad_window_distance_rejected_under_readings(self):
        with self.assertRaises(ValueError):
            DriftMonitor(BEACONS, window_unit="readings",
                         window_distance_m=math.nan)

    def test_int_floats_and_zero_attenuation_still_observe(self):
        monitor = DriftMonitor(
            BEACONS, window_distance_m=24, drift_threshold_db=5,
            noise_db=2, revisit_radius_m=1, floor_height_m=3,
            floor_attenuation_db=0, battery_max_rssi_loss_db=6)
        monitor.observe((10.0, 6.0, 1), {"A": -85.0})
        self.assertEqual(monitor.status("A", floor=1).samples, 1)


class WindowUnitTest(unittest.TestCase):
    def test_unknown_unit_rejected(self):
        for unit in ("time", "metres", None, True, 4, ""):
            with self.subTest(unit=unit):
                with self.assertRaises(ValueError):
                    DriftMonitor(BEACONS, window_unit=unit)

    def test_both_units_still_observe(self):
        for unit in ("readings", "distance"):
            with self.subTest(unit=unit):
                monitor = DriftMonitor(BEACONS, window_unit=unit)
                monitor.observe((10.0, 6.0), {"A": -70.0})
                self.assertEqual(monitor.status("A").samples, 1)


if __name__ == "__main__":
    unittest.main()
