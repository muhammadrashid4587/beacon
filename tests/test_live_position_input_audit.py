"""LivePosition constructor input audit (beacon 0.154.0).

Position / FloorEstimate were audited in v0.153.0, but the
result type the live tracker hands every caller validated
nothing: a nan ``t``, a string coordinate, a bool floor
(silently floor 1) and a ``floor_confidence`` of 2 all
constructed, a string ``heard`` rode along to export as one
beacon per character, duplicate heard / battery ids and a
battery level of 2 were accepted, and list fields aliased the
caller's list so mutating it afterwards rewrote the frozen
position. The constructor now validates the whole input first
and raises ValueError, copies list fields to tuples, and
normalises numbers to float. A beacon both heard and excluded
still constructs: that is the readmission state the tracker
itself emits.
"""

import math
import unittest

from beacon import (Beacon, ExcludedBeacon, ForecastFlag,
                    LivePosition, LiveTracker, PositioningEngine,
                    PositionUncertainty)
from beacon.simulate import rectangular_walk, simulate_walk

BAD_NUMBERS = (True, False, "1.0", None, [1.0], {"v": 1.0},
               math.nan, math.inf, -math.inf, 10 ** 400)
BAD_FLOORS = (True, False, 1.0, "1", None, [1], math.nan)


def _position(**overrides):
    fields = dict(t=0.0, x=2.0, y=2.0, floor=0,
                  floor_confidence=1.0, uncertainty=None,
                  heard=("A", "B", "C"))
    fields.update(overrides)
    return LivePosition(**fields)


def _flag(beacon_id="A"):
    return ForecastFlag(
        beacon_id=beacon_id, milestone="never", hours=math.inf,
        status="ok", hours_to_dark=math.inf,
        hours_to_rssi_loss_db=math.inf,
        hours_to_extra_noise_db=math.inf)


class LivePositionAuditTest(unittest.TestCase):
    def test_bad_numbers_rejected_everywhere(self):
        for bad in BAD_NUMBERS:
            with self.subTest(value=bad):
                for field in ("t", "x", "y", "floor_confidence"):
                    with self.assertRaisesRegex(ValueError, field):
                        _position(**{field: bad})
                with self.assertRaisesRegex(ValueError, "battery"):
                    _position(battery=(("A", bad),))

    def test_bad_floor_rejected(self):
        for bad in BAD_FLOORS:
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "floor"):
                    _position(floor=bad)

    def test_bad_containers_and_entries_rejected(self):
        cases = [
            (dict(uncertainty="ellipse"), "uncertainty"),
            (dict(uncertainty=(2.0, 1.0, 0.0)), "uncertainty"),
            (dict(heard="ABC"), "heard"),
            (dict(heard=None), "heard"),
            (dict(heard=("A", "")), "heard"),
            (dict(heard=("A", 7)), "heard"),
            (dict(excluded="D"), "excluded"),
            (dict(excluded=("D",)), "excluded"),
            # Empty excluded id/reason cases moved to the
            # ExcludedBeacon constructor audit (v0.155.0):
            # they can no longer be constructed at all.
            (dict(battery={"A": 0.5}), "battery"),
            (dict(battery=(("A",),)), "battery"),
            (dict(battery=(("A", 0.5, 0.6),)), "battery"),
            (dict(battery=(("", 0.5),)), "battery"),
            (dict(forecasts="A"), "forecasts"),
            (dict(forecasts=("A",)), "forecasts"),
            (dict(forecast_alerts="A: dark now"),
             "forecast_alerts"),
            (dict(forecast_alerts=("",)), "forecast_alerts"),
            (dict(drift_alarms=("A",)), "drift_alarms"),
            (dict(drift_alerts=(7,)), "drift_alerts"),
            (dict(drift_classifications=("A",)),
             "drift_classifications"),
            (dict(rewalk_confirmations=("A",)),
             "rewalk_confirmations"),
        ]
        for overrides, field in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, field):
                    _position(**overrides)

    def test_whole_constructor_checked_before_ranges(self):
        # A bad heard beside an out-of-range confidence names
        # heard, not the range; likewise a nan battery level
        # beside a duplicate heard id.
        with self.assertRaisesRegex(ValueError, "heard"):
            _position(floor_confidence=2.0, heard="ABC")
        with self.assertRaisesRegex(ValueError, "battery"):
            _position(heard=("A", "A"),
                      battery=(("A", math.nan),))
        with self.assertRaisesRegex(
                ValueError, "floor_confidence must be in"):
            _position(floor_confidence=1.5)
        with self.assertRaisesRegex(
                ValueError, "battery level must be in"):
            _position(battery=(("A", 2.0),))
        with self.assertRaisesRegex(
                ValueError, "battery level must be in"):
            _position(battery=(("A", -0.1),))

    def test_duplicates_rejected(self):
        cases = [
            dict(heard=("A", "B", "A")),
            dict(excluded=(ExcludedBeacon("D", "dark"),
                           ExcludedBeacon("D", "darker"))),
            dict(battery=(("A", 0.5), ("A", 0.6))),
            dict(forecasts=(_flag("A"), _flag("A"))),
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(
                        ValueError, "duplicates"):
                    _position(**overrides)

    def test_lists_copied_not_aliased(self):
        heard = ["A", "B", "C"]
        battery = [["A", 1]]
        alerts = ["A: dark now"]
        position = _position(heard=heard, battery=battery,
                             forecast_alerts=alerts)
        heard.append("D")
        battery[0][1] = 0.0
        alerts.clear()
        self.assertEqual(position.heard, ("A", "B", "C"))
        self.assertEqual(position.battery, (("A", 1.0),))
        self.assertEqual(position.forecast_alerts,
                         ("A: dark now",))

    def test_normal_positions_unchanged(self):
        position = _position(t=0, x=3, y=-2, floor=-1,
                             floor_confidence=0,
                             uncertainty=PositionUncertainty(
                                 2, 1, 0),
                             battery=(("A", 0), ("B", 1)))
        self.assertEqual(
            position,
            _position(t=0.0, x=3.0, y=-2.0, floor=-1,
                      floor_confidence=0.0,
                      uncertainty=PositionUncertainty(
                          2.0, 1.0, 0.0),
                      battery=(("A", 0.0), ("B", 1.0))))
        self.assertEqual(hash(position), hash(_position(
            t=0.0, x=3.0, y=-2.0, floor=-1, floor_confidence=0.0,
            uncertainty=PositionUncertainty(2.0, 1.0, 0.0),
            battery=(("A", 0.0), ("B", 1.0)))))
        # Heard and excluded at once is the readmission state.
        readmitting = _position(
            heard=("A", "B", "C", "D"),
            excluded=(ExcludedBeacon(
                "D", "heard again, 1 of 3 fresh readings "
                     "to re-admit"),))
        self.assertEqual(readmitting.heard[-1], "D")
        self.assertEqual(_position(x=1e308).x, 1e308)

    def test_tracker_output_still_constructs(self):
        beacons = [Beacon("A", 0, 0), Beacon("B", 20, 0),
                   Beacon("C", 20, 12), Beacon("D", 0, 12)]
        steps = simulate_walk(rectangular_walk(20, 12, 10),
                              beacons, noise_db=2.0, seed=7)
        tracker = LiveTracker(PositioningEngine(beacons))
        positions = []
        for i, step in enumerate(steps):
            rssi = dict(step["rssi"])
            if 20 <= i < 35:
                rssi.pop("D", None)  # dies, then readmits
            positions.append(tracker.feed(rssi, float(i),
                                          battery={"A": 1}))
        self.assertTrue(all(p is not None for p in positions))
        # The readmission steps carry D heard and excluded.
        self.assertIn("D", positions[35].heard)
        self.assertEqual(
            [b.id for b in positions[35].excluded], ["D"])
        self.assertEqual(positions[35].battery, (("A", 1.0),))


if __name__ == "__main__":
    unittest.main()
