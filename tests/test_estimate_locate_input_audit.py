"""One-shot ``estimate``/``locate`` input audit (0.130.0).

v0.129.0 audited the library ``feed()`` methods; the one-shot
entry points behind the same readings still took theirs on
trust. An inf RSSI inverted to a 0 m distance and silently
dragged ``estimate`` to that beacon; a bool estimated and
located as 1 dBm; a nan returned a nan floor confidence from
``estimate_floor``, nan distances from ``nearest`` and a nan
position from ``locate`` (and classified a floor at confidence
1.0 on a nan distance); an inf crashed ``locate`` with
ZeroDivisionError; strings and non-mappings crashed with
TypeError/AttributeError; ``k`` accepted a bool as 1 and inf as
"every cell" and crashed on nan/fractional/string; a bool
``sigma_rssi_db`` passed as 1.0. Worse, the stateful surfaces
moved before they raised: a two-beacon set on another floor
switched the engine's floor and reset its filter, then raised
in trilateration, and ``smooth_walk`` reset the engine and fed
steps one by one, so a bad step halfway destroyed the previous
track.

Now every one-shot surface validates the whole input before
any of it is used and raises ValueError: a rejected estimate
changes no floor and no filter, a rejected walk leaves the
previous track intact, and either can be corrected and run
again. Unknown beacon ids still raise — that was always this
family's convention, unlike the stream's ignore.
"""

import math
import unittest
from types import MappingProxyType

from beacon import (Beacon, FingerprintMap, MultiFloorFingerprintMap,
                    PositioningEngine, estimate_floor)

BEACONS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
FLOORS = BEACONS + [Beacon("E", 0, 0, floor=1),
                    Beacon("F", 20, 0, floor=1),
                    Beacon("G", 20, 12, floor=1),
                    Beacon("H", 0, 12, floor=1)]
RSSI = {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}
NAN = float("nan")
INF = float("inf")

BAD_SETS = (
    ("nan rssi", {**RSSI, "A": NAN}),
    ("inf rssi", {**RSSI, "A": INF}),
    ("-inf rssi", {**RSSI, "A": -INF}),
    ("string rssi", {**RSSI, "A": "-62.1"}),
    ("bool rssi", {**RSSI, "A": True}),
    ("None rssi value", {**RSSI, "A": None}),
    ("unknown beacon", {**RSSI, "Z": -60.0}),
    ("unknown beacon, bad value", {**RSSI, "Z": NAN}),
    ("None observations", None),
    ("list observations", [("A", -62.1)]),
    ("string observations", "A"),
    ("empty observations", {}),
    ("two beacons only", {"A": -62.1, "B": -71.4}),
)


class TestEstimateRejectsAtomically(unittest.TestCase):
    def test_rejected_set_moves_no_floor_or_filter(self):
        for label, obs in BAD_SETS:
            with self.subTest(label=label):
                engine = PositioningEngine(FLOORS)
                first = engine.estimate_with_floor(RSSI)
                with self.assertRaises(ValueError):
                    engine.estimate_with_floor(obs)
                self.assertEqual(engine.current_floor, 0)
                # The next good set lands exactly where a clean
                # engine's second set lands: no floor switch, no
                # filter reset or update from the rejected set.
                clean = PositioningEngine(FLOORS)
                clean.estimate_with_floor(RSSI)
                self.assertEqual(engine.estimate_with_floor(RSSI),
                                 clean.estimate_with_floor(RSSI))
                self.assertEqual(first.floor, 0)

    def test_two_beacons_on_another_floor_do_not_switch(self):
        # The pre-audit state mover: this vote wins floor 1 at
        # confidence 1.0, then trilateration raises on two
        # beacons — after the switch and the filter reset.
        engine = PositioningEngine(FLOORS)
        engine.estimate_with_floor(RSSI)
        with self.assertRaises(ValueError):
            engine.estimate_with_floor({"E": -50.0, "F": -55.0})
        self.assertEqual(engine.current_floor, 0)

    def test_raw_floor_and_estimate_validate_too(self):
        for label, obs in BAD_SETS:
            with self.subTest(label=label):
                engine = PositioningEngine(BEACONS)
                with self.assertRaises(ValueError):
                    engine.estimate(obs)
                with self.assertRaises(ValueError):
                    engine.estimate_raw(obs)
                self.assertIsNone(engine.current_floor)
        # estimate_floor needs only one beacon, so the
        # two-beacon set is a valid vote there.
        for label, obs in BAD_SETS:
            if label == "two beacons only":
                continue
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    PositioningEngine(BEACONS).estimate_floor(obs)
                with self.assertRaises(ValueError):
                    estimate_floor(obs, BEACONS)
        vote = estimate_floor({"A": -62.1, "B": -71.4}, BEACONS)
        self.assertTrue(math.isfinite(vote.confidence))

    def test_uncertainty_sigma_validated(self):
        engine = PositioningEngine(BEACONS)
        for sigma in (NAN, INF, -INF, 0, -1.0, "2", True, None):
            with self.subTest(sigma=sigma):
                with self.assertRaises(ValueError):
                    engine.estimate_with_uncertainty(
                        RSSI, sigma_rssi_db=sigma)
        for label, obs in BAD_SETS:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    engine.estimate_with_uncertainty(obs)
        x, y, unc = engine.estimate_with_uncertainty(
            RSSI, sigma_rssi_db=2)
        self.assertTrue(math.isfinite(x) and math.isfinite(y))
        self.assertGreater(unc.semi_major, 0)

    def test_int_and_mapping_inputs_still_estimate(self):
        engine = PositioningEngine(BEACONS)
        x, y = engine.estimate(MappingProxyType(
            {"A": -62, "B": -71, "C": -68, "D": -60}))
        self.assertTrue(math.isfinite(x) and math.isfinite(y))


class TestSmoothWalkRejectsAtomically(unittest.TestCase):
    BAD_WALKS = (
        ("None walk", None),
        ("string walk", "walk"),
        ("mapping walk", RSSI),
        ("int walk", 42),
        ("None step", [RSSI, None]),
        ("nan step", [RSSI, {**RSSI, "A": NAN}]),
        ("inf step", [{**RSSI, "A": INF}]),
        ("bool step", [{**RSSI, "A": True}]),
        ("unknown step", [RSSI, {**RSSI, "Z": -60.0}]),
        ("thin step", [RSSI, {"A": -62.1, "B": -71.4}]),
    )

    def test_rejected_walk_keeps_the_previous_track(self):
        for label, walk in self.BAD_WALKS:
            with self.subTest(label=label):
                engine = PositioningEngine(BEACONS)
                engine.estimate(RSSI)
                with self.assertRaises(ValueError):
                    engine.smooth_walk(walk)
                self.assertEqual(engine.current_floor, 0)
                clean = PositioningEngine(BEACONS)
                clean.estimate(RSSI)
                self.assertEqual(engine.estimate(RSSI),
                                 clean.estimate(RSSI))

    def test_floor_changing_walk_rejected_before_reset(self):
        up = {"E": -62.1, "F": -71.4, "G": -68.0, "H": -59.8}
        engine = PositioningEngine(FLOORS)
        engine.estimate_with_floor(RSSI)
        with self.assertRaises(ValueError):
            engine.smooth_walk([RSSI, up])
        self.assertEqual(engine.current_floor, 0)
        clean = PositioningEngine(FLOORS)
        clean.estimate_with_floor(RSSI)
        self.assertEqual(engine.estimate_with_floor(RSSI),
                         clean.estimate_with_floor(RSSI))

    def test_good_walk_still_smooths_and_resets(self):
        engine = PositioningEngine(BEACONS)
        engine.estimate(RSSI)
        smoothed = engine.smooth_walk((RSSI, RSSI))
        self.assertEqual(len(smoothed), 2)
        self.assertEqual(
            PositioningEngine(BEACONS).smooth_walk([]), [])


def _radio_map():
    radio_map = FingerprintMap(["A", "B", "C", "D"])
    radio_map.add((10, 6), RSSI)
    radio_map.add((2, 2),
                  {"A": -59.0, "B": -80.0, "C": -85.0, "D": -70.0})
    return radio_map


class TestLocateRejectsWhole(unittest.TestCase):
    BAD_K = (0, -1, NAN, INF, 1.5, 3.0, True, "3", None)

    def test_bad_sets_raise_value_error(self):
        radio_map = _radio_map()
        for label, obs in BAD_SETS:
            if label == "two beacons only":
                continue  # a partial vector still locates
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    radio_map.locate(obs)
                with self.assertRaises(ValueError):
                    radio_map.nearest(obs)
        self.assertEqual(
            radio_map.locate({"A": -62.1, "B": -71.4}, k=1),
            (10, 6))

    def test_bad_k_raises_value_error(self):
        radio_map = _radio_map()
        for k in self.BAD_K:
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    radio_map.locate(RSSI, k=k)
                with self.assertRaises(ValueError):
                    radio_map.nearest(RSSI, k=k)
        # k past the cell count still clamps, as before.
        self.assertEqual(len(radio_map.nearest(RSSI, k=1000)), 2)
        self.assertEqual(radio_map.locate(RSSI, k=1), (10, 6))


class TestMultiFloorLocateRejectsWhole(unittest.TestCase):
    def _multi(self):
        floor0 = FingerprintMap(["A", "B"])
        floor0.add((10, 6), {"A": -62.0, "B": -71.0})
        floor1 = FingerprintMap(["E", "F"])
        floor1.add((10, 6), {"E": -62.0, "F": -71.0})
        return MultiFloorFingerprintMap({0: floor0, 1: floor1})

    def test_bad_sets_raise_value_error(self):
        multi = self._multi()
        bad = (
            ("nan rssi", {"A": NAN, "B": -71.0}),
            ("inf rssi", {"A": INF, "B": -71.0}),
            ("bool rssi", {"A": True, "B": -71.0}),
            ("string rssi", {"A": "-62", "B": -71.0}),
            ("unknown beacon", {"A": -62.0, "Z": -60.0}),
            ("None observations", None),
            ("list observations", [("A", -62.0)]),
            ("empty observations", {}),
        )
        for label, obs in bad:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    multi.classify_floor(obs)
                with self.assertRaises(ValueError):
                    multi.locate(obs)
                with self.assertRaises(ValueError):
                    multi.locate_with_floor(obs)

    def test_bad_k_and_good_locate(self):
        multi = self._multi()
        for k in TestLocateRejectsWhole.BAD_K:
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    multi.locate({"A": -62.0}, k=k)
                with self.assertRaises(ValueError):
                    multi.locate_with_floor({"A": -62.0}, k=k)
        pos = multi.locate_with_floor({"A": -62.0, "B": -71.0}, k=1)
        self.assertEqual((pos.x, pos.y, pos.floor), (10, 6, 0))
        self.assertTrue(math.isfinite(pos.floor_confidence))


if __name__ == "__main__":
    unittest.main()
