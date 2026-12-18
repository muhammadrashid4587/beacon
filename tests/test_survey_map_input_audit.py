"""Survey / map-building input audit (0.131.0).

v0.129.0 audited the library ``feed()`` methods and v0.130.0 the
one-shot ``estimate``/``locate`` family; the surfaces that build
the map those readings are matched against still took theirs on
trust. An inf ``grid_points`` width hung forever and a nan one
made nan cells; a nan RSSI or position in a survey step was
averaged into a fingerprint cell; a string RSSI crashed ``add``
after the beacons before it had already been summed; an empty
sample created a phantom cell; a multi-floor step on a floor with
no beacons, or hearing only other floors' beacons, was silently
dropped (the latter leaving a phantom cell that made its floor
look surveyed); calibration fitted ``(nan, nan)`` constants and
swallowed every error as "too little data", so a multi-floor
survey silently calibrated nothing; and the ``from_dict``
loaders coerced strings, truncated fractional counts, let
duplicate cells/floors/beacons overwrite or share, dropped
unknown keys, and loaded a radio map for different beacons than
the survey's without a word.

Now every survey/map-building surface validates the whole input
before any of it is used and raises ValueError: a rejected
sample changes no cell, a rejected survey builds no map, and
either can be corrected and run again. Unknown beacon ids
raise, this family's convention; documented behaviour is kept —
cross-floor readings are dropped from a floor's fingerprints,
a beacon with too little (or non-decreasing) calibration data
is left unchanged, and map-only / steps-only surveys round-trip.
"""

import copy
import math
import unittest

from beacon import (Beacon, FingerprintMap, MultiFloorFingerprintMap,
                    Survey, build_fingerprint_map,
                    build_multifloor_fingerprint_map, calibrate_beacon,
                    calibrate_survey, fit_path_loss, grid_points)

BEACONS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
FLOORS = BEACONS + [Beacon("E", 0, 0, floor=1),
                    Beacon("F", 20, 0, floor=1),
                    Beacon("G", 20, 12, floor=1),
                    Beacon("H", 0, 12, floor=1)]
NAN = float("nan")
INF = float("inf")
STEP = {"true": (1.0, 1.0), "rssi": {"A": -60.0, "B": -70.0}}


class TestGridPoints(unittest.TestCase):
    def test_non_finite_and_wrong_type_rejected(self):
        for args in [(NAN, 12, 2), (INF, 12, 2), (20, NAN, 2),
                     (20, INF, 2), (20, 12, NAN), (20, 12, INF),
                     (20, 12, 2, NAN), (20, 12, 2, INF),
                     ("20", 12, 2), (True, 12, 2), (20, 12, True),
                     (20, 12, 2, True), (20, 12, 2, None)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    grid_points(*args)

    def test_good_grid_unchanged(self):
        self.assertEqual(len(grid_points(20.0, 12.0, 2.0)), 60)


class TestBeaconConstruction(unittest.TestCase):
    def test_bad_beacons_rejected_at_construction(self):
        for kwargs in [dict(id=""), dict(id=None), dict(id=1),
                       dict(x=NAN), dict(x=INF), dict(y="0"),
                       dict(x=True), dict(rssi_at_1m=NAN),
                       dict(path_loss_exponent=0),
                       dict(path_loss_exponent=-2.0),
                       dict(path_loss_exponent=NAN),
                       dict(floor=True), dict(floor=1.5),
                       dict(floor="1")]:
            fields = dict(id="A", x=0, y=0)
            fields.update(kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Beacon(**fields)


class TestFingerprintMapAdd(unittest.TestCase):
    def test_bad_ids_rejected(self):
        for ids in ["AB", [], None, [1, 2], [None], [True], [""],
                    ["A", "A"], {"A": 1}]:
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    FingerprintMap(ids)

    def test_rejected_sample_changes_no_cell(self):
        radio_map = FingerprintMap(["A", "B"])
        radio_map.add((1.0, 1.0), {"A": -60.0, "B": -70.0})
        before = radio_map.to_dict()
        bad = [((NAN, 1.0), {"A": -60.0}),
               ((1.0, INF), {"A": -60.0}),
               (("1", 1.0), {"A": -60.0}),
               ((True, 1.0), {"A": -60.0}),
               ((1.0,), {"A": -60.0}),
               ((1.0, 1.0, 0), {"A": -60.0}),
               (None, {"A": -60.0}),
               ((2.0, 2.0), {"A": NAN}),
               ((2.0, 2.0), {"A": INF}),
               ((2.0, 2.0), {"A": True}),
               # The pre-audit partial apply: A was summed, then
               # B crashed the sample with TypeError.
               ((1.0, 1.0), {"A": -30.0, "B": "-70"}),
               ((1.0, 1.0), {"A": -30.0, "Z": -70.0}),
               ((2.0, 2.0), {}),
               ((2.0, 2.0), None),
               ((2.0, 2.0), [("A", -60.0)])]
        for point, observations in bad:
            with self.subTest(point=point, observations=observations):
                with self.assertRaises(ValueError):
                    radio_map.add(point, observations)
                self.assertEqual(radio_map.to_dict(), before)
        # And a corrected sample still lands.
        radio_map.add((1.0, 1.0), {"A": -62.0, "B": -72.0})
        self.assertEqual(radio_map.fingerprint((1.0, 1.0)),
                         {"A": -61.0, "B": -71.0})


class TestBuildFingerprintMap(unittest.TestCase):
    def test_bad_surveys_rejected_whole(self):
        bad_steps = [
            None, "steps", [None], [{"true": (1, 1)}],
            [{"rssi": {"A": -60.0}}],
            [{**STEP, "junk": 1}],
            [{"true": (1, 1, 0), "rssi": {"A": -60.0}}],
            [STEP, {"true": (2, 2, 0), "rssi": {"A": -60.0}}],
            [{"true": (NAN, 1), "rssi": {"A": -60.0}}],
            [{"true": (1, 1), "rssi": {"A": NAN}}],
            [{"true": (1, 1), "rssi": {"A": INF}}],
            [{"true": (1, 1), "rssi": {"Z": -60.0}}],
            [{"true": (1, 1), "rssi": {}}],
            [{"true": (1, 1), "rssi": None}],
        ]
        for steps in bad_steps:
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    build_fingerprint_map(BEACONS, steps)
        for beacons in [None, [], "AB", BEACONS + BEACONS[:1],
                        [{"id": "A"}]]:
            with self.subTest(beacons=beacons):
                with self.assertRaises(ValueError):
                    build_fingerprint_map(beacons, [STEP])

    def test_good_survey_still_builds(self):
        radio_map = build_fingerprint_map(BEACONS, [STEP])
        self.assertEqual(radio_map.fingerprint((1.0, 1.0)),
                         {"A": -60.0, "B": -70.0})


class TestMultiFloorBuild(unittest.TestCase):
    STEPS = [{"true": (1.0, 1.0, 0),
              "rssi": {"A": -60.0, "E": -80.0}},
             {"true": (1.0, 1.0, 1),
              "rssi": {"E": -60.0, "A": -85.0}}]

    def test_bad_surveys_rejected(self):
        bad = [
            # Unknown id / nan reading used to be dropped.
            [self.STEPS[0],
             {"true": (1, 1, 1), "rssi": {"E": -60.0, "Z": NAN}}],
            # Bool floor used to mean floor 1.
            [{"true": (1, 1, True), "rssi": {"E": -60.0}},
             self.STEPS[0]],
            # A floor with no beacons used to vanish.
            self.STEPS + [{"true": (5, 5, 7), "rssi": {"A": -60.0}}],
            # Single-floor steps in a multi-floor build.
            [STEP],
            # Duplicate beacon id across floors.
            None,
        ]
        for steps in bad[:-1]:
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    build_multifloor_fingerprint_map(FLOORS, steps)
        with self.assertRaises(ValueError):
            build_multifloor_fingerprint_map(
                [Beacon("A", 0, 0), Beacon("A", 0, 0, floor=1)],
                self.STEPS)

    def test_cross_floor_only_step_records_no_phantom_cell(self):
        # Floor 1's only step hears floor 0's beacons: pre-audit
        # it built a phantom cell and the floor looked surveyed.
        steps = [self.STEPS[0],
                 {"true": (2.0, 2.0, 1), "rssi": {"A": -85.0}}]
        with self.assertRaises(ValueError):
            build_multifloor_fingerprint_map(FLOORS, steps)
        # Beside a real floor-1 step it simply records nothing.
        radio_map = build_multifloor_fingerprint_map(
            FLOORS, self.STEPS + steps[1:])
        self.assertEqual(len(radio_map.maps[1]), 1)
        # Cross-floor readings stay out of the fingerprints.
        self.assertEqual(
            radio_map.maps[0].fingerprint((1.0, 1.0)), {"A": -60.0})

    def test_bad_floor_maps_rejected(self):
        cell = build_fingerprint_map(BEACONS, [STEP])
        for floor_maps in [None, {}, {True: cell}, {NAN: cell},
                           {"0": cell}, {0: "x"},
                           {0: FingerprintMap(["A"])}]:
            with self.subTest(floor_maps=floor_maps):
                with self.assertRaises(ValueError):
                    MultiFloorFingerprintMap(floor_maps)
        with self.assertRaises(ValueError):  # id on two floors
            MultiFloorFingerprintMap({0: cell, 1: cell})


class TestMapFromDict(unittest.TestCase):
    def _data(self):
        radio_map = FingerprintMap(["A", "B"])
        radio_map.add((1.0, 1.0), {"A": -60.0, "B": -70.0})
        return radio_map.to_dict()

    def test_bad_dicts_rejected(self):
        def mutated(fn):
            data = copy.deepcopy(self._data())
            fn(data)
            return data

        bad = [
            None, {}, {"beacon_ids": ["A", "B"]},
            mutated(lambda d: d.update(junk=1)),
            mutated(lambda d: d.update(beacon_ids="AB")),
            mutated(lambda d: d.update(cells=None)),
            mutated(lambda d: d["cells"][0].update(junk=1)),
            mutated(lambda d: d["cells"][0].update(point=[NAN, 1])),
            mutated(lambda d: d["cells"][0].update(point=[1])),
            mutated(lambda d: d["cells"][0]["sums"].__setitem__(0, NAN)),
            mutated(lambda d: d["cells"][0]["sums"].__setitem__(0, "-60")),
            mutated(lambda d: d["cells"][0]["sums"].__setitem__(0, True)),
            mutated(lambda d: d["cells"][0]["counts"].__setitem__(0, 1.9)),
            mutated(lambda d: d["cells"][0]["counts"].__setitem__(0, -1)),
            mutated(lambda d: d["cells"][0]["counts"].__setitem__(0, True)),
            # Zero count hiding a non-zero sum.
            mutated(lambda d: d["cells"][0]["counts"].__setitem__(0, 0)),
            # A cell recording no samples at all.
            mutated(lambda d: d["cells"][0].update(
                sums=[0.0, 0.0], counts=[0, 0])),
            # Duplicate cell overwriting the first.
            mutated(lambda d: d["cells"].append(
                {"point": [1.0, 1.0], "sums": [-30.0, -35.0],
                 "counts": [1, 1]})),
            mutated(lambda d: d["cells"][0].update(sums=[-60.0])),
        ]
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    FingerprintMap.from_dict(data)

    def test_multifloor_bad_dicts_rejected(self):
        radio_map = build_multifloor_fingerprint_map(
            FLOORS, TestMultiFloorBuild.STEPS)
        good = radio_map.to_dict()
        self.assertEqual(
            MultiFloorFingerprintMap.from_dict(
                copy.deepcopy(good)).floors, [0, 1])
        for mutate in [
                lambda d: d.update(junk=1),
                lambda d: d["floors"][0].update(floor=True),
                lambda d: d["floors"][0].update(floor=0.5),
                lambda d: d["floors"][0].update(floor="0"),
                lambda d: d["floors"].append(copy.deepcopy(d["floors"][0])),
                lambda d: d["floors"][0].update(junk=1),
                lambda d: d.update(floors=[])]:
            data = copy.deepcopy(good)
            mutate(data)
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    MultiFloorFingerprintMap.from_dict(data)


class TestCalibration(unittest.TestCase):
    def test_fit_path_loss_validates_samples(self):
        for samples in [None, "x", [(1, -59), (NAN, -70)],
                        [(1, -59), (INF, -70)], [(1, -59), (10, NAN)],
                        [(True, -59), (10, -79)],
                        [("1", -59), (10, -79)],
                        [(1, -59, 9), (10, -79, 9)],
                        [(1,), (10, -79)], [None, (10, -79)]]:
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    fit_path_loss(samples)
        rssi_at_1m, exponent = fit_path_loss([(1.0, -59.0),
                                              (10.0, -79.0)])
        self.assertAlmostEqual(rssi_at_1m, -59.0)
        self.assertAlmostEqual(exponent, 2.0)

    def test_calibrate_beacon_validates_and_clamps_zero(self):
        beacon = Beacon("A", 0, 0)
        for samples in [None, [((NAN, 0), -59.0), ((10, 0), -79.0)],
                        [((1, 0), NAN), ((10, 0), -79.0)],
                        [((1, 0, 0), -59.0), ((10, 0), -79.0)]]:
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    calibrate_beacon(beacon, samples)
        with self.assertRaises(ValueError):
            calibrate_beacon("A", [((1, 0), -59.0), ((10, 0), -79.0)])
        # A stop at the beacon itself fits at the model's minimum
        # distance instead of failing (and, via calibrate_survey,
        # silently leaving the beacon uncalibrated).
        fitted = calibrate_beacon(
            beacon, [((0.0, 0.0), -39.0), ((1.0, 0.0), -59.0),
                     ((10.0, 0.0), -79.0)])
        self.assertTrue(math.isfinite(fitted.rssi_at_1m))
        self.assertAlmostEqual(fitted.path_loss_exponent, 2.0,
                               places=6)

    def test_calibrate_survey_validates_whole_survey(self):
        good = [{"true": (1.0, 0.0), "rssi": {"A": -59.0}},
                {"true": (10.0, 0.0), "rssi": {"A": -79.0}}]
        bad = [
            [{"true": (1, 0), "rssi": {"A": -59.0, "Z": NAN}}],
            [{"true": (NAN, 0), "rssi": {"A": -59.0}}] + good[1:],
            [{"true": (1, 0), "rssi": {"A": NAN}}] + good[1:],
            # Multi-floor steps silently calibrated nothing.
            [{"true": (1, 0, 0), "rssi": {"A": -59.0}}] + good[1:],
        ]
        for steps in bad:
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    calibrate_survey(BEACONS, steps)
        with self.assertRaises(ValueError):  # duplicate ids
            calibrate_survey(BEACONS + BEACONS[:1], good)
        # Documented behaviour kept: too little data, and RSSI not
        # decreasing, leave the beacon unchanged.
        unchanged = calibrate_survey(BEACONS, good[:1])
        self.assertEqual(unchanged, BEACONS)
        rising = [{"true": (1.0, 0.0), "rssi": {"A": -79.0}},
                  {"true": (10.0, 0.0), "rssi": {"A": -59.0}}]
        self.assertEqual(calibrate_survey(BEACONS, rising), BEACONS)
        calibrated = calibrate_survey(BEACONS, good)
        self.assertAlmostEqual(calibrated[0].rssi_at_1m, -59.0)
        self.assertEqual(calibrated[1:], BEACONS[1:])


class TestSurvey(unittest.TestCase):
    def _survey(self):
        return Survey.build(BEACONS, [STEP])

    def test_build_validates_whole_survey(self):
        bad = [
            [STEP, {"true": (2, 2, 0), "rssi": {"A": -60.0}}],
            [{"true": (1, 1, 0), "rssi": {"A": -60.0}}, STEP],
            [{"true": (1, 1), "rssi": {"A": NAN}}],
            [{"true": (1, 1), "rssi": {"Z": -60.0}}],
        ]
        for steps in bad:
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    Survey.build(BEACONS, steps)
        with self.assertRaises(ValueError):
            Survey.build(BEACONS + BEACONS[:1], [STEP])
        with self.assertRaises(ValueError):  # direct construction too
            Survey(BEACONS, [{"true": (1, 1), "rssi": {"A": NAN}}])

    def test_steps_are_copied(self):
        steps = [copy.deepcopy(STEP)]
        survey = Survey(BEACONS, steps)
        steps[0]["rssi"]["A"] = NAN
        self.assertEqual(survey.steps[0]["rssi"]["A"], -60.0)

    def test_radio_map_must_match_survey(self):
        other = build_fingerprint_map(
            [Beacon("X", 0, 0), Beacon("Y", 1, 1)],
            [{"true": (1, 1), "rssi": {"X": -60.0}}])
        with self.assertRaises(ValueError):
            Survey(BEACONS, [STEP], radio_map=other)
        with self.assertRaises(ValueError):
            Survey(BEACONS, [STEP], radio_map="map")
        multi = build_multifloor_fingerprint_map(
            FLOORS, TestMultiFloorBuild.STEPS)
        with self.assertRaises(ValueError):  # kind vs steps
            Survey(FLOORS, [STEP], radio_map=multi)
        # Map-only and steps-only surveys still work.
        survey = self._survey()
        map_only = Survey(BEACONS, [], radio_map=survey.radio_map)
        self.assertEqual(map_only.fingerprint_map().locate(
            {"A": -60.0, "B": -70.0}), (1.0, 1.0))
        self.assertEqual(
            Survey(BEACONS, [STEP]).fingerprint_map().cells,
            [(1.0, 1.0)])

    def test_from_dict_validates_whole_file(self):
        good = self._survey().to_dict()
        self.assertEqual(Survey.from_dict(copy.deepcopy(good)).to_dict(),
                         good)

        def mutated(fn):
            data = copy.deepcopy(good)
            fn(data)
            return data

        bad = [
            mutated(lambda d: d.update(version=True)),
            mutated(lambda d: d.update(junk=1)),
            mutated(lambda d: d["beacons"][0].update(x=NAN)),
            mutated(lambda d: d["beacons"][0].update(x="0")),
            mutated(lambda d: d["beacons"][0].update(floor=True)),
            mutated(lambda d: d["beacons"][0].update(junk=1)),
            mutated(lambda d: d["beacons"][0].pop("id")),
            mutated(lambda d: d["beacons"].append(
                dict(d["beacons"][0]))),
            mutated(lambda d: d.update(beacons="AB")),
            mutated(lambda d: d["steps"][0]["rssi"].update(A=NAN)),
            mutated(lambda d: d["steps"][0]["rssi"].update(Z=-1.0)),
            mutated(lambda d: d["steps"][0].update(junk=1)),
            mutated(lambda d: d["steps"][0].update(true=[1, 1, 0, 9])),
            mutated(lambda d: d["radio_map"].update(junk=1)),
            mutated(lambda d: d["radio_map"]["map"].update(
                beacon_ids=["W", "X", "Y", "Z"])),
            mutated(lambda d: d["radio_map"]["map"]["cells"][0]
                    ["sums"].__setitem__(0, NAN)),
        ]
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    Survey.from_dict(data)
        # Omitted steps / radio_map / calibration fields keep
        # their documented defaults.
        minimal = copy.deepcopy(good)
        del minimal["steps"], minimal["radio_map"]
        for entry in minimal["beacons"]:
            del entry["rssi_at_1m"], entry["path_loss_exponent"]
            del entry["floor"]
        loaded = Survey.from_dict(minimal)
        self.assertEqual(loaded.steps, [])
        self.assertIsNone(loaded.radio_map)
        self.assertEqual(loaded.beacons[0].rssi_at_1m, -59.0)

    def test_to_dict_revalidates_mutated_survey(self):
        survey = self._survey()
        survey.steps[0]["rssi"]["A"] = NAN
        with self.assertRaises(ValueError):
            survey.to_dict()


if __name__ == "__main__":
    unittest.main()
