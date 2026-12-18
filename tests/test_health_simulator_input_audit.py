"""Health / simulator input audit (0.132.0).

v0.129.0 audited the library ``feed()`` methods, v0.130.0 the
one-shot ``estimate``/``locate`` family and v0.131.0 the
survey/map-building surfaces; the health check that decides which
beacons to trust and the simulator that generates every survey
still took theirs on trust. A nan RSSI or position averaged into
an "ok" health verdict at a nan mean residual, a survey of only
unknown ids reported every beacon dead, duplicate beacon ids
shared one residual list, a nan threshold classified everything
ok, and a duplicated health-report entry overwrote the earlier
verdict. In the simulator a nan path point poisoned its step's
readings, a negative path-loss exponent inverted the model,
batteries keyed by an unknown id were silently dropped, a
fractional floor simulated a device between floors, and a nan
``rectangular_walk`` width produced a nan path.

Now both families validate the whole input before any verdict or
step is produced and raise ValueError. Documented behaviour is
kept: a step that heard nothing still counts toward
``expected_samples`` (dead-beacon evidence), extra step keys (the
simulator's ``battery``) stay ignored, an empty batteries mapping
degrades nothing, and beacons on one non-zero floor still assess
and simulate against a single-floor survey/path read as walked
on that floor.
"""

import math
import unittest

from beacon import (Beacon, BeaconHealth, BatteryModel,
                    assess_beacon_health, healthy_beacons,
                    simulate_multifloor_walk, simulate_walk,
                    two_floor_walk)
from beacon.simulate import rectangular_walk

BEACONS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
FLOORS = BEACONS + [Beacon("E", 0, 0, floor=1),
                    Beacon("F", 20, 0, floor=1),
                    Beacon("G", 20, 12, floor=1),
                    Beacon("H", 0, 12, floor=1)]
NAN = float("nan")
INF = float("inf")
STEP = {"true": (10.0, 6.0),
        "rssi": {"A": -80.3, "B": -80.3, "C": -80.3, "D": -80.3}}


class TestAssessBeaconHealth(unittest.TestCase):
    def test_bad_surveys_rejected(self):
        bad_steps = [
            None, [], {}, "survey",
            [{"true": (10.0, 6.0)}],
            [{"rssi": {"A": -70.0}}],
            ["step"],
            [{"true": (NAN, 6.0), "rssi": {"A": -70.0}}],
            [{"true": (10.0, INF), "rssi": {"A": -70.0}}],
            [{"true": ("10", 6.0), "rssi": {"A": -70.0}}],
            [{"true": (True, 6.0), "rssi": {"A": -70.0}}],
            [{"true": (10.0,), "rssi": {"A": -70.0}}],
            [{"true": (10.0, 6.0, 0), "rssi": {"A": -70.0}}],
            [{"true": "ab", "rssi": {"A": -70.0}}],
            [{"true": (10.0, 6.0), "rssi": {"A": NAN}}],
            [{"true": (10.0, 6.0), "rssi": {"A": INF}}],
            [{"true": (10.0, 6.0), "rssi": {"A": True}}],
            [{"true": (10.0, 6.0), "rssi": {"A": "-70"}}],
            # Unknown ids raise: a survey of only unknown ids
            # used to report every beacon dead.
            [{"true": (10.0, 6.0), "rssi": {"Z": -70.0}}],
            [{"true": (10.0, 6.0), "rssi": None}],
            # A bad later step rejects the whole survey, even
            # after good steps.
            [STEP, {"true": (1.0, 1.0), "rssi": {"A": NAN}}],
        ]
        for steps in bad_steps:
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    assess_beacon_health(BEACONS, steps)

    def test_bad_beacons_and_threshold_rejected(self):
        for beacons in [None, [], "ABCD", BEACONS + [Beacon("A", 1, 1)],
                        ["A"], FLOORS]:
            with self.subTest(beacons=beacons):
                with self.assertRaises(ValueError):
                    assess_beacon_health(beacons, [STEP])
        for threshold in [NAN, INF, -INF, True, "5", None, 0, -1.0]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    assess_beacon_health(
                        BEACONS, [STEP],
                        drift_threshold_db=threshold)

    def test_good_survey_unchanged(self):
        survey = simulate_walk(rectangular_walk(20, 12, 10), BEACONS,
                               noise_db=0.0, seed=7)
        report = assess_beacon_health(BEACONS, survey)
        self.assertEqual([r.status for r in report], ["ok"] * 4)
        for entry in report:
            self.assertAlmostEqual(entry.mean_residual_db, 0.0,
                                   places=9)
            self.assertEqual(entry.samples, 40)
            self.assertEqual(entry.expected_samples, 40)

    def test_empty_rssi_step_is_dead_evidence(self):
        report = assess_beacon_health(
            BEACONS, [{"true": (10.0, 6.0), "rssi": {}}])
        self.assertEqual([r.status for r in report], ["dead"] * 4)
        self.assertEqual([r.expected_samples for r in report],
                         [1] * 4)

    def test_extra_step_keys_ignored(self):
        # The simulator's battery true charge rides along.
        steps = simulate_walk([(10.0, 6.0)], BEACONS, noise_db=0.0,
                              batteries=BatteryModel(), seed=7)
        self.assertIn("battery", steps[0])
        report = assess_beacon_health(BEACONS, steps)
        self.assertEqual([r.status for r in report], ["ok"] * 4)

    def test_stop_at_beacon_position_scored_at_min_distance(self):
        # -39 dBm is the model at the 0.1 m minimum distance.
        report = assess_beacon_health(
            BEACONS, [{"true": (0.0, 0.0), "rssi": {"A": -39.0}}])
        self.assertEqual(report[0].status, "ok")
        self.assertAlmostEqual(report[0].mean_residual_db, 0.0,
                               places=9)

    def test_single_nonzero_floor_assesses(self):
        upstairs = [Beacon(b.id, b.x, b.y, floor=1) for b in BEACONS]
        report = assess_beacon_health(upstairs, [STEP])
        self.assertEqual(len(report), 4)


class TestBeaconHealthAndHealthyBeacons(unittest.TestCase):
    def test_inconsistent_verdicts_rejected_at_construction(self):
        bad = [dict(id="", status="ok", mean_residual_db=0.0,
                    samples=1, expected_samples=1),
               dict(id="A", status="bogus", mean_residual_db=0.0,
                    samples=1, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=NAN,
                    samples=1, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=INF,
                    samples=1, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=True,
                    samples=1, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=None,
                    samples=1, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=0.0,
                    samples=0, expected_samples=1),
               dict(id="A", status="dead", mean_residual_db=0.0,
                    samples=0, expected_samples=1),
               dict(id="A", status="dead", mean_residual_db=None,
                    samples=1, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=0.0,
                    samples=2, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=0.0,
                    samples=1, expected_samples=0),
               dict(id="A", status="ok", mean_residual_db=0.0,
                    samples=True, expected_samples=1),
               dict(id="A", status="ok", mean_residual_db=0.0,
                    samples=1.0, expected_samples=1)]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BeaconHealth(**kwargs)

    def test_bad_reports_rejected(self):
        good = assess_beacon_health(BEACONS, [STEP])
        # A duplicated entry used to overwrite the ok verdict.
        duplicated = good + [BeaconHealth("A", "dead", None, 0, 1)]
        for report in [None, "ABCD", ["A", "B", "C", "D"],
                       duplicated, good[:3]]:
            with self.subTest(report=report):
                with self.assertRaises(ValueError):
                    healthy_beacons(BEACONS, report)
        with self.assertRaises(ValueError):
            healthy_beacons([], [])
        self.assertEqual(
            [b.id for b in healthy_beacons(BEACONS, good)],
            ["A", "B", "C", "D"])


class TestSimulateWalk(unittest.TestCase):
    def test_bad_paths_and_beacons_rejected(self):
        for path in [None, [], "ab", [(NAN, 6.0)], [(10.0, INF)],
                     [("10", 6.0)], [(True, 6.0)], [(10.0,)],
                     [(10.0, 6.0, 0)], ["ab"],
                     [(10.0, 6.0), (NAN, 6.0)]]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    simulate_walk(path, BEACONS, noise_db=0.0)
        for beacons in [None, [], "ABCD",
                        BEACONS + [Beacon("A", 1, 1)], FLOORS]:
            with self.subTest(beacons=beacons):
                with self.assertRaises(ValueError):
                    simulate_walk([(10.0, 6.0)], beacons,
                                  noise_db=0.0)

    def test_bad_parameters_rejected(self):
        bad_kwargs = [
            dict(noise_db=NAN), dict(noise_db=INF),
            dict(noise_db=-1.0), dict(noise_db=True),
            dict(noise_db="2"),
            dict(path_loss_exponent=NAN),
            dict(path_loss_exponent=INF),
            dict(path_loss_exponent=0),
            dict(path_loss_exponent=-2.0),
            dict(path_loss_exponent=True),
            dict(path_loss_exponent="2"),
            dict(step_seconds=NAN), dict(step_seconds=INF),
            dict(step_seconds=0), dict(step_seconds=-1.0),
            dict(step_seconds=True), dict(step_seconds="1"),
            dict(seed=1.5), dict(seed=True), dict(seed="7"),
            dict(batteries="x"),
            dict(batteries={"Z": BatteryModel()}),
            dict(batteries={"A": "x"}),
            dict(batteries={1: BatteryModel()}),
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    simulate_walk([(10.0, 6.0)], BEACONS, **kwargs)

    def test_good_walk_unchanged_and_reproducible(self):
        path = rectangular_walk(20, 12, 10)
        a = simulate_walk(path, BEACONS, noise_db=2.0, seed=42)
        b = simulate_walk(path, BEACONS, noise_db=2.0, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 40)
        for step in a:
            self.assertEqual(set(step["rssi"]), {"A", "B", "C", "D"})
            for rssi in step["rssi"].values():
                self.assertTrue(math.isfinite(rssi))

    def test_point_at_beacon_reads_at_min_distance(self):
        step = simulate_walk([(0.0, 0.0)], BEACONS, noise_db=0.0)[0]
        self.assertAlmostEqual(step["rssi"]["A"], -39.0, places=9)

    def test_empty_batteries_mapping_degrades_nothing(self):
        steps = simulate_walk([(10.0, 6.0)], BEACONS, noise_db=0.0,
                              batteries={})
        self.assertNotIn("battery", steps[0])
        self.assertEqual(set(steps[0]["rssi"]),
                         {"A", "B", "C", "D"})

    def test_single_nonzero_floor_simulates(self):
        upstairs = [Beacon(b.id, b.x, b.y, floor=1) for b in BEACONS]
        steps = simulate_walk([(10.0, 6.0)], upstairs, noise_db=0.0)
        self.assertEqual(set(steps[0]["rssi"]),
                         {"A", "B", "C", "D"})


class TestSimulateMultifloorWalk(unittest.TestCase):
    def test_bad_inputs_rejected(self):
        for path in [None, [], [(1.0, 1.0)], [(1.0, 1.0, True)],
                     [(1.0, 1.0, 0.5)], [(1.0, 1.0, "0")],
                     [(NAN, 1.0, 0)]]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    simulate_multifloor_walk(path, FLOORS,
                                             noise_db=0.0)
        bad_kwargs = [
            dict(floor_height_m=NAN), dict(floor_height_m=INF),
            dict(floor_height_m=0), dict(floor_height_m=-3.0),
            dict(floor_height_m=True), dict(floor_height_m="3"),
            dict(floor_attenuation_db=NAN),
            dict(floor_attenuation_db=INF),
            dict(floor_attenuation_db=-15.0),
            dict(floor_attenuation_db=True),
            dict(noise_db=NAN), dict(seed="7"),
            dict(batteries={"Z": BatteryModel()}),
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    simulate_multifloor_walk(
                        [(10.0, 6.0, 0)], FLOORS, **kwargs)

    def test_good_walk_unchanged(self):
        steps = simulate_multifloor_walk(
            two_floor_walk(20, 12, 5), FLOORS, noise_db=0.0, seed=7)
        self.assertEqual(len(steps), 40)
        self.assertEqual(steps[0]["true"][2], 0)
        self.assertEqual(steps[-1]["true"][2], 1)
        # Zero attenuation is a real (slab-free) model.
        steps = simulate_multifloor_walk(
            [(10.0, 6.0, 1)], FLOORS, noise_db=0.0,
            floor_attenuation_db=0.0)
        self.assertTrue(all(math.isfinite(r)
                            for r in steps[0]["rssi"].values()))


class TestRectangularWalk(unittest.TestCase):
    def test_bad_rooms_rejected(self):
        bad_args = [(NAN, 12, 10), (INF, 12, 10), (20, NAN, 10),
                    (20, INF, 10), (-20, 12, 10), (20, 0, 10),
                    ("20", 12, 10), (True, 12, 10),
                    (20, 12, 0), (20, 12, -1), (20, 12, 2.5),
                    (20, 12, True), (20, 12, "10"),
                    (20, 12, 10, NAN), (20, 12, 10, INF),
                    (20, 12, 10, -1.0), (20, 12, 10, 6.0),
                    (20, 12, 10, 10.0), (20, 12, 10, True),
                    (20, 12, 10, "2")]
        for args in bad_args:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    rectangular_walk(*args)
                with self.assertRaises(ValueError):
                    two_floor_walk(*args)

    def test_good_walk_unchanged(self):
        path = rectangular_walk(20, 12, 10)
        self.assertEqual(len(path), 40)
        self.assertEqual(path[0], (2.0, 2.0))
        self.assertEqual(len(two_floor_walk(20, 12, 10)), 80)
        # A zero margin walks the walls themselves.
        self.assertEqual(rectangular_walk(20, 12, 1, margin=0)[0],
                         (0, 0))


class TestBatteryModelConstruction(unittest.TestCase):
    def test_bad_fields_rejected(self):
        for kwargs in [dict(initial=True), dict(initial="1"),
                       dict(initial=NAN), dict(initial=INF),
                       dict(cutoff=True), dict(cutoff="0.05"),
                       dict(drain_rate_per_hour=True),
                       dict(drain_rate_per_hour="0.05"),
                       dict(max_rssi_loss_db=False),
                       dict(max_extra_noise_db="3")]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BatteryModel(**kwargs)

    def test_good_model_unchanged(self):
        model = BatteryModel()
        self.assertEqual(model.level_at(0), 1.0)
        self.assertFalse(model.is_dark(1.0))


if __name__ == "__main__":
    unittest.main()
