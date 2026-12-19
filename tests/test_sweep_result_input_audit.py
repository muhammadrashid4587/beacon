"""WalkResult/SweepCell/SweepResult constructor audit (0.160.0).

``MultiDeviceTrackReport`` was audited in v0.159.0, but the
sweep harness's own result types validated nothing: a walk
result with zero loops, an unknown scenario, verdicts missing
the target beacon (so ``verdict_d`` KeyErrored) or naming a
bogus verdict, an alarming set naming a beacon outside the
ward and negative restarts all constructed; a sweep cell with
no seeds (so ``to_dict`` named an empty range), verdict tallies
that did not sum to its seeds, alarms beyond the seed count, a
fake sag on the target beacon itself and a nan restart median
all constructed; and a sweep result holding non-cells at a
negative or nan noise constructed, with every container aliased
to the caller's. The constructors now validate the whole input
first — every field's type and finiteness before any
membership, range or tally relation — raise ValueError, copy
the containers and normalise numbers, to the standard
``run_walk``/``run_drift_sweep`` themselves emit. Loose shapes
still construct: a cell with the default empty tallies, an
empty sweep result awaiting its cells, duplicate cells, seeds
in any order and an alarming beacon read healthy.
"""

import math
import unittest

from beacon import (SweepCell, SweepResult, WalkResult,
                    format_sweep_table)

_DEFAULT = object()


def _walk(**overrides):
    fields = dict(
        seed=7, loops=2, scenario="healthy",
        verdicts={"A": "healthy", "B": "healthy",
                  "C": "uncertain", "D": "battery-sag"},
        alarming=frozenset({"D"}), restarts=3)
    fields.update(overrides)
    return WalkResult(**fields)


def _cell(**overrides):
    fields = dict(
        scenario="healthy", loops=2, seeds=(1, 2, 3),
        verdicts_d={"healthy": 2, "uncertain": 1},
        alarms_d=1, fake_sags={"A": 1},
        restarts_median=1.5)
    fields.update(overrides)
    return SweepCell(**fields)


def _result(cells=_DEFAULT, noise_db=_DEFAULT):
    return SweepResult(
        cells=[_cell()] if cells is _DEFAULT else cells,
        noise_db=2.0 if noise_db is _DEFAULT else noise_db)


class WalkResultAuditTest(unittest.TestCase):
    def test_bad_types_rejected(self):
        for field, bad in (("seed", True), ("seed", "7"),
                           ("loops", 2.0), ("restarts", None),
                           ("scenario", None), ("scenario", 7),
                           ("verdicts", []), ("verdicts", "D"),
                           ("alarming", ["D"]), ("alarming", "D")):
            with self.subTest(field=field, bad=bad):
                with self.assertRaisesRegex(ValueError, field):
                    _walk(**{field: bad})
        for bad in ({"A": "healthy", "B": "healthy",
                     "C": "healthy", "D": None},
                    {"A": "healthy", "B": "healthy",
                     "C": "healthy", "": "healthy"}):
            with self.assertRaisesRegex(ValueError, "verdicts"):
                _walk(verdicts=bad)
        for bad in (frozenset({""}), frozenset({1})):
            with self.assertRaisesRegex(ValueError, "alarming"):
                _walk(alarming=bad)

    def test_membership_and_ranges_rejected(self):
        with self.assertRaisesRegex(ValueError, "loops"):
            _walk(loops=0)
        with self.assertRaisesRegex(ValueError, "scenario"):
            _walk(scenario="not-a-scenario")
        # Missing the target beacon: verdict_d would KeyError.
        with self.assertRaisesRegex(ValueError, "verdicts"):
            _walk(verdicts={"A": "healthy", "B": "healthy",
                            "C": "healthy"})
        with self.assertRaisesRegex(ValueError, "verdicts"):
            _walk(verdicts={"A": "healthy", "B": "healthy",
                            "C": "healthy", "D": "healthy",
                            "E": "healthy"})
        with self.assertRaisesRegex(ValueError, "verdicts"):
            _walk(verdicts={"A": "healthy", "B": "healthy",
                            "C": "healthy", "D": "dead"})
        with self.assertRaisesRegex(ValueError, "alarming"):
            _walk(alarming=frozenset({"E"}))
        with self.assertRaisesRegex(ValueError, "restarts"):
            _walk(restarts=-1)

    def test_whole_constructor_checked_first(self):
        # A string restarts beside an unknown scenario names
        # the restarts; a bad verdict type beside zero loops
        # names the verdicts.
        with self.assertRaisesRegex(ValueError, "restarts"):
            _walk(scenario="nope", restarts="3")
        with self.assertRaisesRegex(ValueError, "verdicts"):
            _walk(loops=0, verdicts={"D": None})

    def test_normal_and_loose_shapes(self):
        walk = _walk()
        self.assertEqual(walk.verdict_d, "battery-sag")
        # The caller's containers are copied/normalised.
        verdicts = {"A": "healthy", "B": "healthy",
                    "C": "healthy", "D": "healthy"}
        alarming = {"A"}
        walk = _walk(verdicts=verdicts, alarming=alarming,
                     seed=-5)
        verdicts["D"] = "moved"
        alarming.add("B")
        self.assertEqual(walk.verdict_d, "healthy")
        self.assertEqual(walk.alarming, frozenset({"A"}))
        self.assertIsInstance(walk.alarming, frozenset)


class SweepCellAuditTest(unittest.TestCase):
    def test_bad_types_rejected(self):
        for field, bad in (("scenario", None), ("loops", True),
                           ("alarms_d", 1.0), ("seeds", "123"),
                           ("seeds", (1, True)), ("seeds", {1, 2}),
                           ("verdicts_d", []), ("fake_sags", "A"),
                           ("restarts_median", "1.5"),
                           ("restarts_median", math.nan),
                           ("restarts_median", math.inf),
                           ("restarts_median", True)):
            with self.subTest(field=field, bad=bad):
                with self.assertRaisesRegex(ValueError, field):
                    _cell(**{field: bad})
        with self.assertRaisesRegex(ValueError, "verdicts_d"):
            _cell(verdicts_d={"healthy": "3"})
        with self.assertRaisesRegex(ValueError, "fake_sags"):
            _cell(fake_sags={"A": None})

    def test_membership_ranges_and_tallies_rejected(self):
        with self.assertRaisesRegex(ValueError, "scenario"):
            _cell(scenario="nope")
        with self.assertRaisesRegex(ValueError, "loops"):
            _cell(loops=0)
        with self.assertRaisesRegex(ValueError, "seeds"):
            _cell(seeds=())
        with self.assertRaisesRegex(ValueError, "verdicts_d"):
            _cell(verdicts_d={"dead": 3})
        # Tallies that do not account for every seed.
        for bad in ({"healthy": 2}, {"healthy": 4},
                    {"healthy": 2, "moved": 2}):
            with self.assertRaisesRegex(ValueError,
                                        "verdicts_d"):
                _cell(verdicts_d=bad)
        # A fake sag is another beacon's, never the target's.
        for bad in ({"D": 1}, {"E": 1}, {"A": 4}, {"A": -1}):
            with self.assertRaisesRegex(ValueError, "fake_sags"):
                _cell(fake_sags=bad)
        for bad in (-1, 4):
            with self.assertRaisesRegex(ValueError, "alarms_d"):
                _cell(alarms_d=bad)
        with self.assertRaisesRegex(ValueError,
                                    "restarts_median"):
            _cell(restarts_median=-0.5)

    def test_whole_constructor_checked_first(self):
        with self.assertRaisesRegex(ValueError,
                                    "restarts_median"):
            _cell(scenario="nope", restarts_median=math.nan)
        with self.assertRaisesRegex(ValueError, "verdicts_d"):
            _cell(seeds=(), verdicts_d={"healthy": "3"})

    def test_normal_and_loose_shapes(self):
        cell = _cell(seeds=[3, 1, 2], restarts_median=2)
        self.assertEqual(cell.seeds, (3, 1, 2))
        self.assertEqual(cell.restarts_median, 2.0)
        self.assertEqual(cell.to_dict()["seeds"], "3-2")
        # Default empty tallies: a cell not yet filled.
        empty = SweepCell("healthy", 1, (1, 2))
        self.assertEqual(empty.verdicts_d, {})
        self.assertEqual(empty.to_dict()["n_seeds"], 2)
        # A zero count entry, and the caller's dicts copied.
        verdicts_d = {"healthy": 3, "moved": 0}
        cell = _cell(verdicts_d=verdicts_d)
        verdicts_d["healthy"] = 0
        self.assertEqual(cell.verdicts_d["healthy"], 3)


class SweepResultAuditTest(unittest.TestCase):
    def test_bad_inputs_rejected(self):
        for bad in (None, "cell", {"healthy": _cell()},
                    [_cell().to_dict()], [None]):
            with self.subTest(cells=bad):
                with self.assertRaisesRegex(ValueError, "cells"):
                    _result(cells=bad)
        for bad in ("2", None, True, math.nan, math.inf, -1.0):
            with self.subTest(noise_db=bad):
                with self.assertRaisesRegex(ValueError,
                                            "noise_db"):
                    _result(noise_db=bad)

    def test_whole_constructor_checked_first(self):
        # A non-cell beside a negative noise names the cell.
        with self.assertRaisesRegex(ValueError, "cells"):
            _result(cells=[None], noise_db=-1.0)

    def test_normal_and_loose_shapes(self):
        result = _result(noise_db=0)
        self.assertEqual(result.noise_db, 0.0)
        self.assertIs(result.cell("healthy", 2),
                      result.cells[0])
        self.assertIn("healthy", format_sweep_table(result))
        # Empty awaiting its cells, as run_drift_sweep builds
        # it; duplicate cells from a doubled request; and the
        # caller's list copied.
        cells = [_cell(), _cell()]
        result = _result(cells=cells)
        cells.clear()
        self.assertEqual(len(result.cells), 2)
        self.assertEqual(SweepResult().cells, [])
        self.assertEqual(SweepResult(cells=(_cell(),)).cells,
                         [_cell()])


if __name__ == "__main__":
    unittest.main()
