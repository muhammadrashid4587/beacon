"""Coverage-heatmap / map-overlay input audit (beacon 0.135.0).

The whole input is validated before any cell, summary or SVG is
produced, following the placement/layout audit (v0.134.0): a bool
sigma or a duplicated beacon used to make every cell's ellipse
raise, and the degenerate-geometry handler turned that into a
ward of degenerate cells; a nan cell summarised to a nan mean;
nan coloured very loose / green; and the overlay rendered a nan
ward width, nan coverage and ``drift="yes"`` without complaint.
"""

import math
import os
import tempfile
import unittest

from beacon import (BatteryModel, Beacon, confidence_colour,
                    coverage_heatmap, heatmap_summary, load_track_json,
                    plan_deployment, planner_colour, planner_heatmap,
                    planner_heatmap_summary, render_map_overlay,
                    write_map_overlay)
from beacon.map_overlay import (CoverageCell, HeatmapSummary,
                                PlannerCell, PlannerHeatmapSummary,
                                load_track_for_overlay)

NAN = math.nan
INF = math.inf
CORNERS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
BAD_NUMBERS = (True, "2", NAN, INF, -INF, None)


def _row(**overrides):
    row = {"t": 0.0, "x": 2.0, "y": 2.0, "floor": 0,
           "ellipse_semi_major_m": 1.0,
           "ellipse_semi_minor_m": 0.5,
           "ellipse_angle_deg": 30.0, "coverage": 1.0}
    row.update(overrides)
    return row


def _plan():
    return plan_deployment(
        {b.id: BatteryModel(drain_rate_per_hour=0.05)
         for b in CORNERS})


class CoverageHeatmapAuditTest(unittest.TestCase):
    def test_bad_input_is_a_caller_error_not_degenerate_cells(self):
        calls = [
            lambda: coverage_heatmap(None),
            lambda: coverage_heatmap("ABCD"),
            lambda: coverage_heatmap(CORNERS[:2]),
            lambda: coverage_heatmap(CORNERS + CORNERS[:1]),
            lambda: coverage_heatmap(
                [CORNERS[0], CORNERS[1], "x"]),
            lambda: coverage_heatmap(CORNERS, sigma_rssi_db=True),
            lambda: coverage_heatmap(CORNERS, sigma_rssi_db="2"),
            lambda: coverage_heatmap(CORNERS, sigma_rssi_db=NAN),
            lambda: coverage_heatmap(CORNERS, width_m=NAN),
            lambda: coverage_heatmap(CORNERS, height_m=True),
            lambda: coverage_heatmap(CORNERS, spacing=NAN),
            lambda: coverage_heatmap(CORNERS, spacing=INF),
            lambda: coverage_heatmap(CORNERS, width_m=1.0),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_degenerate_geometry_still_none_cells(self):
        # Distinct ids at one spot: no defined ellipse anywhere,
        # which is a geometry fact, not a caller error.
        cells = coverage_heatmap(
            [Beacon(c, 5, 5) for c in "ABC"])
        self.assertEqual(len(cells), 60)
        self.assertTrue(
            all(cell.semi_major is None for cell in cells))
        with self.assertRaises(ValueError):
            heatmap_summary(cells)

    def test_corners_heatmap_unchanged(self):
        cells = coverage_heatmap(tuple(CORNERS))
        summary = heatmap_summary(cells)
        self.assertEqual(summary.n_cells, 60)
        self.assertAlmostEqual(summary.mean_semi_major, 6.26,
                               places=2)
        self.assertAlmostEqual(summary.worst_semi_major, 7.78,
                               places=2)
        self.assertEqual(summary.worst_point, (9.0, 1.0))


class HeatmapSummaryAuditTest(unittest.TestCase):
    def test_bad_cells_rejected_whole(self):
        calls = [
            lambda: heatmap_summary(None),
            lambda: heatmap_summary("x"),
            lambda: heatmap_summary([]),
            lambda: heatmap_summary([CoverageCell(1, 1, None)]),
            lambda: heatmap_summary(
                [CoverageCell(1, 1, 1.0), CoverageCell(1, 1, 2.0)]),
            lambda: heatmap_summary([(1, 1, 1.0)]),
            lambda: heatmap_summary(
                [CoverageCell(1, 1, 1.0)], sigma_rssi_db=True),
            lambda: heatmap_summary(
                [CoverageCell(1, 1, 1.0)], sigma_rssi_db=NAN),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()
        # Tuple cells still summarise.
        summary = heatmap_summary((CoverageCell(1, 1, 2.0),))
        self.assertEqual(summary.mean_semi_major, 2.0)

    def test_inconsistent_cells_and_summaries_rejected(self):
        for args in [(NAN, 1, 1.0), (1, "1", 1.0), (1, 1, NAN),
                     (1, 1, -1.0), (1, 1, True), (1, 1, 0.0)]:
            with self.assertRaises(ValueError, msg=repr(args)):
                CoverageCell(*args)
        self.assertIsNone(CoverageCell(1, 1, None).semi_major)

        def summary(**overrides):
            fields = dict(mean_semi_major=4.0,
                          worst_semi_major=8.0,
                          worst_point=(9.0, 1.0),
                          degenerate_cells=0, n_cells=60)
            fields.update(overrides)
            return HeatmapSummary(**fields)

        bad = [dict(mean_semi_major=NAN), dict(mean_semi_major=True),
               dict(worst_semi_major=INF),
               dict(mean_semi_major=9.0),  # worst below the mean
               dict(worst_point=None), dict(worst_point=(1.0,)),
               dict(worst_point=(NAN, 1.0)),
               dict(n_cells=0), dict(n_cells=60.0),
               dict(degenerate_cells=-1),
               dict(degenerate_cells=60),
               dict(n_cells=2, degenerate_cells=1),
               dict(sigma_rssi_db=True)]
        for overrides in bad:
            with self.assertRaises(ValueError, msg=repr(overrides)):
                summary(**overrides)
        self.assertEqual(
            summary(worst_point=[9.0, 1.0]).worst_point, (9.0, 1.0))


class PlannerHeatmapAuditTest(unittest.TestCase):
    def test_bad_input_rejected_whole(self):
        plan = _plan()
        partial = plan_deployment(
            {b.id: BatteryModel(drain_rate_per_hour=0.05)
             for b in CORNERS[:3]})
        calls = [
            lambda: planner_heatmap(None, plan),
            lambda: planner_heatmap(CORNERS + CORNERS[:1], plan),
            lambda: planner_heatmap(CORNERS, "x"),
            lambda: planner_heatmap(CORNERS, None),
            lambda: planner_heatmap(CORNERS, partial),
            lambda: planner_heatmap(CORNERS, plan, width_m=NAN),
            lambda: planner_heatmap(CORNERS, plan, spacing=True),
            lambda: planner_heatmap(CORNERS, plan, height_m=1.0),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_planner_heatmap_unchanged(self):
        cells = planner_heatmap(CORNERS, _plan())
        summary = planner_heatmap_summary(cells)
        self.assertEqual(summary.n_cells, 60)
        self.assertAlmostEqual(summary.earliest_hours, 13.3333,
                               places=3)
        self.assertEqual(summary.earliest_milestone, "extra_noise")

    def test_bad_cells_and_summaries_rejected(self):
        calls = [
            lambda: planner_heatmap_summary(None),
            lambda: planner_heatmap_summary([]),
            lambda: planner_heatmap_summary(
                [PlannerCell(1, 1, 1.0, "A", "dark"),
                 PlannerCell(1, 1, 2.0, "A", "dark")]),
            lambda: planner_heatmap_summary(["x"]),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()
        bad_cells = [(NAN, 1, None, None, None),
                     (1, 1, NAN, "A", "dark"),
                     (1, 1, INF, "A", "dark"),
                     (1, 1, -1.0, "A", "dark"),
                     (1, 1, True, "A", "dark"),
                     (1, 1, None, "A", "dark"),
                     (1, 1, 1.0, None, "dark"),
                     (1, 1, 1.0, "", "dark"),
                     (1, 1, 1.0, "A", "bogus"),
                     (1, 1, 1.0, "A", None)]
        for args in bad_cells:
            with self.assertRaises(ValueError, msg=repr(args)):
                PlannerCell(*args)
        stable = PlannerCell(1, 1, None, None, None)
        self.assertIsNone(stable.hours_to_degrade)

        def summary(**overrides):
            fields = dict(earliest_hours=1.0,
                          earliest_point=(1.0, 1.0),
                          earliest_beacon="A",
                          earliest_milestone="dark",
                          never_degrade_cells=0, n_cells=60)
            fields.update(overrides)
            return PlannerHeatmapSummary(**fields)

        bad = [dict(earliest_hours=NAN), dict(earliest_hours=-1.0),
               dict(earliest_point=None),
               dict(earliest_beacon=None),
               dict(earliest_milestone="bogus"),
               dict(never_degrade_cells=61),
               dict(never_degrade_cells=60),
               dict(n_cells=0), dict(never_degrade_cells=True),
               dict(earliest_hours=None),
               dict(earliest_hours=None, earliest_point=None,
                    earliest_beacon=None, earliest_milestone=None)]
        for overrides in bad:
            with self.assertRaises(ValueError, msg=repr(overrides)):
                summary(**overrides)
        never = summary(earliest_hours=None, earliest_point=None,
                        earliest_beacon=None,
                        earliest_milestone=None,
                        never_degrade_cells=60)
        self.assertIsNone(never.earliest_hours)


class ColourAuditTest(unittest.TestCase):
    def test_bad_axes_and_horizons_rejected(self):
        for bad in BAD_NUMBERS:
            if bad is None:
                continue  # None is the no-ellipse / stable case
            with self.assertRaises(ValueError, msg=repr(bad)):
                confidence_colour(bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                planner_colour(bad)
        with self.assertRaises(ValueError):
            confidence_colour(0.0)
        with self.assertRaises(ValueError):
            confidence_colour(-1.0)
        with self.assertRaises(ValueError):
            planner_colour(-1.0)
        self.assertEqual(confidence_colour(None), "#757575")
        self.assertEqual(confidence_colour(1.0), "#2e7d32")
        self.assertEqual(planner_colour(None), "#00897b")
        self.assertEqual(planner_colour(0.0), "#c0392b")


class RenderOverlayAuditTest(unittest.TestCase):
    def test_bad_knobs_rejected_before_any_svg(self):
        plan = _plan()
        calls = [
            lambda: render_map_overlay([_row()], None),
            lambda: render_map_overlay([_row()], []),
            lambda: render_map_overlay(
                [_row()], CORNERS + CORNERS[:1]),
            lambda: render_map_overlay([_row()], CORNERS,
                                       width_m=NAN),
            lambda: render_map_overlay([_row()], CORNERS,
                                       height_m=0),
            lambda: render_map_overlay([_row()], CORNERS,
                                       heatmap="yes"),
            lambda: render_map_overlay([_row()], CORNERS,
                                       planner=1, plan=plan),
            lambda: render_map_overlay([_row()], CORNERS,
                                       drift="yes"),
            # Knobs are checked even with both heatmaps off, so
            # a bad one is never silently ignored.
            lambda: render_map_overlay([_row()], CORNERS,
                                       heatmap_spacing=NAN),
            lambda: render_map_overlay([_row()], CORNERS,
                                       sigma_rssi_db=True),
            lambda: render_map_overlay([_row()], CORNERS,
                                       floor=True),
            lambda: render_map_overlay([_row()], CORNERS,
                                       floor=0.0),
            lambda: render_map_overlay([_row()], CORNERS,
                                       title=7),
            lambda: render_map_overlay([_row()], CORNERS,
                                       title="  "),
            lambda: render_map_overlay([_row()], CORNERS,
                                       plan="x"),
            lambda: render_map_overlay([_row()], CORNERS[:2],
                                       heatmap=True),
            lambda: render_map_overlay([_row()], CORNERS,
                                       heatmap=True, width_m=1.0),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_bad_rows_rejected_whole(self):
        missing = _row()
        del missing["coverage"]
        bad_rows = [
            None, "x", [], ["x"], [missing],
            [_row(t=NAN)], [_row(x=INF)], [_row(y="2")],
            [_row(floor=True)], [_row(floor=0.0)],
            [_row(coverage=NAN)], [_row(coverage=0.0)],
            [_row(coverage=1.5)], [_row(coverage=True)],
            [_row(device=7)], [_row(device="")],
            [_row(ellipse_semi_major_m=-1.0)],
            [_row(ellipse_semi_major_m=NAN)],
            [_row(ellipse_semi_minor_m=2.0)],
            [_row(ellipse_angle_deg=NAN)],
            [_row(smoothed_ellipse_semi_major_m=-1.0)],
            # A bad row on a floor that is not plotted still
            # rejects the whole track.
            [_row(), _row(t=1.0, floor=1, x=NAN)],
            # Coverage is one located share per device.
            [_row(), _row(t=1.0, coverage=0.5)],
            # Timestamps do not go backwards within a device.
            [_row(t=1.0), _row(t=0.0)],
            [_row(drift_alarms="A")],
            [_row(drift_alarms=[{"id": "A"}])],
            [_row(drift_alarms=[
                {"id": "A", "mean_residual_db": NAN}])],
            [_row(drift_alarms=[
                {"id": "Z", "mean_residual_db": 8.0}])],
            [_row(drift_alarms=[
                {"id": "A", "mean_residual_db": 8.0},
                {"id": "A", "mean_residual_db": 9.0}])],
            [_row(drift_classifications=[
                {"id": "A", "verdict": "bogus"}])],
            [_row(drift_classifications=[
                {"id": "A", "verdict": "moved"},
                {"id": "A", "verdict": "noisy"}])],
        ]
        for rows in bad_rows:
            with self.assertRaises(ValueError, msg=repr(rows)[:80]):
                render_map_overlay(rows, CORNERS)

    def test_bad_smoothed_rows_rejected_whole(self):
        with self.assertRaises(ValueError):
            render_map_overlay([_row()], CORNERS,
                               smoothed_rows=[_row(x=NAN)])
        with self.assertRaises(ValueError):
            render_map_overlay([_row()], CORNERS,
                               smoothed_rows="x")

    def test_valid_overlay_unchanged(self):
        here = os.path.dirname(os.path.abspath(__file__))
        rows = load_track_json(os.path.join(
            here, "..", "examples", "live-track-export.json"))
        svg = render_map_overlay(rows, CORNERS, heatmap=True)
        self.assertEqual(svg.count("data-heatmap-cell="), 60)
        self.assertEqual(svg.count('data-index="'), 40)
        self.assertIn("mean 95% semi-major 6.26 m", svg)
        # A no-ellipse row still plots grey, a tuple track and
        # tuple beacons still render.
        svg = render_map_overlay(
            (dict(_row(), ellipse_semi_major_m=None,
                  ellipse_semi_minor_m=None,
                  ellipse_angle_deg=None),),
            tuple(CORNERS))
        self.assertIn('fill="#757575"', svg)


class WriteOverlayAuditTest(unittest.TestCase):
    def test_bad_paths_rejected(self):
        for bad in (7, None, ""):
            with self.assertRaises(ValueError, msg=repr(bad)):
                load_track_for_overlay(bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                write_map_overlay(
                    "examples/live-track-export.json", CORNERS, bad)

    def test_rejected_write_leaves_existing_output_untouched(self):
        here = os.path.dirname(os.path.abspath(__file__))
        track = os.path.join(
            here, "..", "examples", "live-track-export.json")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "map.svg")
            with open(out, "w", encoding="utf-8") as handle:
                handle.write("previous map")
            with self.assertRaises(ValueError):
                write_map_overlay(track, CORNERS + CORNERS[:1], out)
            with open(out, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "previous map")
            svg = write_map_overlay(track, CORNERS, out)
            with open(out, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), svg)


if __name__ == "__main__":
    unittest.main()
