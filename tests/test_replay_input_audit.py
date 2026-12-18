"""Replay input audit (beacon 0.136.0).

The whole input is validated before any frame is built,
following the coverage-heatmap / map-overlay audit (v0.135.0):
the replay rendered a nan ward width, nan positions, decreasing
timestamps, a duplicated beacon, ``drift="yes"``, a bool
``seconds_per_step``, a bad sigma with the heatmap off, and
forecast flags with nan hours or a duplicated beacon, and an
int title crashed with AttributeError inside escape().
"""

import math
import os
import tempfile
import unittest

from beacon import (Beacon, load_track_json, render_track_replay,
                    write_track_replay)
from beacon.cli import default_beacons
from beacon.replay import ForecastCheck, drift_verdict_colour

NAN = math.nan
INF = math.inf
CORNERS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]


def _row(**overrides):
    row = {"t": 0.0, "x": 2.0, "y": 2.0, "floor": 0,
           "ellipse_semi_major_m": 1.0,
           "ellipse_semi_minor_m": 0.5,
           "ellipse_angle_deg": 30.0, "coverage": 1.0}
    row.update(overrides)
    return row


def _rows():
    return [_row(), _row(t=1.0, x=3.0)]


def _flag(**overrides):
    flag = {"beacon": "A", "milestone": "dark", "hours": 1.0,
            "status": "ok"}
    flag.update(overrides)
    return flag


class ReplayKnobAuditTest(unittest.TestCase):
    def test_bad_knobs_rejected_whole(self):
        calls = [
            lambda: render_track_replay(None, CORNERS),
            lambda: render_track_replay([], CORNERS),
            lambda: render_track_replay("rows", CORNERS),
            lambda: render_track_replay(_rows(), None),
            lambda: render_track_replay(_rows(), []),
            lambda: render_track_replay(_rows(), "ABCD"),
            lambda: render_track_replay(_rows(), CORNERS + CORNERS[:1]),
            lambda: render_track_replay(_rows(), [CORNERS[0], "x"]),
            lambda: render_track_replay(_rows(), CORNERS, width_m=NAN),
            lambda: render_track_replay(_rows(), CORNERS, height_m=True),
            lambda: render_track_replay(_rows(), CORNERS, width_m=-1),
            lambda: render_track_replay(
                _rows(), CORNERS, seconds_per_step=True),
            lambda: render_track_replay(
                _rows(), CORNERS, seconds_per_step=NAN),
            lambda: render_track_replay(
                _rows(), CORNERS, seconds_per_step=0),
            # Checked even with the heatmap off: a bad knob is
            # never silently ignored.
            lambda: render_track_replay(
                _rows(), CORNERS, sigma_rssi_db=NAN),
            lambda: render_track_replay(
                _rows(), CORNERS, heatmap_spacing="2"),
            lambda: render_track_replay(_rows(), CORNERS, loop="yes"),
            lambda: render_track_replay(_rows(), CORNERS, heatmap=1),
            lambda: render_track_replay(_rows(), CORNERS, drift="yes"),
            lambda: render_track_replay(_rows(), CORNERS, forecast="yes"),
            lambda: render_track_replay(_rows(), CORNERS, floor=True),
            lambda: render_track_replay(_rows(), CORNERS, floor="0"),
            lambda: render_track_replay(_rows(), CORNERS, title=5),
            lambda: render_track_replay(_rows(), CORNERS, title="  "),
            lambda: render_track_replay(
                _rows(), CORNERS[:2], heatmap=True),
            lambda: render_track_replay(
                _rows(), CORNERS, heatmap=True, width_m=1.0),
            lambda: render_track_replay(_rows(), CORNERS, floor=3),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_valid_replay_unchanged(self):
        rows = load_track_json("examples/live-track-export.json")
        svg = render_track_replay(rows, default_beacons())
        with open("examples/live-track-replay.svg") as handle:
            self.assertEqual(svg, handle.read())
        # Tuple rows/beacons and a one-frame track still render.
        self.assertIn("Replay:", render_track_replay(
            tuple(_rows()), tuple(CORNERS)))
        self.assertIn("1 frames", render_track_replay(
            [_row()], CORNERS, loop=False))


class ReplayRowAuditTest(unittest.TestCase):
    def test_bad_rows_rejected_whole(self):
        bad = [
            [_row(x=NAN), _row(t=1.0)],
            [_row(t=2.0), _row(t=1.0)],  # key times backwards
            [_row(coverage=NAN), _row(t=1.0)],
            [_row(coverage=0.0), _row(t=1.0)],
            [_row(floor=True), _row(t=1.0)],
            [_row(ellipse_semi_major_m=-1.0), _row(t=1.0)],
            [_row(ellipse_angle_deg=NAN), _row(t=1.0)],
            [_row(device=""), _row(t=1.0)],
            # A bad row on an unplotted floor still rejects.
            [_row(), _row(t=1.0, floor=1, y=INF)],
            [_row(drift_alarms=[{"id": "Z",
                                  "mean_residual_db": 6.0}]),
             _row(t=1.0)],
            [_row(drift_alarms=[{"id": "A",
                                  "mean_residual_db": 6.0}] * 2),
             _row(t=1.0)],
            ["not a row", _row(t=1.0)],
        ]
        missing = _row()
        del missing["coverage"]
        bad.append([missing, _row(t=1.0)])
        for rows in bad:
            with self.assertRaises(ValueError, msg=repr(rows)):
                render_track_replay(rows, CORNERS, drift=True)

    def test_bad_smoothed_rows_rejected_whole(self):
        with self.assertRaises(ValueError):
            render_track_replay(
                _rows(), CORNERS,
                smoothed_rows=[_row(x=NAN), _row(t=1.0)])
        with self.assertRaises(ValueError):
            render_track_replay(_rows(), CORNERS, smoothed_rows=[])
        # The export's own smoothed rows still replay.
        svg = render_track_replay(_rows(), CORNERS,
                                  smoothed_rows=_rows())
        self.assertIn("smoothed", svg)


class ReplayForecastAuditTest(unittest.TestCase):
    def test_bad_flags_and_alerts_rejected_whole(self):
        bad_rows = [
            _row(forecasts=[_flag(hours=NAN)],
                 forecast_alerts=["A: dark now (ok)"]),
            _row(forecasts=[_flag(hours=-1.0)]),
            _row(forecasts=[_flag(hours=True)]),
            _row(forecasts=[_flag(milestone="soon")]),
            _row(forecasts=[_flag(milestone="never", hours=1.0)]),
            _row(forecasts=[_flag(hours=INF)]),
            _row(forecasts=[_flag(status="fine")]),
            _row(forecasts=[_flag(beacon="Z")]),
            _row(forecasts=[_flag(), _flag()]),
            _row(forecasts="A"),
            _row(forecasts=["A"]),
            _row(forecast_alerts=[5]),
            _row(forecast_alerts=[""]),
            # An alert naming no flag used to vanish silently.
            _row(forecast_alerts=["A: dark now (ok)"]),
            _row(forecasts=[_flag()],
                 forecast_alerts=["B: dark now (ok)"]),
            _row(forecasts=[_flag()],
                 forecast_alerts=["A: dark in 1.0h (ok)"] * 2),
        ]
        missing = _flag()
        del missing["hours"]
        bad_rows.append(_row(forecasts=[missing]))
        for row in bad_rows:
            with self.assertRaises(ValueError, msg=repr(row)):
                render_track_replay([row, _row(t=1.0)], CORNERS,
                                    forecast=True)
        # Checked even with forecast off, like the overlay's
        # drift rows.
        with self.assertRaises(ValueError):
            render_track_replay(
                [_row(forecasts=[_flag(hours=NAN)]), _row(t=1.0)],
                CORNERS)

    def test_valid_forecast_still_checked(self):
        rows = [_row(forecasts=[_flag(hours=0.0)],
                     forecast_alerts=["A: dark now (ok)"]),
                _row(t=1.0, drift_alarms=[
                    {"id": "A", "mean_residual_db": 6.0}])]
        svg = render_track_replay(rows, CORNERS, drift=True,
                                  forecast=True)
        self.assertIn("confirmed", svg)
        # A never forecast with no alert is a plan recorded.
        rows = [_row(forecasts=[_flag(milestone="never",
                                      hours=INF)]),
                _row(t=1.0)]
        svg = render_track_replay(rows, CORNERS, forecast=True)
        self.assertIn("no forecast due", svg)


class ForecastCheckAuditTest(unittest.TestCase):
    def test_inconsistent_checks_rejected(self):
        base = dict(beacon="A", milestone="dark", hours=1.0,
                    status="ok", outcome="confirmed",
                    first_alarm_frame=2, first_active_frame=0)
        ForecastCheck(**base)
        bad = [
            dict(beacon=""), dict(beacon=5),
            dict(milestone="soon"), dict(hours=NAN),
            dict(hours=-1.0), dict(hours=True),
            dict(milestone="never"), dict(hours=INF),
            dict(status="fine"), dict(outcome="maybe"),
            dict(first_active_frame=True),
            dict(first_active_frame=-1),
            dict(first_alarm_frame=0),  # not after active
            dict(first_alarm_frame=None),  # confirmed needs one
            dict(outcome="pending"),  # ...but carries one
            dict(outcome="not observed"),
            dict(milestone="never", hours=INF),  # confirmed
        ]
        for override in bad:
            with self.assertRaises(ValueError, msg=repr(override)):
                ForecastCheck(**{**base, **override})
        ForecastCheck(**{**base, "outcome": "pending",
                         "first_alarm_frame": None})
        ForecastCheck(**{**base, "outcome": "contradicted",
                         "milestone": "never", "hours": INF})

    def test_drift_verdict_colour(self):
        self.assertEqual(drift_verdict_colour(None), "#c0392b")
        self.assertEqual(drift_verdict_colour("moved"), "#e67e22")
        # Unknown verdicts still fall back to the alarm red.
        self.assertEqual(drift_verdict_colour("odd"), "#c0392b")
        with self.assertRaises(ValueError):
            drift_verdict_colour(["moved"])


class WriteReplayAuditTest(unittest.TestCase):
    def test_rejected_write_leaves_output_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "replay.svg")
            with open(out, "w") as handle:
                handle.write("previous")
            with self.assertRaises(ValueError):
                write_track_replay(
                    "examples/live-track-export.json", CORNERS,
                    out, seconds_per_step=NAN)
            with open(out) as handle:
                self.assertEqual(handle.read(), "previous")
            for bad_path in (None, "", 5):
                with self.assertRaises(ValueError):
                    write_track_replay(
                        "examples/live-track-export.json",
                        CORNERS, bad_path)
            svg = write_track_replay(
                "examples/live-track-export.json", CORNERS, out)
            with open(out) as handle:
                self.assertEqual(handle.read(), svg)


if __name__ == "__main__":
    unittest.main()
