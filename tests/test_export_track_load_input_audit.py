"""Export / track-load input audit (beacon 0.137.0).

The whole input is validated before any row or file is
produced, following the replay audit (v0.136.0): the export
wrote nan positions and a string ``heard`` became one beacon
per character, the loaders coerced a bool ``t`` to 1.0, floor
0.5 to floor 0 and a header that disagreed with its rows, and
several writers truncated the output file before validating.
"""

import csv
import io
import json
import math
import os
import tempfile
import unittest

from beacon import (LivePosition, export_multi_track_csv,
                    export_smoothed_track_json, export_track_csv,
                    export_track_json, load_track_csv,
                    load_track_json, multi_track_rows,
                    smooth_track_rows, smoothed_track_to_dict,
                    track_from_dict, track_rows, track_to_dict)
from beacon.export import CSV_FIELDS

NAN = math.nan
INF = math.inf


def _position(**overrides):
    fields = dict(t=0.0, x=2.0, y=2.0, floor=0,
                  floor_confidence=1.0, uncertainty=None,
                  heard=("A", "B", "C"))
    fields.update(overrides)
    return LivePosition(**fields)


def _data():
    return track_to_dict([_position(),
                          _position(t=1.0, x=3.0)])


class ExportAuditTest(unittest.TestCase):
    def test_bad_tracks_rejected_whole(self):
        calls = [
            lambda: track_rows(None),
            lambda: track_rows([]),
            lambda: track_rows("positions"),
            lambda: track_rows(["not a position"]),
            lambda: track_rows([_position(x=NAN)]),
            lambda: track_rows([_position(t=True)]),
            lambda: track_rows([_position(floor=0.5)]),
            lambda: track_rows([_position(floor_confidence=2.0)]),
            lambda: track_rows([_position(heard="ABC")]),
            lambda: track_rows([_position(heard=("A", "A"))]),
            lambda: track_rows([_position(heard=("A;B",))]),
            lambda: track_rows([_position(battery=(("A", 2.0),))]),
            lambda: track_rows([_position(
                battery=(("A", 0.5), ("A", 0.6)))]),
            lambda: track_rows([_position(t=1.0),
                                _position(t=0.0)]),
            lambda: track_rows([_position()], device=""),
            lambda: track_rows([_position()], device=7),
            lambda: multi_track_rows(None),
            lambda: multi_track_rows({}),
            lambda: multi_track_rows({"tag": []}),
            lambda: multi_track_rows({None: [_position()]}),
            lambda: multi_track_rows({"tag": [_position(y=INF)]}),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_valid_export_unchanged(self):
        rows = track_rows([_position(), None,
                           _position(t=2.0)], device="tag-1")
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["coverage"] == 2 / 3
                            for row in rows))
        self.assertEqual(track_rows([None, None]), [])
        data = track_to_dict([None])
        self.assertEqual(track_from_dict(data), [])


class SmoothAuditTest(unittest.TestCase):
    def test_bad_knobs_and_rows_rejected_whole(self):
        rows = track_rows([_position(), _position(t=1.0)])
        calls = [
            lambda: smooth_track_rows(None),
            lambda: smooth_track_rows([]),
            lambda: smooth_track_rows(rows, method="bogus"),
            # Knobs are checked even when the method ignores
            # them.
            lambda: smooth_track_rows(rows, window=NAN),
            lambda: smooth_track_rows(rows, window=True),
            lambda: smooth_track_rows(
                rows, method="moving_average",
                measurement_noise_m=NAN),
            lambda: smooth_track_rows(rows,
                                      measurement_noise_m="2"),
            lambda: smooth_track_rows([dict(rows[0], x=NAN)]),
            lambda: smooth_track_rows([dict(rows[0], coverage=0)]),
            lambda: smooth_track_rows(["not a row"]),
            # A bogus method never reaches a header, even with
            # nothing located to smooth.
            lambda: smoothed_track_to_dict([None], method="bogus"),
            lambda: smoothed_track_to_dict([None], window=0),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_minimal_rows_still_smooth(self):
        rows = [{"t": float(i), "x": float(i), "y": 1.0,
                 "floor": 0, "device": None} for i in range(3)]
        self.assertEqual(len(smooth_track_rows(rows)), 3)


class LoadDictAuditTest(unittest.TestCase):
    def test_bad_files_rejected_whole(self):
        mutations = [
            lambda d: d.update(version=True),
            lambda d: d.update(version=99),
            lambda d: d.update(steps=999),
            lambda d: d.update(located=1),
            lambda d: d.update(coverage=NAN),
            lambda d: d.update(coverage=0.5),
            lambda d: d.update(bogus=1),
            lambda d: d.update(smoothed="yes"),
            lambda d: d.update(smoothing_method="rts"),
            lambda d: d.pop("steps"),
            lambda d: d["rows"][0].update(x=NAN),
            lambda d: d["rows"][0].update(t=True),
            lambda d: d["rows"][0].update(x="2.5"),
            lambda d: d["rows"][0].update(floor=0.5),
            lambda d: d["rows"][0].update(floor_confidence=2.0),
            lambda d: d["rows"][0].update(coverage=0.0),
            lambda d: d["rows"][1].update(coverage=0.5),
            lambda d: d["rows"][1].update(t=-1.0),
            lambda d: d["rows"][0].update(bogus=1),
            lambda d: d["rows"][0].pop("x"),
            lambda d: d["rows"][0].update(beacons_used="ABC"),
            lambda d: d["rows"][0].update(
                beacons_used=["A", "A"]),
            lambda d: d["rows"][0].update(beacons_excluded=[
                {"id": "A", "reason": "dark"}]),
            lambda d: d["rows"][0].update(battery={"A": 2.0}),
            lambda d: d["rows"][0].update(
                ellipse_semi_major_m=1.0),
            lambda d: d["rows"][0].update(
                smoothed_ellipse_semi_major_m=1.0),
            lambda d: d["rows"][0].update(device=5),
            lambda d: d["rows"][0].update(forecasts=[{
                "beacon": "A", "milestone": "dark",
                "hours": NAN, "status": "ok"}]),
            lambda d: d["rows"][0].update(forecasts=[{
                "beacon": "A", "milestone": "never",
                "hours": 1.0, "status": "ok"}]),
            lambda d: d["rows"][0].update(
                forecast_alerts=["A: dark now (ok)"]),
            lambda d: d["rows"][0].update(drift_alarms=[
                {"id": "A", "mean_residual_db": 6.0,
                 "samples": 3}] * 2),
            lambda d: d["rows"][0].update(
                drift_alerts=["A: RSSI +6.0 dB off calibration"]),
            lambda d: d["rows"][0].update(
                drift_classifications=[{
                    "id": "A", "verdict": "odd",
                    "mean_residual_db": 0.0,
                    "residual_std_db": 1.0,
                    "time_slope_db_per_step": 0.0,
                    "time_correlation": 0.0, "revisit_pairs": 0,
                    "samples": 1, "reason": "x"}]),
            lambda d: d["rows"][0].update(rewalk_confirmations=[{
                "id": "A", "outcome": "maybe", "reason": "x",
                "first_verdict": "battery-sag",
                "rewalk_verdict": "healthy",
                "rewalk_mean_residual_db": 0.0}]),
        ]
        for mutate in mutations:
            data = _data()
            mutate(data)
            with self.assertRaises(ValueError):
                track_from_dict(data)
        with self.assertRaises(ValueError):
            track_from_dict(["not", "a", "dict"])
        data = _data()
        data["rows"] = ["not a row", data["rows"][1]]
        with self.assertRaises(ValueError):
            track_from_dict(data)

    def test_legacy_and_valid_files_still_load(self):
        rows = load_track_json("examples/live-track-export.json")
        self.assertEqual(
            rows, load_track_csv("examples/live-track-export.csv"))
        self.assertEqual(len(rows), 40)
        # Missing newer keys default empty, as before.
        data = _data()
        for row in data["rows"]:
            for field in ("battery", "forecasts",
                          "forecast_alerts", "drift_alarms",
                          "drift_alerts", "drift_classifications",
                          "device", "rewalk_confirmations"):
                del row[field]
        loaded = track_from_dict(data)
        self.assertEqual(loaded[0]["forecasts"], [])
        self.assertIsNone(loaded[0]["device"])


class LoadCsvAuditTest(unittest.TestCase):
    def _csv_text(self, mutate=None):
        rows = track_rows([_position(), _position(t=1.0)])
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        from beacon.export import _row_to_csv
        rendered = [_row_to_csv(row) for row in rows]
        if mutate is not None:
            mutate(rendered)
        writer.writerows(rendered)
        return buffer.getvalue()

    def _load_text(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "track.csv")
            with open(path, "w", encoding="utf-8",
                      newline="") as handle:
                handle.write(text)
            return load_track_csv(path)

    def test_bad_csv_rejected_whole(self):
        mutations = [
            lambda r: r[0].update(x="nan"),
            lambda r: r[0].update(x="1_0"),
            lambda r: r[0].update(floor="0.5"),
            lambda r: r[0].update(coverage="0.0"),
            lambda r: r[0].update(beacons_used="A;A"),
            lambda r: r[0].update(beacons_excluded=""),
            lambda r: r[0].update(beacons_excluded=json.dumps(
                [{"id": 5, "reason": "dark"}])),
            lambda r: r[0].update(battery="A=0.5;A=0.6"),
            lambda r: r[0].update(battery="A0.5"),
            lambda r: r[0].update(battery="A=2.0"),
            lambda r: r[0].update(forecasts="not json"),
            lambda r: r[0].update(forecast_alerts="A: dark now (ok)"),
            lambda r: r[1].update(t="-1.0"),
        ]
        for mutate in mutations:
            with self.assertRaises(ValueError):
                self._load_text(self._csv_text(mutate))
        # Short and over-long records reject, not TypeError.
        lines = self._csv_text().splitlines()
        with self.assertRaises(ValueError):
            self._load_text("\n".join(
                [lines[0], lines[1].rsplit(",", 1)[0]]) + "\n")
        with self.assertRaises(ValueError):
            self._load_text("\n".join(
                [lines[0], lines[1] + ",extra"]) + "\n")
        self.assertEqual(len(self._load_text(self._csv_text())), 2)


class WriteAuditTest(unittest.TestCase):
    def test_rejected_write_leaves_output_untouched(self):
        # A nan x no longer constructs (LivePosition audit,
        # v0.154.0); an id carrying the CSV separator still
        # constructs and is rejected at export instead.
        bad = [_position(heard=("A;B",))]
        writers = [
            lambda path: export_track_json(bad, path),
            lambda path: export_track_csv(bad, path),
            lambda path: export_smoothed_track_json(
                [_position()], path, method="bogus"),
            lambda path: export_multi_track_csv(
                {"tag": bad}, path),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for index, write in enumerate(writers):
                out = os.path.join(tmp, f"out-{index}")
                with open(out, "w") as handle:
                    handle.write("previous")
                with self.assertRaises(ValueError):
                    write(out)
                with open(out) as handle:
                    self.assertEqual(handle.read(), "previous")
            for bad_path in (None, "", 5):
                with self.assertRaises(ValueError):
                    export_track_json([_position()], bad_path)
                with self.assertRaises(ValueError):
                    load_track_json(bad_path)
                with self.assertRaises(ValueError):
                    load_track_csv(bad_path)

    def test_round_trips_unchanged(self):
        positions = [_position(), None, _position(t=2.0, x=4.0)]
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "track.json")
            csv_path = os.path.join(tmp, "track.csv")
            export_track_json(positions, json_path, device="tag-1")
            export_track_csv(positions, csv_path, device="tag-1")
            self.assertEqual(load_track_json(json_path),
                             load_track_csv(csv_path))
            self.assertEqual(
                load_track_json(json_path),
                track_rows(positions, device="tag-1"))
            # A repeated JSON key rejects instead of last-wins.
            with open(json_path) as handle:
                text = handle.read()
            with open(json_path, "w") as handle:
                handle.write(text.replace(
                    '"steps": 3', '"steps": 3, "steps": 3', 1))
            with self.assertRaises(ValueError):
                load_track_json(json_path)


if __name__ == "__main__":
    unittest.main()
