"""Multi-device load input audit (beacon 0.138.0).

The whole input is validated before any truth, row or track
is produced, following the export/track-load audit
(v0.137.0): the ground-truth loader coerced a bool ``t`` to
1.0 and a string ``x`` to a float and loaded nan truth, the
smoothed-file loader crashed on a JSON list, and
``tracks_from_export_rows`` trusted hand-built rows and
truths — a nan position rebuilt into the track, mixed
named/unnamed rows dropping the named ones.
"""

import copy
import json
import math
import os
import tempfile
import unittest

from beacon import (LivePosition, export_smoothed_track_json,
                    export_track_json, load_ground_truth,
                    load_smoothed_track_file, track_rows,
                    tracks_from_export_rows)
from beacon.multi_device import parse_device_line

NAN = math.nan
INF = math.inf


def _position(**overrides):
    fields = dict(t=0.0, x=2.0, y=2.0, floor=0,
                  floor_confidence=1.0, uncertainty=None,
                  heard=("A", "B", "C"))
    fields.update(overrides)
    return LivePosition(**fields)


def _rows():
    return track_rows([_position(), _position(t=1.0, x=3.0)],
                      device="tag-1")


def _truth():
    return {"tag-1": [{"t": 0.0, "x": 2.0, "y": 2.0,
                       "floor": None},
                      {"t": 1.0, "x": 3.0, "y": 2.0,
                       "floor": None}]}


def _write(tmp, name, text):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


class GroundTruthAuditTest(unittest.TestCase):
    def test_bad_files_rejected_whole(self):
        texts = [
            '{"a": [{"t": 0, "x": NaN, "y": 2}]}',
            '{"a": [{"t": Infinity, "x": 1, "y": 2}]}',
            '{"a": [{"t": true, "x": 1, "y": 2}]}',
            '{"a": [{"t": 0, "x": "1.5", "y": 2}]}',
            '{"a": [{"t": 0, "x": 1, "y": 2, "floor": true}]}',
            '{"a": [{"t": 0, "x": 1, "y": 2, "floor": 1.0}]}',
            '{"a": [{"t": 0, "x": 1, "y": 2, "floor": 0.5}]}',
            '{"a": [{"t": 0, "x": 1, "y": 2, "z": 9}]}',
            '{"a": [{"t": 0, "t": 1, "x": 1, "y": 2}]}',
            '{"a": [{"t": 1, "x": 1, "y": 2},'
            ' {"t": 0, "x": 1, "y": 2}]}',
            '{"a": [{"t": 0, "x": 1, "y": 2},'
            ' {"t": 0, "x": 1, "y": 2}]}',
            '{"a": []}',
            '{"": [{"t": 0, "x": 1, "y": 2}]}',
            '[{"t": 0, "x": 1, "y": 2}]',
            'not json',
            # One bad device rejects the whole file, even
            # after a good one.
            '{"a": [{"t": 0, "x": 1, "y": 2}],'
            ' "b": [{"t": 0, "x": NaN, "y": 2}]}',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for text in texts:
                path = _write(tmp, "truth.json", text)
                with self.assertRaises(ValueError):
                    load_ground_truth(path)
            for bad_path in (None, "", 5):
                with self.assertRaises(ValueError):
                    load_ground_truth(bad_path)

    def test_valid_truth_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                tmp, "truth.json",
                '{"tag-1": [{"t": 0, "x": 1, "y": 2},'
                ' {"t": 1, "x": 1.5, "y": 2.5, "floor": null}],'
                ' "tag-2": [{"t": 0, "x": 1, "y": 2,'
                ' "floor": 1}]}')
            loaded = load_ground_truth(path)
        self.assertEqual(loaded, {
            "tag-1": [{"t": 0.0, "x": 1.0, "y": 2.0,
                       "floor": None},
                      {"t": 1.0, "x": 1.5, "y": 2.5,
                       "floor": None}],
            "tag-2": [{"t": 0.0, "x": 1.0, "y": 2.0,
                       "floor": 1}],
        })


class SmoothedFileAuditTest(unittest.TestCase):
    def _smoothed_path(self, tmp, mutate=None):
        path = os.path.join(tmp, "smoothed.json")
        export_smoothed_track_json([_position()], path)
        if mutate is not None:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            mutate(data)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
        return path

    def test_bad_files_rejected_whole(self):
        mutations = [
            lambda d: d.update(smoothed="yes"),
            lambda d: d.update(smoothed=1),
            lambda d: d.update(smoothing_method="bogus"),
            lambda d: d.update(smoothing_method=123),
            lambda d: d.update(smoothing_method=None),
            lambda d: d["rows"][0].update(x=NAN),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for mutate in mutations:
                path = self._smoothed_path(tmp, mutate)
                with self.assertRaises(ValueError):
                    load_smoothed_track_file(path)
            # A JSON list is a ValueError, not AttributeError.
            path = _write(tmp, "list.json", "[1, 2]")
            with self.assertRaises(ValueError):
                load_smoothed_track_file(path)
            # A repeated header key rejects, not last-wins.
            path = self._smoothed_path(tmp)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            _write(tmp, "smoothed.json", text.replace(
                '"smoothed": true',
                '"smoothed": true, "smoothed": true', 1))
            with self.assertRaises(ValueError):
                load_smoothed_track_file(path)
            # A raw export is still refused.
            raw = os.path.join(tmp, "raw.json")
            export_track_json([_position()], raw)
            with self.assertRaises(ValueError):
                load_smoothed_track_file(raw)
            for bad_path in (None, "", 5):
                with self.assertRaises(ValueError):
                    load_smoothed_track_file(bad_path)

    def test_valid_and_legacy_files_still_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, method = load_smoothed_track_file(
                self._smoothed_path(tmp))
            self.assertEqual(method, "rts")
            self.assertEqual(len(rows), 1)
            # A smoothed header without a method is the
            # legacy "rts".
            path = self._smoothed_path(
                tmp, lambda d: d.pop("smoothing_method"))
            rows, method = load_smoothed_track_file(path)
            self.assertEqual(method, "rts")


class TracksFromRowsAuditTest(unittest.TestCase):
    def test_bad_rows_rejected_whole(self):
        rows = _rows()
        calls = [
            lambda: tracks_from_export_rows(None, _truth()),
            lambda: tracks_from_export_rows("rows", _truth()),
            lambda: tracks_from_export_rows([], _truth()),
            lambda: tracks_from_export_rows(
                [dict(rows[0], x=NAN), rows[1]], _truth()),
            lambda: tracks_from_export_rows(
                [dict(rows[0], t=True), rows[1]], _truth()),
            lambda: tracks_from_export_rows(
                [{k: v for k, v in rows[0].items()
                  if k != "x"}, rows[1]], _truth()),
            lambda: tracks_from_export_rows(
                [dict(rows[0], device=5), rows[1]], _truth()),
            lambda: tracks_from_export_rows(
                [dict(rows[0], beacons_used="ABC"), rows[1]],
                _truth()),
            lambda: tracks_from_export_rows(
                [dict(rows[0], battery="A=0.5"), rows[1]],
                _truth()),
            lambda: tracks_from_export_rows(
                [dict(rows[0], ellipse_semi_major_m=1.0),
                 rows[1]], _truth()),
            # Mixed named/unnamed rows used to drop the
            # named ones silently.
            lambda: tracks_from_export_rows(
                rows + track_rows([_position(t=2.0)]),
                _truth()),
            # Row coverage disagreeing with the truth's
            # steps: the file and the truth count different
            # walks.
            lambda: tracks_from_export_rows(
                [dict(row, coverage=0.5) for row in rows],
                _truth()),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_bad_truths_rejected_whole(self):
        rows = _rows()
        bad_truths = [
            None,
            {},
            {"tag-1": []},
            {"": _truth()["tag-1"]},
            {"tag-1": [{"t": 0.0, "x": NAN, "y": 2.0},
                       {"t": 1.0, "x": 3.0, "y": 2.0}]},
            {"tag-1": [{"t": True, "x": 2.0, "y": 2.0},
                       {"t": 1.0, "x": 3.0, "y": 2.0}]},
            {"tag-1": [{"t": 0.0, "x": 2.0, "y": 2.0,
                        "floor": 0.5},
                       {"t": 1.0, "x": 3.0, "y": 2.0,
                        "floor": 0}]},
            {"tag-1": [{"t": 0.0, "x": 2.0, "y": 2.0, "z": 1},
                       {"t": 1.0, "x": 3.0, "y": 2.0}]},
            {"tag-1": [{"t": 0.0, "x": 2.0, "y": 2.0},
                       {"t": 0.0, "x": 3.0, "y": 2.0}]},
            {"tag-1": [{"t": 1.0, "x": 2.0, "y": 2.0},
                       {"t": 0.0, "x": 3.0, "y": 2.0}]},
        ]
        for truth in bad_truths:
            with self.assertRaises(ValueError):
                tracks_from_export_rows(rows, truth)

    def test_inputs_never_mutated(self):
        rows = _rows()
        truth = _truth()
        rows_before = copy.deepcopy(rows)
        truth_before = copy.deepcopy(truth)
        tracks_from_export_rows(rows, truth)
        self.assertEqual(rows, rows_before)
        self.assertEqual(truth, truth_before)
        bad_rows = [dict(rows[0], x=NAN), rows[1]]
        with self.assertRaises(ValueError):
            tracks_from_export_rows(bad_rows, truth)
        self.assertEqual(repr(bad_rows[0]["x"]), "nan")
        self.assertEqual(truth, truth_before)

    def test_valid_alignment_unchanged(self):
        tracks, scorer_truths = tracks_from_export_rows(
            _rows(), _truth())
        self.assertEqual(
            [(p.t, p.x) for p in tracks["tag-1"]],
            [(0.0, 2.0), (1.0, 3.0)])
        self.assertEqual(scorer_truths["tag-1"],
                         [(2.0, 2.0), (3.0, 2.0)])
        # An unlocated step stays None, and a truth point
        # without a floor key is unfloored (it used to crash
        # with KeyError hand-built).
        rows = track_rows([_position(), None,
                           _position(t=2.0, x=4.0)],
                          device="tag-1")
        truth = {"tag-1": [{"t": float(i), "x": 2.0, "y": 2.0}
                           for i in range(3)]}
        tracks, _ = tracks_from_export_rows(rows, truth)
        self.assertIsNone(tracks["tag-1"][1])
        # Unnamed single-device rows still score against the
        # truth's one device.
        rows = track_rows([_position(), _position(t=1.0)])
        tracks, _ = tracks_from_export_rows(rows, _truth())
        self.assertEqual(len(tracks["tag-1"]), 2)


class ParseDeviceLineAuditTest(unittest.TestCase):
    def test_bad_lines_rejected(self):
        for line in (5, None, b'{"device": "a"}',
                     '{"device": "a", "device": "b", "t": 0,'
                     ' "rssi": {"A": -60}}'):
            with self.assertRaises(ValueError):
                parse_device_line(line)

    def test_valid_line_unchanged(self):
        # Extra keys stay ignored, as on the single-device
        # stream.
        self.assertEqual(
            parse_device_line(
                '{"device": "tag-1", "t": 0,'
                ' "rssi": {"A": -60}, "scanner": "ward-3"}'),
            ("tag-1", 0.0, {"A": -60.0}))


if __name__ == "__main__":
    unittest.main()
