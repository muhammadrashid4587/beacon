"""Tracking / multi-device CLI flag audit (0.128.0).

v0.125.0-v0.127.0 audited ``beacon.cli``; the two tracking CLIs
(``beacon.tracking``, ``beacon.multi_device``) still silently
ignored flags off their surface: ``--battery-drain-per-hour``
and ``--drift-beacon`` on a stream, the forecast inputs
(``--forecast-window-hours``, ``--drain-rate``,
``--battery-levels``) without ``--forecast``,
``--smoothing-noise-m`` with no smoothed output, and — on
``--evaluate-smoothed-file``, which runs no tracker at all —
the tracker tunables, ``--forecast`` and ``--drift``. A
non-finite numeric flag passed every ``<= 0`` check (``nan``
compares False to everything), a duplicated
``--battery-levels`` beacon silently overwrote the first
level, two export flags naming one path overwrote each
other, and an unwritable export/report path crashed with a
traceback. Now every flag must belong to its surface (exit 2,
every offending flag named; a default typed or not stays
accepted) and non-finite values are errors. The library
entry points behind the flags (``LiveTracker``,
``MultiDeviceTracker``, both ``run_demo``\\ s) reject the
non-finite values of their own, and a stream line carrying a
non-finite ``t`` or RSSI fails the run with exit 2 instead of
poisoning the track.
"""

import contextlib
import io
import json
import math
import os
import tempfile
import unittest

from beacon import Beacon, PositioningEngine
from beacon.multi_device import MultiDeviceTracker
from beacon.multi_device import main as multi_main
from beacon.multi_device import run_demo as multi_run_demo
from beacon.simulate import rectangular_walk
from beacon.tracking import LiveTracker
from beacon.tracking import main as tracking_main
from beacon.tracking import parse_line
from beacon.tracking import run_demo as tracking_run_demo

BEACONS = [Beacon("A", 0, 0), Beacon("B", 20, 0),
           Beacon("C", 20, 12), Beacon("D", 0, 12)]
RSSI = {"A": -62.1, "B": -71.4, "C": -68.0, "D": -59.8}
LINE = json.dumps({"t": 0.0, "rssi": RSSI}) + "\n"
DEVICE_LINE = json.dumps(
    {"device": "tag-1", "t": 0.0, "rssi": RSSI}) + "\n"
FILE_ARGV = ["--evaluate-smoothed-file", "track.json",
             "--ground-truth", "truth.json"]


def _run(main, argv, stream=""):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        try:
            code = main(argv, input_stream=io.StringIO(stream),
                        output_stream=out)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class TestNonFiniteValues(unittest.TestCase):
    # Every numeric flag on both CLIs, at nan and inf, on a
    # surface where the flag would otherwise be used.
    TRACKING = (
        ["--stale-after"], ["--dark-after"], ["--sigma-rssi"],
        ["--export-smoothed-json", "x.json", "--smoothing-noise-m"],
        ["--demo", "--battery-drain-per-hour"],
        ["--forecast", "--forecast-window-hours"],
        ["--forecast", "--drain-rate"],
    )
    MULTI = (
        ["--stale-after"], ["--dark-after"], ["--sigma-rssi"],
        ["--export-smoothed-json", "x.json", "--smoothing-noise-m"],
        ["--forecast", "--forecast-window-hours"],
        ["--forecast", "--drain-rate"],
    )

    def test_tracking_non_finite_is_exit_2(self):
        for argv in self.TRACKING:
            for bad in ("nan", "inf", "-inf"):
                with self.subTest(argv=argv, bad=bad):
                    code, _, err = _run(
                        tracking_main,
                        argv[:-1] + [f"{argv[-1]}={bad}"])
                    self.assertEqual(code, 2)
                    self.assertIn("finite", err)

    def test_multi_non_finite_is_exit_2(self):
        for argv in self.MULTI:
            for bad in ("nan", "inf", "-inf"):
                with self.subTest(argv=argv, bad=bad):
                    code, _, err = _run(
                        multi_main,
                        argv[:-1] + [f"{argv[-1]}={bad}"])
                    self.assertEqual(code, 2)
                    self.assertIn("finite", err)

    def test_drift_beacon_offset_must_be_finite(self):
        for main in (tracking_main, multi_main):
            for bad in ("A:nan", "A:inf"):
                with self.subTest(main=main.__module__, bad=bad):
                    code, _, err = _run(
                        main, ["--demo", "--drift",
                               "--drift-beacon", bad])
                    self.assertEqual(code, 2)
                    self.assertIn("--drift-beacon", err)

    def test_battery_levels_non_finite_and_duplicate(self):
        for main in (tracking_main, multi_main):
            with self.subTest(main=main.__module__):
                code, _, _ = _run(
                    main, ["--forecast", "--battery-levels", "A=nan"])
                self.assertEqual(code, 2)
                code, _, err = _run(
                    main, ["--forecast", "--battery-levels",
                           "A=0.9,A=0.1"])
                self.assertEqual(code, 2)
                self.assertIn("duplicate", err)


class TestFlagsOffSurface(unittest.TestCase):
    def test_tracking_wrong_surface(self):
        cases = (
            (["--battery-drain-per-hour", "5"],
             "--battery-drain-per-hour"),
            (["--drift", "--drift-beacon", "A:12"], "--drift-beacon"),
            (["--drift-beacon", "A:12"], "--drift-beacon"),
            (["--forecast-window-hours", "1"],
             "--forecast-window-hours"),
            (["--drain-rate", "0.1"], "--drain-rate"),
            (["--battery-levels", "A=1.0"], "--battery-levels"),
            (["--smoothing-noise-m", "1"], "--smoothing-noise-m"),
            (["--smoothing-noise-m", "1", "--export-json", "x.json"],
             "--smoothing-noise-m"),
        )
        for argv, flag in cases:
            with self.subTest(argv=argv):
                code, out, err = _run(tracking_main, argv, LINE)
                self.assertEqual(code, 2)
                self.assertIn(flag, err)
                self.assertEqual(out, "")

    def test_tracking_defaults_typed_stay_accepted(self):
        code, out, _ = _run(
            tracking_main,
            ["--battery-drain-per-hour", "0",
             "--forecast-window-hours", "24", "--drain-rate", "0.05"],
            LINE)
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 1)

    def test_tracking_every_offender_named(self):
        code, _, err = _run(
            tracking_main,
            ["--battery-drain-per-hour", "5", "--drain-rate", "0.1",
             "--smoothing-noise-m", "1"])
        self.assertEqual(code, 2)
        for flag in ("--battery-drain-per-hour", "--drain-rate",
                     "--smoothing-noise-m"):
            self.assertIn(flag, err)

    def test_multi_wrong_surface(self):
        cases = (
            (["--drift", "--drift-beacon", "A:12"], "--drift-beacon"),
            (["--forecast-window-hours", "1"],
             "--forecast-window-hours"),
            (["--drain-rate", "0.1"], "--drain-rate"),
            (["--battery-levels", "A=1.0"], "--battery-levels"),
            (["--smoothing-noise-m", "1"], "--smoothing-noise-m"),
            (["--demo", "--evaluate", "--smoothing-noise-m", "1"],
             "--smoothing-noise-m"),
        )
        for argv, flag in cases:
            with self.subTest(argv=argv):
                code, out, err = _run(multi_main, argv, DEVICE_LINE)
                self.assertEqual(code, 2)
                self.assertIn(flag, err)
                self.assertEqual(out, "")

    def test_multi_defaults_typed_stay_accepted(self):
        code, out, _ = _run(
            multi_main,
            ["--stale-after", "5", "--dark-after", "10",
             "--readmit-after", "3", "--sigma-rssi", "2",
             "--forecast-window-hours", "24", "--drain-rate", "0.05"],
            DEVICE_LINE)
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 1)

    def test_file_report_rejects_tracker_flags(self):
        # --evaluate-smoothed-file runs no tracker, so nothing
        # that tunes or attaches to one may ride along.
        cases = (
            ["--stale-after", "9"], ["--dark-after", "20"],
            ["--readmit-after", "1"], ["--sigma-rssi", "1"],
            ["--forecast"], ["--drift"],
            ["--forecast", "--battery-levels", "A=0.5"],
            ["--drain-rate", "0.1"],
            ["--forecast-window-hours", "1"],
            ["--smoothing-noise-m", "1"],
            ["--evaluate"], ["--evaluate-smoothed"],
            ["--evaluate-json", "r.json"],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                code, _, err = _run(multi_main, FILE_ARGV + argv)
                self.assertEqual(code, 2)
                self.assertIn(argv[0], err)

    def test_file_report_defaults_typed_stay_accepted(self):
        # Defaults ask for nothing; the run then fails only on
        # the missing track file, not on the flags.
        code, _, err = _run(
            multi_main,
            FILE_ARGV + ["--stale-after", "5", "--drain-rate", "0.05",
                         "--forecast-window-hours", "24"])
        self.assertEqual(code, 2)
        self.assertIn("track.json", err)


class TestOutputPaths(unittest.TestCase):
    def test_two_exports_one_path(self):
        for main, line in ((tracking_main, LINE),
                           (multi_main, DEVICE_LINE)):
            with self.subTest(main=main.__module__):
                code, _, err = _run(
                    main, ["--export-json", "x.json",
                           "--export-csv", "./x.json"], line)
                self.assertEqual(code, 2)
                self.assertIn("same path", err)

    def test_report_json_over_input_file(self):
        code, _, err = _run(
            multi_main,
            FILE_ARGV + ["--evaluate-smoothed-file-json", "track.json"])
        self.assertEqual(code, 2)
        self.assertIn("same path", err)
        code, _, err = _run(
            multi_main,
            ["--demo", "--evaluate-json", "r.json",
             "--export-json", "r.json"])
        self.assertEqual(code, 2)
        self.assertIn("same path", err)

    def test_unwritable_export_is_exit_2_not_traceback(self):
        missing = os.path.join("no-such-dir-128", "x.json")
        for main, line in ((tracking_main, LINE),
                           (multi_main, DEVICE_LINE)):
            with self.subTest(main=main.__module__):
                code, out, err = _run(
                    main, ["--export-json", missing], line)
                self.assertEqual(code, 2)
                self.assertIn("no-such-dir-128", err)
                # The streamed position still printed.
                self.assertEqual(len(out.splitlines()), 1)


class TestStreamLines(unittest.TestCase):
    def test_non_finite_stream_values_fail_the_run(self):
        bad_lines = (
            '{"t": NaN, "rssi": {"A": -60}}\n',
            '{"t": Infinity, "rssi": {"A": -60}}\n',
            '{"t": 0, "rssi": {"A": NaN}}\n',
            '{"t": 0, "rssi": {"A": "loud"}}\n',
            '{"t": 0, "rssi": {"A": true}}\n',
            'not json\n',
        )
        for line in bad_lines:
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    parse_line(line)
                code, _, _ = _run(tracking_main, [], line)
                self.assertEqual(code, 2)
                device_line = line.replace(
                    "{", '{"device": "tag-1", ', 1) \
                    if line.startswith("{") else line
                code, _, _ = _run(multi_main, [], device_line)
                self.assertEqual(code, 2)


class TestLibraryEntryPoints(unittest.TestCase):
    def test_live_tracker_rejects_non_finite(self):
        for kwargs in ({"stale_after": math.nan},
                       {"dark_after": math.inf},
                       {"sigma_rssi_db": math.nan},
                       {"forecast_window_hours": math.inf}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LiveTracker(PositioningEngine(BEACONS), **kwargs)

    def test_multi_tracker_rejects_non_finite_eagerly(self):
        # Before the first device arrives, not on its first feed.
        for kwargs in ({"stale_after": math.nan},
                       {"dark_after": math.inf},
                       {"readmit_after": 0},
                       {"sigma_rssi_db": math.nan},
                       {"forecast_window_hours": math.nan}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MultiDeviceTracker(BEACONS, **kwargs)

    def test_run_demo_rejects_non_finite_and_unknown(self):
        sink = io.StringIO()
        with self.assertRaises(ValueError):
            tracking_run_demo(5.0, 10.0, 3, 2.0, sink,
                              battery_drain_per_hour=math.nan)
        with self.assertRaises(ValueError):
            tracking_run_demo(5.0, 10.0, 3, 2.0, sink,
                              drift_beacon=("A", math.inf))
        with self.assertRaises(ValueError):
            tracking_run_demo(5.0, 10.0, 3, 2.0, sink,
                              drift_beacon=("Z", 12.0))
        with self.assertRaises(ValueError):
            multi_run_demo(5.0, 10.0, 3, 2.0, sink,
                           drift_beacon=("A", math.nan))
        with self.assertRaises(ValueError):
            multi_run_demo(5.0, 10.0, 3, 2.0, sink,
                           drift_beacon=("Z", 12.0))
        self.assertEqual(sink.getvalue(), "")


class TestValidSurfacesStillRun(unittest.TestCase):
    def test_tracking_forecast_stream(self):
        code, out, _ = _run(
            tracking_main,
            ["--forecast", "--forecast-window-hours", "1",
             "--drain-rate", "0.1", "--battery-levels", "A=0.9"],
            LINE)
        self.assertEqual(code, 0)
        line = json.loads(out)
        self.assertEqual(len(line["position"]["forecasts"]), 4)

    def test_multi_file_report_still_scores(self):
        walk = rectangular_walk(20.0, 12.0, 10)
        truths = {
            device: [{"t": float(i), "x": x, "y": y}
                     for i, (x, y) in enumerate(path)]
            for device, path in (("tag-1", walk),
                                 ("tag-2", list(reversed(walk))))
        }
        with tempfile.TemporaryDirectory() as tmp:
            track_path = os.path.join(tmp, "smoothed.json")
            truth_path = os.path.join(tmp, "truth.json")
            with open(truth_path, "w", encoding="utf-8") as handle:
                json.dump(truths, handle)
            code, _, _ = _run(
                multi_main,
                ["--demo", "--export-smoothed-json", track_path,
                 "--smoothing-noise-m", "1.0"])
            self.assertEqual(code, 0)
            code, out, _ = _run(
                multi_main,
                ["--evaluate-smoothed-file", track_path,
                 "--ground-truth", truth_path])
            self.assertEqual(code, 0)
            self.assertIn("overall:", out)


if __name__ == "__main__":
    unittest.main()
