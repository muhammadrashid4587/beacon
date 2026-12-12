"""Battery report sequence numbers (v0.106.0).

``observe_battery`` used to store reported levels with no
sequence number, so a report could not be aligned with the
readings around it once reporting was sparse or dropouts
broke index alignment (the gap the v0.104.0 timing notes
named). Reports are now stamped with the step they arrived
at, the stamp rides on every classification and through the
live-track export, and ``confirm_battery_sag`` carries the
re-walk's report span. The stamp is recorded, never read by
the classifier: no verdict moves because of it, so the
canonical tallies stand by construction.

Why it matters, measured on the v0.105.0 re-walk cells
(seeds 1-30, telemetry leg only): the predicted loss averages
the first and last five reports, so sparser reporting pulls
both edge means inside the walk and shrinks the prediction —
a genuine drain at charge 0.36 predicts 2.53-3.03 dB with a
report every step (mean 2.77, past the 1.5 dB gate on 30/30),
2.03-2.49 every fourth step (30/30), and only 1.24-1.73
every eighth (mean 1.51, past the gate on 16/30). A step
under a still-drifting bias predicts 0.82-1.35 dB dense and
nothing at all every fourth step — the bias saturates, the
reports stop, and fewer than ten survive, so the re-walk is
inconclusive rather than confirmed. Sparse reporting costs
confirmations; it does not manufacture them. Without the
sequence stamp none of that was visible after the fact.
"""

import random
import tempfile
import unittest
from pathlib import Path

from beacon import (BatteryModel, BatteryTelemetry, DriftMonitor,
                    PositioningEngine, confirm_battery_sag,
                    export_track_csv, export_track_json,
                    load_track_csv, load_track_json, track_from_dict,
                    track_rows, track_to_dict)
from beacon.drift import DriftClassification
from beacon.simulate import simulate_walk
from beacon.sweep import build_steps, default_beacons, walk_path
from beacon.tracking import LiveTracker


def classification(**overrides):
    fields = dict(
        id="D", floor=0, verdict="battery-sag",
        mean_residual_db=-2.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="test", battery_telemetry_loss_db=2.0,
        battery_report_count=78, battery_report_first_seq=1,
        battery_report_last_seq=78)
    fields.update(overrides)
    return DriftClassification(**fields)


class ReportSeqTest(unittest.TestCase):
    def test_default_seq_is_observation_count(self):
        monitor = DriftMonitor(default_beacons())
        monitor.observe_battery({"D": 0.9})
        monitor.observe((2.0, 2.0), {"D": -70.0})
        monitor.observe_battery({"D": 0.89})
        monitor.observe((2.0, 2.0), {"D": -70.0})
        monitor.observe_battery({"D": 0.88}, seq=40)
        self.assertEqual(
            monitor.battery_reports("D"),
            ((0, 0.9), (1, 0.89), (40, 0.88)))

    def test_feed_stamps_the_step_it_fed(self):
        monitor = DriftMonitor(default_beacons())
        step = {"true": (2.0, 2.0), "rssi": {"D": -70.0},
                "battery_reports": {"D": 0.9}}
        monitor.feed(step)
        monitor.feed(step)
        self.assertEqual(
            [seq for seq, _ in monitor.battery_reports("D")],
            [1, 2])

    def test_bad_seq_rejected_and_unknown_beacon(self):
        monitor = DriftMonitor(default_beacons())
        for seq in (-1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                monitor.observe_battery({"D": 0.9}, seq=seq)
        self.assertEqual(monitor.battery_reports("D"), ())
        with self.assertRaises(ValueError):
            monitor.battery_reports("Z")

    def test_reset_forgets_reports_and_stamps(self):
        monitor = DriftMonitor(default_beacons())
        monitor.observe_battery({"D": 0.9}, seq=7)
        monitor.reset()
        self.assertEqual(monitor.battery_reports("D"), ())
        result = monitor.classify("D")
        self.assertEqual(result.battery_report_count, 0)
        self.assertIsNone(result.battery_report_first_seq)
        self.assertIsNone(result.battery_report_last_seq)

    def test_classification_carries_report_span(self):
        monitor = DriftMonitor(default_beacons())
        for seq in range(1, 41, 4):
            monitor.observe_battery({"D": 0.9}, seq=seq)
        # Unheard beacon: the span still rides on the verdict.
        result = monitor.classify("D")
        self.assertEqual(result.battery_report_count, 10)
        self.assertEqual(result.battery_report_first_seq, 1)
        self.assertEqual(result.battery_report_last_seq, 37)
        as_dict = result.to_dict()
        self.assertEqual(as_dict["battery_report_count"], 10)
        self.assertEqual(as_dict["battery_report_last_seq"], 37)
        # A beacon with no reports says so, not null count.
        other = monitor.classify("A")
        self.assertEqual(other.battery_report_count, 0)
        self.assertIsNone(other.battery_report_first_seq)


class LiveTrackSeqTest(unittest.TestCase):
    def _track(self):
        steps = build_steps(7, 2, "healthy")
        beacons = default_beacons()
        monitor = DriftMonitor(beacons)
        tracker = LiveTracker(PositioningEngine(beacons),
                              drift_monitor=monitor)
        positions = []
        for i, step in enumerate(steps):
            battery = ({"D": 0.9 - 0.001 * i}
                       if i % 4 == 0 else None)
            positions.append(
                tracker.feed(step["rssi"], float(i),
                             battery=battery))
        return monitor, positions

    def test_tracker_stamps_feed_steps_not_flush(self):
        # The monitor is fed held readings in a flush once the
        # consensus tally settles; the stamps are the feed
        # steps the reports arrived on (1, 5, 9, ...), not the
        # monitor's lagging observation count.
        monitor, positions = self._track()
        seqs = [seq for seq, _ in monitor.battery_reports("D")]
        self.assertEqual(seqs, list(range(1, 81, 4)))
        last = [p for p in positions if p is not None][-1]
        carried = {c.id: c for c in last.drift_classifications}
        self.assertEqual(carried["D"].battery_report_count, 20)
        self.assertEqual(carried["D"].battery_report_first_seq, 1)
        self.assertEqual(carried["D"].battery_report_last_seq, 77)

    def test_export_round_trip_carries_span(self):
        _monitor, positions = self._track()
        rows = track_rows(positions)
        loaded = track_from_dict(track_to_dict(positions))
        self.assertEqual(loaded, rows)
        carried = {c["id"]: c
                   for c in loaded[-1]["drift_classifications"]}
        self.assertEqual(carried["D"]["battery_report_count"], 20)
        self.assertEqual(carried["D"]["battery_report_last_seq"], 77)
        with tempfile.TemporaryDirectory() as tmp:
            json_path = str(Path(tmp) / "track.json")
            csv_path = str(Path(tmp) / "track.csv")
            export_track_json(positions, json_path)
            export_track_csv(positions, csv_path)
            self.assertEqual(load_track_json(json_path), rows)
            self.assertEqual(load_track_csv(csv_path), rows)

    def test_pre_seq_file_loads_with_null_span(self):
        _monitor, positions = self._track()
        data = track_to_dict(positions)
        for row in data["rows"]:
            for carried in row["drift_classifications"]:
                for key in ("battery_report_count",
                            "battery_report_first_seq",
                            "battery_report_last_seq"):
                    del carried[key]
        loaded = track_from_dict(data)
        carried = {c["id"]: c
                   for c in loaded[-1]["drift_classifications"]}
        self.assertIsNone(carried["D"]["battery_report_count"])
        self.assertIsNone(carried["D"]["battery_report_first_seq"])
        self.assertIsNone(carried["D"]["battery_report_last_seq"])


class ConfirmSpanTest(unittest.TestCase):
    def test_confirmation_carries_rewalk_span(self):
        result = confirm_battery_sag(
            classification(),
            classification(battery_report_count=10,
                           battery_report_first_seq=1,
                           battery_report_last_seq=73))
        self.assertEqual(result.outcome, "confirmed")
        self.assertEqual(result.rewalk_battery_report_count, 10)
        self.assertEqual(result.rewalk_battery_report_first_seq, 1)
        self.assertEqual(result.rewalk_battery_report_last_seq, 73)
        self.assertEqual(
            result.to_dict()["rewalk_battery_report_last_seq"], 73)


class SparseReportingMeasuredTest(unittest.TestCase):
    """Seed 1 of the measured sparse cells (seeds 1-30 above)."""

    def _genuine_reports(self, stride):
        steps = simulate_walk(
            walk_path(2), default_beacons(), noise_db=2.0,
            seed=501,
            batteries={"D": BatteryModel(
                initial=0.36, drain_rate_per_hour=0.12)},
            step_seconds=120)
        rng = random.Random(3001)
        telemetry = BatteryTelemetry()
        monitor = DriftMonitor(default_beacons())
        for i, step in enumerate(steps):
            level = step.get("battery", {}).get("D")
            if level is None or level <= 0.05:
                continue
            reported = telemetry.report(
                max(0.0, min(1.0, level)), rng)
            if i % stride == 0 and reported is not None:
                monitor.observe_battery(
                    {"D": reported}, seq=i + 1)
        return monitor

    def test_sparse_reporting_shrinks_predicted_loss(self):
        dense = self._genuine_reports(1)
        self.assertEqual(len(dense.battery_reports("D")), 78)
        self.assertAlmostEqual(
            dense.battery_telemetry_loss_db("D"), 2.98, places=2)
        sparse = self._genuine_reports(8)
        reports = sparse.battery_reports("D")
        self.assertEqual(len(reports), 10)
        self.assertEqual(reports[0][0], 1)
        self.assertEqual(reports[-1][0], 73)
        # The last five reports sit at steps 41-73 instead of
        # 74-78, well before the cell empties, so the same
        # drain predicts barely half the loss — the span on
        # the classification is what makes that visible.
        self.assertAlmostEqual(
            sparse.battery_telemetry_loss_db("D"), 1.56, places=2)

    def test_drifting_bias_sparse_reports_vanish(self):
        # A step under a bias drifting -0.65 over two loops:
        # reports stop once the reported level saturates, so
        # every fourth step only five survive — under the ten
        # a comparison needs, and the telemetry leg reads
        # nothing rather than confirming a fake.
        rng = random.Random(3001)
        telemetry = BatteryTelemetry()
        monitor = DriftMonitor(default_beacons())
        for i in range(80):
            level = max(0.0, 0.20 - 0.65 * i / 79)
            if level <= 0.05:
                continue
            reported = telemetry.report(level, rng)
            if i % 4 == 0 and reported is not None:
                monitor.observe_battery(
                    {"D": reported}, seq=i + 1)
        self.assertEqual(len(monitor.battery_reports("D")), 5)
        self.assertIsNone(monitor.battery_telemetry_loss_db("D"))


if __name__ == "__main__":
    unittest.main()
