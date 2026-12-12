"""Re-walk confirmation on the live track (v0.107.0).

v0.105.0 built ``confirm_battery_sag`` and v0.106.0 stamped
the re-walk's report span on it, but a verdict and its re-walk
still travelled separately, joined by hand. A tracker given
``rewalk_of`` now carries the confirmation on every live
position — inconclusive while the re-walk's reports are too
few to compare, then the outcome as the evidence accumulates
— and the track export (JSON and CSV) carries it per row,
with pre-v0.107.0 files loading it as empty. No classifier
code moved: the confirmation is recomputed from the same
classifications the track already carried.
"""

import csv
import json
import os
import random
import tempfile
import unittest

from beacon import (BatteryModel, BatteryTelemetry, DriftMonitor,
                    PositioningEngine, confirm_battery_sag)
from beacon.drift import REWALK_MIN_REPORT_SPAN, DriftClassification
from beacon.export import (CSV_FIELDS, SMOOTHED_CSV_FIELDS,
                           _row_to_csv, export_smoothed_track_csv,
                           export_track_csv, export_track_json,
                           load_track_csv, load_track_json,
                           smooth_track_rows, track_rows)
from beacon.simulate import simulate_walk
from beacon.sweep import build_steps, default_beacons, walk_path
from beacon.tracking import LiveTracker


def prior(verdict="battery-sag", beacon_id="D"):
    return DriftClassification(
        id=beacon_id, floor=0, verdict=verdict,
        mean_residual_db=-2.0, residual_std_db=2.0,
        time_slope_db_per_step=0.0, time_correlation=0.0,
        revisit_delta_db=None, revisit_pairs=0, samples=20,
        reason="first walk", battery_telemetry_loss_db=2.0)


def run_track(steps, levels, seed, rewalk_of=(prior(),)):
    """A second device's walk through a re-walk tracker."""
    rng = random.Random(seed + 3000)
    telemetry = BatteryTelemetry()
    reports = []
    for level in levels:
        if level is None or level <= 0.05:
            reports.append(None)
            continue
        reported = telemetry.report(
            max(0.0, min(1.0, level)), rng)
        reports.append({"D": reported}
                       if reported is not None else None)
    beacons = default_beacons()
    monitor = DriftMonitor(beacons)
    tracker = LiveTracker(PositioningEngine(beacons),
                          drift_monitor=monitor,
                          rewalk_of=rewalk_of)
    positions = [tracker.feed(step["rssi"], float(i),
                              battery=reports[i])
                 for i, step in enumerate(steps)]
    return tracker, monitor, positions


def genuine_track(seed=1, loops=2, **kwargs):
    steps = simulate_walk(
        walk_path(loops), default_beacons(), noise_db=2.0,
        seed=seed + 500,
        batteries={"D": BatteryModel(
            initial=0.36, drain_rate_per_hour=0.12)},
        step_seconds=120)
    levels = [step.get("battery", {}).get("D") for step in steps]
    return run_track(steps, levels, seed, **kwargs)


def step_track(seed=1, **kwargs):
    steps = build_steps(seed + 500, 2, "healthy")
    for step in steps:
        step["rssi"]["D"] -= 3.0
    return run_track(steps, [0.20] * 80, seed, **kwargs)


class RewalkLiveTrackTest(unittest.TestCase):
    def test_genuine_drain_confirms_on_the_track(self):
        # Seed 1 of the v0.105.0 genuine cell: the same walk
        # that confirms by hand confirms on the track, and the
        # first steps read inconclusive — too few reports to
        # compare — rather than carrying no answer at all.
        tracker, monitor, positions = genuine_track()
        located = [p for p in positions if p is not None]
        first = located[0].rewalk_confirmations
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].outcome, "inconclusive")
        self.assertIsNone(
            first[0].rewalk_battery_telemetry_loss_db)
        # No step ever reads refuted: the minimum-span guard
        # holds the early steps inconclusive (without it this
        # walk read refuted on steps 10-17, and every genuine
        # seed 1-30 did at some early step).
        self.assertNotIn(
            "refuted",
            [p.rewalk_confirmations[0].outcome for p in located])
        last = located[-1].rewalk_confirmations[0]
        self.assertEqual(last.outcome, "confirmed")
        self.assertEqual(last.first_verdict, "battery-sag")
        self.assertGreaterEqual(
            last.rewalk_battery_telemetry_loss_db, 1.5)
        # The span stamp rides along: 78 reports, steps 1-78.
        self.assertEqual(last.rewalk_battery_report_count, 78)
        self.assertEqual(last.rewalk_battery_report_first_seq, 1)
        self.assertEqual(last.rewalk_battery_report_last_seq, 78)
        # Identical to joining by hand after the walk.
        by_hand = confirm_battery_sag(prior(), monitor.classify("D"))
        self.assertEqual(last, by_hand)
        self.assertEqual(tracker.rewalk_confirmations(), (last,))
        self.assertEqual(
            located[-1].to_dict()["rewalk_confirmations"],
            [last.to_dict()])

    def test_step_refutes_on_the_track(self):
        # Seed 1 of the stopped-bias cell: refuted on the
        # track, exactly as by hand.
        _, monitor, positions = step_track()
        located = [p for p in positions if p is not None]
        # Refuted only once the reports span the minimum: the
        # first decisive step is the first whose span clears
        # it, not step 10 where the prediction first exists.
        decisive = [i for i, p in enumerate(located)
                    if p.rewalk_confirmations[0].outcome
                    != "inconclusive"]
        first = located[decisive[0]].rewalk_confirmations[0]
        self.assertGreaterEqual(
            first.rewalk_battery_report_last_seq
            - first.rewalk_battery_report_first_seq,
            REWALK_MIN_REPORT_SPAN)
        last = located[-1].rewalk_confirmations[0]
        self.assertEqual(last.outcome, "refuted")
        self.assertLess(last.rewalk_battery_telemetry_loss_db, 0.5)
        self.assertEqual(
            last, confirm_battery_sag(prior(),
                                      monitor.classify("D")))

    def test_minimum_span_guard(self):
        # A refuted-looking prediction on a short span decides
        # nothing; the same prediction at the minimum span
        # refutes; and a pre-v0.106.0 classification with no
        # stamps keeps the unguarded rule.
        def rewalk(first_seq, last_seq):
            return DriftClassification(
                id="D", floor=0, verdict="healthy",
                mean_residual_db=-0.1, residual_std_db=2.0,
                time_slope_db_per_step=0.0, time_correlation=0.0,
                revisit_delta_db=None, revisit_pairs=0, samples=20,
                reason="re-walk", battery_telemetry_loss_db=0.1,
                battery_report_count=10,
                battery_report_first_seq=first_seq,
                battery_report_last_seq=last_seq)
        short = confirm_battery_sag(prior(), rewalk(1, 10))
        self.assertEqual(short.outcome, "inconclusive")
        self.assertIn("span only 9 steps", short.reason)
        at_minimum = confirm_battery_sag(
            prior(), rewalk(1, 1 + REWALK_MIN_REPORT_SPAN))
        self.assertEqual(at_minimum.outcome, "refuted")
        unstamped = confirm_battery_sag(prior(), rewalk(None, None))
        self.assertEqual(unstamped.outcome, "refuted")

    def test_ordinary_track_carries_no_confirmations(self):
        _, _, positions = genuine_track(rewalk_of=())
        for position in positions:
            if position is not None:
                self.assertEqual(position.rewalk_confirmations, ())
        self.assertTrue(all(
            row["rewalk_confirmations"] == []
            for row in track_rows(positions)))

    def test_rewalk_of_validation(self):
        beacons = default_beacons()
        engine = PositioningEngine(beacons)
        with self.assertRaises(ValueError):
            # No monitor: nothing to read classifications from.
            LiveTracker(engine, rewalk_of=(prior(),))
        with self.assertRaises(ValueError):
            LiveTracker(engine, drift_monitor=DriftMonitor(beacons),
                        rewalk_of=(prior(), prior()))
        with self.assertRaises(ValueError):
            LiveTracker(engine, drift_monitor=DriftMonitor(beacons),
                        rewalk_of=(prior(beacon_id="Z"),))

    def test_reset_keeps_prior_but_restarts_evidence(self):
        tracker, _, _ = genuine_track()
        self.assertEqual(
            tracker.rewalk_confirmations()[0].outcome, "confirmed")
        tracker.reset()
        # The prior verdict is configuration and survives; the
        # evidence does not, so the outcome is inconclusive
        # again until reports accumulate.
        self.assertEqual(
            tracker.rewalk_confirmations()[0].outcome,
            "inconclusive")


class RewalkExportTest(unittest.TestCase):
    def test_json_and_csv_round_trip(self):
        _, _, positions = genuine_track()
        rows = track_rows(positions)
        self.assertEqual(
            rows[-1]["rewalk_confirmations"][0]["outcome"],
            "confirmed")
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "rewalk.json")
            csv_path = os.path.join(tmp, "rewalk.csv")
            smoothed_path = os.path.join(tmp, "rewalk-smoothed.csv")
            export_track_json(positions, json_path)
            export_track_csv(positions, csv_path)
            export_smoothed_track_csv(positions, smoothed_path)
            self.assertEqual(load_track_json(json_path), rows)
            self.assertEqual(load_track_csv(csv_path), rows)
            self.assertEqual(load_track_csv(smoothed_path),
                             smooth_track_rows(rows))

    def test_pre_v0107_files_load_empty_confirmations(self):
        _, _, positions = genuine_track()
        rows = track_rows(positions)
        with tempfile.TemporaryDirectory() as tmp:
            # JSON without the field, as written before v0.107.0.
            old_rows = [{k: v for k, v in row.items()
                         if k != "rewalk_confirmations"}
                        for row in rows]
            json_path = os.path.join(tmp, "old.json")
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump({"format": "beacon-live-track",
                           "version": 1, "steps": len(rows),
                           "located": len(rows), "coverage": 1.0,
                           "rows": old_rows}, handle)
            loaded = load_track_json(json_path)
            self.assertTrue(all(
                row["rewalk_confirmations"] == []
                for row in loaded))
            # Raw CSV with the eighteen-column header, and a
            # smoothed CSV with the ellipse columns straight
            # after device, as written before v0.107.0.
            for name, fields, source in (
                    ("old.csv", CSV_FIELDS[:-1], rows),
                    ("old-smoothed.csv",
                     CSV_FIELDS[:-1]
                     + SMOOTHED_CSV_FIELDS[len(CSV_FIELDS):],
                     smooth_track_rows(rows))):
                path = os.path.join(tmp, name)
                with open(path, "w", encoding="utf-8",
                          newline="") as handle:
                    writer = csv.DictWriter(
                        handle, fieldnames=list(fields),
                        extrasaction="ignore")
                    writer.writeheader()
                    for row in source:
                        writer.writerow(
                            _row_to_csv(
                                row,
                                smoothed=name.startswith(
                                    "old-smoothed")))
                loaded = load_track_csv(path)
                self.assertTrue(all(
                    row["rewalk_confirmations"] == []
                    for row in loaded), name)
                self.assertEqual(
                    [row["x"] for row in loaded],
                    [row["x"] for row in source], name)


if __name__ == "__main__":
    unittest.main()
