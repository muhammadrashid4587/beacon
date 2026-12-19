"""MultiDeviceTrackReport constructor audit (beacon 0.159.0).

``TrackReport`` was audited in v0.158.0, but the multi-device
report that pools one per device validated nothing itself: an
empty or non-dict ``by_device``, a blank or non-string device
id, a non-report value or overall, and an overall that was no
pool of its devices at all — steps or located steps that did
not sum, a mean that was not the located-weighted mean, a
median or p90 outside every device's, a worst step no device
walked, a floor accuracy set when a device had none (or
missing, or not the weighted share) — all constructed, and
the frozen report aliased the caller's dict, so mutating it
afterwards rewrote the report. The constructor now validates
the whole input first — every field's type before any
emptiness or consistency — raises ValueError, and copies
``by_device``, to the standard the scorer itself emits.
Beyond the pooled relations the figures are not cross-gated:
a median or p90 anywhere inside the per-device range, rather
than the exact pooled quantile, still constructs.
"""

import unittest

from beacon import (MultiDeviceTrackReport, TrackReport,
                    format_multi_device_report)


def _device(**overrides):
    fields = dict(
        steps=40, located=25, coverage=0.625,
        mean_error_m=1.5, median_error_m=1.0, p90_error_m=2.5,
        max_error_m=4.0, floor_accuracy=0.8)
    fields.update(overrides)
    return TrackReport(**fields)


def _other():
    return _device(steps=20, located=15, coverage=0.75,
                   mean_error_m=3.0, median_error_m=2.0,
                   p90_error_m=4.0, max_error_m=6.0,
                   floor_accuracy=0.6)


def _overall(**overrides):
    # The pool of _device() and _other(): 60 steps, 40 located,
    # mean (1.5*25 + 3.0*15) / 40, floor share (20 + 9) / 40.
    fields = dict(
        steps=60, located=40, coverage=40 / 60,
        mean_error_m=2.0625, median_error_m=1.5,
        p90_error_m=3.5, max_error_m=6.0,
        floor_accuracy=0.725)
    fields.update(overrides)
    return TrackReport(**fields)


_DEFAULT = object()


def _report(by_device=_DEFAULT, overall=_DEFAULT):
    return MultiDeviceTrackReport(
        by_device=({"tag-1": _device(), "tag-2": _other()}
                   if by_device is _DEFAULT else by_device),
        overall=_overall() if overall is _DEFAULT else overall)


class MultiDeviceTrackReportAuditTest(unittest.TestCase):
    def test_bad_types_rejected(self):
        for bad in (None, [], "tag-1", 42, {_device()}):
            with self.subTest(by_device=bad):
                with self.assertRaisesRegex(ValueError,
                                            "by_device"):
                    _report(by_device=bad)
        for bad in ("", None, 1, True, b"tag-1"):
            with self.subTest(device_id=bad):
                with self.assertRaisesRegex(ValueError,
                                            "by_device"):
                    _report(by_device={bad: _device(),
                                       "tag-2": _other()})
        for bad in (None, "report", {}, _overall().to_dict()):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError,
                                            "by_device"):
                    _report(by_device={"tag-1": bad,
                                       "tag-2": _other()})
                with self.assertRaisesRegex(ValueError,
                                            "overall"):
                    _report(overall=bad)

    def test_empty_by_device_rejected(self):
        with self.assertRaisesRegex(ValueError, "by_device"):
            _report(by_device={})

    def test_pooled_consistency_rejected(self):
        with self.assertRaisesRegex(ValueError, "steps"):
            _report(overall=_overall(steps=61,
                                     coverage=40 / 61))
        with self.assertRaisesRegex(ValueError, "located"):
            _report(overall=_overall(located=41,
                                     coverage=41 / 60))
        with self.assertRaisesRegex(ValueError, "mean_error_m"):
            _report(overall=_overall(mean_error_m=2.25))
        # A pooled quantile cannot sit outside every device's:
        # medians are 1.0 and 2.0, p90s 2.5 and 4.0.
        for bad in (0.5, 2.5):
            with self.assertRaisesRegex(ValueError,
                                        "median_error_m"):
                _report(overall=_overall(median_error_m=bad))
        for bad in (2.0, 4.5):
            with self.assertRaisesRegex(ValueError,
                                        "p90_error_m"):
                _report(overall=_overall(p90_error_m=bad))
        for bad in (5.0, 7.0):
            with self.assertRaisesRegex(ValueError,
                                        "max_error_m"):
                _report(overall=_overall(max_error_m=bad))

    def test_floor_accuracy_pooling_rejected(self):
        # One device without floors: the overall figure is
        # None, however good the other device's is.
        mixed = {"tag-1": _device(floor_accuracy=None),
                 "tag-2": _other()}
        with self.assertRaisesRegex(ValueError,
                                    "floor_accuracy"):
            _report(by_device=mixed)
        _report(by_device=mixed,
                overall=_overall(floor_accuracy=None))
        # Every device floored: the overall figure is set, and
        # is the located-weighted share, not either device's.
        with self.assertRaisesRegex(ValueError,
                                    "floor_accuracy"):
            _report(overall=_overall(floor_accuracy=None))
        for bad in (0.8, 0.6, 0.7):
            with self.assertRaisesRegex(ValueError,
                                        "floor_accuracy"):
                _report(overall=_overall(floor_accuracy=bad))

    def test_whole_constructor_checked_before_consistency(self):
        # A string overall beside an empty by_device names the
        # overall; a bad value or key beside a pooled mismatch
        # names the by_device entry, not the mismatch.
        with self.assertRaisesRegex(ValueError, "overall"):
            _report(by_device={}, overall="pooled")
        with self.assertRaisesRegex(ValueError, "by_device"):
            _report(by_device={"tag-1": None,
                               "tag-2": _other()},
                    overall=_overall(steps=61,
                                     coverage=40 / 61))
        with self.assertRaisesRegex(ValueError, "by_device"):
            _report(by_device={"": _device(),
                               "tag-2": _other()},
                    overall=_overall(mean_error_m=2.25))

    def test_normal_report_unchanged(self):
        report = _report()
        self.assertEqual(list(report.by_device),
                         ["tag-1", "tag-2"])
        self.assertEqual(report.to_dict()["overall"],
                         _overall().to_dict())
        text = format_multi_device_report(report)
        self.assertEqual(len(text.splitlines()), 3)
        self.assertTrue(text.splitlines()[2]
                        .startswith("overall: steps: 60"))
        # The caller's dict is copied: mutating it afterwards
        # does not rewrite the frozen report.
        by_device = {"tag-1": _device(), "tag-2": _other()}
        report = _report(by_device=by_device)
        by_device["tag-3"] = _device()
        del by_device["tag-1"]
        self.assertEqual(list(report.by_device),
                         ["tag-1", "tag-2"])
        # One device pools to itself, exactly as the scorer
        # emits it.
        single = _report(by_device={"tag-1": _device()},
                         overall=_device())
        self.assertEqual(single.overall, _device())

    def test_loose_shapes_still_construct(self):
        # A median or p90 anywhere inside the per-device
        # range, not only the exact pooled quantile.
        report = _report(overall=_overall(median_error_m=2.0,
                                          p90_error_m=2.5))
        self.assertEqual(report.overall.median_error_m, 2.0)
        # A device literally named "overall", and a
        # whitespace id the tracker would also accept.
        named = _report(by_device={"overall": _device(),
                                   " ": _other()})
        self.assertEqual(list(named.by_device),
                         ["overall", " "])


if __name__ == "__main__":
    unittest.main()
