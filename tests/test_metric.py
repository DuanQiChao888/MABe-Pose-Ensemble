"""Run with PYTHONPATH=src python -m unittest discover -s tests -v."""

import json
import random
import unittest

import pandas as pd

from mabe_metric import EVENT_COLUMNS, _intersection, _union, evaluate, evaluate_details, validate_submission


def events(*rows):
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def bout(start, stop, *, video=1, action="sniff", target="mouse2"):
    return (video, "mouse1", target, action, start, stop)


class MetricTests(unittest.TestCase):
    def setUp(self):
        allowed = json.dumps(
            ["mouse1,mouse2,sniff", "mouse1,mouse2,chase", "mouse1,self,rear", "mouse1,mouse3,sniff"]
        )
        self.meta = pd.DataFrame(
            [(1, "lab-A", allowed), (2, "lab-A", allowed), (3, "lab-B", allowed)],
            columns=["video_id", "lab_id", "behaviors_labeled"],
        )

    def test_interval_math_against_sets(self):
        rng = random.Random(987)
        for _ in range(300):
            a, b = [
                [tuple(sorted((rng.randrange(80), rng.randrange(80)))) for _ in range(rng.randrange(10))]
                for _ in range(2)
            ]

            def expand(spans):
                return {t for start, end in spans for t in range(start, end)}

            self.assertEqual(expand(_union(a)), expand(a))
            self.assertEqual(_intersection(_union(a), _union(b)), len(expand(a) & expand(b)))

    def test_duplicate_bouts_and_gap_penalty(self):
        truth = events(bout(0, 9), bout(8, 10), bout(30, 40))
        pred = events(bout(0, 40), bout(10, 18), bout(0, 40))
        self.assertAlmostEqual(evaluate(self.meta, truth, pred), 2 / 3)

    def test_sparse_labels_and_irrelevant_videos(self):
        truth = events(bout(0, 10))
        pred = events(bout(0, 10), bout(0, 10, action="dig"), bout(1, 400, video=2))
        self.assertEqual(evaluate(self.meta, truth, pred), 1)
        extra = events(bout(0, 10), bout(10, 11, action="chase"))
        self.assertEqual(evaluate(self.meta, truth, extra), 0.5)
        missing = events(bout(0, 10), bout(10, 15, action="dig"))
        self.assertEqual(evaluate(self.meta, missing, missing), 0.5)

    def test_macro_average_by_lab_after_pooling_frames(self):
        truth = events(bout(0, 2), bout(0, 8, video=2), bout(12, 16, action="chase"), bout(0, 2, video=3))
        pred = events(bout(0, 2), bout(0, 2, video=3))
        result = evaluate_details(self.meta, truth, pred)
        self.assertAlmostEqual(result["by_lab"]["lab-A"], (4 / 12 + 0) / 2)
        self.assertAlmostEqual(result["score"], ((4 / 12 + 0) / 2 + 1) / 2)

    def test_overlap_applies_to_one_ordered_pair(self):
        truth = events(
            bout(0, 10),
            bout(10, 14, action="chase"),
            bout(5, 20, target="mouse3"),
            bout(5, 10, target="self", action="rear"),
        )
        self.assertEqual(evaluate(self.meta, truth, truth), 1)
        bad = events(bout(0, 10), bout(9, 12, action="chase"))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            evaluate(self.meta, truth, bad)

    def test_submission_checks(self):
        pred = events(bout(1, 5), bout(5, 7, action="chase"))
        pred.insert(0, "row_id", [0, 1])
        self.assertEqual(validate_submission(self.meta, pred), 2)
        for invalid in (
            pred.drop(columns="row_id"),
            pred.assign(row_id=1),
            pred.assign(action="absent"),
            pred.assign(stop_frame=pred.start_frame),
            pred.assign(start_frame=-1),
        ):
            with self.subTest(columns=invalid.columns), self.assertRaises(ValueError):
                validate_submission(self.meta, invalid)

    def test_empty_submission_fails(self):
        with self.assertRaises(ValueError):
            evaluate(self.meta, events(bout(1, 4)), events())


if __name__ == "__main__":
    unittest.main()
