"""Synthetic checks for the standalone submission validator."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.verify_submission import verify

HEADER = "row_id,video_id,agent_id,target_id,action,start_frame,stop_frame\n"
EVENT = "0,1,mouse1,mouse2,sniff,3,9\n"


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "prediction.csv"

    def check_csv(self, text):
        self.path.write_bytes(text.encode("utf-8"))
        return verify(self.path)

    def test_documented_example(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "events.csv"
        self.assertEqual(verify(example), 4)

    def test_adjacent_and_parallel_events(self):
        text = (
            "\ufeff" + HEADER + EVENT
            + "1,1,mouse2,mouse1,chase,3,9\n"
            + "2,1,mouse1,self,rear,2,10\n"
            + "3,2,mouse1,mouse2,sniff,3,9\n"
            + "4,1,mouse1,mouse2,chase,0,3\n"
            + "5,1,mouse1,mouse2,sniff,9,10\n"
        )
        self.assertEqual(self.check_csv(text), 6)

    def test_overlaps_in_unsorted_and_interleaved_events(self):
        for action in ("chase", "sniff"):
            text = HEADER + EVENT + "1,1,mouse1,self,rear,0,1\n" + f"2,1,mouse1,mouse2,{action},0,4\n"
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "Overlapping"):
                self.check_csv(text)

    def test_row_ids_start_at_zero_without_gaps_or_repeats(self):
        for rows in ("1,1,mouse1,self,rear,0,2\n", EVENT + EVENT, EVENT + "2,1,mouse1,self,rear,4,5\n"):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "row_id"):
                self.check_csv(HEADER + rows)

    def test_invalid_frames(self):
        for bounds in ("-1,1", "2,2", "8,1", "0,1.5", "NaN,2"):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.check_csv(HEADER + EVENT.replace("3,9", bounds))

    def test_missing_or_malformed_input(self):
        for text in (
            "",
            HEADER,
            EVENT,
            HEADER.replace("agent_id,target_id", "target_id,agent_id") + EVENT,
            HEADER + EVENT.replace("sniff", " "),
            HEADER + EVENT.replace(",mouse2", ""),
            HEADER + EVENT.replace("mouse1", "mouse1,mouse2"),
            HEADER + '0,1,"mouse1',
        ):
            with self.subTest(text=text), self.assertRaises((ValueError, csv.Error)):
                self.check_csv(text)


if __name__ == "__main__":
    unittest.main()
