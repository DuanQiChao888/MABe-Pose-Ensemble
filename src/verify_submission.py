"""Check a decoded MABe CSV offline with the Python standard library.

This checks the export conventions of decode.to_csv_frame. Scoring and
checking the allowed actions for each video require separate metadata.
"""

import argparse
import csv
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

HEADER = ["row_id", "video_id", "agent_id", "target_id", "action", "start_frame", "stop_frame"]


def verify(path):
    """Return the number of events, or raise ValueError for an invalid export."""
    spans = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != HEADER:
            raise ValueError(f"Expected the header {','.join(HEADER)}")
        count = 0
        for row in rows:
            if len(row) != len(HEADER) or any(not field.strip() for field in row):
                raise ValueError(f"Expected seven nonempty fields on line {rows.line_num}")
            row_id, video, agent, target, _, start, stop = row
            if row_id != str(count):
                raise ValueError(f"Expected row_id {count} on line {rows.line_num}")
            for field, value in (("video_id", video), ("start_frame", start), ("stop_frame", stop)):
                if not (value.isascii() and value.isdecimal()):
                    raise ValueError(f"Expected a nonnegative integer for {field} on line {rows.line_num}")
            start, stop = int(start), int(stop)
            if start >= stop:
                raise ValueError(f"Empty or reversed interval [{start}, {stop}) at row_id {row_id}")
            spans[int(video), agent, target].append((start, stop, count))
            count += 1

    if not count:
        raise ValueError("No events to verify")
    for key, intervals in spans.items():
        intervals.sort()
        for (_, stop, prev), (start, _, curr) in pairwise(intervals):
            if start < stop:
                raise ValueError(f"Overlapping events for {key} at frame {start} in rows {prev} and {curr}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path("submissions/submission.csv"),
        help="Prediction CSV (default %(default)s)",
    )
    args = parser.parse_args()
    try:
        count = verify(args.csv)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    unit = "event" if count == 1 else "events"
    print(f"Verified CSV structure and intervals for {count:,} {unit} in {args.csv}")


if __name__ == "__main__":
    main()
