"""Local MABe 2025 F1 using interval arithmetic.

Scoring semantics checked against Kaggle's MABe F Beta, version 8.
https://www.kaggle.com/code/metric/mabe-f-beta
https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/discussion/610204

Events use [start_frame, stop_frame), agent IDs such as mouse1, and target
IDs such as mouse2 or self. Convert numeric training annotations first.
"""

import json
from collections import defaultdict
from numbers import Integral
from statistics import fmean

import pandas as pd

EVENT_COLUMNS = ["video_id", "agent_id", "target_id", "action", "start_frame", "stop_frame"]
SUBMISSION_COLUMNS = ["row_id", *EVENT_COLUMNS]


def _metadata(frame, videos=None):
    info = {}
    for video, lab, raw in frame[["video_id", "lab_id", "behaviors_labeled"]].itertuples(
        index=False, name=None
    ):
        if videos is not None and video not in videos:
            continue
        if video in info:
            raise ValueError(f"Duplicate video_id in metadata: {video}")
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, (list, tuple, set)):
            raise ValueError(f"Expected a list of labeled behaviors for video {video}")
        info[video] = (lab, set(raw))
    if videos is not None and videos.difference(info):
        raise ValueError(f"Missing metadata for video {next(iter(videos.difference(info)))}")
    return info


def _union(spans):
    """Merge abutting and overlapping bouts of a single action."""
    merged = []
    for start, stop in sorted(spans):
        if stop <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def _intersection(a, b):
    j = overlap = 0
    for start, stop in a:
        while j < len(b) and b[j][0] < stop:
            left, right = b[j]
            overlap += max(0, min(right, stop) - max(left, start))
            if right > stop:
                break
            j += 1
    return overlap


def _index(frame, info, *, prediction=False, strict=False):
    if frame.empty:
        raise ValueError("No events to evaluate")
    if frame[EVENT_COLUMNS].isna().any().any():
        raise ValueError("Missing values in an event")
    segments = defaultdict(list)
    for video, agent, target, action, start, stop in frame[EVENT_COLUMNS].itertuples(index=False, name=None):
        if not isinstance(start, Integral) or not isinstance(stop, Integral) or stop < start:
            raise ValueError(f"Invalid frame bounds for video {video}: [{start}, {stop})")
        if strict and (start < 0 or start == stop):
            raise ValueError(f"Expected a nonempty interval at a nonnegative frame in video {video}")
        if prediction and (video not in info or f"{agent},{target},{action}" not in info[video][1]):
            if strict:
                raise ValueError(
                    f"Unknown video or unscored prediction: {video}, {agent}, {target}, {action}"
                )
            continue
        segments[video, str(agent), str(target), action].append((int(start), int(stop)))

    pairs = defaultdict(list)
    for key, spans in segments.items():
        segments[key] = _union(spans)
        if prediction:
            pairs[key[:3]].extend(segments[key])
    # A frame may be shared across targets. A directed pair may have just one
    # predicted action on it. Repeated predictions of that action were merged.
    for key, spans in pairs.items():
        spans.sort()
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise ValueError(f"Overlapping actions for {key} at frame {spans[i][0]}")
    return segments


def validate_submission(metadata, submission_df):
    """Perform stricter preflight checks than scoring, including an exact CSV header.

    Invalid predictions that the competition metric would silently discard
    are also flagged here. Row IDs must be unique. Returns the row count.
    """
    if list(submission_df.columns) != SUBMISSION_COLUMNS:
        raise ValueError(f"Expected columns in order: {SUBMISSION_COLUMNS}")
    if submission_df.row_id.isna().any() or not submission_df.row_id.is_unique:
        raise ValueError("Expected unique non-null row_id values")
    info = _metadata(metadata, set(submission_df.video_id))
    _index(submission_df, info, prediction=True, strict=True)
    return len(submission_df)


def evaluate_details(train_df, truth_df, submission_df):
    """Return score, lab-level scores and per-action frame counts in a dictionary.

    Only videos present in truth_df enter the score. All truth events count,
    but only labeled agent/target/action triples can produce predictions.
    Each lab's mean covers all actions in the truth or retained predictions.
    """
    info = _metadata(train_df, set(truth_df.video_id))
    ref = _index(truth_df, info)
    pred = _index(submission_df, info, prediction=True)
    counts = defaultdict(lambda: [0, 0, 0])
    for key in ref.keys() | pred.keys():
        video, _, _, action = key
        lab = info[video][0]
        truth_spans = ref.get(key, ())
        predicted = pred.get(key, ())
        common = _intersection(truth_spans, predicted)
        row = counts[str(lab), action]
        row[0] += common
        row[1] += sum(b - a for a, b in predicted) - common
        row[2] += sum(b - a for a, b in truth_spans) - common

    actions = []
    by_lab = defaultdict(list)
    for (lab, action), (tp, fp, fn) in sorted(counts.items()):
        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0.0
        actions.append(dict(lab_id=lab, action=action, tp=tp, fp=fp, fn=fn, f1=f1))
        by_lab[lab].append(f1)
    labs = {lab: fmean(values) for lab, values in by_lab.items()}
    return {"score": fmean(labs.values()), "by_lab": labs, "by_action": actions}


def evaluate(train_df, truth_df, submission_df) -> float:
    """Frame-level F1, macro-averaged over actions within a lab, then over labs."""
    return evaluate_details(train_df, truth_df, submission_df)["score"]
