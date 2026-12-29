"""Build per-video caches. No test videos or auxiliary duplicate datasets in the folds."""

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from features import HZ, streams, triples

DATA = Path("data")
CACHE = Path("features")


def annotated(row):
    p = DATA / "train_annotation" / row.lab_id / f"{row.video_id}.parquet"
    if not p.exists():
        return []
    out = []
    for a, t, act, s, e in pd.read_parquet(p)[
        ["agent_id", "target_id", "action", "start_frame", "stop_frame"]
    ].itertuples(index=False, name=None):
        out.append(
            (
                int(row.video_id),
                f"mouse{int(a)}",
                "self" if a == t else f"mouse{int(t)}",
                str(act),
                int(s),
                int(e),
            )
        )
    return out


def process(arguments):
    row, actions, truth = arguments
    vid = int(row.video_id)
    meta = CACHE / f"{vid}.json"
    entries = []
    source = DATA / "train_tracking" / row.lab_id / f"{vid}.parquet"
    for i, j, acts, step, edges, x in streams(row, source):
        active_ids = [actions.index(a) for a in acts]
        name = f"{vid}_{i}_{j}"
        y = np.zeros((len(x), len(actions)), dtype=np.uint8)
        for v, a, b, act, s, e in truth:
            if i == a and j == b and act in acts:
                q, r = np.searchsorted(step, [s, e])
                y[q:r, actions.index(act)] = 1
        if not np.isfinite(x).all():
            raise ValueError(f"nonfinite features {vid}")
        np.save(CACHE / (name + "_x.npy"), x)
        np.save(CACHE / (name + "_y.npy"), y)
        fps = float(row.frames_per_second)
        if not np.isfinite(fps) or fps <= 0:
            fps = float(edges[-1] - edges[0]) / float(row.video_duration_sec)
        entries.append(
            dict(
                video=vid,
                lab=row.lab_id,
                name=name,
                i=i,
                j=j,
                active=active_ids,
                n=len(x),
                start=int(edges[0]),
                end=int(edges[-1]),
                fps=fps,
                count=y.sum(0).tolist(),
                dim=x.shape[1],
            )
        )
    if not entries:
        raise ValueError(f"No labeled pairs {vid}")
    meta.write_text(json.dumps(entries))
    return entries


def folds(entries, nfold):
    """Stratify videos within each lab by action coverage and duration."""
    result = {}
    rng = np.random.default_rng(2025)
    for lab in sorted({e["lab"] for e in entries}):
        sub = [e for e in entries if e["lab"] == lab]
        vids = sorted(set(e["video"] for e in sub))
        coverage = np.stack(
            [np.sqrt(np.sum([e["count"] + [e["n"]] for e in sub if e["video"] == v], 0)) for v in vids]
        )
        coverage /= coverage.sum(0, keepdims=True) + 1e-6
        coverage = np.column_stack([coverage, np.ones(len(vids)) * 2.0 / len(vids)])
        totals = np.zeros((nfold, coverage.shape[1]))
        nums = np.zeros(nfold)
        for idx in np.argsort(-coverage.sum(1)):
            score = totals @ coverage[idx] + rng.uniform(0, 1e-6, nfold)
            score[nums >= np.ceil(len(vids) / nfold)] = 1e6
            fold = int(score.argmin())
            result[vids[idx]] = fold
            totals[fold] += coverage[idx]
            nums[fold] += 1
    return result


def main():
    CACHE.mkdir(exist_ok=False)
    df = pd.read_csv(DATA / "train.csv")
    df = df.loc[~df.lab_id.str.startswith(("CalMS21", "CRIM13", "MABe22")) & df.behaviors_labeled.notna()]
    rows = [
        r
        for _, r in df.iterrows()
        if (DATA / "train_annotation" / r.lab_id / f"{r.video_id}.parquet").is_file()
    ]
    if not rows:
        raise ValueError("No labeled videos. Check data/train_annotation/<lab_id>/<video_id>.parquet")
    if len({int(r.video_id) for r in rows}) != len(rows):
        raise ValueError("Duplicate video IDs would overwrite training data")
    actions = sorted({z for row in rows for act in triples(row).values() for z in act})
    labs = sorted(set(r.lab_id for r in rows))
    print(len(rows), "videos", len(labs), "labs", len(actions), "actions", actions)
    truth = {int(r.video_id): annotated(r) for r in rows}
    pd.DataFrame(
        [t for ts in truth.values() for t in ts],
        columns=["video_id", "agent_id", "target_id", "action", "start_frame", "stop_frame"],
    ).to_csv(CACHE / "truth.csv", index=False)
    print("annotations", sum(map(len, truth.values())))
    work = [(row, actions, truth[int(row.video_id)]) for row in rows]
    work.sort(key=lambda z: -z[0].video_duration_sec * len(triples(z[0])))
    now = time.time()
    entries = []
    workers = int(os.getenv("JOBS", min(12, os.cpu_count() or 1)))
    if workers == 1:
        for batch in map(process, work):
            entries.extend(batch)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for no, batch in enumerate(pool.map(process, work)):
                entries.extend(batch)
                if no % 30 == 0:
                    print(no, round(time.time() - now, 1), "s", len(entries), "pairs")
    partitions = folds(entries, 4)
    for e in entries:
        e["fold"] = partitions[e["video"]]
    assert len({e["dim"] for e in entries}) == 1
    print(
        "Total",
        len(entries),
        sum(e["n"] for e in entries),
        "input",
        entries[0]["dim"],
        Counter(partitions.values()),
    )
    pd.DataFrame([(v, f) for v, f in partitions.items()], columns=["video_id", "fold"]).to_csv(
        CACHE / "folds.csv", index=False
    )
    (CACHE / "index.json").write_text(json.dumps(dict(actions=actions, labs=labs, entries=entries, hz=HZ)))
    print("READY")


if __name__ == "__main__":
    main()
