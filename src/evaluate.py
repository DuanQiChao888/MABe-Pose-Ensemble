"""Video-disjoint OOF estimates and regularized lab-by-action calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from decode import decode, smooth, to_csv_frame
from mabe_metric import evaluate_details, validate_submission


def boundaries(e, hz):
    times = e["start"] + np.arange(e["n"], dtype=np.float64) * e["fps"] / hz
    return np.r_[e["start"], np.ceil((times[1:] + times[:-1]) / 2).astype("int64"), e["end"]]


def estimate(histogram):
    # Coarse grid with shrinkage for lab/action combinations with few positives.
    total = histogram[..., 1].sum(-1)
    cumulative = histogram[..., ::-1, :].cumsum(-2)[..., ::-1, :]
    f1 = 2 * cumulative[..., 1] / np.maximum(total[..., None] + cumulative[..., 0], 1)
    grid = np.arange(10, 96, 2)
    best = grid[np.argmax(f1[..., grid] - 0.18 * ((grid - 60) / 100) ** 2, axis=-1)] / 100.0
    strength = total / (total + 500)
    # A laboratory can list a category in metadata yet provide no positive examples.
    # Suppress only when the calibration partition has no positive labels for that class.
    return np.where(total > 0, 0.6 + (best - 0.6) * strength, 2.0)


def main(source):
    root = Path(source)
    meta = pd.read_csv("data/train.csv")
    truth = pd.read_csv("features/truth.csv")
    info = json.loads(Path("features/index.json").read_text())
    entries = info["entries"]
    labs = info["labs"]
    actions = info["actions"]
    hist = np.zeros((4, len(labs), len(actions), 101, 2))
    cache = []
    for e in entries:
        y = np.load("features/" + e["name"] + "_y.npy", mmap_mode="r")
        p = smooth(np.load(root / f"val{e['fold']}" / (e["name"] + ".npy")))
        assert p.shape == (e["n"], len(e["active"]))
        f = e["fold"]
        l = labs.index(e["lab"])
        cache.append((e, p))
        for k, j in enumerate(e["active"]):
            bins = np.minimum(100, (p[:, k] * 100).astype(np.int32))
            hist[f, l, j, :, 0] += np.bincount(bins, minlength=101)
            hist[f, l, j, :, 1] += np.bincount(bins, weights=y[:, j], minlength=101)
        del y
    cross = np.array([estimate(hist.sum(0) - hist[i]) for i in range(4)])
    final = estimate(hist.sum(0))
    (root / "thresholds.json").write_text(json.dumps(final.tolist()))
    for mode, t in [
        ("fixed", np.full_like(cross, 0.60)),
        ("supported", np.where(cross > 1, 2.0, 0.60)),
        ("cross", cross),
        ("fitted", np.stack([final] * 4)),
    ]:
        events = []
        for e, p in cache:
            th = t[e["fold"], labs.index(e["lab"]), e["active"]]
            events.extend(
                decode(
                    e["video"],
                    e["i"],
                    e["j"],
                    [actions[j] for j in e["active"]],
                    boundaries(e, info["hz"]),
                    p,
                    th,
                )
            )
        sub = to_csv_frame(events)
        validate_submission(meta, sub)
        details = evaluate_details(meta, truth, sub)
        print(mode, len(sub), details["score"], {k: round(v, 3) for k, v in details["by_lab"].items()})
        sub.to_csv(root / ("oof_" + mode + ".csv"), index=False)
        (root / ("metrics_" + mode + ".json")).write_text(json.dumps(details, indent=2))
        pd.DataFrame(details["by_action"]).to_csv(root / ("per_action_" + mode + ".csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="artifacts")
    main(ap.parse_args().source)
