"""Pose features shared between training and offline Kaggle inference."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

HZ = 15
PARTS = [
    "nose",
    "ear_left",
    "ear_right",
    "head",
    "neck",
    "body_center",
    "tail_base",
    "hip_left",
    "hip_right",
    "lateral_left",
    "lateral_right",
    "tail_tip",
]


def triples(row):
    raw = json.loads(row.behaviors_labeled) if isinstance(row.behaviors_labeled, str) else []
    allowed = defaultdict(set)
    for entry in raw:
        t = entry.split(",")
        if (
            len(t) == 3
            and t[0].startswith("mouse")
            and (t[1] == "self" or t[1].startswith("mouse"))
            and "'" not in entry
        ):
            allowed[t[0], t[1]].add(t[2])
    return {k: sorted(v) for k, v in sorted(allowed.items())}


def norm(a):
    return np.sqrt((a * a).sum(-1) + 1e-6)


def dot(a, b):
    return (a * b).sum(-1)


def unit(a):
    return a / np.maximum(norm(a)[:, None], 0.05)


def shift(x, n):
    # Sample x[t+n], extending the first and last frames.
    n = min(max(n, 1 - len(x)), len(x) - 1)
    if not n:
        return x
    y = np.empty_like(x)
    if n > 0:
        y[:-n] = x[n:]
        y[-n:] = x[-1]
    else:
        y[-n:] = x[:n]
        y[:-n] = x[0]
    return y


def difference(x, n):
    return shift(x, n) - shift(x, -n)


class InvalidTracking(ValueError):
    """A video lacks usable pose data or time / space calibration."""


def poses(row, path):
    """Handle non-consecutive mouse IDs, sparse frames, and lab-specific keypoints."""
    tr = pd.read_parquet(path, columns=["video_frame", "mouse_id", "bodypart", "x", "y"])
    if tr.empty:
        raise InvalidTracking("empty pose file")
    if tr.video_frame.isna().any() or tr.mouse_id.isna().any():
        tr = tr.dropna(subset=["video_frame", "mouse_id"])
    if tr.empty:
        raise InvalidTracking("no identified mouse frames")
    frames = tr.video_frame.to_numpy(dtype=np.int64)
    start, end = int(frames.min()), int(frames.max()) + 1
    fps = float(row.frames_per_second)
    if not np.isfinite(fps) or fps <= 0:
        duration = float(row.video_duration_sec)
        if not np.isfinite(duration) or duration <= 0:
            raise InvalidTracking("unknown frame rate")
        fps = (end - start) / duration
    times = np.arange(start, end, fps / HZ, dtype=np.float64)
    step = np.minimum(np.rint(times).astype("int64"), end - 1)
    # Round each prediction boundary to the original video frame grid.
    edges = np.r_[start, np.ceil((times[1:] + times[:-1]) / 2).astype("int64"), end]
    scale = float(row.pix_per_cm_approx)
    if not np.isfinite(scale) or scale <= 0:
        sizes = [(row.video_width_pix, row.arena_width_cm), (row.video_height_pix, row.arena_height_cm)]
        ratios = [
            float(p) / float(c) for p, c in sizes if np.isfinite(p) and np.isfinite(c) and min(p, c) > 0
        ]
        if not ratios:
            raise InvalidTracking("unknown pixel scale")
        scale = float(np.median(ratios))
    index = pd.Categorical(tr.bodypart, categories=PARTS).codes
    coords = tr[["x", "y"]].to_numpy(dtype=np.float32) / scale
    ids = tr.mouse_id.to_numpy()
    keep = (index >= 0) & np.isfinite(coords).all(1)
    result = {}
    for mid in sorted(np.unique(ids)):
        ok = (ids == mid) & keep
        if not ok.any():
            continue
        pts = {}
        for i, k in enumerate(PARTS):
            sel = ok & (index == i)
            if not sel.any():
                continue
            f = frames[sel]
            xy = coords[sel]
            if np.any(f[1:] < f[:-1]):
                perm = np.argsort(f)
                f = f[perm]
                xy = xy[perm]
            pts[k] = np.stack([np.interp(times, f, c) for c in xy.T], 1).astype("float32")
        fallback = sum(pts.values()) / len(pts)
        tail = pts.get("tail_base", fallback)
        ear = (
            (pts["ear_left"] + pts["ear_right"]) / 2
            if "ear_left" in pts and "ear_right" in pts
            else pts.get("head", pts.get("nose", fallback))
        )
        nose = pts.get("nose", pts.get("head", ear + 0.23 * (ear - tail)))
        neck = pts.get("neck", 0.75 * ear + 0.25 * tail)
        center = pts.get("body_center", (ear + tail) / 2)
        hip = (
            (pts["hip_left"] + pts["hip_right"]) / 2
            if "hip_left" in pts and "hip_right" in pts
            else 0.5 * (center + tail)
        )
        axis = unit(ear - tail)
        head = unit(nose - ear) if "nose" in pts and "ear_left" in pts else axis
        extras = []
        for left, right in [
            ("ear_left", "ear_right"),
            ("hip_left", "hip_right"),
            ("lateral_left", "lateral_right"),
        ]:
            extras.append(
                norm(pts[left] - pts[right])
                if left in pts and right in pts
                else np.zeros(len(step), np.float32)
            )
        extras.append(norm(pts.get("tail_tip", tail) - tail))
        result["mouse" + str(int(mid))] = (nose, ear, neck, center, hip, tail, axis, head, extras)
    if not result:
        raise InvalidTracking("no valid body parts")
    return result, step, edges


def feature_matrix(a, b, row, is_self, near):
    n, e, k, c, h, t, u, v, extras = a
    m, f, l, d, g, r, w, z, extras_b = b
    features = []

    def add(*xs):
        features.extend(xs)

    dist = norm(d - c)
    link = unit(d - c)
    add(np.full(len(c), float(is_self), dtype=np.float32), near, dist, np.log1p(dist))
    add(dot(u, link), dot(-w, link), dot(v, link), dot(-z, link), dot(u, w), dot(v, z))
    add(dot(unit(d - n), v), dot(unit(c - m), z), dot(unit(r - n), v), dot(unit(t - m), z))
    for p in (n, e, k, c, h, t):
        for q in (m, f, l, d, g, r):
            add(norm(p - q))
    add(np.minimum.reduce([norm(n - q) for q in [m, f, l, d, g, r]]))
    for p, q, o, x, y, s, axis, head, extra in (a, b):
        add(
            norm(p - s),
            norm(q - s),
            norm(p - q),
            norm(o - s),
            norm(o - x),
            norm(y - x),
            norm(s - x),
            norm(x - p),
            dot(axis, head),
            dot(unit(p - x), unit(x - s)),
            *extra,
        )
        # Distance to the observed arena boundary; use robust within-video extrema.
        lo, hi = np.percentile(x, [1, 99], axis=0).astype("float32")
        add(np.minimum(x - lo, hi - x).min(1), norm(x - (lo + hi) / 2))
        for win in (1, 4, 12):
            vel = difference(x, win) * (HZ / (2 * win))
            add(
                norm(vel),
                dot(vel, axis),
                norm(difference(p, win)) * (HZ / (2 * win)),
                norm(difference(s, win)) * (HZ / (2 * win)),
                dot(shift(axis, -win), shift(axis, win)),
            )
        add(norm(difference(p - s, 2)), norm(difference(p - x, 1)), norm(difference(head, 2)))
    for win in (1, 4, 12):
        va = difference(c, win) * (HZ / (2 * win))
        vb = difference(d, win) * (HZ / (2 * win))
        add(
            dot(unit(va), unit(vb)),
            dot(va, link),
            dot(-vb, link),
            norm(va - vb),
            difference(dist, win) * HZ / (2 * win),
        )
    for x in [dist, norm(n - r), norm(n - m), norm(n - d), norm(difference(c, 1)) * 7.5, norm(n - t)]:
        for win in [7, 31]:
            avg = uniform_filter1d(x, win, mode="nearest")
            add(avg, np.sqrt(np.maximum(0, uniform_filter1d(x * x, win, mode="nearest") - avg * avg)))
    raw = np.array(features, dtype="float32").T
    # Compress large motion errors before fitting fold-specific standardization.
    return (np.sign(raw) * np.log1p(np.abs(raw))).astype("float16")


def streams(row, path):
    tracks, step, edges = poses(row, path)
    for agent in tracks:
        others = [k for k in tracks if k != agent]
        a = tracks[agent]
        if others:
            distances = np.stack([norm(a[3] - tracks[b][3]) for b in others], axis=1)
            near = distances.min(1)
        else:
            near = np.zeros(len(step), dtype="float32")
        for (i, j), acts in triples(row).items():
            if i != agent:
                continue
            if j == "self":
                if len(others) > 1:
                    sel = distances.argmin(1)
                    b = tuple(
                        np.stack([tracks[m][s] for m in others], 1)[np.arange(len(sel)), sel]
                        for s in range(8)
                    )
                    b = b + (
                        [
                            np.stack([tracks[m][8][s] for m in others], 1)[np.arange(len(sel)), sel]
                            for s in range(4)
                        ],
                    )
                else:
                    b = tracks[others[0]] if others else a
            elif j in tracks:
                b = tracks[j]
            else:
                continue
            yield i, j, acts, step, edges, feature_matrix(a, b, row, j == "self", near)
