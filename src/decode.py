"""Convert smoothed probabilities to mutually exclusive actions for each ordered pair."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def smooth(probs):
    return gaussian_filter1d(probs.astype("float32"), sigma=1.15, axis=0, mode="nearest")


def decode(video, a, b, actions, edges, probs, thresholds):
    # Compare excess log-odds over action-specific decision thresholds.
    th = np.array(thresholds, dtype="float32").clip(0.01, 0.995)
    odds = probs * (1 - th) / (th * (1 - probs) + 1e-8)
    odds[:, np.asarray(thresholds) > 1] = 0
    winner = odds.argmax(1)
    winner[np.max(odds, axis=1) < 1] = -1
    cuts = np.r_[0, 1 + np.flatnonzero(winner[1:] != winner[:-1]), len(winner)]
    previous = None
    for s, e in zip(cuts[:-1], cuts[1:]):
        k = winner[s]
        if k < 0 or edges[e] <= edges[s]:
            continue
        if e - s < 2 and probs[s, k] < th[k] + 0.14:
            continue
        item = [int(video), a, b, actions[k], int(edges[s]), int(edges[e])]
        if previous is not None and previous[3] == item[3] and s - prev_stop <= 2:
            previous[-1] = item[-1]
        else:
            if previous is not None:
                yield previous
            previous = item
        prev_stop = e
    if previous is not None:
        yield previous


def to_csv_frame(events):
    out = pd.DataFrame(
        events, columns=["video_id", "agent_id", "target_id", "action", "start_frame", "stop_frame"]
    )
    out = out.sort_values(["video_id", "agent_id", "target_id", "start_frame"]).reset_index(drop=True)
    out.insert(0, "row_id", np.arange(len(out)))
    return out
