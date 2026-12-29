"""Offline inference. Expects the four competition files/directories through the standard input mount."""

import base64
import gc
import hashlib
import io
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from decode import decode, smooth, to_csv_frame
from features import HZ, InvalidTracking, streams, triples
from mabe_metric import validate_submission
from model import PoseNet, sequence_logits


def unpack(spec, device):
    if spec["hz"] != HZ:
        raise ValueError("Sampling rate mismatch")
    result = []
    for entry in spec["networks"]:
        blob = base64.b64decode(entry["arrays"])
        if hashlib.sha256(blob).hexdigest() != entry["digest"]:
            raise ValueError("Corrupt array archive")
        net = PoseNet(
            spec["dim"], len(spec["labs"]), len(spec["actions"]), entry["width"], entry["recurrent"]
        )
        state = net.state_dict()
        with np.load(io.BytesIO(zlib.decompress(blob)), allow_pickle=False) as src:
            for k in state:
                if not k.endswith("num_batches_tracked"):
                    state[k] = torch.from_numpy(src[k].astype("float32"))
            mean = torch.from_numpy(src["mean"]).to(device)
            std = torch.from_numpy(src["std"]).to(device)
        net.load_state_dict(state)
        result.append((net.eval().to(device), mean, std))
    return result


def usable_streams(row, source):
    try:
        yield from streams(row, source)
    except InvalidTracking as problem:
        print("Skipped video", row.video_id, problem)


@torch.inference_mode()
def predict(metadata, tracking, spec, device="cpu", progress=True):
    models = unpack(spec, device)
    thresholds = np.asarray(spec["thresholds"])
    actions = spec["actions"]
    labs = spec["labs"]
    events = []
    for num, (_, row) in enumerate(metadata.iterrows(), 1):
        video = int(row.video_id)
        source = Path(tracking) / str(row.lab_id) / (str(video) + ".parquet")
        if not source.is_file():
            raise FileNotFoundError(source)
        if row.lab_id in labs:
            lab = labs.index(row.lab_id)
            cutoffs = thresholds[lab]
        else:
            # For unseen labs use the closest annotation vocabulary and neutral thresholds.
            active = {a for group in triples(row).values() for a in group}
            available = [{actions[i] for i in np.flatnonzero(t <= 1)} for t in thresholds]
            lab = int(np.argmax([len(a & active) / max(1, len(a | active)) for a in available]))
            cutoffs = np.full(len(actions), 0.60)
            print("Unseen lab, using closest vocabulary for video", video)
        for agent, target, allowed, step, edges, raw in usable_streams(row, source):
            names = [a for a in allowed if a in actions and cutoffs[actions.index(a)] <= 1]
            if not names:
                continue
            ids = [actions.index(a) for a in names]
            x = torch.from_numpy(raw).to(device=device, dtype=torch.float32)
            if x.shape[1] != spec["dim"]:
                raise ValueError("Feature count mismatch")
            preds = []
            for net, mean, std in models:
                z = ((x - mean) / std).clamp_(-6.0, 6.0)
                logits = sequence_logits(net, z, lab)
                preds.append(logits[:, ids].sigmoid().cpu().numpy())
            probs = smooth(np.mean(preds, axis=0))
            if not np.isfinite(probs).all():
                raise ValueError("Invalid scores")
            events.extend(decode(video, agent, target, names, edges, probs, cutoffs[ids]))
            del x, z, logits, preds, raw
        if progress and (num % 10 == 0 or num == len(metadata)):
            print(f"{num}/{len(metadata)} videos, {len(events)} detected events", flush=True)
        if num % 10 == 0:
            gc.collect()
    frame = to_csv_frame(events)
    validate_submission(metadata, frame)
    return frame


def submit(root, spec, output):
    torch.set_num_threads(3)
    data = Path(root)
    meta = pd.read_csv(data / "test.csv")
    frame = predict(meta, data / "test_tracking", spec)
    frame.to_csv(output, index=False)
    print("Saved", output, "for", len(meta), "input videos")
    return frame


if __name__ == "__main__":
    submit("data", json.loads(Path("submissions/bundle.json").read_text()), "submissions/submission.csv")
