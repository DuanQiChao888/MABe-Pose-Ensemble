"""Train one video-grouped fold. Each worker uses one GPU and distinct output files."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import PoseNet, sequence_logits

CACHE = Path("features")
OUT = Path("artifacts")


def array(entry, kind):
    return np.load(CACHE / (entry["name"] + "_" + kind + ".npy"), mmap_mode="r")


def load_fold(items, n_labels, labs, device):
    # Only training videos are used for feature statistics and the sampler.
    lengths = np.array([e["n"] for e in items])
    n = int(lengths.sum())
    width = items[0]["dim"]
    X = torch.empty((n, width), device=device, dtype=torch.float16)
    Y = torch.empty((n, n_labels), device=device, dtype=torch.uint8)
    masks = np.zeros((len(items), n_labels), dtype=np.float32)
    labidx = np.array([labs.index(e["lab"]) for e in items])
    stats = []
    idx = []
    starts = []
    ends = []
    histogram = []
    center = []
    p = 0
    for a, e in enumerate(items):
        x = array(e, "x")
        y = array(e, "y")
        q = p + len(x)
        X[p:q].copy_(torch.from_numpy(x.copy()))
        Y[p:q].copy_(torch.from_numpy(y.copy()))
        stats.append(x[::79].astype("float32"))
        masks[a, e["active"]] = 1
        sample = np.arange(0, len(x), 96)
        counts = np.add.reduceat(y, sample, axis=0, dtype="float32")
        histogram.append(counts)
        center.extend((np.minimum(sample + 48, len(x) - 1) + p).tolist())
        idx.extend([a] * len(sample))
        starts.append(p)
        ends.append(q - 1)
        p = q
    stats = np.concatenate(stats)
    avg = stats.mean(0)
    std = np.maximum(stats.std(0), 0.06)
    lab_counts = np.bincount(labidx, weights=lengths, minlength=len(labs))
    action_sum = np.zeros((len(labs), n_labels), dtype=np.float64)
    np.add.at(action_sum, labidx, np.array([e["count"] for e in items]))
    histogram = np.vstack(histogram)
    item_labs = labidx[idx]
    bg = 1 / (lab_counts[item_labs] + 1) ** 0.72
    pos = (np.minimum(histogram / 10, 1) / (action_sum[item_labs] + 250) ** 0.65).sum(1)
    weights = 0.38 * bg / bg.sum() + 0.62 * pos / max(pos.sum(), 1e-10)
    probs = weights / weights.sum()
    aux = [avg, std, np.array(center), np.array(idx), np.array(starts), np.array(ends), masks, labidx]
    return X, Y, probs, [torch.as_tensor(a, device=device) for a in aux]


def standardize(x, mean, std):
    return ((x.float() - mean) / std).clamp_(-6, 6)


def run(fold, steps, width, batch, seed, recurrent, device="cuda", output=OUT):
    output = Path(output)
    output.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed + fold)
    np.random.seed(seed + fold)
    if device == "cuda":
        if hasattr(torch.backends, "fp32_precision") and hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cudnn.conv.fp32_precision = "tf32"
            torch.backends.cuda.matmul.fp32_precision = "tf32"
        else:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
    data = json.loads((CACHE / "index.json").read_text())
    train = [e for e in data["entries"] if e["fold"] != fold]
    validation = [e for e in data["entries"] if e["fold"] == fold]
    if {e["video"] for e in train} & {e["video"] for e in validation}:
        raise ValueError("video leakage")
    labs = data["labs"]
    actions = data["actions"]
    device = torch.device("cuda:0" if device == "cuda" else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full training. Use --device cpu only for small tests.")
    mixed = use_cuda and torch.cuda.is_bf16_supported()
    n_labels = len(actions)
    t = time.time()
    print(
        "fold",
        fold,
        "train",
        len(train),
        "val",
        len(validation),
        "device",
        torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "bfloat16",
        mixed,
    )
    X, Y, probs, meta = load_fold(train, n_labels, labs, device)
    avg, std, center, idx, starts, ends, masks, labidx = meta
    model = PoseNet(X.shape[1], len(labs), n_labels, width, recurrent).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015, fused=use_cuda)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.003,
        epochs=1,
        steps_per_epoch=steps,
        pct_start=0.09,
        div_factor=12.0,
        final_div_factor=15.0,
    )
    # Sample 17-second windows, balancing labs and rare positive events.
    pick = torch.tensor(np.random.choice(len(probs), size=(steps, batch), p=probs), device=device)
    rel = torch.arange(-128, 128, device=device)
    losses = []
    print(
        "prepared", X.shape, torch.cuda.memory_allocated() / 1e9, "GB", round(time.time() - t, 1), "seconds"
    )
    torch.backends.cudnn.benchmark = True
    for s in range(steps):
        model.train()
        choice = pick[s]
        entry = idx[choice]
        times = center[choice, None] + rel + torch.randint(-42, 43, (batch, 1), device=device)
        valid = (times >= starts[entry, None]) & (times <= ends[entry, None])
        times = times.maximum(starts[entry, None]).minimum(ends[entry, None])
        x = standardize(X.index_select(0, times.flatten()).view(batch, len(rel), -1), avg, std)
        y = Y.index_select(0, times.flatten()).view(batch, len(rel), -1).float()
        mask = masks[entry, None, :] * valid[:, :, None]
        x = x + torch.randn_like(x) * 0.025
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
            logits = model(x, labidx[entry])
            loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            loss = (loss * mask * (1 + 2.5 * y)).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
        if (s + 1) % 200 == 0 or s in (0, 19, 99, steps - 1):
            value = float(torch.stack(losses).mean())
            if not np.isfinite(value):
                raise RuntimeError("Non-finite training loss")
            print(f"step {s+1}/{steps}, loss {value:.6f}, elapsed {time.time()-t:.1f}s")
            losses = []
        if s + 1 in (steps // 2, steps):
            checkpoint = {
                "state": model.state_dict(),
                "mean": avg,
                "std": std,
                "width": width,
                "steps": s + 1,
                "fold": fold,
                "labs": labs,
                "actions": actions,
                "dim": X.shape[1],
                "hz": data["hz"],
                "recurrent": recurrent,
                "planned_steps": steps,
            }
            torch.save(checkpoint, output / f"fold{fold}.tmp")
            os.replace(output / f"fold{fold}.tmp", output / f"fold{fold}.pt")
    torch.backends.cudnn.benchmark = False
    del X, Y
    model.eval()
    out = output / f"val{fold}"
    out.mkdir(exist_ok=True)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
        for e in validation:
            x = torch.as_tensor(array(e, "x").copy(), device=device)
            x = standardize(x, avg, std)
            logits = sequence_logits(model, x, labs.index(e["lab"]))
            predictions = logits[:, e["active"]].float().sigmoid().cpu().numpy()
            if not np.isfinite(predictions).all():
                raise ValueError(e["name"])
            np.save(out / (e["name"] + ".npy"), predictions.astype("float16"))
    print("COMPLETE", fold, "seconds", round(time.time() - t, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda", help="CPU is intended for small smoke tests"
    )
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--width", type=int, default=80)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--recurrent", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = vars(parser.parse_args())
    run(**args)
