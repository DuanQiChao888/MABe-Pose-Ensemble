"""Export only numeric arrays and action names for an offline CPU notebook."""

import base64
import hashlib
import io
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch


def export(mode):
    dirs = ["artifacts", "recurrent"] if mode == "ensemble" else [mode]
    data = {
        "mode": mode,
        "thresholds": json.loads((Path(mode) / "thresholds.json").read_text()),
        "networks": [],
    }
    for d in dirs:
        for fold in range(4):
            f = Path(d) / f"fold{fold}.pt"
            ck = torch.load(f, map_location="cpu", weights_only=True)
            planned = ck.get("planned_steps", 4000 if ck.get("recurrent") else 3600)
            if ck["fold"] != fold or ck["steps"] != planned:
                raise ValueError(f"Unexpected fold or incomplete checkpoint: {f}")
            for key in ["actions", "labs", "dim", "hz"]:
                if key in data:
                    assert data[key] == ck[key]
                data[key] = ck[key]
            arrays = {"mean": ck["mean"].numpy(), "std": ck["std"].numpy()}
            arrays.update(
                {
                    k: t.numpy().astype("float16")
                    for k, t in ck["state"].items()
                    if not k.endswith("num_batches_tracked")
                }
            )
            assert all(np.isfinite(a).all() for a in arrays.values())
            raw = io.BytesIO()
            np.savez(raw, **arrays)
            blob = zlib.compress(raw.getvalue(), 6)
            data["networks"].append(
                dict(
                    width=ck["width"],
                    recurrent=ck.get("recurrent", False),
                    fold=fold,
                    digest=hashlib.sha256(blob).hexdigest(),
                    arrays=base64.b64encode(blob).decode(),
                )
            )
    Path("submissions").mkdir(exist_ok=True)
    Path("submissions/bundle.json").write_text(json.dumps(data, separators=(",", ":")))
    print(mode, len(data["networks"]), "models", Path("submissions/bundle.json").stat().st_size, "bytes")


if __name__ == "__main__":
    export(sys.argv[1])
