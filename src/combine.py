"""Average out-of-fold predictions for the same held-out streams."""

import json
from pathlib import Path

import numpy as np


def main():
    entries = json.loads(Path("features/index.json").read_text())["entries"]
    for entry in entries:
        path = Path(f"val{entry['fold']}") / (entry["name"] + ".npy")
        a, b = [np.load(Path(folder) / path) for folder in ("artifacts", "recurrent")]
        expected = (entry["n"], len(entry["active"]))
        if a.shape != expected or b.shape != expected:
            raise ValueError(f"Mismatched probabilities for {path}")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Non-finite probabilities for {path}")
        dest = Path("ensemble") / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, ((a.astype("float32") + b) / 2).astype("float16"))
    print("Ensembled", len(entries), "streams")


if __name__ == "__main__":
    main()
