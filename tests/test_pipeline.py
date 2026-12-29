"""CPU smoke test using only generated tracks. No competition files or CUDA required."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import build_notebook
import combine
import evaluate
import export
import inference
import prepare
import train
import verify_notebook
from decode import decode
from model import PoseNet


class DenseActionNet(PoseNet):
    """Use a positive initial logit for toy clips where every frame is labeled.

    This makes the pipeline test independent of convergence after just two steps.
    Actual training keeps the default sparse-action prior.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        torch.nn.init.constant_(self.output[-1].bias, 2.5)


def make_data():
    """Write four training clips and a separate inference clip with a single action."""
    meta = []
    for video in range(5):
        split = "train" if video < 4 else "test"
        base = Path("data") / (split + "_tracking") / "lab"
        base.mkdir(parents=True, exist_ok=True)
        # Nonzero frame origin and nonconsecutive mouse IDs test alignment.
        rows = [
            (frame, mouse, part, frame / 3 + mouse + dx, 2 * mouse)
            for frame in range(100, 340)
            for mouse in (1, 3)
            for part, dx in [("nose", 2), ("tail_base", 0)]
        ]
        pd.DataFrame(rows, columns=["video_frame", "mouse_id", "bodypart", "x", "y"]).to_parquet(
            base / f"{video}.parquet", index=False
        )
        if split == "train":
            annotations = Path("data/train_annotation/lab")
            annotations.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [dict(agent_id=1, target_id=3, action="follow", start_frame=100, stop_frame=340)]
            ).to_parquet(annotations / f"{video}.parquet", index=False)
        meta.append(
            dict(
                video_id=video,
                lab_id="lab",
                frames_per_second=30,
                video_duration_sec=8,
                pix_per_cm_approx=4,
                behaviors_labeled=json.dumps(["mouse1,mouse3,follow"]),
            )
        )
    pd.DataFrame(meta[:4]).to_csv("data/train.csv", index=False)
    pd.DataFrame(meta[4:]).to_csv("data/test.csv", index=False)


class PipelineTests(unittest.TestCase):
    def test_exclusive_decoding(self):
        scores = np.array([[0.98, 0.1], [0.9, 0.1], [0.2, 0.9], [0.05, 0.87], [0.01, 0.99]])
        events = list(
            decode(1, "mouse1", "mouse3", ["walk", "follow"], [1, 3, 5, 7, 9, 11], scores, [0.6, 0.6])
        )
        self.assertEqual(
            events, [[1, "mouse1", "mouse3", "walk", 1, 5], [1, "mouse1", "mouse3", "follow", 5, 11]]
        )

    @patch("train.PoseNet", DenseActionNet)
    def test_synthetic_pipeline(self):
        previous = Path.cwd()
        with (
            tempfile.TemporaryDirectory() as work,
            patch.dict(os.environ, {"JOBS": "1"}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                os.chdir(work)
                make_data()
                prepare.main()
                info = json.loads(Path("features/index.json").read_text())
                self.assertEqual({e["fold"] for e in info["entries"]}, set(range(4)))
                self.assertEqual({e["dim"] for e in info["entries"]}, {158})
                for folder, recurrent in [("artifacts", False), ("recurrent", True)]:
                    for fold in range(4):
                        train.run(
                            fold,
                            steps=2,
                            width=8,
                            batch=2,
                            seed=2025,
                            recurrent=recurrent,
                            device="cpu",
                            output=folder,
                        )
                combine.main()
                evaluate.main("ensemble")
                export.export("ensemble")
                spec = json.loads(Path("submissions/bundle.json").read_text())
                self.assertEqual(len(spec["networks"]), 8)
                frame = inference.submit("data", spec, "submissions/submission.csv")
                self.assertEqual(set(frame.video_id), {4})
                self.assertEqual(set(frame.action), {"follow"})
                self.assertTrue((frame.start_frame >= 100).all() and (frame.stop_frame <= 340).all())
                build_notebook.main()
                verify_notebook.main()
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
