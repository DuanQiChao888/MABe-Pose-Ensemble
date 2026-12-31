<picture><img src="docs/cover.svg" width="100%" alt="MABe 2025 · Mouse social behavior recognition"></picture>

<p align="center">
  <a href="https://www.kaggle.com/competitions/MABe-mouse-behavior-detection"><picture><img src="docs/compass.svg" alt="" width="24" align="absmiddle"></picture> <strong>Kaggle</strong></a> &#160; &#160; <a href="README.zh-CN.md"><picture><img src="docs/book.svg" alt="" width="24" align="absmiddle"></picture> <strong>中文说明</strong></a> &#160; &#160; <a href="examples/events.csv"><picture><img src="docs/chest.svg" alt="" width="24" align="absmiddle"></picture> <strong>Example</strong></a>
</p>

**Mouse social behavior recognition** · Two temporal networks turn tracked keypoints into events with an actor, a target and a frame interval.

<picture><img src="docs/achievements.svg" width="100%" alt="Kaggle late submission · Public 0.55008, private 0.52541"></picture>

The eight networks combine a dilated TCN and a recurrent variant across four folds. The Kaggle scores above come from a late submission, which carries no official rank or medal.

### When can two actions overlap?

![Timeline of four synthetic events. At frame 20 the first mouse switches from sniffing to chasing.](docs/events.svg)

**Each tile represents one frame.** In the [synthetic CSV](examples/events.csv), mouse 1 sniffs mouse 2 during frames 4–19, then starts chasing at frame 20. Both intervals share an endpoint because the stop frame is exclusive. Mouse 2 can sniff mouse 1 at the same time. Reversing the direction creates a different ordered pair.

### Verify the example

Use Python 3.10 or later from the repository root. These checks need no competition data, GPU, or external packages.

```bash
python src/verify_submission.py examples/events.csv
python -m unittest discover -s tests -p "test_submission.py"
```

The [validator](src/verify_submission.py) checks seven columns, consecutive row IDs starting at zero, valid frame bounds and non-overlapping intervals per video and ordered pair. Pass another CSV to inspect your own export. Checking allowed actions and calculating F1 require additional data.

### Local validation

The ensemble reached **0.54144 out-of-fold F1** after calibration. Its largest gain came from masking actions with no positive examples in the training folds for a given lab.

<details>
<summary><strong>Compare all three models and review the evaluation limits</strong></summary>

Kaggle reported **0.55008 public** and **0.52541 private** on the late submission. The table below uses local validation videos.

| Model | Threshold 0.60 | With support mask | Cross-calibrated |
| --- | ---: | ---: | ---: |
| Dilated TCN | 0.47605 | 0.52016 | 0.53291 |
| TCN + bidirectional GRU | 0.48161 | 0.52168 | 0.53356 |
| Equal-weight ensemble | 0.49933 | 0.52993 | 0.54144 |

These are local out-of-fold F1 estimates from the original experiment. Each video belongs to one fold. The support mask excludes lab/action combinations with no positive labels in the training folds. Calibration for a held-out fold uses the other three folds' out-of-fold predictions. The models behind those predictions saw the held-out fold during training, so this estimate is **not nested cross-validation**. Model selection also used these results. The `fitted` output is an in-sample diagnostic. Video grouping does not guarantee independent animals across videos.

</details>

<details>
<summary><strong>Follow the pipeline from keypoints to frame intervals</strong></summary>

1. [Prepare streams](src/prepare.py) from 352 annotated videos across 15 labs. Exclude the CalMS21, CRIM13 and MABe22 auxiliary collections. Use 37,231 events spanning 34 actions. [Features](src/features.py) describe pose, orientation, velocity, distances and relative motion at 15 Hz.
2. [Train](src/train.py) two [temporal networks](src/model.py) per fold. Fit normalization on training videos and mask unlabelled actions. The TCN uses width 80 and 3,600 optimizer steps. The recurrent variant uses width 64 and 4,000 steps.
3. [Combine](src/combine.py) the two held-out predictions per video, [calibrate](src/evaluate.py) thresholds for each lab and action, and [decode](src/decode.py) half-open frame intervals. Predictions for one ordered pair cannot overlap. Concurrent events for different pairs are allowed.
4. [Export](src/export.py) numeric parameters for all eight networks. [Inference](src/inference.py) averages their probabilities and maps the resulting events back to the original frame rate.

</details>

### Training and inference

[Training source on Kaggle](https://www.kaggle.com/code/dqduan/mabe-pose-ensemble-training-source) · [Metric tests](tests/test_metric.py) · [Pipeline test](tests/test_pipeline.py)

<details>
<summary><strong>Train four folds on one to four GPUs</strong></summary>

Use Linux, Bash and Python 3.10+. Install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) appropriate for the machine, then run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests use synthetic cases, including a small CPU training and export round trip. For the full experiment, obtain the [competition files](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data) separately. Arrange them under the working directory as follows.

```text
data/
  train.csv
  test.csv
  train_tracking/<lab_id>/<video_id>.parquet
  train_annotation/<lab_id>/<video_id>.parquet
  test_tracking/<lab_id>/<video_id>.parquet
```

Run **one** of these commands in a fresh working directory containing `data/`. The launcher checks the GPUs and refuses to reuse existing run directories. Set `JOBS` to limit preprocessing concurrency.

```bash
JOBS=4 bash train_all.sh 0          # one GPU, four folds in sequence
JOBS=8 bash train_all.sh 0 1 2 3    # one fold per GPU
```

Two or three GPU IDs work as well. On repeat runs, use a new working directory and call the launcher by its absolute path. The original four-GPU run used RTX 3090 cards, Python 3.10, PyTorch 2.1.0a0, NumPy 1.22.2, pandas 1.5.3, SciPy 1.11.1 and PyArrow 11.0.0. The feature cache alone used about 5.8 GB. Library, device and numerical differences can affect scores.

### Outputs

| Generated locally | Purpose |
| --- | --- |
| `features/folds.csv` | Check the video split |
| `artifacts/` and `recurrent/` | Checkpoints, held-out predictions and metrics |
| `ensemble/metrics_cross.json` | Local score and lab breakdown |
| `ensemble/per_action_cross.csv` | Per-action counts and F1 |
| `submissions/bundle.json` | Private model parameters for inference |
| `submissions/submission.csv` | Predictions on the available example input |

</details>

<details>
<summary><strong>Build the offline inference notebook</strong></summary>

After training, build and test an inference notebook against your own bundle.

```bash
python src/verify_submission.py submissions/submission.csv
python src/build_notebook.py
python src/verify_notebook.py
```

The last command checks that the generated notebook matches the current sources and produces a byte-identical example CSV. Attach the competition input and exactly one matching `bundle.json` as a private dataset to `submissions/mabe.ipynb`. Run offline. Kaggle supplies the hidden test input during scoring. The example CSV alone cannot reproduce the hidden scores.

</details>

### Sources and license

This repository contains code, tests and a synthetic example. Obtain the competition data separately and keep trained weights, actual predictions and Kaggle credentials private.

- Jennifer J. Sun et al., [MABe Challenge 2025 data](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original training run used a [public mirror](https://www.kaggle.com/datasets/absentminded/mabe-dataset). The training and test metadata CSVs matched the official copies byte for byte. Individual Parquet files were not compared separately.
- The [local scorer](src/mabe_metric.py) follows the grouping and interval conventions of [MABe F Beta](https://www.kaggle.com/code/metric/mabe-f-beta). Kaggle computes the official scores.
- The [second-place write-up](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/writeups/2nd-place-solution) informed the temporal modelling and lab-specific calibration.

The source code is released under the [MIT License](LICENSE). Competition data and third-party dependencies retain their respective licenses.

---

Other Kaggle projects · [Ames Housing](https://github.com/DuanQiChao888/kaggle-house-price-forecast) · [CIFAR-10](https://github.com/DuanQiChao888/kaggle-CIFAR-10-Object-Recognition-in-Images)
