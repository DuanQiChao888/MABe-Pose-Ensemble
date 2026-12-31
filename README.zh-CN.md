<picture><img src="docs/cover.svg" width="100%" alt="MABe 2025 · 小鼠社会行为识别"></picture>

<p align="center">
  <a href="https://www.kaggle.com/competitions/MABe-mouse-behavior-detection"><picture><img src="docs/compass.svg" alt="" width="24" align="absmiddle"></picture> <strong>比赛</strong></a> &#160; &#160; <a href="README.md"><picture><img src="docs/book.svg" alt="" width="24" align="absmiddle"></picture> <strong>English</strong></a> &#160; &#160; <a href="examples/events.csv"><picture><img src="docs/chest.svg" alt="" width="24" align="absmiddle"></picture> <strong>事件样例</strong></a>
</p>

**小鼠社会行为识别**　从关键点轨迹判断哪只小鼠对谁做了什么，以及动作从哪一帧开始、到哪一帧结束。

<picture><img src="docs/achievements.svg" width="100%" alt="赛后提交 · 公开榜 0.55008，私榜 0.52541"></picture>

两个时序网络各训练四折，推理时平均八组预测。以上成绩来自 Kaggle 赛后提交，不计入正式排名或奖牌。

### 两个动作什么时候可以同时发生？

![同一视频的三条时间线。第一只小鼠在第 20 帧从嗅探切换为追逐，反向的嗅探可以同时发生。](docs/events.svg)

**一格代表一帧。** 在[合成样例](examples/events.csv)中，1 号小鼠从第 4 帧到第 19 帧嗅探 2 号，第 20 帧开始追逐。区间左闭右开，所以相邻动作可以共享边界。2 号对 1 号的嗅探方向相反，可以与前两个动作同时发生。

### 核验样例

只需 Python 3.10 及以上版本，在仓库根目录运行以下命令。无需联网、下载数据或安装 PyTorch。

```bash
python src/verify_submission.py examples/events.csv
python -m unittest discover -s tests -p "test_submission.py"
```

[校验脚本](src/verify_submission.py)检查七列表头、从零开始连续的行号、帧边界和同一视频内同一有序鼠对的动作重叠。把路径换成自己的 CSV 即可复查导出文件。判断动作是否在标注范围内、计算 F1 还需要相应数据。

### 本地验证

两组模型等权融合后，按实验室和动作校准得到 **0.54144** 的折外 F1。最大的提升来自剔除该实验室训练折中没有正例的动作。

<details>
<summary><strong>对比三种模型与校准效果</strong></summary>

赛后提交的公开榜分数为 **0.55008**，私榜分数为 **0.52541**。下表使用本地视频分组验证结果。

| 模型 | 阈值 0.60 | 加入训练折正例掩码 | 交叉校准 |
| --- | ---: | ---: | ---: |
| 时序卷积网络 | 0.47605 | 0.52016 | 0.53291 |
| 时序卷积网络与双向 GRU | 0.48161 | 0.52168 | 0.53356 |
| 两组概率等权平均 | 0.49933 | 0.52993 | 0.54144 |

四折按整段视频划分，各有 89、88、89、86 段。每折用其他三折的折外预测估计各实验室、各动作的阈值，稀有动作的阈值向 0.60 收缩。其他三折的模型训练用过该验证折，所以交叉校准结果不具备严格嵌套验证的独立性。划分也没有排除不同视频出现同一只小鼠的可能。程序生成的 fitted 结果只适合诊断。

</details>

<details>
<summary><strong>从关键点轨迹到动作区间</strong></summary>

1. [准备数据](src/prepare.py)。按视频划分四折，保留 15 个实验室的 352 段视频，共 37,231 个事件、34 类行为。关键点按 15 Hz 重采样，生成描述姿态、方向、速度和相对运动的 [158 维特征](src/features.py)。
2. [训练模型](src/train.py)。每折分别训练时序卷积网络和带双向 GRU 的时序网络，各训练 3,600 和 4,000 步。只在已标注的鼠对和动作上计算损失。
3. [合并概率](src/combine.py)，[校准阈值](src/evaluate.py)。推理时平均八个模型的概率，平滑后按阈值[解码](src/decode.py)，再映射回原视频的帧区间。

</details>

### 训练与推理

[Kaggle 训练源码](https://www.kaggle.com/code/dqduan/mabe-pose-ensemble-training-source) · [评分测试](tests/test_metric.py) · [流程测试](tests/test_pipeline.py)

<details>
<summary><strong>使用一至四张显卡完成四折训练</strong></summary>

在 Linux 和 Python 3.10 环境下安装适合显卡驱动的 PyTorch。将[比赛数据](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data)解压到 `data/`，确保该目录直接包含 `train.csv`、`test.csv`、`train_tracking/`、`train_annotation/` 和 `test_tracking/`。在新的工作目录运行以下命令。

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
JOBS=8 bash train_all.sh 0 1 2 3
```

如只有一张卡，将训练命令换成 `JOBS=4 bash train_all.sh 0`。脚本会顺序完成四折。重新训练请另建目录，避免复用旧缓存。测试使用合成数据。完整训练的特征缓存约占 5.8 GB，另需预留原始数据、检查点和折外预测的空间。

</details>

<details>
<summary><strong>生成并检查离线推理 Notebook</strong></summary>

训练完成后，在同一工作目录运行以下命令。

```bash
python src/verify_submission.py submissions/submission.csv
python src/build_notebook.py
python src/verify_notebook.py
```

工作目录下的 `ensemble/metrics_cross.json` 记录分实验室成绩。生成的 `submissions/bundle.json` 含训练参数，应保持私密。离线推理 Notebook 需要同时挂载匹配的参数文件和比赛输入。最后一条命令还会检查 Notebook 与当前源码是否一致，以及样例 CSV 是否逐字节相同。公开样例只供检查流程，隐藏测试由 Kaggle 运行。仓库只发布代码、测试和合成样例。

</details>

### 来源

原始实验使用 [Jennifer J. Sun 等人的比赛数据](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data)的[公开副本](https://www.kaggle.com/datasets/absentminded/mabe-dataset)，已逐字节核对两份官方元数据 CSV，未逐个比对 Parquet 文件。数据采用 CC BY 4.0 许可。[本地评分器](src/mabe_metric.py)参考[官方指标](https://www.kaggle.com/code/metric/mabe-f-beta)。建模与校准参考[赛后第二名方案](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/writeups/2nd-place-solution)。本仓库源码采用 [MIT 许可](LICENSE)。

---

其他 Kaggle 项目 · [Ames 房价预测](https://github.com/DuanQiChao888/kaggle-house-price-forecast) · [CIFAR-10 图像分类](https://github.com/DuanQiChao888/kaggle-CIFAR-10-Object-Recognition-in-Images)
