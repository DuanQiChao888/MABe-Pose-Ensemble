# MABe 小鼠社会行为识别

本项目从小鼠关键点轨迹中识别单鼠行为和有方向的双鼠交互，输出动作类别、起始帧和结束帧。完整训练使用 4 折时序卷积网络和 4 折带双向 GRU 的时序网络，支持 1 至 4 张 CUDA 显卡。仓库仅发布源码、测试和说明。模型参数、比赛数据、预测结果和账号凭据均由使用者自行管理。

[比赛主页](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/overview) · [Kaggle 训练源码](https://www.kaggle.com/code/dqduan/mabe-pose-ensemble-training-source) · [English](README.md)

## 原始实验结果

赛后提交的 Kaggle Public Score 为 **0.55008**，Private Score 为 **0.52541**。该结果不计入正式名次或奖牌。下面的表格列出训练集视频分组交叉验证得到的本地 F1。

| 模型 | 阈值 0.60 | 加入训练折正例掩码 | 交叉校准 |
| --- | ---: | ---: | ---: |
| 时序卷积网络 | 0.47605 | 0.52016 | 0.53291 |
| 时序卷积网络与双向 GRU | 0.48161 | 0.52168 | 0.53356 |
| 两组概率等权平均 | 0.49933 | 0.52993 | 0.54144 |

四折按整段视频划分，各有 89、88、89、86 段。每折用其他三折的折外预测估计各实验室、各动作的阈值，稀有动作的阈值向 0.60 收缩。其他三折的模型训练用过该验证折，所以交叉校准结果不具备严格嵌套验证的独立性。划分也没有排除不同视频出现同一只小鼠的可能。程序生成的 fitted 结果只适合诊断。

## 训练与复核

在 Linux 和 Python 3.10 环境下安装适合显卡驱动的 PyTorch。将[比赛数据](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data)解压到 `data/`，确保该目录直接包含 `train.csv`、`test.csv`、`train_tracking/`、`train_annotation/` 和 `test_tracking/`。在新的工作目录运行以下命令。

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
JOBS=8 bash train_all.sh 0 1 2 3
python src/build_notebook.py
python src/verify_notebook.py
```

如只有一张卡，将训练命令换成 `JOBS=4 bash train_all.sh 0`。脚本会顺序完成四折。重新训练请另建目录，避免复用旧缓存。测试使用合成数据。完整训练的特征缓存约占 5.8 GB，另需预留原始数据、检查点和折外预测的空间。

训练脚本筛选 15 个实验室的 352 段视频，涉及 34 类行为和 37,231 个标注事件。关键点按 15 Hz 重采样，每个单鼠或鼠对生成 158 维特征。两类网络每折分别训练 3,600 和 4,000 步。模型只计算已标注鼠对和动作上的损失。推理时平均八个模型的概率，平滑后用校准阈值解码，再映射回原视频的左闭右开帧区间。

工作目录下的 `ensemble/metrics_cross.json` 记录分实验室成绩。生成的 `submissions/bundle.json` 含训练参数，应保持私密。离线推理 Notebook 需要同时挂载匹配的参数文件和比赛输入。公开样例只供检查流程，隐藏测试由 Kaggle 运行。

## 来源

原始实验使用 [Jennifer J. Sun 等人的比赛数据](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data)的[公开副本](https://www.kaggle.com/datasets/absentminded/mabe-dataset)，已逐字节核对两份官方元数据 CSV，未逐个比对 Parquet 文件。数据采用 CC BY 4.0 许可。[本地评分器](src/mabe_metric.py)参考[官方指标](https://www.kaggle.com/code/metric/mabe-f-beta)。建模与校准参考[赛后第二名方案](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/writeups/2nd-place-solution)。本仓库源码采用 [MIT 许可](LICENSE)。
