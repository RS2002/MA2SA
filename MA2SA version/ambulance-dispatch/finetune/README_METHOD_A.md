# MA2SA 救护车调度

将训练包解压到现有救护车工程，在同一目录运行以下命令。沿用原工程的 Python 环境和 `localhost:6000` 上的 OSRM 服务。

```bat
python run_method_a.py
```

默认从当前目录读取 `pretrain.pth` 和 `ViT_pretrain.pth`，从 `../data/` 读取 `NY_dic.pkl`、`Record.xlsx`、`hospital.xlsx` 和 `EMS.xlsx`。训练默认是第 1 天 11 时、60 步、400 台救护车、95% 的呼叫采样率，奖励参数为 `[10, 1, 1]`。

训练在可用救护车与待处理呼叫之间做最大基数匹配。Actor 使用正负高斯噪声配对，并分别对两次匹配中接到呼叫的车辆计算行级熵。每辆入选车辆的熵由它对全部候选呼叫的未加噪分数计算。`--entropy_rate` 默认 `0.05`，设为 `0` 可关闭。默认固定 `V(s)=0`，需要训练状态价值基线时显式加入 `--train_v`，`--no_train_v` 仍可用于显式关闭。

训练权重 `latest.pth` 和 `best.pth` 写入 `runs/method_a_no_null_entropy/`。可用 `--output_dir` 指定新的运行目录。

将 `evaluate_method_a.py` 放在训练入口旁，使用完整权重执行确定性评估。

```bat
python evaluate_method_a.py --model_path runs\method_a_no_null_entropy\best.pth
```

省略 `--model_path` 时优先读取新训练目录中的 `latest.pth`，其次读取当前目录中的 `latest.pth`。
原评估时段为第 1 天的 7、8、16、19、21 时。结果以原救护车 `eval.py` 的文本格式逐时追加到权重旁的 `eval_result.txt`。同时评估多个 checkpoint 时，可用 `--output_path` 为每个 checkpoint 指定各自的文本文件。
