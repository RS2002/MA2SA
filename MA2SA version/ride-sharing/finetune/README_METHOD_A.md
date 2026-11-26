# MA2SA 网约车版本 A（行级 entropy 版本）

将 ZIP 内的文件解压到现有 `finetune2-vit-revise` 目录，替换旧的 `run_method_a.py`。
版本 A 的模块放在独立的 `ma2sa_method_a/` 下。沿用有原始依赖的
`zzj` 环境以及原来的 OSRM 路由服务（`localhost:6000`）。

```bat
cd path/to/MA2SA\ version/ride-sharing/finetune
python run_method_a.py
```

默认读取 `pretrain.pth`、`ViT_pretrain.pth`、
`../data/yellow_tripdata_2024-07.parquet` 和 `../data/Manhattan_dic.pkl`。
脚本按权重选择单向或双向历史编码器。ZIP 只含源码和说明。
公开订单数据见 [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)。

## 训练和评估

- 训练时对可用司机与真实订单的边加独立高斯噪声，默认标准差为
  `0.05`。匈牙利算法先接满可匹配的数量，再在这些匹配中选择总效用最高的方案。
  当司机和订单数量不等时，多出来的一侧自然未匹配。
- 每轮固定 actor 收集轨迹。两个 critic 用回放更新，并用同样的高斯分布生成
  下一状态的目标匹配。Actor 从本轮状态重新采样，用生成匹配的同一次噪声和
  去掉状态价值基线的 Q 值计算梯度。噪声只沿必定全部匹配的一侧去均值。
- 每轮最多更新一次 actor。两个 critic 的更新次数沿用原训练调度，
  移到每轮数据收集之后。Critic 步只更新 critic，actor 步同时更新状态价值基线。
  策略计算关闭 dropout，遗留的 epsilon 参数仅用于命令兼容。
- actor 更新加入行级 assignment entropy 正则，默认系数为 `0.05`。它对每个可用
  司机的订单 utility 做 softmax 后计算熵，再对司机求平均。这是原始 MA2SA 的
  行级熵形式，不是联合 Hungarian matching 策略的精确熵。使用
  `--entropy_rate 0` 可以关闭该正则项。
- 周期评估关闭高斯噪声，按原始效用匹配并选择 `best.pth`。
  如需额外记录随机策略评估，可加 `--eval_stochastic`。

稳定性默认设置为前 10 个 episode 只更新 critic，之后再启用 actor。Actor
学习率为 `1e-5`，critic 学习率为 `1e-4`。Actor 每个状态默认使用一对相反的
高斯噪声并平均两次 score-function 更新，关闭配对噪声可加
`--no_antithetic`。这些设置只改变优化过程，最大基数匹配和奖励保持不变。

默认固定状态价值基线 `V(s)=0`。如果要启用可训练的 `V(s)`，显式加入
`--train_v`。它从零初始化，在每轮结束后的同一次 actor 优化器更新中，用本轮抽取的最多
16 个状态拟合第一个 critic 对新采样匹配的估值。该轮抽到的状态中没有可选择的匹配时，
actor 和 `V` 都跳过更新。价值头的梯度单独裁剪，因此价值损失不会通过联合裁剪缩小 actor
梯度。`--no_train_v` 保留为显式关闭开关。

## 评估已有 checkpoint

新版评估入口是 `evaluate_method_a.py`。它直接加载完整的 `best.pth` 或
`latest.pth`，并由 `Worker.observe()` 完成带约束的最大匹配。评估默认关闭高斯
扰动，使用确定性策略：

```bat
cd path/to/MA2SA\ version/ride-sharing/finetune
python evaluate_method_a.py --model_path runs\method_a_no_null\best.pth
```

如果 checkpoint 位于其他目录，替换 `--model_path`。结果按原版格式追加写入
checkpoint 所在目录的 `eval_result.txt`，也会按小时打印 reward、服务订单数、
服务率、接驾时间和绕路时间。需要检查带固定高斯扰动的策略时，显式添加
`--stochastic`。也可以用 `--output_path` 指定其他 `.txt` 文件。
OSRM 路由服务仍需运行在 `localhost:6000`。

如果要评估预训练模型而没有完整微调 checkpoint，可以改用
`--pretrain_model_path pretrain.pth`。此时同目录还必须有对应的
`ViT_pretrain.pth`，并且不要同时传入 `--model_path`。

默认值写在 `run_method_a.py`。其中 `demand_sample_rate=0.99` 现在实际传入
需求环境，桌面原版虽然声明了该默认值，但环境用自己的 `0.95`。
QK 归一化、特征、环境和奖励仍沿用原实现。
旧版权重的张量结构可以继续加载。自然无匹配时 critic 仍可估值。

结果写入 `runs/method_a_no_null/`。目录已有记录时脚本会拒绝覆盖。
`latest.pth` 和 `best.pth` 保存模型权重。用于训练的价值基线和优化器状态未写入权重文件。
