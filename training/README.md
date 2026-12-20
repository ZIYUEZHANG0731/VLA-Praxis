# 监督微调与采样审计

[采样器](build_indices.py)为四组监督微调（SFT）生成等长的动作窗口起点表。组号第一位为 `1` 时，用教师示范替换部分自采起点。第二位为 `1` 时，在另一组位置用原任务回放替换自采起点。其余位置在四组中保持一致。公开参数仅用于演示接口，不能据此还原历史训练配方。

## 先运行合成示例

在仓库根目录使用 Python 3.10 或更新版本。以下命令只需标准库。

```sh
work=$(mktemp -d)
python3 -I -S -B training/prepare.py --demo --export "$work/plan"
python3 -I -S -B training/fit.py "$work/plan" 11
python3 -I -S -B training/audit.py --demo
python3 -I -S -B training/check_worker.py
python3 -I -S -B tests/test_training.py
python3 -I -S -B tests/test_audit.py
```

示例每组每轮选 24 个起点，每轮更新两次。审计示例在临时目录生成两组多进程日志并核对顺序。合成计划无法启动训练。

## 用自己的数据配对

将 `DATA` 设为[轨迹导出器](../experience/code/g5_export.py)生成的三个数据集的上级目录，`PLAN` 设为仓库外尚不存在的目录。先用下列示例参数生成并检查计划，再按自己的硬件与实验设计调整。

```sh
python3 -I -S -B training/prepare.py --data "$DATA" --export "$PLAN" \
  --ranks 2 --micro-batch 2 --accumulation 3 --epochs 2 \
  --teacher-share 1/3 --replay-share 1/6 --goal-share 3/4
python3 -I -S -B training/fit.py "$PLAN" 11
```

- 每个目录需有 `g5_segments.jsonl`。每行包含轨迹路径 `path`、指令 `task`、类别 `kind` 和半开帧区间 `[begin, end)`。路径末四级标识套件、任务、初态和轨迹。同一轨迹的分段需有序且不重叠。
- `g5_f` 提供互异的 `rft` 自采帧。`g5_d_BC` 的 `rft` 帧须来自 `g5_f`，另含 `demonstration` 示范帧。`g5_d_mix` 从完整的 `g5_d_BC` 清单开始，再附加 `rehearsal_goal` 和 `rehearsal_spatial`。导出时回绕复用的帧不能参与配对。
- 全局批量等于进程数 × 每进程微批大小 × 梯度累积次数。自采起点数向下取整至完整全局批次。示范和回放占全部起点的份额可用分数或小数表示，须为正且和不超过 1。两者分别从非共享和共享的自采帧中选取替换位置。目标个数向下取整，任一类不足一个或可选帧不足时会报错。
- `--goal-share` 控制回放中 Goal 的份额，取值从 0 到 1。Goal 个数向下取整，其余归 Spatial。实际个数记录在 `plan.json` 的 `replacements` 中。每轮更新数乘以轮数得到总更新数。

默认运行 [fit.py](fit.py) 只会从原始清单重建计划，核对 `plan.json` 与 `slots.json`。旧版计划需要重新导出。计划包含本机数据路径，请与训练输出一同留在仓库外。

## 在本地 RLinf 环境中训练

使用仅开启回环网络的 Linux 主机，按[依赖版本](../dependencies/sources.tsv)准备 RLinf、OpenPI、LeRobot、Ray、OmegaConf、PyTorch、π0.5 权重、分词器与本地缓存。请在当前终端导出下列环境变量。

| 变量 | 内容 |
| --- | --- |
| `PRAXIS_RLINF`、`OPENPI_DATA_HOME` | RLinf 源码目录和 OpenPI 缓存目录 |
| `PRAXIS_SFT_MODEL`、`PRAXIS_SFT_NORM` | 模型目录及父模型归一化文件的绝对路径 |
| `PRAXIS_SFT_LOG` | 本次运行独占的新日志目录，使用绝对路径 |
| `PRAXIS_SFT_SEED` | 自选非负整数。比较配方时，同一组使用相同种子 |
| `CUDA_VISIBLE_DEVICES` | 逗号分隔的互异本机设备编号，数量与 `--ranks` 相同 |

[RLinf YAML 示例](../configs/sft.example.yaml)采用单机 OpenPI、FP32 和 `no_shard`，每个进程需要容纳完整模型。请按本机显存和检查点核对模型维度、动作窗口及优化器设置。训练入口从计划注入逻辑设备范围、微批、全局批量、轮数和总更新数。`data.train_data_paths` 只指向 `g5_f`，其余来源由[读取器](p2_indexed_worker.py)按索引打开。

启动时使用装有依赖的 Python。下列命令会启动训练，须同时提供 `--run` 和可信的 `--config`。

```sh
python3 -B training/fit.py "$PLAN" 11 --config configs/sft.example.yaml --run
```

每个用到的数据集都需要 `meta/info.json` 和 `g5_dataset_receipt.json`。入口核对帧数、回合数和归一化文件。读取器还会比对 LeRobot 回合边界与原分段，每个分段各自构成一个回合。OpenPI 和 LeRobot 在回合内取动作窗口并在末尾填充，避免跨段拼接。离线示例未检验真实图像、动作内容、GPU 兼容性或训练收敛。上游可能将解析后的配置写入日志，请勿公开本地日志。

## 审计自己的多进程日志

[审计器](audit.py)每个 `--logs` 接受三个参数，依次为自选种子组别名、配方名和日志目录。每个目录包含从零开始的 `native-rank-<rank>.jsonl`。同一组内只比较不同配方在同一进程上的**索引表位置顺序**。对应位置的来源帧可以因配方而异。组别由调用者指定，审计器无法从采样顺序证明实际种子相同。

```sh
python3 -I -S -B training/audit.py --plan "$PLAN" \
  --logs trialA 00 "$LOG_A" --logs trialA 11 "$LOG_B"
```

没有计划文件时，可用 `--starts-per-epoch N --ranks R --micro-batch M --accumulation A --epochs E` 替换 `--plan "$PLAN"`。单个日志目录也可审计，此时不会比较不同配方。

每行记录一次更新。`rank` 和 `epoch` 从零开始，`update` 从 1 开始连续递增，`optimizer` 必须为 `true`，`grad_norm` 须为有限非负数。可选的 `arm` 字段须与配方名一致。`micro_batches` 是按累积顺序排列的二维整数数组，每行长度等于微批大小。每轮所有进程合起来必须恰好覆盖每个位置一次。缺少进程、漏步、重复、越界和同组顺序不一致都会导致命令失败。
