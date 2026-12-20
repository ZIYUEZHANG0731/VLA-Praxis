# 教师示范、接管与轨迹切段

[采集调度器](code/g5_collect.py)交替安排两类回合。`H1` 由教师从初态开始。`H2p` 先让学生执行动作，只有学生用完动作预算、回合未结束且仍有时间时，[教师才接管](code/handoff.py)。教师使用最新相机画面和实测夹爪间距继续任务。[切段工具](code/g5_export.py)核对动作来源、提议顺序和实际执行值，剔除失败抓取，并从接管示范中移除学生前缀。

## 离线检查

在仓库根目录使用 Python 3.10 或更新版本。前两条命令用标准库检查配置、跨进程传递、接管、切分、学生选择和[闭环判分](../methods/README.md)。后三条只预览候选回合数。使用[示例配置](../configs/collection.example.json)时，自采、复习和单个策略的独立评测分别有 4、8 和 14 个候选回合。这些命令不启动服务或生成真实轨迹。

```sh
python3 -I -S -B experience/verify.py
python3 -I -S -B tests/test_collection.py
python3 -S -B experience/code/g5_pure.py rft
python3 -S -B experience/code/g5_pure.py rehearsal
python3 -S -B experience/code/g5_pure.py a
```

安装 NumPy 后，可用 `python3 -I -B experience/verify_segments.py` 生成临时 NPZ 数据并运行真实切段函数。测试包括前缀剔除、失败抓取、动作与提议不符以及复用原始轨迹时的校验。

## 自定义采集计划

未设置 `PRAXIS_COLLECTION_CONFIG` 时，所有入口都读取示例。要使用自己的配置，先在仓库外复制一份并按需编辑，再预览候选数。独立测试始终使用示例。

```sh
work=$(mktemp -d)
cp configs/collection.example.json "$work/collection.json"
export PRAXIS_COLLECTION_CONFIG="$work/collection.json"
python3 -S -B experience/code/g5_pure.py a
```

[计划读取器](code/g5_config.py)在作业开始时检查以下设置。

| 字段 | 约束和用途 |
| --- | --- |
| `tasks`、`teacher_tasks`、`acceptance` | 任务编号为 0 到 9。教师任务取自全部任务。验收项为互异的 `[教师任务, DEV 初态]`。通过验收的首轮接管回合直接纳入采集统计。 |
| `states` | 每组列出互异的初态编号，取值 1 到 50。环境种子保留该编号，底层状态下标为编号对 50 取余。换位任务的开发集 `DEV` 与选模集 `SEL` 互斥。原版 Goal 和 Spatial 的复习集 `rehearsal` 与技能保持评测集 `retention` 互斥。 |
| `repeats` | 每组列出独立策略的重复编号，取互异非负整数。`[4]` 表示只跑一次，编号为 4。`[0, 1]` 表示每个任务和初态跑两次。教师回合另按占用时长调度。 |
| `limits`、`prefix_steps`、`wall_seconds` | 独立策略按套件使用 `swap`、`goal` 或 `spatial` 动作上限。教师回合使用 `teacher` 总步数上限和每回合时间上限。接管前的学生预算按重复轮次循环，每项应为正整数，不能超过 `swap`，且须小于 `teacher`。 |
| `selection_gap`、`min_dev_successes` | 在教师任务上比较两组学生的 `SEL` 成功数。差距小于 `selection_gap` 时，先比较每次成功的时间成本。`min_dev_successes` 是首个学生预算内的 `DEV` 成功数门槛。两项均为正整数，不能超过对应的教师任务回合数。 |
| `namespace` | 为新实验选择非空名称。完整配置的摘要决定候选顺序与策略种子。子进程、断点恢复、导出和选模均检查配置摘要。更改配置后请使用新的作业目录。 |

## 外部输入与执行边界

GPU 作业须显式传入 `--run`，使用仅开启回环网络的 Linux 环境并启用 Python 断言。请按[依赖表](../dependencies/sources.tsv)核对本地 RPent、RLinf、OpenPI、LIBERO、LIBERO-PRO、Pydantic AI、PyTorch、NumPy、ImageIO/FFmpeg、vLLM 和 LeRobot 接口。还需自备仿真与渲染资源、模型、分词器和 SAM 3 权重。离线检查未验证这些外部组件的兼容性。

| 入口 | 本地输入与用途 |
| --- | --- |
| [g5_launch.py](code/g5_launch.py) | `--acceptance` 检查接管。可用 `--baseline-per-hour` 提供本机参考吞吐量。没有参考值时，后续调度使用两个规划服务。 |
| [g5_collect.py](code/g5_collect.py) | `m2_collect` 读取通过检查的接管记录。`d2` 还需 `--prefix-model` 指定学生。两者均须通过 `--hours-per-arm` 指定每组累计占用的时长。 |
| [g5_pure.py](code/g5_pure.py) | `rft` 和 `rehearsal` 使用父模型采集轨迹。`a` 独立评测父模型。评测学生时用 `--model` 指定本地检查点。 |
| [g5_export.py](code/g5_export.py) | 读取 `--acceptance`、`--collection`、`--rft` 指定的 JSONL 记录及其关联的原生轨迹、工具日志和归一化文件。在 `--output` 下写入 LeRobot 数据集。复习组另以 `--d-mix-base` 和 `--rehearsal` 作为输入，帧数从基础数据集收据推算。 |
| [g5_select.py](code/g5_select.py) | 需要采集状态文件和 `a`、`f`、`d_BC`、`d_DAg` 的完整评测记录。`--also` 添加其他学生。`--final` 同时纳入 `e` 和 `e80`。技能保持只在 `retention` 初态上统计。 |

采集前将 `PRAXIS_RUN` 和 `PRAXIS_RUNTIME` 分别设为仓库外的新作业目录与本地缓存目录，使用绝对路径。配置 `PRAXIS_RPENT`、`PRAXIS_LIBERO` 源码目录，`PRAXIS_MODELS` 指向包含 `RLinf-Pi05-LIBERO-130-fullshot-SFT` 的目录，`PRAXIS_QWEN` 指向 Qwen3.6-27B 权重。教师采集需要四张兼容 GPU。每回合前会检查剩余空间，`PRAXIS_MIN_FREE_BYTES` 默认 4 GiB，不能保证全部作业所需容量。

示例规模仅适合检查接口，无法保证采到足够的成功轨迹。若接管组没有可用帧，可以分别用 `--arm d_BC` 和 `--arm f` 导出示范混合组与等帧数的自采组。仍需提供完整的验收、采集与自采记录。用于[训练](../training/README.md)时，`g5_f`、`g5_d_BC`、`g5_d_mix` 提供可选帧池，实际采样比例由训练计划控制。请将配置、日志、轨迹、视频、模型、分段清单和计划保存在仓库外。
