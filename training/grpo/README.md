# 在自己的初态池上运行 GRPO

[训练入口](run.py)使用 RLinf 的具身训练循环。每组从同一任务、同一初态采样多条轨迹，由 RLinf 计算组内相对优势并更新策略。你可以从兼容的基础模型开始，也可以从已微调的策略继续做 GRPO。两种起点共用以下检查。

## 离线示例

在仓库根目录运行，Python 3.10 及以上版本只需标准库。

```sh
python3 -I -S -B training/grpo/run.py --demo
python3 -X utf8 -I -S -B tests/test_grpo.py
```

示例核对两组模拟重置、一个梯度指标和一份临时断点。测试还会模拟存储不足、保存中断和恢复。它们不加载模型、不启动仿真，也不能重算历史实验。

## 从上游配方生成训练配置

准备[指定版本](../../dependencies/sources.tsv)的 RLinf 源码、Hydra 和 OmegaConf。将 `PRAXIS_RLINF` 设为源码根目录的绝对路径，`CUDA_VISIBLE_DEVICES` 设为你分配的本机设备下标列表，用逗号分隔。生成配置只读取列表，无需初始化 GPU。模型、归一化文件、配置和输出都使用仓库外的绝对路径。

1. 在仓库外准备初态清单。下面是虚构的 JSON 格式示例。将 `suite` 换成本地已注册的套件名，`trial_counts` 按任务顺序列出每项任务的初态总数。每对数字为从零开始的任务下标和该任务内的初态下标。`train` 与 `held_out` 都必须非空、内部无重复且互不相交。未列入 `train` 的初态也不能参与训练。

   ```json
   {
     "suite": "toy",
     "trial_counts": [3, 2],
     "train": [[0, 2], [1, 0]],
     "held_out": [[0, 1]]
   }
   ```

2. 复制[配置模板](../../configs/grpo.example.yaml)到本地工作目录。将 `reset_pool` 指向清单，填写所有空值。新作业的 `runner.resume_dir` 保留为 `null`。梯度阈值是演示值，请根据模型设定。把 `pause_below_bytes` 设得比完整断点加上一步运行开销更大，为暂停保存留出空间。

   ```sh
   work=$(mktemp -d)
   cp configs/grpo.example.yaml "$work/job.yaml"
   ```

3. 在 `overrides` 中填写模型目录、父模型归一化文件、两个随机种子、新日志目录、更新步数、保存间隔和批量参数。每个设备运行一个共置的 actor、环境和采样进程组。`env.train.total_num_envs` 要能被设备数乘以 `algorithm.group_size` 整除，组大小至少为 2。`actor.global_batch_size` 要能被设备数乘以 `actor.micro_batch_size` 整除。按需增加其他上游字段，例如 `actor.optim.lr`。

4. 编辑后运行以下命令。入口从上游 `examples/embodiment/config/libero_goal_grpo_openpi_pi05.yaml` 组合依赖，自动对齐训练与采样模型路径、任务套件、分组大小、逻辑设备布局和步数上限。检查通过后写出新 YAML，已有文件不会被覆盖。

   ```sh
   python3 -I -B training/grpo/run.py --config "$work/job.yaml" --render "$work/resolved.yaml"
   ```

生成的文件用于本地核对。启动时仍以 `job.yaml` 和当前上游源码为准。上游会打印配置，请勿在其中放入凭据或公开运行日志。

## 显式启动及恢复

训练需要仅启用回环接口的 Linux 环境、适配的本地 Ray、PyTorch、OpenPI、LIBERO 模拟器、对应套件和模型资产。确保模型与分词器已离线缓存。任务目录名须与注册套件名相同，初态直接从该套件读取。LIBERO-Plus 会跳过显式初态设置，入口会拒绝该模式。启动只支持单机、单流水阶段，禁用评测、训练管线、异步预取和解耦环境。使用已安装依赖的 Python 执行以下命令。

```sh
python3 -I -B training/grpo/run.py --config "$work/job.yaml" --run
```

- [环境进程](worker.py)按套件的实际初态数量计算偏移，逐组检查请求和重置后的任务、初态下标，并核对 BDDL 所属套件。每步计算优势前，[训练循环](driver.py)核对所有进程和采样轮的重置记录。这里核对的是下标，不比较物理状态向量。
- RLinf 在更新后报告指标。出现非有限训练标量、梯度范数缺失或梯度连续超限时，入口中止并拒绝发布本步断点。该检查无法撤回已经发生的内存更新。
- [保存逻辑](guards.py)在日志目录下暂存完整权重、分布式断点元数据和分片，检查非空文件、分片数并记录 SHA-256，再整体更名为 `checkpoints/global_step_N`。每步开始前检查日志卷剩余空间。低于阈值时，若有尚未保存的有效更新就先保存，再以状态码 75 暂停。磁盘已满导致写入失败时会报错并保留旧断点。
- 腾出空间后，把 `runner.resume_dir` 指向最近一份完整的 `global_step_N` 目录，换一个新的日志目录，再运行同一条启动命令。恢复前会检查文件、训练配置、初态清单和归一化文件，接续步数和梯度连续超限计数。若第一次更新前就暂停，保留原恢复位置。恢复依赖 RLinf 的 actor 断点，不能保证复原仿真进程的随机状态或逐条采样顺序。

已通过合成测试和指定上游配方的本地渲染检查。真实 GPU 训练、断点张量加载与仿真兼容性仍需在目标环境验证。
