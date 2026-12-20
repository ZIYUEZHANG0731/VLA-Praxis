# 学生独立评测

在仓库根目录用 Python 3.10 及以上版本运行。以下标准库检查使用合成动作和模拟接口，覆盖预热期间意外终止、动作块形状、截断、判分边界、输入一致性和结果缺失。它们不加载模型，也不复算历史实验结果。

```sh
python3 -I -S -B evaluation/verify.py
python3 -I -S -B tests/test_evaluation.py
```

[轻量评测循环](protocol.py)接受观察、单步执行函数、策略函数和回合种子。每次查询返回五个七维动作，逐步执行至原生终止、截断或 1,000 步。该接口以原生终止判成功，在同一轨迹上统计 300、600、1,000 步的结果。单独截断不计成功。教师接管使用[另一套判分规则](../methods/README.md)。

## 在本地运行一回合

先按[场景说明](../scenes/README.md)生成输入目录，将其路径设为 `START`。第一条命令只检查任务文件、初态摘要和种子。第二条会启动仿真和推理，需要兼容的 RLinf、RPent、OpenPI、PyTorch、OmegaConf、NumPy、LIBERO-PRO 及仿真资产。请准备本地 π0.5 权重 `CHECKPOINT` 和基础模型的归一化文件 `NORM`。原工程使用定制接口，[上游版本](../dependencies/sources.tsv)供核对。

```sh
python3 -I -S -B evaluation/evaluate.py "$START"
work=$(mktemp -d)
python3 -B evaluation/evaluate.py "$START" --weights "$CHECKPOINT" --norm "$NORM" --out "$work/episode"
python3 -I -S -B evaluation/verify.py --case "$START" "$work/episode/result.json"
```

[RLinf 适配器](runtime.py)核对初态、物理场景、预热结果、相机形状和实际消费的动作。此处的成功标记取自模拟器最后一步的 `check_success()`。输出目录须为新路径，包含结果摘要和带首帧的 `trajectory.npz`。可重复提供 `--case` 核对同一策略在多个初态上的结果。离线检查只覆盖提供的输入和摘要，无法验证轨迹真实性或 GPU 兼容性。
