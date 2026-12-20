# 生成与检查仿真初态

在仓库根目录运行 `python3 -I -S -B scenes/verify.py`。Python 3.10 及以上版本只需标准库。程序解析 [LIBERO-PRO 的十个原始任务](original/)，按原位置重建七条摆放关系，并逐字节比对 BDDL。[上游许可](LICENSE.LIBERO-PRO.txt)随原件保留。公开版不含实验初态或派生布局。

## 在自己的环境中采样

安装兼容的 LIBERO-PRO、MuJoCo 3.3.0、robosuite 1.5.2 和 NumPy 1.26.4，配置仿真资产与离屏渲染。参考[上游版本](../dependencies/sources.tsv)和[仿真参数](physics.json)。以下命令会运行仿真，示例参数表示任务 0、候选序号 0。任一检查失败时请先查看报错，候选可能无法通过几何检查。

```sh
work=$(mktemp -d)
python3 -B scenes/simulate.py 0 0 --out "$work/base"
python3 -I -S -B evaluation/evaluate.py "$work/base"
```

[仿真程序](simulate.py)比较两个实例的重置结果及 15 步预热后的物理状态、双相机画面和本体感知。几何检查涵盖物体穿透、目标接近路径，以及适用任务的关节运动范围或推盘路径。通过检查后，新目录中会有任务 BDDL、`state.npy` 和 `case.json`，可用于[独立评测](../evaluation/README.md)。这些检查不能保证策略成功。

## 配对布局

`--layout` 接受 `WAPCKSR` 七个字母的任意排列。按酒瓶、黑碗、盘子、奶油奶酪、柜子、炉灶、酒架的顺序，每个字母指定该物体使用的同名原始区域。省略参数时沿用上游摆放。生成器只替换初始摆放关系，保留任务指令和目标。

给 `LAYOUT` 赋一个不同于原始摆放的排列，再执行下面的命令。任务与候选序号相同的两个布局共享重置种子和策略种子。配对检查要求两侧的布局不同，原始及预热后状态均不重复。

```sh
python3 -B scenes/simulate.py 0 0 --layout "$LAYOUT" --out "$work/variant"
python3 -I -S -B scenes/verify.py --pair "$work/base" "$work/variant"
```
