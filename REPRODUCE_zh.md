# 从 GitHub 拉取、运行和部署

[English](REPRODUCE.md) · [项目首页](README_zh.md) · [线上演示](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=zh)

## 首次运行

准备 Git 和 Python 3.10 或更高版本。在终端执行以下命令，预览和离线测试只用标准库。

```sh
git clone https://github.com/ZIYUEZHANG0731/VLA-Praxis.git
cd VLA-Praxis
python3 -X utf8 -I -S -B tests/run.py
python3 -B tools/preview.py
```

看到 `All public offline checks passed` 表示测试通过。浏览器打开 [本地项目页](http://127.0.0.1:8000/?lang=zh)。预览服务仅监听本机，按 `Ctrl+C` 停止。端口占用时用 `python3 -B tools/preview.py --port 8080`，再打开 [8080 端口](http://127.0.0.1:8080/?lang=zh)。

已有副本可在仓库根目录执行 `git pull --ff-only`，再运行测试。若本地有独立提交导致无法快进，请保留自己的副本，另选空目录重新克隆。

## 部署项目页

将 [docs](docs/) **目录内的文件**按原相对路径发布到静态站点，包括隐藏的 `.nojekyll`、`index.html` 和整个 `assets/`。不要把工作目录或数据目录作为站点根目录。

在自己的 GitHub 仓库中，进入 **Settings → Pages**，选择 **Deploy from a branch**，选 `main` 分支和 `/docs` 目录，保存。部署完成后打开 Pages 给出的地址，切换语言，播放影片并拖动进度条。其他静态服务器需正确返回 `video/mp4`，支持 HTTP 字节范围请求。项目页无需构建或后端服务。

## 运行离线示例

在仓库根目录执行。四个示例依次生成配对采样计划，检查多进程采样记录，演练 GRPO 训练保护逻辑，最后比较两组配对结果并做 Holm 校正。示例数据均为合成数据，无需模型或 GPU。

```sh
python3 -I -S -B training/prepare.py --demo
python3 -I -S -B training/audit.py --demo
python3 -I -S -B training/grpo/run.py --demo
python3 -I -S -B replication/paired.py --demo
```

[自动化检查](.github/workflows/checks.yml)在 Python 3.10 和 3.13 上运行测试，另在 3.13 上用 NumPy 验证轨迹切段。装好 NumPy 后也可单独执行 `python3 -I -B experience/verify_segments.py`。

## 接入自己的训练环境

先参考[依赖版本](dependencies/sources.tsv)准备兼容的软件、仿真资产、模型权重和数据。按需把下列模板复制到仓库外，替换示例设置。请使用新的输出目录，并把配置、日志和检查点保留在本地。

| 环节 | 模板与用法 |
|---|---|
| 采集与接管 | [示例配置](configs/collection.example.json)定义任务、初态和接管条件。将 `PRAXIS_COLLECTION_CONFIG` 指向自己的 JSON 绝对路径，再按[采集说明](experience/README.md)预览候选回合。 |
| 监督微调 | 按[训练说明](training/README.md)用自己的分段清单生成计划，核对[训练配置](configs/sft.example.yaml)和设备分配。采样审计可读取自己的多进程日志。 |
| GRPO | 参考[运行说明](training/grpo/README.md)设置[训练模板](configs/grpo.example.yaml)中的初态池、外部依赖和保存条件。 |
| 独立评测 | [生成场景](scenes/README.md)后运行[独立评测](evaluation/README.md)，按[配对统计](replication/README.md)说明比较同一批初态下的策略表现。 |

仅在完成外部环境和输入检查后使用训练入口的 `--run`。离线示例验证程序行为，不能重算历史实验成绩。
