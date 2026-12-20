# Clone, run and deploy VLA Praxis

[简体中文](REPRODUCE_zh.md) · [Overview](README.md) · [Live study](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=en)

## First run

Install Git and Python 3.10 or later. The tests and preview use the Python standard library.

```sh
git clone https://github.com/ZIYUEZHANG0731/VLA-Praxis.git
cd VLA-Praxis
python3 -X utf8 -I -S -B tests/run.py
python3 -B tools/preview.py
```

Look for `All public offline checks passed`, then open the [local study](http://127.0.0.1:8000/?lang=en). The server listens on loopback. Press `Ctrl+C` to stop it. If port 8000 is in use, run `python3 -B tools/preview.py --port 8080` and open [port 8080](http://127.0.0.1:8080/?lang=en).

To update an existing checkout, run `git pull --ff-only` at the repository root and repeat the checks. If local commits prevent a fast-forward, keep your work and clone into a fresh directory.

## Deploy the site

Publish the **contents** of [docs](docs/) with their relative paths intact, including `.nojekyll`, `index.html` and the entire `assets/` directory. Keep working files and data directories outside the web root.

On your own GitHub repository, open **Settings → Pages**. Choose **Deploy from a branch**, select `main` and `/docs`, then save. After deployment, open the URL from Pages, switch languages, play the film and seek through it. Other static servers should serve `video/mp4` and accept HTTP byte-range requests. The site requires no build step or backend.

## Run the offline examples

From the repository root, build a paired sampling plan, audit samples across ranks, exercise the GRPO training checks, then compare two policies against a shared baseline with Holm correction. All examples use synthetic inputs and run without models or GPUs.

```sh
python3 -I -S -B training/prepare.py --demo
python3 -I -S -B training/audit.py --demo
python3 -I -S -B training/grpo/run.py --demo
python3 -I -S -B replication/paired.py --demo
```

The [CI workflow](.github/workflows/checks.yml) runs the suite on Python 3.10 and 3.13 and adds a NumPy trajectory test on 3.13. To run the latter with NumPy installed, use `python3 -I -B experience/verify_segments.py`.

## Connect your own training environment

Supply compatible [upstream dependencies](dependencies/sources.tsv), simulator assets, weights and datasets. Copy the templates you need outside the checkout, replace example settings and choose fresh output directories. Keep your local configurations, logs and checkpoints outside the repository.

| Stage | Getting started |
|---|---|
| Collection and handoffs | Set `PRAXIS_COLLECTION_CONFIG` to the absolute path of your own [collection profile](configs/collection.example.json). Preview the candidate episodes using the [collection guide](experience/README.md). |
| Supervised fine-tuning | Follow the [training guide](training/README.md) to prepare a plan from your own segments, check your [SFT configuration](configs/sft.example.yaml) and allocate devices. The sampling audit accepts local rank logs. |
| GRPO | Use the [run guide](training/grpo/README.md) and [GRPO template](configs/grpo.example.yaml) to provide a reset pool, dependencies and checkpoint settings. |
| Solo evaluation | [Generate scenes](scenes/README.md), [evaluate a policy](evaluation/README.md), then [compare paired outcomes](replication/README.md) for policies on the same starts. |

Use the training entry points with `--run` only after configuring the environment and inputs. The offline examples test program behavior and cannot reproduce the historical scores.
