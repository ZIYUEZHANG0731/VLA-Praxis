# VLA Praxis

*Towards Recursive Self-Improvement in Robot-Use Agents and Vision-Language-Action Policies*

[简体中文](README_zh.md) · [Interactive study](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=en) · [Narrated film · 3:19](https://ziyuezhang0731.github.io/VLA-Praxis/assets/VLA-Praxis-Showcase-1080p.mp4) · [Cite this project](CITATION.cff)

**What can a robot learn when its own attempts never succeed?** In four of ten LIBERO tasks with moved objects, the base policy collected no successful episodes. A tool-using teacher demonstrated those tasks. With the teacher removed, the first π0.5 student solved three of the four at least once on the frozen test.

![Teacher demonstrations and takeovers feed student training. The student is evaluated alone and returns to collect experience.](figures/architecture-en.png)

## Selected results

On the frozen LIBERO Goal Swap test, students act without the teacher or planner. Each policy runs 800 episodes across 10 tasks and 100 initial states, with eight trials per state.

| Policy | Solo success rate |
|---|---:|
| Fine-tuning on self-collected successes only | 47.25% |
| GRPO only | 48.38% |
| First student trained on self-collected successes and demonstrations | **62.63%** |
| Second student retrained from the base on both rounds of experience | **68.25%** |
| First student followed by 80 GRPO updates | **73.88%** |

The first student gained **14.25 percentage points** over GRPO alone. Retraining on two rounds and continuing the first student with GRPO are separate branches. Their data and training budgets differ, so the scores do not establish which approach performs better at equal cost.

**Where did the gains come from?** We grouped tasks after evaluation by whether self-collection had supplied any successes. On the four uncovered tasks, the self-only student scored 0/320 and the first student scored 134/320 (**41.88%**). The other six tasks lost 11 successes in total, leaving a net gain of 123. Demonstrations also expanded task coverage, which makes the contribution of teacher reasoning hard to isolate.

**Did the teacher need to intervene less?** Teacher handoffs fell from 148 to 110 across 148 paired development trials, a 25.7% decrease. After pooling both rounds of experience, the second student improved overall but regressed on two tasks.

### Fixed-budget comparisons

A separate experiment held the sample count and optimizer updates fixed across four recipes. The differences below are averages over five training seeds.

- **Demonstrations.** Without replay, adding demonstrations raised success by **26.4 percentage points** on the Goal Swap development set.
- **Replay.** With the demonstration share fixed, replay raised success by 39.4 points on original Goal, 22.6 on original Spatial and **8.6 on independently held-out layouts**. Goal Swap development performance fell by 4.8 points.

All results come from simulation. On a separate Spatial Swap test the first student scored below GRPO alone. That panel included one rerun and is descriptive. Researchers specified the tasks, handoff limits and training rules. Public examples use synthetic inputs. The repository excludes original trial tables, training datasets and model weights.

## Clone and run

Install Git and Python 3.10 or later. These commands use the Python standard library.

```sh
git clone https://github.com/ZIYUEZHANG0731/VLA-Praxis.git
cd VLA-Praxis
python3 -X utf8 -I -S -B tests/run.py
python3 -B tools/preview.py
```

Open the [local study](http://127.0.0.1:8000/?lang=en) to explore the system, watch 22 simulation clips across nine cases and play the narrated film. Press `Ctrl+C` to stop the server. See the [deployment guide](REPRODUCE.md) for details.

## Explore the code

| Stage | Implementation |
|---|---|
| [Collect experience](experience/README.md) | Qwen3.6-27B plans with perception and control tools. The teacher can demonstrate from reset or [take over from the latest observation](experience/code/handoff.py) when a student exhausts its action budget. |
| [Process trajectories](experience/code/g5_export.py) | Track the source of each action and remove failed picks. Keep only post-handoff teacher actions when extracting rescues. |
| [Supervised fine-tuning](training/README.md) | Keep action windows inside segments and control the training mixture by index. [Audit sampling](training/audit.py) across ranks for coverage, order and finite gradients. |
| [GRPO post-training](training/grpo/README.md) | Restrict training starts, validate resets, monitor gradients and check saved state before resuming after a storage pause. |
| [Build scenes](scenes/README.md) and [evaluate the student](evaluation/README.md) | Remove the teacher, planner and teacher memory. The simulator determines whether the student finishes within its action budget. |
| [Compare paired outcomes](replication/README.md) | Group repeats by start, compute paired tests and stratified bootstrap intervals, and apply Holm correction across comparisons. |

## License and citation

The original code and accompanying software documentation use the [MIT License](LICENSE). For academic use, please cite [VLA Praxis](CITATION.cff). See [copyright and research use](NOTICE.md) and [third-party notices](THIRD_PARTY.md) for other materials.
