# VLA Praxis

*Towards Recursive Self-Improvement in Robot-Use Agents and Vision-Language-Action Policies*

[简体中文](README_zh.md) · [Interactive study](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=en) · [Narrated film · 3:19](https://ziyuezhang0731.github.io/VLA-Praxis/assets/VLA-Praxis-Showcase-1080p.mp4) · [Setup and deployment](REPRODUCE.md) · [Citation](CITATION.cff)

**Can a robot learn a task it has yet to complete on its own?** After we moved objects in LIBERO, the base π0.5 policy collected no successful trials on four of ten tasks. We fine-tuned the first student on a mix of teacher demonstrations and the policy's own successes. On a frozen test without the teacher, the student solved three of those four tasks at least once.

When the first student returned to collect experience, the teacher intervened **38 fewer times** across 148 matched pairs of trials. A second student trained on both rounds scored **45 more successes** than the first on the same 800 solo trials. On one task alone, placing a bowl on a cabinet, it succeeded 40 fewer times.

## How experience returns to training

![The teacher demonstrates or takes over. The student learns from selected actions, takes a solo test, then returns to collect experience.](figures/architecture-en.png)

1. **Demonstrate or take over.** The teacher plans with Qwen3.6-27B and calls perception and control tools through RPent, including SAM 3 for segmentation. It can demonstrate from the start. If the student runs out of steps, the teacher can take over using fresh images and the current gripper state.
2. **Select actions and fine-tune.** The system records who executed each action and removes failed grasps. For takeover examples, it keeps only the teacher's actions after handoff. Each segment becomes a separate LeRobot episode so action windows stay within segment boundaries during supervised fine-tuning (SFT).
3. **Test the student alone.** The teacher, planner, and teacher memory are absent. The π0.5 student uses the instruction, main and wrist camera images, and robot state. The simulator scores each episode. Frozen test trajectories stay out of training and model selection.
4. **Collect again.** In round two, the first student starts each trial. The teacher takes over unfinished trials. Researchers pool experience from both rounds and train the second student from the same π0.5 base checkpoint.

## How often does the student succeed on its own?

The [frozen Goal Swap test](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=en#student) covers 10 tasks and 100 held-out initial states. Each policy gets eight trials per state, for 800 episodes. The table shows five selected policies.

| Policy | Successes | Solo success rate |
|---|---:|---:|
| SFT on self-collected successes only | 378/800 | 47.25% |
| Group relative policy optimization (GRPO) alone | 387/800 | 48.38% |
| First student trained on self-collected successes and demonstrations | 501/800 | **62.63%** |
| Second student retrained on both rounds of experience | 546/800 | **68.25%** |
| First student with 80 additional GRPO updates | 591/800 | **73.88%** |

The first student scored **14.25 percentage points** above GRPO alone. Retraining on both rounds and continuing the first student with GRPO were separate experiments with different data and training budgets.

**Where did demonstrations help?** The first student and the self-only baseline used the same base model and frame count. We grouped tasks after evaluation by whether self-collection had supplied any successes. On the four uncovered tasks, the score rose from 0/320 to **134/320 (41.88%)**. The other six tasks saw 11 fewer successes in total, leaving a net gain of 123. Demonstrations also expanded task coverage, so we cannot isolate the contribution of teacher reasoning.

## What changed when the student returned to collection?

The base policy went first in round one. The first student took its place in round two. We matched [148 pairs of development trials](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=en#rounds) by task, registered initial state, and the number of steps allowed before handoff.

| Collection outcome | Round one | Round two |
|---|---:|---:|
| Completed before handoff | 0 | 38 |
| Teacher took over | 148 | 110 |
| Completed after handoff | 35 | 35 |
| Total successes | 35/148 | 73/148 |

Teacher interventions fell by **25.7%**. Both rounds had the same number of successful rescues. All 38 additional successes came before handoff. Furniture positions, first-action noise, and the teacher's policy also changed, so we cannot attribute the entire difference to the student.

On the frozen solo test, the second student improved on five tasks, tied on three, and regressed on two. Scores moved in opposite directions for two objects placed on the same cabinet.

| Two tasks from the frozen test | First student | Second student | Change in successes |
|---|---:|---:|---:|
| Place the wine bottle on top of the cabinet | 11/80 | 44/80 | +33 |
| Place the bowl on top of the cabinet | 77/80 | 37/80 | −40 |

The second student also learned from trials outside the matched subset. The training set grew from 69,718 to 134,786 frames. A separate experiment held the training budget fixed to study demonstrations and replay.

## What do demonstrations and replay change at a fixed budget?

The [ablation study](https://ziyuezhang0731.github.io/VLA-Praxis/?lang=en#budget) compared four recipes using the same base model and the same five training seeds. All 20 students saw the same number of samples and received 1,632 updates each. Demonstrations began at reset and excluded takeovers. Replay used successful trials from the original Goal and Spatial suites.

Each cell shows the mean success rate across five seeds. All recipes include self-collected successes. Bold marks the highest rate in each row.

| Evaluation | Self only | Add replay | Add demos | Add both | Trials per cell |
|---|---:|---:|---:|---:|---:|
| Goal Swap development set | 43.0% | 43.1% | **69.4%** | 64.6% | 1,000 |
| Original Goal | 46.4% | 90.0% | 55.5% | **94.9%** | 1,000 |
| Original Spatial | 64.9% | 98.1% | 76.2% | **98.8%** | 1,000 |
| Recombined object placements (P3) | 30.4% | 32.6% | 41.0% | **47.4%** | 500 |
| Independent layouts (P4) | 38.6% | 43.4% | 46.8% | **55.4%** | 500 |

- **Demonstrations filled gaps in self-collection.** Without replay, adding demonstrations raised success by **26.4 percentage points** on the Goal Swap development set. This set uses different initial states from the frozen test above.
- **Replay helped retain earlier skills.** With the demonstration share fixed, replay raised success by 39.4 percentage points on original Goal and 22.6 on original Spatial. Success rose by **8.6 points** on independent layouts but fell by **4.8 points** on the Goal Swap development set.

The table covers 16,000 student episodes. Another 200 reference episodes from the base policy on P3 and P4 bring the study total to 16,200.

## Distributed training and inference

- **Concurrent collection.** Multiple vLLM planners run alongside perception and policy services on one host. As each simulation finishes, the scheduler assigns the next trial to an available instance and tracks how much time each group has used.
- **Paired SFT.** RLinf, Ray, and PyTorch FSDP distribute sampling positions across processes on one host. Demonstrations and replay replace disjoint sets of positions. The audit checks that each position appears once per epoch, that paired runs follow the same index order, and that gradient norms are finite.
- **GRPO post-training.** Before computing relative advantages, the system checks that each group shares an approved task and initial state index. The training loop monitors gradients and disk space, can pause on low storage, and verifies checkpoint shards and file hashes before resuming.

## Limits of the evidence

These experiments change layouts in existing LIBERO simulation tasks. On a separate Spatial Swap test, the first student scored below GRPO alone. We reran one episode and report the comparison descriptively. Researchers chose the tasks, handoff limits, and update rules. We have yet to test new tasks, physical robots, or policies that decide when to seek help or retrain.

## Clone and run

Install Git and Python 3.10 or later. The offline checks and local preview use the Python standard library.

```sh
git clone https://github.com/ZIYUEZHANG0731/VLA-Praxis.git
cd VLA-Praxis
python3 -X utf8 -I -S -B tests/run.py
python3 -B tools/preview.py
```

Look for `All public offline checks passed`. Open the [local study](http://127.0.0.1:8000/?lang=en) to explore nine cases with 22 simulation clips and a narrated Mandarin film. Press `Ctrl+C` to stop the server.

The public examples use synthetic inputs to check the code and cannot reproduce the historical scores. The repository excludes episode-level and per-seed records, raw training data, full experiment configurations, and model weights. See the [deployment guide](REPRODUCE.md) to host the site or connect your own training environment.

## Explore the code

| Question | Implementation and guide |
|---|---|
| How are trials scheduled and control handed over? | [Collection](experience/README.md) · [Scheduler](experience/code/g5_collect.py) · [Handoff](experience/code/handoff.py) |
| How are actions attributed and trajectories split? | [Filtering and LeRobot export](experience/code/g5_export.py) |
| How are training mixtures and sampling order checked? | [SFT](training/README.md) · [Indexed worker](training/p2_indexed_worker.py) · [Sampling audit](training/audit.py) |
| How does GRPO restrict starts and resume training? | [Run guide](training/grpo/README.md) · [Checkpoint checks](training/grpo/guards.py) |
| How are scenes built and scored? | [Simulation scenes](scenes/README.md) · [Solo evaluation](evaluation/README.md) |
| How can I compare policies on the same starts? | [Paired tests, stratified bootstrap intervals, and Holm correction](replication/README.md) |

## License and citation

The [MIT License](LICENSE) covers the original code and accompanying software documentation. For academic use, please cite [VLA Praxis](CITATION.cff). See [copyright and research use](NOTICE.md) for result tables, images, and videos, and [third-party notices](THIRD_PARTY.md) for the underlying models, frameworks, and simulators.
