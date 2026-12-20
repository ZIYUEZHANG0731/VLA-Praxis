"""Interleave the two DEV collection arms and stop on measured slot occupancy."""

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import argparse
import json
import itertools
import math
import os
from pathlib import Path
import signal
import threading
import time

import agent as native
import dev_rpc
from g5_capacity import case_roots, output_root, require_run_paths, StorageFloor
from g5_cases import WALL_LIMIT, run_case
from g5_config import PLAN
from g5_launch import RUN, monitor, next_dir, services, space


def candidates(stage):
    if stage not in ("m2_collect", "d2"):
        raise ValueError("Unknown collection stage")
    accepted = set(PLAN.acceptance)
    for repeat in itertools.count(1):
        k = PLAN.prefix(repeat)
        for i, key in enumerate(PLAN.teacher_grid(repeat)):
            if stage == "d2":
                yield "H2p", key, repeat, k
                continue
            arms = ("H1", "H2p") if (i + repeat) % 2 else ("H2p", "H1")
            for arm in arms:
                if not (arm == "H2p" and repeat == 1 and key in accepted):
                    yield arm, key, repeat, k if arm == "H2p" else 0


def summarize(stage, done, initial, wall, phase, target_seconds):
    data = {}
    for arm in ("H2p",) if stage == "d2" else ("H1", "H2p"):
        combined = initial[arm] + done[arm]
        in_scope = [r for r in combined if r["success"]]
        data[arm] = {
            "episode_count": len(combined),
            "successful": len(in_scope),
            "prefix_successes": sum(
                (r.get("pi05_prefix") or {}).get("terminated", False) for r in combined
            ),
            "inherited": len(initial[arm]),
            "slot_seconds": sum(r["wall_s"] for r in combined),
            "env_steps": sum(r["steps"] for r in combined),
            "input_tokens": sum(r["planner_input_tokens"] for r in combined),
            "output_tokens": sum(r["planner_output_tokens"] for r in combined),
        }
    native.write(
        RUN / f"{stage}_status.json",
        {
            "collection_sha256": PLAN.signature,
            "phase": phase,
            "arms": data,
            "wall_s": wall,
            "target_slot_seconds": target_seconds,
            "time": dev_rpc.stamp(),
        },
    )
    return data


def completed_rows(stage):
    recorded = {}
    for root in case_roots(stage):
        for path in root.glob("*/*/episode.json"):
            row = native.read(path)
            key = PLAN.check_teacher(stage, row)
            if key in recorded:
                raise RuntimeError(f"Duplicate successful episode receipt: {stage}/{key}")
            recorded[key] = row
    return recorded


def dispatch(stage, observations, engines, env_gpu, target_seconds):
    initial = defaultdict(list)
    if stage == "m2_collect":
        initial["H2p"] = native.rows(RUN / "m1_h2p_episodes.jsonl")
        PLAN.check_teacher_rows("m1_h2p", initial["H2p"])
    recorded = completed_rows(stage)
    done = defaultdict(list)
    for row in recorded.values():
        done[row["harness"]].append(row)
    total = {a: sum(r["wall_s"] for r in initial[a] + done[a]) for a in ("H1", "H2p")}
    arms = ("H2p",) if stage == "d2" else ("H1", "H2p")
    started = time.monotonic()
    upstream = iter(candidates(stage))
    buffers = {arm: [] for arm in arms}
    rotation = iter(itertools.cycle(arms))
    stopped = set()
    storage_wait = False
    jobs = {}
    gpu_count = {gpu: 0 for gpu in engines}
    occupied = {arm: 0 for arm in arms}

    def candidate_for(arm):
        while not buffers[arm]:
            new_arm, key, rep, k = next(upstream)
            if (
                (new_arm, key, rep) not in recorded
                and new_arm not in stopped
                and total[new_arm] < target_seconds
            ):
                buffers[new_arm].append((key, rep, k))
        return buffers[arm].pop(0)

    with ThreadPoolExecutor(max_workers=2 * len(engines)) as pool:
        while True:
            for gpu in engines:
                while gpu_count[gpu] < 2 and not storage_wait and not native.SHUTDOWN.is_set():
                    choices = [
                        arm
                        for arm in arms
                        if total[arm] < target_seconds
                        and arm not in stopped
                        and (target_seconds - total[arm] > WALL_LIMIT or occupied[arm] == 0)
                    ]
                    if not choices:
                        break
                    arm = next(rotation)
                    if arm not in choices:
                        arm = choices[0]
                    key, repeat, k = candidate_for(arm)
                    f = pool.submit(
                        run_case, stage, arm, key, repeat, k, gpu, observations, engines, env_gpu
                    )
                    jobs[f] = (gpu, arm)
                    gpu_count[gpu] += 1
                    occupied[arm] += 1
            if not jobs:
                break
            finished, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in finished:
                gpu, arm = jobs.pop(job)
                gpu_count[gpu] -= 1
                occupied[arm] -= 1
                try:
                    row = job.result()
                except StorageFloor:
                    storage_wait = True
                except Exception as error:
                    if any(
                        p.poll() is not None for p, _ in [*observations.values(), *engines.values()]
                    ):
                        raise
                    stopped.add(arm)
                    native.record(RUN, f"{stage}_stopped_arms", {"arm": arm, "reason": repr(error)})
                else:
                    done[arm].append(row)
                    total[arm] += row["wall_s"]
            summarize(stage, done, initial, time.monotonic() - started, "running", target_seconds)
    if storage_wait and any(total[arm] < target_seconds for arm in arms):
        # Completed episode receipts remain the resume cursor. Seal only after
        # the budget closes or the line stops for a non-storage reason.
        summarize(
            stage, done, initial, time.monotonic() - started, "waiting_storage", target_seconds
        )
        print(f"{stage} paused at storage limit. Episode receipts retained.", flush=True)
        return
    records = [r for arm in arms for r in done[arm]]
    phase = (
        "complete"
        if not native.SHUTDOWN.is_set() and all(total[a] >= target_seconds for a in arms)
        else "partial"
    )
    target = RUN / f"{stage}_episodes.jsonl"
    if not target.exists():
        with target.open("x") as f:
            for row in sorted(
                records,
                key=lambda r: (r["harness"], r["repeat"], r["task_id"], r["initial_state_id"]),
            ):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(stage, done, initial, time.monotonic() - started, phase, target_seconds)
    return summary


def main(stage, prefix_model, target_seconds):
    if not math.isfinite(target_seconds) or target_seconds <= 0:
        raise ValueError("Specify a positive, finite time budget per arm")
    require_run_paths()
    native.require_loopback()
    if stage not in ("m2_collect", "d2") or (stage == "d2") != bool(prefix_model):
        raise ValueError("Only round two requires --prefix-model")
    if os.environ.get("G5_PREFIX_MODEL"):
        raise ValueError("Use --prefix-model explicitly instead of an inherited model override")
    if prefix_model:
        os.environ["G5_PREFIX_MODEL"] = str(prefix_model.resolve(strict=True))
    if (RUN / f"{stage}_episodes.jsonl").exists():
        raise FileExistsError("Existing collection receipts require a separate run")
    accepted = native.read(RUN / "m1_h2p_summary.json")
    PLAN.check_receipt(accepted)
    if accepted["handoff_accepted"] is not True:
        raise ValueError("The teacher handoff check did not pass")
    space()
    threading.Thread(target=monitor, daemon=True).start()
    gpus = (1, 2, 3) if accepted["three_engine_layout_passed"] else (2, 3)
    env_gpu = 0 if len(gpus) == 3 else 1
    last = 0
    last_progress = time.monotonic()
    while not native.SHUTDOWN.is_set():
        with ExitStack() as stack:
            output = next_dir(output_root(), f"{stage}_services")
            try:
                obs, engines = services(stack, output, gpus)
                dispatch(stage, obs, engines, env_gpu, target_seconds)
                return
            except (FileNotFoundError, ValueError):
                raise
            except Exception as error:
                print(f"{stage} recovery: {error!r}", flush=True)
                count = len(completed_rows(stage))
                if count > last:
                    last, last_progress = count, time.monotonic()
                if time.monotonic() - last_progress >= 7200:
                    raise
        native.SHUTDOWN.wait(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["m2_collect", "d2"])
    p.add_argument("--prefix-model", type=Path)
    p.add_argument("--run", action="store_true", required=True, help="start the GPU services")
    p.add_argument("--hours-per-arm", type=float, required=True, help="occupied slot-hours per arm")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: native.SHUTDOWN.set())
    main(a.stage, a.prefix_model, 3600 * a.hours_per_arm)
