"""Seeded ODE evaluation and parent trajectory collection on allowed keys."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import agent as native
import dev_rpc
from g5_config import ORIGINAL, PLAN, check_resets
from g5_launch import CODE, RUN, environment, policy_command, space
from g5_capacity import WORK, check_runtime, require_run_paths

LIBERO_SOURCE = Path(os.environ.get("PRAXIS_LIBERO", WORK / "src/LIBERO_g3")).resolve()
STANDARD = LIBERO_SOURCE / "libero/libero"
cases = PLAN.pure_cases


def rehearsal_frame_counts(rows):
    totals = dict.fromkeys(ORIGINAL, 0)
    for row in rows:
        if row["success"]:
            assert row["flywheel"] and row["steps"] == row["first_terminated_step"]
            totals[row["split"]] += row["steps"]
    return totals


def standard_config():
    config = RUN / "standard_libero_config"
    config.mkdir(exist_ok=True)
    path = config / "config.yaml"
    if not path.exists():
        data = {
            "benchmark_root": str(STANDARD),
            "bddl_files": str(STANDARD / "bddl_files"),
            "init_states": str(STANDARD / "init_files"),
            "datasets": str(STANDARD.parent / "datasets"),
            "assets": str(STANDARD / "assets"),
        }
        with path.open("x") as f:
            json.dump(data, f, indent=2)
    return config


def run_episode(case, label, key, gpu, listen):
    native.require_loopback()
    import imageio.v2 as imageio
    import numpy as np
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    from rpent.robots.components.pi05_vla_client import Pi05VLAClient
    from robots.libero.env_client import LiberoEnvClient

    split, suite, task, trial, repeat, limit = key
    episode_seed = PLAN.pure_seed(label, *key)
    env = environment(gpu, case)
    env.update(
        G5_CASE_SUITE=suite,
        G5_CASE_SPLIT=split,
        G5_MODEL=label,
        G5_REPEAT=str(repeat),
        G5_ACTION_LIMIT=str(limit),
        G5_CASE_TASK=str(task),
        G5_CASE_TRIAL=str(trial),
        G5_EPISODE_SEED=str(episode_seed),
        VLA_ALLOWED_PHYSICAL_GPUS=str(gpu),
    )
    if split in ORIGINAL:
        env.update(LIBERO_TYPE="standard", LIBERO_CONFIG_PATH=str(standard_config()))
        env["PYTHONPATH"] += os.pathsep + str(LIBERO_SOURCE)
    port = native.port()
    horizon = limit + 15
    cmd = [
        str(native.RUNTIME),
        "-B",
        str(CODE / "g5_env.py"),
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--suite",
        suite,
        "--task",
        str(task),
        "--seed",
        str(trial),
        "--max-episode-steps",
        str(horizon),
    ]
    native.write(case / "command.json", cmd)
    start = time.monotonic()
    child = native.spawn(cmd, gpu, case / "env.log", env)
    try:
        native.wait_http(child, port)
        simulator = LiberoEnvClient(
            HttpRpcClient(f"http://127.0.0.1:{port}"),
            expected_meta={
                "suite": suite,
                "task": task,
                "seed": trial,
                "max_episode_steps": horizon,
            },
        )
        model = Pi05VLAClient(HttpRpcClient(f"http://127.0.0.1:{listen}"), embodiment="libero")
        instruction = simulator.last_obs["task_descriptions"]
        keys = native.rows(case / "initial_key.jsonl")
        check_resets(keys, task, trial)
        first = None
        steps = calls = 0
        terminal = truncated = False
        if label in {"rft", "rehearsal"}:
            from robots.libero.flywheel import create_episode_writer

            data = create_episode_writer(
                {"root": str(case / "flywheel"), "suite": suite, "task_id": task, "seed": trial},
                simulator.last_obs,
            )
            data.begin_primitive("pi05_original")
        else:
            data = None
        video = case / "episode.mp4"
        with imageio.get_writer(
            video,
            fps=20,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=16,
            ffmpeg_log_level="error",
            output_params=["-threads", "1"],
        ) as writer:
            while steps < limit and not (terminal or truncated):
                if native.SHUTDOWN.is_set() or child.poll() is not None:
                    raise RuntimeError("Pure VLA worker interrupted")
                calls += 1
                actions = np.asarray(
                    model.predict(
                        simulator.last_obs,
                        options={
                            "mode": "eval",
                            "g5_trace": {
                                "case": str(case),
                                "seed": episode_seed,
                                "call": calls,
                                "round": 0,
                            },
                        },
                    )
                )
                assert actions.shape == (5, 7) and np.isfinite(actions).all()
                proposal = data.add_proposal(instruction, actions) if data is not None else None
                for index, action in enumerate(actions[: limit - steps]):
                    obs, reward, terminal, truncated, _info = simulator.step(action)
                    steps += 1
                    writer.append_data(np.ascontiguousarray(obs["main_images"], dtype=np.uint8))
                    if data is not None:
                        data.add_transition(
                            action,
                            obs,
                            reward,
                            terminal,
                            truncated,
                            vla_id=proposal,
                            proposal_index=index,
                        )
                    if terminal or truncated:
                        if terminal:
                            first = steps
                        break
        rows = native.rows(case / "native_steps.jsonl")
        assert len(rows) == steps and 0 < steps <= limit
        assert bool(first) == any(r["terminated"] for r in rows)
        assert not (case / "boundary.jsonl").exists() and not any(x >= start for x in native.CROSS)
        if data is not None:
            data.end_primitive()
            export = data.finalize() if first else None
        else:
            export = None
        row = {
            "collection_sha256": PLAN.signature,
            "model": label,
            "split": split,
            "suite": suite,
            "task_id": task,
            "initial_state_id": trial,
            "repeat": repeat,
            "episode_seed": episode_seed,
            "action_limit": limit,
            "steps": steps,
            "success": bool(first),
            "first_terminated_step": first,
            "truncated": bool(truncated),
            "policy_calls": calls,
            "instruction": instruction,
            "initial_state_sha256": keys[0]["state_vector_sha256"],
            "wall_s": time.monotonic() - start,
            "gpu": gpu,
            "flywheel": str(export) if export else None,
            "video": str(video),
            "video_sha256": dev_rpc.digest(video),
        }
        native.write(case / "episode.json", row)
        return row
    finally:
        native.stop(child)


def collect(label, model):
    """Serial driver for a fresh local collection. Each case gets a separate directory."""
    require_run_paths()
    native.require_loopback()
    # The parent imports the RPC clients from the same RPent checkout as its children.
    if str(native.R) not in sys.path:
        sys.path.insert(1, str(native.R))
    space()
    folder = RUN / "code" / "cases" / ("pure_" + label)
    receipts = RUN / f"pure_{label}_episodes.jsonl"
    if receipts.exists():
        raise FileExistsError(receipts)
    folder.mkdir(parents=True, exist_ok=False)
    listen = native.port()
    policy = native.spawn(policy_command(listen, model), 0, folder / "pi.log", environment(0))
    try:
        native.wait_http(policy, listen)
        with receipts.open("x") as output:
            for index, key in enumerate(cases(label)):
                check_runtime()
                if policy.poll() is not None:
                    raise RuntimeError("Local policy service exited")
                case = folder / f"episode_{index:04d}"
                case.mkdir()
                row = run_episode(case, label, key, 1, listen)
                output.write(json.dumps(row) + "\n")
                output.flush()
    finally:
        native.stop(policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview a collection grid or run it locally")
    parser.add_argument(
        "label", choices=["rft", "rehearsal", "a", "f", "d_BC", "d_DAg", "d_mix", "d2",
                          "e", "e80", "g", "dose1", "dose2"]
    )
    parser.add_argument("--model", type=Path, help="Student checkpoint for student evaluation")
    parser.add_argument("--run", action="store_true", help="Start the policy and simulator")
    args = parser.parse_args()
    print(f"{args.label}: {sum(1 for _ in cases(args.label))} candidate episodes")
    if args.run:
        if (args.label in {"rft", "rehearsal", "a"}) == bool(args.model):
            parser.error("Supply --model only for student evaluations")
        collect(args.label, args.model)
