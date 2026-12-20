"""Run configured H2′ acceptance keys and account for each native DEV action."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import time

import agent as native
import dev_rpc
from g5_capacity import case_roots, output_root
from g5_config import PLAN, SWAP, check_resets
from g5_launch import CODE, MEMORY, RUN, next_dir, space, status, environment as child_environment
from g5_planner import PlannerProxy

KEYS = PLAN.acceptance
WALL_LIMIT = PLAN.wall_seconds


class ServiceLost(RuntimeError):
    pass


def quantile(values, p):
    if not values:
        return None
    values = sorted(values)
    i = (len(values) - 1) * p
    lower = int(i)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (i - lower)


def locate(case, prefix):
    if not prefix.get("handoff"):
        return None
    for tool in native.rows(case / "tools.jsonl"):
        if tool["name"] in (
            "view_env_state",
            "back_project",
            "segment",
            "view_camera_meta",
            "read_image",
        ):
            requested = tool["args"].get("step", -1)
            return {
                "tool": tool["name"],
                "step": requested,
                "latest": requested in (-1, None)
                or (
                    requested == prefix["latest_state_step"]
                    and tool["policy_steps"] == prefix["steps"]
                ),
                "round": tool["round"],
                "policy_steps": tool["policy_steps"],
            }
    return {"latest": False}


def existing(family):
    receipts = sorted(family.glob("attempt_*/episode.json"))
    if len(receipts) > 1:
        raise RuntimeError(f"Duplicate valid results: {family}")
    return native.read(receipts[0]) if receipts else None


def execute(
    case, arm, task, trial, repeat, prefix_steps, planner_gpu, backend, obs, env_gpu, stage
):
    assert planner_gpu in {1, 2, 3} and env_gpu in {0, 1}
    seed = PLAN.teacher_seed(stage, arm, task, trial, repeat, prefix_steps)
    env = child_environment(env_gpu, case)
    env.update(
        G5_CASE_SUITE=SWAP,
        G5_CASE_SPLIT="DEV",
        G5_STAGE=stage,
        G5_REPEAT=str(repeat),
        G5_CASE_TASK=str(task),
        G5_CASE_TRIAL=str(trial),
        G5_HARNESS_MODE=arm,
        G5_EPISODE_SEED=str(seed),
        G5_PREFIX_STEPS=str(prefix_steps),
    )
    port = native.port()
    environment = [
        str(native.RUNTIME),
        "-B",
        str(CODE / "g5_env.py"),
        "--suite",
        SWAP,
        "--task",
        str(task),
        "--seed",
        str(trial),
        "--max-episode-steps",
        str(PLAN.limits["teacher"]),
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    (case / "notes").mkdir()
    flywheel = case / "flywheel"
    native.write(
        case / "case.json",
        {
            "stage": stage,
            "harness": arm,
            "task": task,
            "trial": trial,
            "repeat": repeat,
            "episode_seed": seed,
            "K": prefix_steps,
            "environment": environment,
            "planner_gpu": planner_gpu,
            "env_gpu": env_gpu,
        },
    )
    simulator = client = None
    start = time.monotonic()
    try:
        simulator = native.spawn(environment, env_gpu, case / "env.log", env)
        native.wait_http(simulator, port)
        with PlannerProxy(case, seed, backend) as proxy:
            client_command = [
                str(native.API),
                "-B",
                str(CODE / "g5_client.py"),
                "--robot",
                "libero",
                "--libero-type",
                "pro",
                "--suite",
                SWAP,
                "--task",
                str(task),
                "--seed",
                str(trial),
                "--planner",
                "api",
                "--model",
                "openai-chat:" + native.MODEL,
                "--base-url",
                proxy,
                "--reasoning-effort",
                "none",
                "--max-tokens",
                "8192",
                "--max-turns",
                "100",
                "--planner-timeout-s",
                str(WALL_LIMIT),
                "--max-episode-steps",
                str(PLAN.limits["teacher"]),
                "--memory-profile",
                "local",
                "--memory-dir",
                str(MEMORY),
                "--env-endpoint",
                f"http://127.0.0.1:{port}",
                "--vla-endpoint",
                f"http://127.0.0.1:{obs['pi'][1]}",
                "--sam3-endpoint",
                f"http://127.0.0.1:{obs['sam'][1]}",
                "--output-dir",
                str(case / "native"),
                "--collect-flywheel-data",
                "--flywheel-root",
                str(flywheel),
            ]
            native.write(case / "client_command.json", client_command)
            ready = time.monotonic()
            client = native.spawn(
                client_command, None, case / "agent.log", {**env, "CUDA_VISIBLE_DEVICES": ""}
            )
            ret = native.wait_client(client, WALL_LIMIT + 600)
            finished = time.monotonic()
        transcripts = list((case / "native").glob("transcript*.json"))
        if ret or len(transcripts) != 1:
            raise RuntimeError(f"Agent rc={ret}, transcripts={len(transcripts)}")
        if (case / "planner_errors.jsonl").is_file() or (case / "boundary.jsonl").is_file():
            raise RuntimeError(f"Planner or scope error: {case}")
        if any(event >= start for event in native.CROSS):
            raise RuntimeError("GPU assignment violation during this case")
        result = native.read(transcripts[0])
        steps = native.rows(case / "native_steps.jsonl")
        assert all(row["step"] == i for i, row in enumerate(steps, 1))
        terminal = next((row["step"] for row in steps if row["terminated"]), None)
        success = terminal is not None
        truncated = any(row["truncated"] for row in steps)
        error = result.get("error")
        if error and not (
            success
            or error.startswith("planner timed out after")
            or (truncated and "terminated episode" in error)
        ):
            raise RuntimeError(error)
        keys = native.rows(case / "initial_key.jsonl")
        check_resets(keys, task, trial)
        p = native.read(case / "vla_prefix.json") if arm == "H2p" else {}
        if p.get("handoff"):
            assert p["latest_state_step"] > 0 and p["steps"] == prefix_steps
        if arm == "H2p":
            assert bool(p["terminated"]) == bool(success and terminal <= p["steps"])
        export = list(flywheel.glob("**/transitions.npz"))
        if success and len(export) != 1:
            raise RuntimeError(f"Successful case must have 1 native flywheel export: {len(export)}")
        stats = result.get("stats", {})
        request = native.rows(case / "planner.jsonl")
        marks = native.rows(case / "physics.jsonl")
        guidance = native.rows(case / "guides.jsonl")
        row = {
            "collection_sha256": PLAN.signature,
            "harness": arm,
            "task_id": task,
            "initial_state_id": trial,
            "repeat": repeat,
            "seed": seed,
            "success": success,
            "first_terminated_step": terminal,
            "steps": len(steps),
            "truncated": truncated,
            "planner_note": error,
            "pi05_prefix": p,
            "first_location": locate(case, p),
            "wall_s": finished - start,
            "agent_wall_s": finished - ready,
            "start_unix_s": time.time() - (time.monotonic() - start),
            "end_unix_s": time.time() - (time.monotonic() - finished),
            "planner_turns": int(stats.get("turns_used") or 0),
            "planner_input_tokens": int(stats.get("total_input_tokens") or 0),
            "planner_output_tokens": int(stats.get("total_output_tokens") or 0),
            "planner_request_count": len(request),
            "planner_gpu": planner_gpu,
            "planner_cached_tokens": sum(
                (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                for r in request
            ),
            "pi_wait_s": [r["wait_s"] for r in native.rows(case / "pi.jsonl")],
            "sam_wait_s": [r["wait_s"] for r in native.rows(case / "sam.jsonl")],
            "initial_state_sha256": keys[0]["state_vector_sha256"],
            "reset_count": len(native.rows(case / "env_resets.jsonl")),
            "physical_reset_digests": marks,
            "guide_attempts": len(guidance),
            "guide_successes": sum(x["success"] for x in guidance),
            "io_denials": len(native.rows(case / "io_denied.jsonl")),
            "case": str(case),
            "transcript": str(transcripts[0]),
            "flywheel": str(export[0].parent) if export else None,
        }
        native.write(case / "episode.json", row)
        return row
    finally:
        native.stop(client)
        native.stop(simulator)


def run_case(stage, arm, key, repeat, prefix, gpu, obs, engines, env_gpu):
    task, trial = key
    name = f"{arm}_t{task}_s{trial}_r{repeat}"
    seen = [record for root in case_roots(stage) if (record := existing(root / name)) is not None]
    if len(seen) > 1:
        raise RuntimeError(f"Duplicate valid results across volumes: {stage}/{name}")
    if seen:
        if PLAN.check_teacher(stage, seen[0]) != (arm, key, repeat):
            raise ValueError("Existing receipt belongs to another teacher case")
        return seen[0]
    family = output_root() / "code" / "cases" / stage / name
    since = time.monotonic()
    services = [*obs.values(), *engines.values()]
    while not native.SHUTDOWN.is_set():
        if any(p.poll() is not None for p, _ in services):
            raise ServiceLost(f"A shared service stopped while dispatching {family}")
        space()
        attempt = next_dir(family, "attempt")
        try:
            return execute(
                attempt, arm, task, trial, repeat, prefix, gpu, engines[gpu][1], obs, env_gpu, stage
            )
        except Exception as exc:
            native.write(
                attempt / "infra_error.json", {"error": repr(exc), "time": dev_rpc.stamp()}
            )
            print(f"{stage}: {attempt.parent.name}: {exc!r}", flush=True)
            if (attempt / "boundary.jsonl").is_file():
                native.SHUTDOWN.set()
                raise
            if time.monotonic() - since >= 7200:
                raise RuntimeError(f"Case blocked for two hours: {family}") from exc
            native.SHUTDOWN.wait(10)
    raise RuntimeError("G5 supervision stopped")


def summarize_m1(rows, baseline_per_hour=None):
    handoffs = [r for r in rows if r["pi05_prefix"].get("handoff")]
    layout_wall = max(r["end_unix_s"] for r in rows) - min(r["start_unix_s"] for r in rows)
    pi_queue = [s for r in rows for s in r["pi_wait_s"]]
    sam_queue = [s for r in rows for s in r["sam_wait_s"]]
    early = sum(r["pi05_prefix"].get("terminated", False) for r in rows)
    latest = sum(r["first_location"]["latest"] for r in handoffs)
    rate = len(rows) * 3600 / layout_wall
    if baseline_per_hour is not None and not (
        math.isfinite(baseline_per_hour) and baseline_per_hour > 0
    ):
        raise ValueError("Baseline throughput must be positive and finite")
    ratio = rate / baseline_per_hour if baseline_per_hour is not None else None
    ok = latest / len(handoffs) >= 0.90 if handoffs else None
    layout = (
        ratio is not None
        and ratio >= 1.30
        and bool(pi_queue)
        and quantile(pi_queue, 0.95) < 1
        and (not sam_queue or quantile(sam_queue, 0.95) < 1)
    )
    return {
        "collection_sha256": PLAN.signature,
        "keys": len(rows),
        "successes": sum(r["success"] for r in rows),
        "prefix_successes": early,
        "handoffs": len(handoffs),
        "first_location_latest": latest,
        "handoff_accepted": ok,
        "pi_queue_p95_s": quantile(pi_queue, 0.95),
        "pi_request_count": len(pi_queue),
        "sam_queue_p95_s": quantile(sam_queue, 0.95),
        "sam_request_count": len(sam_queue),
        "throughput_episode_per_hour": rate,
        "baseline_per_hour": baseline_per_hour,
        "layout_ratio": ratio,
        "three_engine_layout_passed": layout,
        "wall_s": layout_wall,
        "d_DAg_slot_seconds": sum(r["wall_s"] for r in rows),
        "planner_input_tokens": sum(r["planner_input_tokens"] for r in rows),
        "planner_output_tokens": sum(r["planner_output_tokens"] for r in rows),
    }


def m1(obs, engines, baseline_per_hour=None):
    pools = {gpu: ThreadPoolExecutor(max_workers=2) for gpu in engines}
    completed = []
    status("m1_h2p", done=0, total=len(KEYS))
    try:
        pending = [
            pools[gpu].submit(run_case, "m1_h2p", "H2p", key, 1, PLAN.prefix(1), gpu, obs, engines, 0)
            for i, key in enumerate(KEYS)
            for gpu in [list(engines)[i % len(engines)]]
        ]
        for job in as_completed(pending):
            completed.append(job.result())
            status(
                "m1_h2p",
                done=len(completed),
                total=len(KEYS),
                successes=sum(r["success"] for r in completed),
            )
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
    assert len({(r["task_id"], r["initial_state_id"]) for r in completed}) == len(KEYS)
    with (RUN / "m1_h2p_episodes.jsonl").open("x") as f:
        for row in sorted(completed, key=lambda r: (r["task_id"], r["initial_state_id"])):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize_m1(completed, baseline_per_hour)
    native.write(RUN / "m1_h2p_summary.json", summary)
    status("m1_h2p_complete", **summary)
    return summary
