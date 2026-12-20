"""Own the G5 loopback services and resume DEV work using recorded results."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import threading
import time

import agent as native
import dev_rpc
from g5_capacity import PUBLIC as RUN, ROOT, WORK, check_runtime, require_run_paths
from g5_config import PLAN

CODE = Path(__file__).resolve().parent

CACHE = WORK / "cache"
MEMORY = RUN / "empty_memory"
BASE_ENV = native.setup_env


def status(phase, **data):
    native.write(RUN / "status.json", {"phase": phase, **data, "updated": dev_rpc.stamp()})


def space():
    RUN.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (CACHE / "short").mkdir(parents=True, exist_ok=True)
    free = check_runtime()
    return free["public"], free["work"]


def environment(gpu, case=None):
    result = BASE_ENV(gpu, case)
    result.update(
        PRAXIS_COLLECTION_CONFIG=str(PLAN.path),
        G5_COLLECTION_SHA256=PLAN.signature,
        VLLM_RPC_BASE_PATH=str(CACHE / "short"),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        VLLM_HOST_IP="127.0.0.1",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_SOCKET_IFNAME="lo",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        G5_MEMORY=str(MEMORY),
        G5_MAIN_ROOT=str(RUN),
    )
    if case is None:
        result["G5_EPISODE_SEED"] = str(PLAN.seed("service", gpu) % (2**32))
    return result


def monitor():
    busmap = {
        b.strip().lower(): int(i)
        for i, b in (line.split(",") for line in native.nvidia("gpu", "index,pci.bus_id"))
    }
    while not native.SHUTDOWN.wait(10):
        try:
            with native.OWN_LOCK:
                own = native.OWN.copy()
            for line in native.nvidia("compute-apps", "pid,gpu_bus_id"):
                pid, bus = line.split(",")
                pid, gpu = int(pid), busmap[bus.strip().lower()]
                try:
                    group = os.getpgid(pid)
                    if group in own and gpu != own[group][1]:
                        native.CROSS.append(time.monotonic())
                        native.record(
                            RUN, "gpu_violation", {"pid": pid, "gpu": gpu, "group": group}
                        )
                        native.SHUTDOWN.set()
                except ProcessLookupError:
                    continue
        except (OSError, ValueError) as exc:
            native.record(RUN, "monitor_warning", {"error": repr(exc)})


def next_dir(parent, prefix):
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        candidate = parent / f"{prefix}_{number:04}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            number += 1


def planner_command(gpu, listen):
    model = Path(os.environ["PRAXIS_QWEN"]).resolve(strict=True)
    return [
        os.environ.get("PRAXIS_VLLM", "vllm"),
        "serve",
        str(model),
        "--served-model-name",
        native.MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(listen),
        "--seed",
        str(PLAN.seed("planner", gpu) % (2**32)),
        "--max-model-len",
        "262144",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
        "--max-num-seqs",
        "2",
        "--dtype",
        "bfloat16",
    ]


def engine(folder, gpu):
    listen = native.port()
    command = planner_command(gpu, listen)
    process = native.spawn(command, gpu, folder / f"vllm_gpu{gpu}.log", environment(gpu))
    return process, listen, command


def policy_command(listen, model=None):
    models = Path(os.environ.get("PRAXIS_MODELS", ROOT / "models"))
    path = (model or models / "RLinf-Pi05-LIBERO-130-fullshot-SFT").resolve(strict=True)
    script = "g5_pi.py" if model else "agent_components.py"
    return [
        str(native.RUNTIME),
        "-B",
        str(CODE / script),
        "pi",
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(listen),
        "--embodiment",
        "libero",
        "--model-path",
        str(path),
    ]


def services(stack, folder, gpus):
    native.require_loopback()
    observations = {}
    for kind in ("pi", "sam"):
        listen = native.port()
        cmd = [
            str(native.RUNTIME),
            "-B",
            str(CODE / "agent_components.py"),
            kind,
            "--transport",
            "http",
            "--host",
            "127.0.0.1",
            "--port",
            str(listen),
        ]
        if kind == "pi":
            override = os.environ.get("G5_PREFIX_MODEL")
            cmd = policy_command(listen, Path(override) if override else None)
        process = native.spawn(cmd, 0, folder / f"{kind}.log", environment(0))
        stack.callback(native.stop, process)
        observations[kind] = process, listen
        native.write(folder / f"{kind}.json", {"argv": cmd, "pid": process.pid, "gpu": 0})
    engines = {}
    for gpu in gpus:
        process, listen, cmd = engine(folder, gpu)
        stack.callback(native.stop, process)
        engines[gpu] = process, listen
        native.write(folder / f"gpu{gpu}.json", {"argv": cmd, "pid": process.pid, "gpu": gpu})
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(native.wait_http, *item) for item in observations.values()]
        jobs += [pool.submit(native.wait_http, *item, True) for item in engines.values()]
        for job in jobs:
            job.result()
    return observations, engines


def run_acceptance(baseline_per_hour=None):
    """Run the H2p acceptance grid once."""
    require_run_paths()
    if baseline_per_hour is not None and not (
        math.isfinite(baseline_per_hour) and baseline_per_hour > 0
    ):
        raise ValueError("Baseline throughput must be positive and finite")
    native.require_loopback()
    if (RUN / "m1_h2p_summary.json").exists() or (RUN / "m1_h2p_episodes.jsonl").exists():
        raise FileExistsError("Existing acceptance results need a separate run directory")
    if os.environ.get("G5_PREFIX_MODEL"):
        raise ValueError("M1 uses the parent model, without a prefix override")
    space()
    MEMORY.mkdir(exist_ok=True)
    note = MEMORY / "MEMORY.md"
    if not note.exists():
        note.touch(exist_ok=False)
    if note.stat().st_size or set(MEMORY.iterdir()) != {note}:
        raise ValueError("M1 requires empty memory")
    from g5_cases import m1

    threading.Thread(target=monitor, daemon=True).start()
    with ExitStack() as stack:
        bundle = next_dir(RUN, "m1_services")
        status("m1_starting_services", bundle=str(bundle))
        obs, engines = services(stack, bundle, (1, 2, 3))
        status("m1_services_ready", bundle=str(bundle))
        m1(obs, engines, baseline_per_hour)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Start the H2p acceptance collection.")
    parser.add_argument("--acceptance", action="store_true", required=True)
    parser.add_argument("--run", action="store_true", required=True, help="start the GPU services")
    parser.add_argument(
        "--baseline-per-hour", type=float, help="local reference throughput in episodes/hour"
    )
    args = parser.parse_args()
    run_acceptance(args.baseline_per_hour)
