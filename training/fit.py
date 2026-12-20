"""Verify one arm of a local plan. Training requires --run and an external RLinf configuration."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_indices import ARMS, VERSION, Schedule, Shares, check
from prepare import build


def read_plan(folder, arm):
    folder = folder.resolve()
    saved = json.loads((folder / "plan.json").read_bytes())
    data = Path(saved["data"]) if saved["data"] is not None else None
    check(data is None or data.is_absolute(), "export with an absolute dataset root")
    check(saved.get("version") == VERSION, "unsupported plan version, export again")
    slots, plan = build(data, Schedule(**saved["schedule"]), Shares(**saved["shares"]))
    check(saved == plan, "plan or segment metadata changed, export again")
    slotfile = folder / "slots.json"
    check(
        hashlib.sha256(slotfile.read_bytes()).hexdigest() == plan["slots_sha256"],
        "slot table changed, export again",
    )
    check(arm in ARMS, "unknown arm")
    return plan, slotfile, sorted({name for name, _ in slots[arm]})


def placement(schedule):
    # Ray's visible logical devices are numbered from zero on this single node.
    return "0" if schedule.ranks == 1 else f"0-{schedule.ranks - 1}"


def plan_environment(plan):
    schedule = Schedule(**plan["schedule"])
    return {
        "PRAXIS_DATA": plan["data"],
        "PRAXIS_SCHEDULE": json.dumps(plan["schedule"]),
        "PRAXIS_BOUNDARIES": json.dumps(plan["boundaries_sha256"]),
        "PRAXIS_MICRO_BATCH": str(schedule.micro_batch),
        "PRAXIS_GLOBAL_BATCH": str(schedule.global_batch),
        "PRAXIS_PLACEMENT": placement(schedule),
        "PRAXIS_EPOCHS": str(schedule.epochs),
        "PRAXIS_UPDATES": str(plan["total_updates"]),
    }


def check_devices(mask, ranks):
    devices = mask.split(",")
    check(
        len(devices) == ranks
        and all(d.isascii() and d.isdecimal() for d in devices)
        and len({int(d) for d in devices}) == ranks,
        "set CUDA_VISIBLE_DEVICES to one distinct local device index per rank",
    )


def check_inputs(cfg, plan, names):
    data = Path(plan["data"])
    schedule = Schedule(**plan["schedule"])
    actor = cfg.actor
    model = Path(actor.model.model_path)
    norm = Path(actor.model.openpi_data.norm_stats_path)
    output = Path(cfg.runner.logger.log_path)
    check(model.is_absolute() and model.is_dir(), "missing absolute model directory")
    check(norm.is_absolute() and norm.is_file(), "missing absolute normalization path")
    check(output.is_absolute() and not output.exists(), "use a new absolute log directory")
    check(type(actor.seed) is int and actor.seed >= 0, "expected a non-negative integer seed")
    check(
        cfg.cluster.num_nodes == 1
        and cfg.cluster.component_placement["actor,env,rollout"] == placement(schedule),
        "use the logical device placement from the plan",
    )
    expected = {
        "micro batch": (actor.micro_batch_size, schedule.micro_batch),
        "global batch": (actor.global_batch_size, schedule.global_batch),
        "epochs": (cfg.runner.max_epochs, schedule.epochs),
        "runner steps": (cfg.runner.max_steps, plan["total_updates"]),
        "optimizer steps": (actor.optim.total_training_steps, plan["total_updates"]),
    }
    for field, (value, target) in expected.items():
        check(type(value) is int and value == target, f"{field} differs from plan")
    check(list(cfg.data.train_data_paths) == [str(data / "g5_f")], "incorrect base dataset path")
    norm_sha = hashlib.sha256(norm.read_bytes()).hexdigest()
    for name in names:
        folder = data / ("g5_" + name)
        check((folder / "meta/info.json").is_file(), "missing LeRobot dataset " + name)
        receipt = json.loads((folder / "g5_dataset_receipt.json").read_bytes())
        check(
            receipt["arm"] == name
            and receipt["frame_count"] == plan["sizes"][name]
            and receipt["episode_count"] == plan["episode_counts"][name]
            and receipt["reused_rft_frames"] == 0,
            "dataset receipt differs from manifest " + name,
        )
        check(receipt["norm_source_sha256"] == norm_sha, "normalization mismatch " + name)
    return output


def train(config, arm, plan, slotfile, names):
    check(plan["data"] is not None, "synthetic plans cannot start training")
    schedule = Schedule(**plan["schedule"])
    check_devices(os.environ.get("CUDA_VISIBLE_DEVICES", ""), schedule.ranks)
    rl = Path(os.environ["PRAXIS_RLINF"]).resolve()
    check((rl / "examples/sft/train_vla_sft.py").is_file(), "RLinf source checkout missing")
    paths = [str(HERE), str(rl), str(HERE.parent / "experience/code")]
    sys.path[:0] = paths
    old = os.environ.get("PYTHONPATH", "")
    os.environ.update(
        PRAXIS_SLOTS=str(slotfile),
        PRAXIS_ARM=arm,
        PRAXIS_ARM_SHA=plan["arms"][arm]["sha256"],
        **plan_environment(plan),
        PRAXIS_SIZES=json.dumps(plan["sizes"]),
        PYTHONPATH=os.pathsep.join(paths + ([old] if old else [])),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_IB_DISABLE="1",
        RAY_USAGE_STATS_ENABLED="0",
        WANDB_MODE="disabled",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        JAX_PLATFORMS="cpu",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    os.environ.pop("RAY_ADDRESS", None)
    from loopback import ray_loopback_only

    ray_loopback_only()
    import ray
    from examples.sft import train_vla_sft as official
    from omegaconf import OmegaConf
    from p2_indexed_worker import AuditedSftWorker

    cfg = OmegaConf.load(config)
    OmegaConf.resolve(cfg)
    output = check_inputs(cfg, plan, names)
    output.mkdir(exist_ok=False, parents=True)
    official.FSDPVlaSftWorker = AuditedSftWorker
    native_init = ray.init
    tmp = tempfile.mkdtemp(prefix="px-", dir="/tmp")
    os.environ["RAY_TMPDIR"] = tmp

    def init_ray(**kwargs):
        if "address" in kwargs or ray.is_initialized():
            return native_init(**kwargs)
        return native_init(
            address="local",
            _node_ip_address="127.0.0.1",
            include_dashboard=False,
            _temp_dir=tmp,
            num_gpus=schedule.ranks,
            **kwargs,
        )

    ray.init = init_ray
    try:
        official.main.__wrapped__(cfg)
    finally:
        ray.init = native_init
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory exported by prepare.py")
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--config", type=Path, help="trusted, fully composed local RLinf YAML")
    parser.add_argument("--run", action="store_true", help="start training on the explicitly allocated local devices")
    args = parser.parse_args()
    if args.run != bool(args.config):
        parser.error("use --run and --config together")
    selected = read_plan(args.folder, args.arm)
    print(f"Verified arm {args.arm} and slot table. Sources: {', '.join(selected[2])}", flush=True)
    if args.run:
        if selected[0]["data"] is None:
            parser.error("synthetic plans cannot start training")
        train(args.config, args.arm, *selected)
