"""Run the synthetic GRPO checks or explicitly launch a local, offline RLinf job."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from grpo.driver import Run, StoragePause, guarded_runner
from grpo.guards import Checkpoints, Metrics, ResetPool, file_digest, positive, require


def demo():
    pool = ResetPool({"suite": "toy", "trial_counts": [3, 2],
                      "train": [[0, 2], [1, 0]], "held_out": [[0, 1]]})
    pool.check([2, 2, 3, 3], 2, 4, [(0, 2), (0, 2), (1, 0), (1, 0)])
    metrics = Metrics(limit=1.5, patience=2)
    metrics.observe({"train/grad_norm": 0.5})
    metrics.finish_step()

    def synthetic_actor(actor, step):
        (actor / "model_state_dict").mkdir()
        (actor / "model_state_dict/full_weights.pt").write_bytes(b"toy weights")
        (actor / "dcp_checkpoint").mkdir()
        (actor / "dcp_checkpoint/.metadata").write_bytes(b"toy metadata")
        (actor / "dcp_checkpoint/toy.distcp").write_bytes(b"toy shard")

    with TemporaryDirectory() as tmp:
        checks = Checkpoints(1, "toy")
        checkpoint = checks.save(Path(tmp), 1, metrics.streak, "storage_pause", synthetic_actor)
        require(checks.verify(checkpoint) == (1, 0), "synthetic checkpoint mismatch")
    print("Synthetic GRPO example: grouped resets, metrics and checkpoint readback passed.")


def external(value):
    require(isinstance(value, str) and Path(value).is_absolute(), "expected an absolute local path")
    path = Path(value)
    require(not path.resolve().is_relative_to(ROOT), "keep job inputs and outputs outside the checkout")
    return path


def devices(mask):
    ids = mask.split(",")
    require(all(i.isascii() and i.isdecimal() for i in ids) and len(set(map(int, ids))) == len(ids),
            "set CUDA_VISIBLE_DEVICES to distinct local device indices")
    return len(ids)


def placement(ranks):
    return {"actor,env,rollout": "0" if ranks == 1 else f"0-{ranks - 1}"}


def overrides(options, ranks, suite):
    values = options["overrides"]
    required = {"actor.model.model_path", "actor.model.openpi_data.norm_stats_path", "actor.seed",
                "env.train.seed", "runner.logger.log_path", "runner.max_steps", "runner.save_interval",
                "env.train.total_num_envs", "env.train.rollout_epoch", "algorithm.group_size",
                "algorithm.update_epoch", "actor.micro_batch_size", "actor.global_batch_size"}
    missing = sorted(k for k in required if values.get(k) is None)
    require(not missing, "fill the recipe fields: " + ", ".join(missing))
    derived = {
        "cluster.component_placement": placement(ranks),
        "rollout.model.model_path": values["actor.model.model_path"],
        "runner.max_epochs": values["runner.max_steps"],
        "env.train.task_suite_name": suite,
        "env.train.video_cfg.save_video": False,
        "env.train.group_size": values["algorithm.group_size"],
    }
    require(values.keys().isdisjoint(derived), "do not override derived recipe fields")
    return values | derived


def preflight(cfg, options, ranks, pool_data):
    pool = ResetPool(json.loads(pool_data))
    actor, algo, train = cfg["actor"], cfg["algorithm"], cfg["env"]["train"]
    rollout, cluster, runner = cfg["rollout"], cfg["cluster"], cfg["runner"]
    require(cluster["num_nodes"] == 1 and cluster["component_placement"] == placement(ranks)
            and rollout["pipeline_stage_num"] == 1, "use one co-located rank per visible device")
    require(runner["task_type"] == "embodied" and algo["adv_type"] == "grpo"
            and runner["only_eval"] is False and runner["val_check_interval"] == -1
            and runner.get("ckpt_path") is None and algo["loss_type"] == "actor"
            and not cfg.get("reward", {}).get("use_reward_model"), "use training-only GRPO")
    require(not any(runner.get(k) for k in ("use_training_pipeline", "overlap_env_bootstrap",
                                            "enable_decoupled_mode")), "disable pipeline and prefetch")
    require(train["env_type"] == "libero" and train["task_suite_name"] == pool.suite
            and train["auto_reset"] is False and train["is_eval"] is False
            and train["use_fixed_reset_state_ids"] is True and train.get("specific_reset_id") is None
            and train.get("task_id_filter") is None, "use the training pool as the sole reset source")
    variant = os.environ.get("LIBERO_TYPE", train.get("libero_variant", "standard"))
    require(variant != "plus", "LIBERO-Plus skips explicit initial states")
    group = algo["group_size"]
    require(positive(group) and group > 1 and group == train["group_size"]
            and positive(train["total_num_envs"]) and train["total_num_envs"] % (ranks * group) == 0,
            "each worker must receive complete GRPO groups")
    steps = train["max_steps_per_rollout_epoch"]
    chunks = actor["model"]["num_action_chunks"]
    require(positive(steps) and positive(chunks) and steps % chunks == 0,
            "rollout length must cover a whole number of action chunks")
    require(positive(actor["micro_batch_size"]) and positive(actor["global_batch_size"])
            and actor["global_batch_size"] % (ranks * actor["micro_batch_size"]) == 0,
            "invalid distributed batch sizes")
    require(all(type(x["seed"]) is int and x["seed"] >= 0 for x in (actor, train)),
            "explicit actor and training environment seeds required")
    model = external(actor["model"]["model_path"])
    norm = external(actor["model"]["openpi_data"]["norm_stats_path"])
    require(model.is_dir() and norm.is_file() and rollout["model"]["model_path"] == str(model),
            "missing local model, mismatched rollout model or missing normalization file")
    output = external(runner["logger"]["log_path"])
    require(not os.path.lexists(output), "use a new log directory for every attempt")
    budget, interval, floor = runner["max_steps"], runner["save_interval"], options["pause_below_bytes"]
    require(all(map(positive, (budget, interval, floor, train["rollout_epoch"], algo["update_epoch"])))
            and runner["max_epochs"] == budget,
            "positive step, save, space and rollout limits required")

    # Output paths and resume_dir change on restart. Bind the trainable configuration instead.
    identity = dict(actor=actor, rollout=rollout, algorithm=algo, ranks=ranks, budget=budget,
                    variant=variant, limit=options["grad_norm_limit"], patience=options["grad_patience"],
                    train={k: v for k, v in train.items() if k != "video_cfg"},
                    pool=sha256(pool_data).hexdigest(), norm=file_digest(norm))
    checks = Checkpoints(ranks, sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
    resume = runner.get("resume_dir")
    start, streak = (0, 0) if resume is None else checks.verify(external(resume))
    require(start < budget, "no updates remaining")
    metrics = Metrics(options["grad_norm_limit"], options["grad_patience"], streak)
    return Run(output, checks, metrics, start, budget, interval, floor, train["rollout_epoch"],
               train["total_num_envs"] // ranks)


def prepare(config):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    options = OmegaConf.to_container(OmegaConf.load(external(str(config))), resolve=True)
    ranks = devices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    rl = external(os.environ.get("PRAXIS_RLINF"))
    embodiment = rl / "examples/embodiment"
    os.environ["EMBODIED_PATH"] = str(embodiment)
    pool = external(options["reset_pool"])
    pool_data = pool.read_bytes()
    patch = overrides(options, ranks, ResetPool(json.loads(pool_data)).suite)
    with initialize_config_dir(version_base="1.1", config_dir=str(embodiment / "config")):
        cfg = compose(config_name="libero_goal_grpo_openpi_pi05")
    for key, value in patch.items():
        OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    OmegaConf.resolve(cfg)
    plan = preflight(OmegaConf.to_container(cfg, throw_on_missing=True), options, ranks, pool_data)
    return cfg, plan, rl, pool, sha256(pool_data).hexdigest()


def launch(cfg, plan, rl, pool, pool_digest):
    require((rl / "examples/embodiment/train_embodied_agent.py").is_file(), "missing RLinf checkout")
    paths = [str(ROOT / "training"), str(rl), str(ROOT / "experience/code")]
    sys.path[:0] = paths
    old = os.environ.get("PYTHONPATH", "")
    os.environ.update(
        PYTHONPATH=os.pathsep.join(paths + ([old] if old else [])),
        NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo", NCCL_IB_DISABLE="1",
        RAY_USAGE_STATS_ENABLED="0", WANDB_MODE="disabled", HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", JAX_PLATFORMS="cpu",
    )
    os.environ.pop("RAY_ADDRESS", None)
    from loopback import ray_loopback_only

    ray_loopback_only()
    receipts = plan.output / "resets"
    plan.output.mkdir(parents=True, exist_ok=False)
    receipts.mkdir()
    os.environ.update(PRAXIS_GRPO_POOL=str(pool), PRAXIS_GRPO_POOL_SHA=pool_digest,
                      PRAXIS_GRPO_RECEIPTS=str(receipts))
    import ray
    from examples.embodiment import train_embodied_agent as official
    from grpo.worker import TrainingWorker

    native_init, native_runner, native_worker = ray.init, official.EmbodiedRunner, official.EnvWorker
    with TemporaryDirectory(prefix="px-", dir="/tmp") as tmp:
        os.environ["RAY_TMPDIR"] = tmp

        def local_ray(address=None, **kwargs):
            require(address in (None, "local"), "only local Ray is supported")
            kwargs.update(_node_ip_address="127.0.0.1", include_dashboard=False,
                          _temp_dir=tmp, num_gpus=plan.checkpoints.ranks)
            return native_init(address="local", **kwargs)

        ray.init = local_ray
        official.EnvWorker = TrainingWorker
        official.EmbodiedRunner = guarded_runner(native_runner, plan)
        try:
            official.main.__wrapped__(cfg)
        finally:
            ray.init, official.EmbodiedRunner, official.EnvWorker = native_init, native_runner, native_worker
            ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="exercise the guards without training")
    mode.add_argument("--render", type=Path, help="write a new, fully composed RLinf YAML only")
    mode.add_argument("--run", action="store_true", help="launch local RLinf training")
    parser.add_argument("--config", type=Path, help="trusted local copy of configs/grpo.example.yaml")
    args = parser.parse_args()
    if args.demo:
        if args.config:
            parser.error("use --demo alone")
        return demo()
    if not args.config:
        parser.error("provide --config with --render or --run")
    job = prepare(args.config)
    if args.render:
        from omegaconf import OmegaConf

        with external(str(args.render)).open("x", encoding="utf-8") as stream:
            stream.write(OmegaConf.to_yaml(job[0], resolve=True))
        print("Verified and rendered the local RLinf configuration. No training started.")
        return
    try:
        launch(*job)
    except StoragePause as error:
        parser.exit(75, f"Paused: {error}\n")


if __name__ == "__main__":
    main()
