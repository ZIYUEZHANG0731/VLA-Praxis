"""Exercise pool isolation, native hook order, storage pause and resume without RLinf."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from grpo import run
from grpo.driver import StoragePause, guarded_runner
from grpo.guards import Metrics, ResetPool

SPLIT = {"suite": "toy", "trial_counts": [3, 2], "train": [[0, 2], [1, 0]], "held_out": [[0, 1]]}


class GuardTests(unittest.TestCase):
    def test_variable_trial_counts_and_actual_resets(self):
        pool = ResetPool(SPLIT)
        self.assertEqual(pool.train, {2, 3})
        pool.check([3, 3], 2, 2, [(1, 0)] * 2)
        for ids, actual in (([3, 3], [(0, 2)] * 2), ([3, 3], [(1, 0)]),
                            ([1, 1], None), ([2, 3], None), ([3], None), ([3.0, 3.0], None)):
            with self.subTest(ids=ids, actual=actual), self.assertRaises(ValueError):
                pool.check(ids, 2, 2, actual)

    def test_invalid_splits(self):
        for train in ([], [[0, 1]], [[0, 3]], [[1, -1]], [[True, 0]], [[0, 2], [0, 2]]):
            with self.subTest(train=train), self.assertRaises(ValueError):
                ResetPool(dict(SPLIT, train=train))

    def test_worker_checks_the_applied_slot_before_issuing_a_receipt(self):
        class Array(list):
            def tolist(self):
                return list(self)

            def __getitem__(self, index):
                if isinstance(index, list):
                    return Array(self[i] for i in index)
                return super().__getitem__(index)

        class Env:
            def _compute_total_num_group_envs(self):
                self.trial_id_bins = [3, 2]

            def _reconfigure(self, ids, indices):
                self.task_ids = Array([1, 1])
                self.trial_ids = Array([0, 0])
                self.states = self._get_reset_states(indices)

        class Worker:
            def _bootstrap_and_send_train(self, channel, step, epoch, previous):
                self.env._reconfigure([3, 3], [0, 1])

        modules = {
            "numpy": SimpleNamespace(asarray=lambda a, **kw: Array(a), int64=int),
            "rlinf.envs.sim.libero.libero_env": SimpleNamespace(LiberoEnv=Env),
            "rlinf.workers.env.env_worker": SimpleNamespace(EnvWorker=Worker),
        }
        with patch.dict(sys.modules, modules), TemporaryDirectory() as tmp:
            from grpo.worker import TrainingEnv, TrainingWorker

            worker = TrainingWorker()
            worker.env = env = TrainingEnv()
            worker._rank = 0
            env.group_size = env.num_envs = 2
            env.cfg = SimpleNamespace(task_suite_name="toy")
            env.is_eval = env.auto_reset = False
            env.use_fixed_reset_state_ids = True
            env.specific_reset_id = None
            env.task_suite = SimpleNamespace(
                get_task=lambda t: SimpleNamespace(problem_folder="toy"),
                get_task_init_states=lambda t: ["allowed", "unused"],
            )
            pool = Path(tmp) / "pool"
            pool.write_bytes(json.dumps(SPLIT).encode())
            with patch.dict(os.environ, PRAXIS_GRPO_POOL=str(pool), PRAXIS_GRPO_RECEIPTS=tmp,
                            PRAXIS_GRPO_POOL_SHA=sha256(pool.read_bytes()).hexdigest()):
                env._compute_total_num_group_envs()
                worker._bootstrap_and_send_train(None, 2, 0)
                self.assertEqual(env.states, ["allowed", "allowed"])
                self.assertEqual((Path(tmp) / "2-0-0").read_bytes(), b"2")
                env.task_suite.get_task_init_states = lambda t: ["shortened"]
                with self.assertRaisesRegex(ValueError, "count changed"):
                    worker._bootstrap_and_send_train(None, 2, 1)
                self.assertFalse((Path(tmp) / "2-0-1").exists())
                with self.assertRaisesRegex(ValueError, "partial reset"):
                    env._reconfigure([3, 3], [0, 0])
                pool.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "pool changed"):
                    env._compute_total_num_group_envs()

    def test_metrics(self):
        metrics = Metrics(1.5, 2)
        for key in ("train/loss", "train/grad_norm", "env/success_once"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.assertRaises(FloatingPointError):
                    metrics.observe({key: value})
        with self.assertRaisesRegex(ValueError, "missing gradient"):
            metrics.finish_step()
        for value in ("unknown", True, -1):
            with self.assertRaises(ValueError):
                metrics.observe({"train/grad_norm": value})
        for value in (2, 2, 1):
            metrics.observe({"train/grad_norm": value})
        metrics.finish_step()
        self.assertEqual(metrics.streak, 1)
        metrics.observe({"train/grad_norm": 1.5})
        metrics.finish_step()
        self.assertEqual(metrics.streak, 0)

    def test_demo_and_launch_gate(self):
        cli = [sys.executable, "-X", "utf8", "-I", "-S", "-B", str(ROOT / "training/grpo/run.py")]
        result = subprocess.run(cli + ["--demo"], capture_output=True, check=True)
        self.assertIn(b"Synthetic GRPO example", result.stdout)
        for args in ([], ["--demo", "--run"], ["--demo", "--config", "job"], ["--run"],
                     ["--config", "job"], ["--config", "job", "--ru"],
                     ["--config", "job", "--render", "out", "--run"]):
            with self.subTest(args=args):
                self.assertEqual(subprocess.run(cli + args, capture_output=True).returncode, 2)


class NativeLoop:
    """Just the RLinf call sequence. Actor writes small synthetic files instead of tensors."""

    def __init__(self, plan, norms, skip_receipt=False, fail_save=None):
        self.plan, self.norms = plan, norms
        self.global_step, self.max_steps = plan.start, plan.budget
        self.skip_receipt, self.fail_save = skip_receipt, fail_save
        self.timer = lambda *args, **kwargs: nullcontext()
        self.metric_logger = SimpleNamespace(log=lambda data, step: None)
        self.actor = SimpleNamespace(save_checkpoint=self.save)
        self.overlap_env_bootstrap = self.finished = False

    def save(self, path, step):
        actor = Path(path)
        (actor / "model_state_dict").mkdir()
        (actor / "model_state_dict/full_weights.pt").write_bytes(b"weights")
        if self.fail_save == step:
            raise OSError("storage exhausted")
        dcp = actor / "dcp_checkpoint"
        dcp.mkdir()
        (dcp / ".metadata").write_bytes(b"metadata")
        for rank in range(self.plan.checkpoints.ranks):
            (dcp / f"{rank}.distcp").write_bytes(b"shard")
        return SimpleNamespace(wait=lambda: None)

    def _log_step_metrics(self, step):
        self.metric_logger.log({"env/success_once": 0}, step)
        self.metric_logger.log(data={"train/grad_norm": self.norms[step]}, step=step)

    def _finish_run(self):
        self.finished = True

    def run(self):
        for step in range(self.global_step, self.max_steps):
            with self.timer("step", trace_args={"step_idx": step}):
                for rank in range(self.plan.checkpoints.ranks):
                    for epoch in range(self.plan.epochs):
                        if not (self.skip_receipt and rank == epoch == 0):
                            name = self.plan.output / "resets" / f"{step}-{rank}-{epoch}"
                            name.write_text(str(self.plan.per_rank))
                with self.timer("cal_adv_and_returns"):
                    pass
                self.global_step += 1
                if self.global_step % self.plan.interval == 0:
                    self._save_checkpoint()
            self._log_step_metrics(step)
        self._finish_run()


class RunTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, LIBERO_TYPE="standard")
        environment.start()
        self.addCleanup(environment.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pool = json.dumps(SPLIT).encode()
        self.options = json.loads((ROOT / "configs/grpo.example.yaml").read_bytes())
        with self.assertRaisesRegex(ValueError, "recipe fields"):
            run.overrides(self.options, 2, "toy")
        self.options["pause_below_bytes"] = 1024
        (self.root / "model").mkdir()
        (self.root / "norm").write_text("{}")
        self.options["overrides"].update({
            "actor.model.model_path": str(self.root / "model"),
            "actor.model.openpi_data.norm_stats_path": str(self.root / "norm"),
            "actor.seed": 731, "env.train.seed": 876,
            "runner.logger.log_path": str(self.root / "logs"),
            "runner.max_steps": 3, "runner.save_interval": 2,
            "env.train.total_num_envs": 12, "env.train.rollout_epoch": 2,
            "algorithm.group_size": 3, "algorithm.update_epoch": 2,
            "actor.micro_batch_size": 2, "actor.global_batch_size": 8,
        })
        self.cfg = {
            "cluster": {"num_nodes": 1}, "rollout": {"pipeline_stage_num": 1},
            "runner": {"task_type": "embodied", "only_eval": False, "val_check_interval": -1},
            "algorithm": {"adv_type": "grpo", "loss_type": "actor"},
            "actor": {"model": {"num_action_chunks": 5}},
            "env": {"train": {"env_type": "libero", "auto_reset": False, "is_eval": False,
                              "max_steps_per_rollout_epoch": 10,
                              "use_fixed_reset_state_ids": True}},
        }
        for key, value in run.overrides(self.options, 2, "toy").items():
            *parents, name = key.split(".")
            node = self.cfg
            for parent in parents:
                node = node.setdefault(parent, {})
            node[name] = value

    def test_reject_partial_rollout_chunk(self):
        self.cfg["env"]["train"]["max_steps_per_rollout_epoch"] = 7
        with self.assertRaisesRegex(ValueError, "action chunks"):
            run.preflight(self.cfg, self.options, 2, self.pool)

    def prepare(self):
        plan = run.preflight(self.cfg, self.options, 2, self.pool)
        (plan.output / "resets").mkdir(parents=True)
        return plan

    def simulate(self, plan, norms, **kwargs):
        return guarded_runner(NativeLoop, plan)(plan, norms, **kwargs)

    def test_recipe_and_geometry(self):
        self.assertEqual(self.cfg["cluster"]["component_placement"], {"actor,env,rollout": "0-1"})
        self.assertEqual(self.cfg["runner"]["max_epochs"], 3)
        for mask in ("", "0,00", "-1", "1,,2"):
            with self.assertRaises(ValueError):
                run.devices(mask)
        for key in ("use_training_pipeline", "overlap_env_bootstrap", "enable_decoupled_mode"):
            bad = deepcopy(self.cfg)
            bad["runner"][key] = True
            with self.assertRaisesRegex(ValueError, "pipeline"):
                run.preflight(bad, self.options, 2, self.pool)
        with patch.dict(os.environ, LIBERO_TYPE="plus"), self.assertRaisesRegex(ValueError, "Plus"):
            self.prepare()
        self.cfg["env"]["train"]["total_num_envs"] = 9
        with self.assertRaisesRegex(ValueError, "complete GRPO groups"):
            self.prepare()

    def test_missing_receipt_blocks_first_update(self):
        plan = self.prepare()
        runner = self.simulate(plan, [], skip_receipt=True)
        with self.assertRaisesRegex(ValueError, "receipts"):
            runner.run()
        self.assertEqual(runner.global_step, 0)

    def test_invalid_update_never_published(self):
        plan = self.prepare()
        with self.assertRaises(FloatingPointError):
            self.simulate(plan, [0.1, float("nan")]).run()
        self.assertFalse((plan.output / "checkpoints").exists())

    def test_low_storage_before_first_update(self):
        plan = self.prepare()
        runner = self.simulate(plan, [])
        with patch("grpo.driver.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaises(StoragePause):
                runner.run()
        self.assertTrue(runner.finished)
        self.assertFalse((plan.output / "checkpoints").exists())

    def test_pause_and_resume_without_resetting_gradient_streak(self):
        plan = self.prepare()
        usage = [SimpleNamespace(free=plan.floor), SimpleNamespace(free=plan.floor - 1)]
        with patch("grpo.driver.shutil.disk_usage", side_effect=usage), self.assertRaises(StoragePause):
            self.simulate(plan, [2]).run()
        saved = plan.output / "checkpoints/global_step_1"
        self.assertEqual(plan.checkpoints.verify(saved), (1, 1))
        self.assertEqual(json.loads((saved / "manifest.json").read_bytes())["reason"], "storage_pause")
        self.cfg["runner"]["resume_dir"] = str(saved)
        self.cfg["runner"]["logger"]["log_path"] = str(self.root / "resume")
        resumed = self.prepare()
        self.assertEqual(resumed.start, 1)
        with self.assertRaisesRegex(FloatingPointError, "consecutive"):
            self.simulate(resumed, [None, 2]).run()
        self.cfg["runner"]["logger"]["log_path"] = str(self.root / "another")
        final = self.prepare()
        self.simulate(final, [None, 0.5, 1]).run()
        self.assertEqual(final.checkpoints.verify(final.output / "checkpoints/global_step_3"), (3, 0))

    def test_incomplete_save_and_tampering(self):
        plan = self.prepare()
        with self.assertRaisesRegex(OSError, "storage exhausted"):
            self.simulate(plan, [0.1] * 3, fail_save=3).run()
        folder = plan.output / "checkpoints"
        saved = folder / "global_step_2"
        self.assertEqual(list(folder.iterdir()), [saved])
        self.assertEqual(plan.checkpoints.verify(saved), (2, 0))
        self.cfg["runner"]["resume_dir"] = str(saved)
        self.cfg["runner"]["logger"]["log_path"] = str(self.root / "new")
        self.cfg["actor"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.prepare()
        shard = saved / "actor/dcp_checkpoint/0.distcp"
        shard.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "contents changed"):
            plan.checkpoints.verify(saved)
        shard.unlink()
        with self.assertRaisesRegex(ValueError, "shard count"):
            plan.checkpoints.verify(saved)
        shard.symlink_to(self.root / "norm")
        with self.assertRaisesRegex(ValueError, "symlink"):
            plan.checkpoints.verify(saved)


if __name__ == "__main__":
    unittest.main()
