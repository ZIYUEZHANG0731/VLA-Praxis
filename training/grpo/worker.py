"""LIBERO worker for a single, co-located RLinf training job."""

from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from rlinf.envs.sim.libero.libero_env import LiberoEnv
from rlinf.workers.env.env_worker import EnvWorker

from .guards import ResetPool, require


_RECEIPT = ContextVar("reset_receipt", default=None)


class TrainingEnv(LiberoEnv):
    def _compute_total_num_group_envs(self):
        super()._compute_total_num_group_envs()
        data = Path(os.environ["PRAXIS_GRPO_POOL"]).read_bytes()
        require(sha256(data).hexdigest() == os.environ["PRAXIS_GRPO_POOL_SHA"], "pool changed")
        self.pool = ResetPool(json.loads(data))
        require(self.cfg.task_suite_name == self.pool.suite and self.trial_id_bins == self.pool.counts,
                "suite or trial counts differ from reset pool")
        require(not self.is_eval and not self.auto_reset and self.use_fixed_reset_state_ids
                and self.specific_reset_id is None, "unsafe environment reset mode")
        self._valid_reset_state_ids = np.asarray(sorted(self.pool.train), dtype=np.int64)

    def get_env_fn_params(self, *args, **kwargs):
        params = super().get_env_fn_params(*args, **kwargs)
        require(params and all(Path(row["bddl_file_name"]).resolve(strict=True).parent.name
                               == self.pool.suite for row in params), "unexpected BDDL suite")
        return params

    def _get_reset_states(self, env_idx):
        # Some LIBERO-PRO paths wrap out-of-range trials modulo a smaller state file.
        # Index the registered suite directly so a missing trial cannot become a held-out one.
        states = []
        for index in env_idx:
            task, trial = int(self.task_ids[index]), int(self.trial_ids[index])
            require(self.pool.encode((task, trial)) in self.pool.train, "unapproved suite reset")
            require(self.task_suite.get_task(task).problem_folder == self.pool.suite,
                    "initial states must belong to the registered suite")
            trials = self.task_suite.get_task_init_states(task)
            require(len(trials) == self.pool.counts[task], "initial state count changed")
            states.append(trials[trial])
        return states

    def _reconfigure(self, reset_state_ids, env_idx):
        ids = np.asarray(reset_state_ids).tolist()
        require(np.asarray(env_idx).tolist() == list(range(self.num_envs)), "partial reset")
        self.pool.check(ids, self.group_size, self.num_envs)
        super()._reconfigure(reset_state_ids, env_idx)
        actual = zip(self.task_ids[env_idx].tolist(), self.trial_ids[env_idx].tolist(), strict=True)
        self.pool.check(ids, self.group_size, self.num_envs, actual)
        receipt = _RECEIPT.get()
        if receipt is not None:
            with receipt.open("xb") as stream:
                stream.write(str(len(ids)).encode())


class TrainingWorker(EnvWorker):
    def _setup_env_and_wrappers(self, env_cls, env_cfg, num_envs_per_stage):
        return super()._setup_env_and_wrappers(TrainingEnv, env_cfg, num_envs_per_stage)

    def _bootstrap_and_send_train(self, rollout_channel, step_id, epoch_id, previous_env_parts=None):
        # A fresh run directory, one outstanding step, and exclusive creation prevent reuse.
        receipt = Path(os.environ["PRAXIS_GRPO_RECEIPTS"]) / f"{step_id}-{self._rank}-{epoch_id}"
        token = _RECEIPT.set(receipt)
        try:
            return super()._bootstrap_and_send_train(
                rollout_channel, step_id, epoch_id, previous_env_parts
            )
        finally:
            _RECEIPT.reset(token)
