"""Frozen-state RLinf adapter. Import after selecting the proper LIBERO package."""
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np
from omegaconf import OmegaConf
from rlinf.envs.sim.libero.libero_env import LiberoEnv

from scenes.verify import PARAMS

WARMUP_STEPS = PARAMS["warmup_steps"]
CAMERA_PIXELS = PARAMS["camera_pixels"]


def hash_array(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def goal_and_language(path):
    before, tail = path.read_text(encoding="utf8").split("(:init")
    return before, tail.split("(:goal")[1]


def frozen_scene(sim, fields):
    values = {name: hash_array(getattr(sim.model, name)) for name in fields}
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


class ObservedEnv:
    def __init__(self, base, key, fields):
        self.base, self.key, self.fields = base, key, fields
        self.native_steps = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset(self, **kwargs):
        self.native_steps = 0
        seed = self.key["reset_seed"]
        random.seed(seed)
        np.random.seed(seed)
        self.base.seed(seed)
        return self.base.reset(**kwargs)

    def set_init_state(self, value):
        result = self.base.set_init_state(value)
        actual_scene = frozen_scene(self.base.sim, self.fields)
        if actual_scene != self.key["scene_sha256"]:
            raise RuntimeError(f"Frozen physical scene differs for {self.key['id']}")
        if hash_array(self.base.get_sim_state()) != self.key["state_sha256"]:
            raise RuntimeError(f"Starting physics differs for {self.key['id']}")
        if self.base.env.control_freq != PARAMS["control_hz"]:
            raise RuntimeError("Native control frequency differs")
        return result

    def step(self, action):
        obs, reward, done, info = self.base.step(action)
        self.native_steps += 1
        success = bool(self.base.check_success())
        if self.native_steps <= WARMUP_STEPS and (done or success):
            raise RuntimeError(f"Terminal state during warmup step {self.native_steps}")
        if self.native_steps >= WARMUP_STEPS:
            obs["_native_step"] = {
                "action": np.asarray(action).copy(), "step": self.native_steps - WARMUP_STEPS,
                "sim_state": np.asarray(self.base.get_sim_state()).copy(),
                "sim_time": float(self.base.sim.data.time), "success": success,
                "terminated": bool(done),
            }
            if self.native_steps == WARMUP_STEPS:
                obs["_native_step"]["scene_sha256"] = frozen_scene(self.base.sim, self.fields)
        return obs, reward, done, info


class FrozenEnv(LiberoEnv):
    def __init__(self, manifest, key, vector, bddl):
        self.key, self.vector, self.bddl = key, vector, bddl
        self.fields = manifest["scene_model_fields"]
        horizon = manifest["steps_per_episode_limit"] + WARMUP_STEPS
        cfg = OmegaConf.create({
            "env_type": "libero", "task_suite_name": manifest["suite"], "auto_reset": False,
            "ignore_terminations": False, "max_steps_per_rollout_epoch": horizon,
            "max_episode_steps": horizon, "use_rel_reward": False, "use_step_penalty": False,
            "reward_coef": 1.0, "reset_gripper_open": True, "is_eval": True, "seed": key["reset_seed"],
            "group_size": 1, "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
            "specific_reset_id": key["task"],
            "video_cfg": {"save_video": False, "info_on_video": True, "video_base_dir": "."},
            "init_params": {"camera_heights": CAMERA_PIXELS, "camera_widths": CAMERA_PIXELS, "camera_depths": True,
                            "horizon": horizon},
        })
        super().__init__(cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)

    def _compute_total_num_group_envs(self):
        self.total_num_group_envs = self.task_suite.get_num_tasks()
        self.trial_id_bins = [1] * self.total_num_group_envs
        self.cumsum_trial_id_bins = np.cumsum(self.trial_id_bins)
        self._valid_reset_state_ids = np.asarray([self.key["task"]])

    def _get_reset_states(self, env_idx):
        if list(self.task_ids[env_idx]) != [self.key["task"]]:
            raise RuntimeError("Requested initial condition differs from the frozen key")
        return [self.vector.copy()]

    def get_env_fn_params(self, env_idx=None):
        params = super().get_env_fn_params(env_idx)
        if not params:
            raise ValueError("No environment configuration")
        for entry in params:
            original = Path(entry["bddl_file_name"]).resolve(strict=True)
            if self.bddl is not None:
                if sha256(original.read_bytes()).hexdigest() != self.key["original_sha256"]:
                    raise ValueError("Benchmark task differs from registered parent")
                if (sha256(self.bddl.read_bytes()).hexdigest() != self.key["bddl_sha256"]
                        or goal_and_language(original) != goal_and_language(self.bddl)):
                    raise ValueError("Modified language, goal or layout")
                entry["bddl_file_name"] = str(self.bddl)
        return params

    def get_env_fns(self):
        key, fields = self.key, self.fields

        def wrap(factory):
            def create():
                random.seed(key["reset_seed"])
                np.random.seed(key["reset_seed"])
                return ObservedEnv(factory(), key, fields)
            return create

        return [wrap(factory) for factory in super().get_env_fns()]


def unpack(obs):
    return {key: value[0].detach().cpu().numpy().copy() for key, value in obs.items()
            if key in ("main_images", "wrist_images", "states")} | {"task_descriptions": obs["task_descriptions"][0]}


def check_start(env, obs, row):
    native = env.current_raw_obs[0]["_native_step"]
    if native["step"] != 0 or native["terminated"] or native["success"]:
        raise RuntimeError("The independent initial state terminated in warmup")
    if hash_array(native["sim_state"]) != row["cpu_replay"]["settled_state_sha256"]:
        raise RuntimeError(f"Production settled physical state differs for {row['id']}")
    if native["scene_sha256"] != row["scene_sha256"]:
        raise RuntimeError(f"Production settled physical scene differs for {row['id']}")
    if any(obs[name].shape != (CAMERA_PIXELS, CAMERA_PIXELS, 3) for name in ("main_images", "wrist_images")):
        raise RuntimeError("Production dual camera shape differs")
    return native


def rollout(manifest, row, vector_bytes, bddl, predict):
    """One episode. The caller supplies a policy and receives the result plus arrays."""
    import io
    if sha256(vector_bytes).hexdigest() != row["file_sha256"]:
        raise ValueError("Wrong NPY for selected key")
    vector = np.load(io.BytesIO(vector_bytes), allow_pickle=False)
    if vector.ndim != 1 or not np.isfinite(vector).all() or hash_array(vector) != row["state_sha256"]:
        raise ValueError("Wrong physics state")
    attempt_start = time.time()
    env = FrozenEnv(manifest, row, vector, bddl)
    try:
        observation = unpack(env.reset()[0])
        native = check_start(env, observation, row)
        states = [observation["states"]]
        main, wrist = [observation["main_images"]], [observation["wrist_images"]]
        physical, sim_time = [native["sim_state"]], [native["sim_time"]]
        actions, elapsed, rewards, native_done, native_success, native_truncated, queries = [], [], [], [], [], [], []
        done = False
        limit = manifest["steps_per_episode_limit"]
        while len(actions) < limit and not done:
            proposal, query = predict(observation, row["policy_seed"], len(queries) + 1)
            if proposal.shape != (5, 7) or not np.isfinite(proposal).all():
                raise RuntimeError("Invalid native ODE proposal")
            queries.append({**query, "first_action_index": len(actions), "proposal_sha256": hash_array(proposal)})
            for action in proposal[:limit - len(actions)]:
                result, reward, term, trunc, _ = env.step(action[None], auto_reset=False)
                native = env.current_raw_obs[0]["_native_step"]
                if native["step"] != len(actions) + 1 or not np.array_equal(action, native["action"]):
                    raise RuntimeError("Submitted action differs from the action consumed by the simulator")
                if native["terminated"] != bool(term[0]):
                    raise RuntimeError("Native termination differs from the RLinf task result")
                observation = unpack(result)
                actions.append(native["action"])
                main.append(observation["main_images"])
                wrist.append(observation["wrist_images"])
                states.append(observation["states"])
                elapsed.append(time.time() - attempt_start)
                physical.append(native["sim_state"])
                sim_time.append(native["sim_time"])
                rewards.append(float(reward[0]))
                native_done.append(bool(term[0]))
                native_success.append(native["success"])
                native_truncated.append(bool(trunc[0]))
                done = native_done[-1] or native_truncated[-1]
                if done:
                    break
        result = {
            "case": row["id"], "task": row["task"], "ordinal": row["ordinal"],
            "suite": manifest["suite"], "state_sha256": row["state_sha256"],
            "scene_sha256": row["scene_sha256"],
            "policy_seed": row["policy_seed"], "reset_seed": row["reset_seed"],
            "steps": len(actions), "success": native_success[-1],
            "native_terminated": native_done[-1], "native_truncated": native_truncated[-1],
            "reached_frozen_horizon": len(actions) == limit,
            "terminal": "task_success" if native_success[-1] else ("native_terminal" if done else "action_horizon"),
            "policy_queries": queries,
        }
        arrays = dict(actions=actions, main_images=main, wrist_images=wrist,
                      proprioception=states, sim_state=physical, sim_time=sim_time,
                      wall_elapsed=elapsed, reward=rewards, native_success=native_success,
                      terminated=native_done, truncated=native_truncated)
        return result, arrays
    finally:
        env.env.close()
