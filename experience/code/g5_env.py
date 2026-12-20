"""RPent environment with checked collection keys and seeded physical resets."""

from hashlib import sha256
import json
import os
from pathlib import Path
import threading

import numpy as np

# Load EGL and the Libero bridge in their registered order.
from robots.libero.env_server import main
from rlinf.envs.sim.libero import venv
from rlinf.envs.sim.libero.libero_env import LiberoEnv
from agent_components import physical_worker
from g5_config import PLAN, native_id

OUT = Path(os.environ["G5_CASE"])
TASK = int(os.environ["G5_CASE_TASK"])
TRIAL = int(os.environ["G5_CASE_TRIAL"])
SUITE = os.environ["G5_CASE_SUITE"]
PLAN.verify_child(os.environ)
lock = threading.RLock()
steps = 0
resets = 0
reconfigure_native = LiberoEnv._reconfigure
states_native = LiberoEnv._get_reset_states
step_native = LiberoEnv.step
reset_native = LiberoEnv.reset


def append(name, value):
    with (OUT / f"{name}.jsonl").open("a") as stream:
        stream.write(json.dumps(value, separators=(",", ":")) + "\n")


def verify(self, tasks, trials):
    count = int(self.trial_id_bins[TASK])
    if str(self.cfg.task_suite_name) != SUITE or (tasks, trials) != ([TASK], [native_id(TRIAL, count)]):
        append(
            "boundary", {"tasks": tasks, "trials": trials, "suite": str(self.cfg.task_suite_name)}
        )
        raise RuntimeError("Requested reset does not match the declared collection key")


def reconfigure(self, ids, env_idx):
    tasks, trials = self._get_task_and_trial_ids_from_reset_state_ids(ids)
    verify(self, tasks.tolist(), trials.tolist())
    return reconfigure_native(self, ids, env_idx)


def states(self, env_idx):
    verify(self, self.task_ids[env_idx].tolist(), self.trial_ids[env_idx].tolist())
    value = states_native(self, env_idx)
    vector = np.ascontiguousarray(value[0])
    append(
        "initial_key",
        {
            "task": TASK,
            "trial": TRIAL,
            "seed": int(self.seed),
            "runtime_rid": int(self.trial_ids[env_idx][0]),
            "native_trial_count": int(self.trial_id_bins[TASK]),
            "state_vector_sha256": sha256(vector.tobytes()).hexdigest(),
        },
    )
    return value


def reset(self, *args, **kwargs):
    global resets
    with lock:
        if steps:
            raise RuntimeError("Evaluation cannot reset after its first action")
        response = reset_native(self, *args, **kwargs)
        resets += 1
        observations = response[0]
        fields = {
            key: sha256(np.ascontiguousarray(observations[key]).tobytes()).hexdigest()
            for key in ("states", "main_images", "wrist_images")
            if observations.get(key) is not None
        }
        append("env_resets", {"reset": resets, "policy_steps": steps, "observation_sha256": fields})
        return response


def step(self, *args, **kwargs):
    global steps
    with lock:
        result = step_native(self, *args, **kwargs)
        steps += 1
        append(
            "native_steps",
            {
                "step": steps,
                "reset": resets,
                "terminated": bool(np.asarray(result[2]).any()),
                "truncated": bool(np.asarray(result[3]).any()),
            },
        )
        return result


LiberoEnv._reconfigure = reconfigure
LiberoEnv._get_reset_states = states
LiberoEnv.step = step
LiberoEnv.reset = reset
if __name__ == "__main__":
    # Replace only the process target. The spawned child imports the native worker
    # in a fresh interpreter and physical_worker delegates to that implementation.
    if os.environ.get("VLA_LIBERO_MP_START_METHOD") != "spawn":
        raise RuntimeError("Physical traces require a fresh spawned worker")
    venv._worker = physical_worker
    main()
