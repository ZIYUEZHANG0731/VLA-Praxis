"""Project-owned deterministic adapters for the local RPent services."""

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time


from g5_capacity import output_root

CASE_ROOT = output_root() / "code" / "cases"
OUT = Path(os.environ["G5_CASE"]) if "G5_CASE" in os.environ else None
SEED = int(os.environ.get("G5_EPISODE_SEED", "0"))
LOCK = threading.RLock()


def record(folder, name, payload):
    with LOCK, (Path(folder) / f"{name}.jsonl").open("a") as file:
        file.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def traced(trace):
    path = Path(trace["case"])
    if (
        not path.is_absolute()
        or path.resolve() != path
        or not path.is_relative_to(CASE_ROOT)
        or not path.is_dir()
    ):
        raise ValueError("Trace must point to this run's case directory")
    return path


def derived(seed, index):
    digest = hashlib.sha256(json.dumps([seed, index], separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63)


def array(value):
    import numpy as np

    x = np.ascontiguousarray(value)
    return {
        "shape": list(x.shape),
        "dtype": x.dtype.str,
        "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def pi():
    import torch
    from rpent.robots.components import pi05_vla_server as native

    class SeededPi(native.Pi05VLAFacade):
        lock = threading.Lock()

        def predict(self, obs, options=None):
            begun = time.perf_counter()
            options = options or {}
            trace = options["g5_trace"]
            folder = traced(trace)
            seed = derived(int(trace["seed"]), int(trace["call"]))
            with self.lock:
                entered = time.perf_counter()
                device = next(self._model.parameters()).device
                generator = torch.Generator(device=device).manual_seed(seed)
                size = (len(obs["states"]), self._model.action_horizon, self._model.action_dim)
                noise = torch.randn(size, device=device, generator=generator)
                with torch.no_grad():
                    result, _ = self._model.predict_action_batch(
                        obs, mode=options.get("mode", "eval"), rng=generator, noise=noise
                    )
                actions = result.detach().cpu().numpy()
                record(
                    folder,
                    "pi",
                    {
                        "call": trace["call"],
                        "round": trace["round"],
                        "seed": seed,
                        "noise": array(noise.detach().cpu().numpy()),
                        "actions": array(actions),
                        "wait_s": entered - begun,
                        "service_s": time.perf_counter() - entered,
                    },
                )
                return actions

    native.Pi05VLAFacade = SeededPi
    native.main()


def sam():
    from rpent.robots.components import sam3_server as native

    class ObservedSam(native.Sam3Facade):
        queue = threading.Lock()

        def segment(self, *args, g5_trace=None, **kwargs):
            begun = time.perf_counter()
            folder = traced(g5_trace)
            with self.queue:
                entered = time.perf_counter()
                result = super().segment(*args, **kwargs)
                record(
                    folder,
                    "sam",
                    {
                        "call": g5_trace["call"],
                        "round": g5_trace["round"],
                        "response": result,
                        "wait_s": entered - begun,
                        "service_s": time.perf_counter() - entered,
                    },
                )
                return result

    native.Sam3Facade = ObservedSam
    native.main()


def physical_worker(parent, pipe, factory, buffer=None):
    from rlinf.envs.sim.libero import venv
    import numpy as np

    count = {"reset": 0, "native": 0, "policy": 0, "settle_left": 0}
    child_seed = int(os.environ["G5_EPISODE_SEED"])

    def seed_physical():
        value = int(np.random.SeedSequence([child_seed, count["reset"]]).generate_state(1)[0])
        np.random.seed(value)
        return value

    class Observed:
        def __init__(self, base):
            self.base = base

        def __getattr__(self, name):
            return getattr(self.base, name)

        def snapshot(self, kind, extra=None):
            env = self.base
            while hasattr(env, "env"):
                env = env.env
            sim = env.sim
            d, m = sim.data, sim.model
            fields = {
                k: array(getattr(d, k))
                for k in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat")
                if hasattr(d, k)
            }
            fields.update(body_pos=array(m.body_pos), body_quat=array(m.body_quat))
            record(
                OUT,
                "physics",
                {
                    "kind": kind,
                    "reset": count["reset"],
                    "native_steps": count["native"],
                    "policy_steps": count["policy"],
                    "sim_time": float(d.time).hex(),
                    "state": fields,
                    **(extra or {}),
                },
            )

        def reset(self, **kwargs):
            value = seed_physical()
            result = self.base.reset(**kwargs)
            count["reset"] += 1
            count["settle_left"] = 15
            self.snapshot("reset", {"seed": value})
            return result

        def set_init_state(self, data):
            result = self.base.set_init_state(data)
            self.snapshot("set_init_state")
            return result

        def step(self, action):
            result = self.base.step(action)
            count["native"] += 1
            if count["settle_left"]:
                count["settle_left"] -= 1
                tag = "settle"
            else:
                count["policy"] += 1
                tag = "policy"
            if os.environ.get("G5_FULL_PHYSICS_TRACE") == "1":
                self.snapshot(tag, {"action": array(action)})
            return result

    cls = venv.OffScreenRenderEnv

    def rebuild(*args, **kwargs):
        seed_physical()
        return Observed(cls(*args, **kwargs))

    venv.OffScreenRenderEnv = rebuild

    # The imported initial factory closes over the original environment class.
    def initial():
        seed_physical()
        return Observed(factory.data())

    return venv._worker(parent, pipe, venv.CloudpickleWrapper(initial), buffer)


if __name__ == "__main__":
    import torch
    import numpy as np

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    operation = sys.argv.pop(1)
    {"pi": pi, "sam": sam}[operation]()
