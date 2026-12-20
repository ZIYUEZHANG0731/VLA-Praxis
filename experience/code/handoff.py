"""Select the latest observation when a teacher takes control."""

import math
import re
import time

OLD = re.compile(r'view_env_state\(\{["\']step["\']\s*:\s*0\}\)')
NEW = 'view_env_state({"step": -1})'
ADDENDUM = (
    "The VLA has already attempted the original task and did not succeed. "
    "Start by calling view_env_state with step -1 to inspect the latest camera images. "
    "Step 0 shows the scene before the VLA acted. Objects may have moved. "
    "If any guide describes initial localization using step 0, use step -1 at this handoff. "
    "Use the wrist image to check the gripper before making any motion. "
    "The gripper is currently {gripper} (measured finger separation {width:.4f} m). "
    "It may already be holding an object. Continue from the current state."
)


def handoff_prompts(system, user, width):
    assert math.isfinite(width) and width >= 0
    system, n_system = OLD.subn(NEW, system)
    user, n_user = OLD.subn(NEW, user)
    if (n_system, n_user) != (2, 1):
        raise RuntimeError(f"H2′ prompt anchors changed: system={n_system}, user={n_user}")
    system = system.replace("INSPECT INITIAL STATE:", "INSPECT THE CURRENT STATE:")
    gripper = "open" if width >= 0.06 else "closed"
    details = ADDENDUM.format(gripper=gripper, width=width)
    return system + "\n\n" + details, user + "\n\n" + details, gripper


def run_prefix(toolkit, K, budget, native_steps):
    """Run a student up to the budget, then capture the current scene for the teacher."""
    started = time.monotonic()
    primitives = toolkit.primitives
    env = primitives.env
    instruction = primitives._last_obs["task_descriptions"]
    assert (
        isinstance(instruction, str)
        and instruction.strip()
        and not (env.terminated or env.truncated)
    )
    steps = 0
    primitives.begin_primitive("pi05_prefix")
    try:
        while (
            steps < K
            and time.monotonic() - started < budget
            and not (env.terminated or env.truncated)
        ):
            obs = {**primitives._last_obs, "task_descriptions": instruction}
            obs.setdefault("extra_view_images", None)
            actions = primitives.model.predict(obs, options={"mode": "eval"})
            assert len(actions) == 5
            for action in actions[: K - steps]:
                if time.monotonic() - started >= budget:
                    break
                primitives._step_env(action)
                steps += 1
                if env.terminated or env.truncated:
                    break
    finally:
        primitives.end_primitive()
    elapsed = time.monotonic() - started
    assert steps == native_steps()
    prefix = {
        "limit": K,
        "steps": steps,
        "terminated": env.terminated,
        "truncated": env.truncated,
        "elapsed_s": elapsed,
        "instruction": instruction,
        "remaining_wall_s": max(0, budget - elapsed),
        "handoff": not (env.terminated or env.truncated) and elapsed < budget,
    }
    if steps:
        observation = toolkit.get_env_state(
            command={"action": "pi05_prefix"}, result={"prefix_steps": steps}, elapsed_s=elapsed
        )
        prefix["latest_state_step"] = observation.data["step"]
    return prefix
