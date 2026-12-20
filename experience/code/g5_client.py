"""H2′ handoff plus audited native tool execution in the project wrapper."""

from hashlib import sha256
import json
import os
from pathlib import Path

from handoff import handoff_prompts, run_prefix
from g5_config import PLAN
import agent_client
from rpent.planner.api_loop import ApiAgentLoop
from rpent.planner.base import PlannerResult
from rpent.tools.toolkit import Toolkit

__all__ = ["native_solve", "native_steps", "Toolkit"]

OUT = Path(os.environ["G5_CASE"])
MODE = os.environ["G5_HARNESS_MODE"]
K = int(os.environ["G5_PREFIX_STEPS"])
PLAN.verify_child(os.environ)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prompts(system, user, filename):
    evidence = {}
    for kind, value in (("system", system), ("user", user)):
        path = OUT / f"{kind}_prompt{filename}.txt"
        path.write_text(value)
        evidence[kind] = {"file": path.name, "sha256": sha256(value.encode()).hexdigest()}
    save("prompt_hashes" + filename + ".json", evidence)


def native_steps():
    path = OUT / "native_steps.jsonl"
    if not path.is_file():
        return 0
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 1024))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)["step"]
        except (json.JSONDecodeError, KeyError):
            continue
    return 0


agent_client.policy_count = native_steps
agent_client.install()
native_solve = ApiAgentLoop.solve


def solve(self, *, system_prompt, user_message, toolkit, max_turns, **kwargs):
    if MODE != "H2p":
        prompts(system_prompt, user_message, "")
        return native_solve(
            self,
            system_prompt=system_prompt,
            user_message=user_message,
            toolkit=toolkit,
            max_turns=max_turns,
            **kwargs,
        )
    prompts(system_prompt, user_message, "_original")
    budget = float(self.timeout_s)
    prefix = run_prefix(toolkit, K, budget, native_steps)
    if not prefix["handoff"]:
        save("vla_prefix.json", prefix)
        return PlannerResult(
            stats={
                "turns_used": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "tool_calls": 0,
            }
        )
    width = float(toolkit.primitives._last_obs_gripper)
    system, user, gripper = handoff_prompts(system_prompt, user_message, width)
    prefix.update(gripper=gripper, finger_separation_m=width)
    assert prefix["latest_state_step"] > 0
    save("vla_prefix.json", prefix)
    prompts(system, user, "")
    self.timeout_s = prefix["remaining_wall_s"]
    try:
        return native_solve(
            self,
            system_prompt=system,
            user_message=user,
            toolkit=toolkit,
            max_turns=max_turns,
            **kwargs,
        )
    finally:
        self.timeout_s = budget


ApiAgentLoop.solve = solve
if __name__ == "__main__":
    from rpent.cli.main import main

    main()
