"""Closed evaluation protocol and action audit. Input logs are supplied by the caller."""

from hashlib import sha256
from pathlib import Path
import json
import functools
import math

SUITES = ("libero_goal_swap", "libero_spatial_swap")
RULES = json.loads(Path(__file__).with_name("conditions.json").read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def derived(*fields):
    return int.from_bytes(
        sha256(json.dumps(fields, separators=(",", ":")).encode()).digest()[:8], "big"
    ) % (2**63)


def repeats_for(freeze, suite):
    return freeze["agent_repeats"] if suite == SUITES[0] else freeze["transfer"]["agent_repeats"]


def schedule(repeats):
    return [
        (label, repeat)
        for repeat in range(max(repeats.values()))
        for label, count in repeats.items()
        if repeat < count
    ]


def verify_reset_agreement(rows):
    paired = {}
    for row in rows:
        key = row["suite"], row["task_id"], row["initial_state_id"]
        actual = row["initial_state_sha256"]
        require(
            paired.setdefault(key, actual) == actual, f"Closed reset SHA differs within key {key}"
        )


def native_provenance(events, count, prefix_count):
    current = 0
    vla = 0
    for event in events:
        first, last, source = (event[k] for k in ("first_step", "last_step", "source"))
        if (
            first != current + 1
            or not first <= last <= count
            or (first <= prefix_count) != (source == "vla_prefix")
            or (first <= prefix_count < last)
        ):
            raise ValueError("Closed-loop action provenance and native steps differ")
        if source in ("vla_prefix", "vla_tool"):
            vla += last - first + 1
        elif source != "planner":
            raise ValueError("Unknown closed-loop action source")
        current = last
    if current != count:
        raise ValueError("Incomplete closed-loop native action provenance")
    return {"vla": vla, "total": count}


def claim(suite, condition, task, trial, repeat):
    require(suite in SUITES and task in range(10) and trial in range(1, 51), "Wrong key")
    require(0 <= repeat < repeats_for(RULES, suite).get(condition, 0), "Wrong repeat")
    (memory,) = [k for k in ("empty", "M_eval") if condition in RULES["memory"][k]]
    return dict(
        suite=suite,
        task_id=task,
        initial_state_id=trial,
        runtime_rid=trial % 50,
        model=RULES["agent_model_bindings"][condition],
        memory=memory,
        condition=condition,
        repeat=repeat,
        harness=RULES["harness"],
        K=RULES["K"],
        episode_seed=derived("example-closed-v1", suite, condition, RULES["harness"], repeat, task, trial),
        flywheel=RULES["flywheel"],
        wall_limit_s=RULES["wall_limit_s"],
    )


def check_prefix_time(prefix, finished):
    """When timing is recorded, use the same handoff rule as run_prefix."""
    wall = RULES["wall_limit_s"]
    if "elapsed_s" not in prefix and "remaining_wall_s" not in prefix:
        return
    for key in ("elapsed_s", "remaining_wall_s"):
        value = prefix.get(key, 0)
        require(
            type(value) in (float, int) and math.isfinite(value) and value >= 0,
            f"Invalid closed-loop prefix {key}",
        )
    if "elapsed_s" in prefix:
        left = max(0, wall - prefix["elapsed_s"])
        remaining = prefix.get("remaining_wall_s", left)
        require(
            (remaining > 0) == (left > 0) and math.isclose(remaining, left, abs_tol=1e-6),
            "Inconsistent closed-loop prefix timing",
        )
    else:
        remaining = prefix["remaining_wall_s"]
    require(remaining <= wall, "Remaining time exceeds the closed-loop budget")
    require(
        prefix["handoff"] == (not finished and remaining > 0),
        "Closed-loop handoff disagrees with the remaining time",
    )


def audit(claim, native_steps, resets, prefix, invoked, provenance, result):
    task, trial = claim["task_id"], claim["initial_state_id"]
    if any(row["step"] != step for step, row in enumerate(native_steps, 1)):
        raise ValueError("Closed-loop native step numbering is not contiguous")
    first = next((row["step"] for row in native_steps if row["terminated"]), None)
    truncated = any(row["truncated"] for row in native_steps)
    error = result.get("error")
    if error and not (
        first is not None
        or error.startswith("planner timed out after")
        or (truncated and "terminated episode" in error)
    ):
        raise ValueError(error)
    shas = {entry["state_vector_sha256"] for entry in resets}
    if len(shas) != 1 or any(
        (row["task"], row["trial"], row["seed"], row["runtime_rid"], row["native_trial_count"])
        != (task, trial, trial, claim["runtime_rid"], 50)
        for row in resets
    ):
        raise ValueError("Closed-loop initial state differs from the frozen attempt key")
    budget = RULES["K"]
    count = prefix.get("steps")
    require(
        claim.get("K") == budget
        and claim.get("wall_limit_s", RULES["wall_limit_s"]) == RULES["wall_limit_s"]
        and prefix.get("limit", budget) == budget
        and type(count) is int
        and 0 <= count <= min(budget, len(native_steps)),
        "Closed-loop prefix differs from the registered budget",
    )
    student = native_steps[:count]
    if any(row["terminated"] or row["truncated"] for row in student[:-1]):
        raise ValueError("Closed-loop prefix continued after the episode stopped")
    prefix_terminated = first == count
    prefix_truncated = bool(student and student[-1]["truncated"])
    if (
        type(prefix.get("handoff")) is not bool
        or len(invoked) != int(prefix["handoff"])
        or prefix.get("terminated") is not prefix_terminated
        or prefix.get("truncated", prefix_truncated) is not prefix_truncated
    ):
        raise ValueError("Closed-loop actual handoff or prefix evidence differs")
    check_prefix_time(prefix, prefix_terminated or prefix_truncated)
    if invoked:
        require(
            count == budget
            and invoked[0].get("native_step") == count
            and not (prefix_terminated or prefix_truncated),
            "Closed-loop handoff requires an unfinished prefix at the budget",
        )
    else:
        require(count == len(native_steps), "Closed-loop actions after prefix without handoff")

    return dict(
        **claim,
        steps=len(native_steps),
        success=first is not None,
        first_terminated_step=first,
        truncated=truncated,
        initial_state_sha256=shas.pop(),
        handoff_invoked=bool(invoked),
        native_action_sources=native_provenance(provenance, len(native_steps), count),
    )


def instrument(g5_client, LiberoPrimitives, record, case, memory, repo):
    """Install once in a disposable client process. The caller provides read-only memory."""
    memory = Path(memory).resolve(strict=True)
    native_solve = g5_client.native_solve

    @functools.wraps(native_solve)
    def observed_solve(*args, **kwargs):
        record(case, "handoff_invocations", {"native_step": g5_client.native_steps()})
        return native_solve(*args, **kwargs)

    g5_client.native_solve = observed_solve
    begin = LiberoPrimitives.begin_primitive
    end = LiberoPrimitives.end_primitive

    @functools.wraps(begin)
    def observed_begin(self, name):
        self._g5_audit_primitive = name
        return begin(self, name)

    @functools.wraps(end)
    def observed_end(self):
        try:
            return end(self)
        finally:
            self._g5_audit_primitive = None

    LiberoPrimitives.begin_primitive = observed_begin
    LiberoPrimitives.end_primitive = observed_end

    def observe(method, provenance):
        @functools.wraps(method)
        def observed(self, *args, **kwargs):
            before = g5_client.native_steps()
            try:
                return method(self, *args, **kwargs)
            finally:
                last = g5_client.native_steps()
                if last > before:
                    record(
                        case,
                        "action_provenance",
                        {"first_step": before + 1, "last_step": last, "source": provenance(self)},
                    )

        return observed

    def primitive_source(self):
        return (
            "vla_prefix"
            if getattr(self, "_g5_audit_primitive", None) == "pi05_prefix"
            else "planner"
        )

    LiberoPrimitives._step_env = observe(LiberoPrimitives._step_env, primitive_source)
    LiberoPrimitives._vlm_chunk = observe(LiberoPrimitives._vlm_chunk, lambda _: "vla_tool")
    toolkit_execute = g5_client.Toolkit.execute_tool

    @functools.wraps(toolkit_execute)
    def observed_tool(self, name, args):
        result = toolkit_execute(self, name, args)
        if name in ("read_text_file", "list_dir") and args.get("path"):
            requested = (Path(repo) / args["path"]).resolve()
            if requested.is_relative_to(memory):
                record(
                    case,
                    "memory_accesses",
                    {
                        "tool": name,
                        "path": str(requested.relative_to(memory)),
                        "success": not bool(result.data.get("error")),
                    },
                )
        return result

    g5_client.Toolkit.execute_tool = observed_tool
