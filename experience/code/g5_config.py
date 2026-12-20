"""Shared collection grids, handoff rules and receipt checks. Standard library only."""

import hashlib
from itertools import product
import json
import os
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[2] / "configs/collection.example.json"
SWAP = "libero_goal_swap"
ORIGINAL = {"goal": "libero_goal", "spatial": "libero_spatial"}
SPLITS = ("DEV", "SEL", *ORIGINAL)
GROUPS = {"DEV", "SEL", "rehearsal", "retention"}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def unique_fields(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "Duplicate collection setting")
    return fields


def integer(value, low=1, high=None):
    return type(value) is int and low <= value and (high is None or value <= high)


def native_id(trial, count):
    """RPent keeps the one-based seed but selects the state using a zero-based RID."""
    require(type(count) is int and count == 50 and integer(trial, 1, count), "Expected a 50-state LIBERO task")
    return trial % count


def check_resets(rows, task, trial):
    require(rows, "Missing physical reset")
    for row in rows:
        rid = native_id(trial, row["native_trial_count"])
        require(
            (row["task"], row["trial"], row["seed"], row["runtime_rid"]) == (task, trial, trial, rid),
            "Physical reset differs from the requested case",
        )
    require(len({row["state_vector_sha256"] for row in rows}) == 1, "Inconsistent initial states")


def ids(values, low, high, name):
    require(
        isinstance(values, list) and values and all(integer(i, low, high) for i in values)
        and len(values) == len(set(values)),
        f"Invalid or duplicate values in {name}",
    )
    return tuple(values)


class Collection:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        raw = json.loads(self.path.read_bytes(), object_pairs_hook=unique_fields)
        fields = {
            "namespace", "tasks", "teacher_tasks", "acceptance", "states", "repeats",
            "limits", "prefix_steps", "wall_seconds", "selection_gap", "min_dev_successes",
        }
        require(isinstance(raw, dict) and raw.keys() == fields, "Unexpected collection settings")
        require(isinstance(raw["namespace"], str) and raw["namespace"].strip(), "Missing namespace")
        for group, names in (
            ("states", GROUPS), ("repeats", GROUPS), ("limits", {"swap", "teacher", *ORIGINAL}),
        ):
            require(isinstance(raw[group], dict) and raw[group].keys() == names, f"Invalid {group}")
        self.tasks = ids(raw["tasks"], 0, 9, "tasks")
        self.teacher_tasks = ids(raw["teacher_tasks"], 0, 9, "teacher_tasks")
        require(set(self.teacher_tasks) <= set(self.tasks), "Teacher task outside the panel")
        self.states = {name: ids(values, 1, 50, name) for name, values in raw["states"].items()}
        for first, second in (("DEV", "SEL"), ("rehearsal", "retention")):
            require(set(self.states[first]).isdisjoint(self.states[second]), f"{first}/{second} overlap")
        self.repeats = {
            name: ids(values, 0, None, f"{name} repeats") for name, values in raw["repeats"].items()
        }
        self.limits = raw["limits"]
        self.wall_seconds = raw["wall_seconds"]
        for value in (*self.limits.values(), self.wall_seconds):
            require(integer(value), "Expected positive integer limits")
        self.prefix_steps = ids(
            raw["prefix_steps"], 1, min(self.limits["swap"], self.limits["teacher"] - 1), "prefix_steps"
        )
        pairs = raw["acceptance"]
        require(isinstance(pairs, list) and pairs, "Missing acceptance keys")
        for pair in pairs:
            require(
                isinstance(pair, list) and len(pair) == 2 and all(type(i) is int for i in pair)
                and pair[0] in self.teacher_tasks and pair[1] in self.states["DEV"],
                "Acceptance key outside the teacher grid",
            )
        self.acceptance = tuple(map(tuple, pairs))
        require(len(set(self.acceptance)) == len(pairs), "Duplicate acceptance key")
        self.selection_gap = raw["selection_gap"]
        self.min_dev_successes = raw["min_dev_successes"]
        require(integer(self.selection_gap, 1, self.panel_size("SEL")), "Invalid selection gap")
        require(integer(self.min_dev_successes, 1, self.panel_size("DEV")), "Invalid DEV threshold")
        encoded = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        self.signature = hashlib.sha256(encoded).hexdigest()

    def seed(self, *key):
        raw = json.dumps((self.signature, *key), separators=(",", ":")).encode()
        return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**63)

    def panel_size(self, name):
        return len(self.teacher_tasks) * len(self.states[name]) * len(self.repeats[name])

    def teacher_grid(self, repeat):
        pairs = product(self.teacher_tasks, self.states["DEV"])
        return sorted(pairs, key=lambda pair: self.seed("teacher-order", repeat, *pair))

    def prefix(self, repeat):
        require(integer(repeat), "Teacher repeats start at one")
        return self.prefix_steps[(repeat - 1) % len(self.prefix_steps)]

    def teacher_seed(self, stage, arm, task, trial, repeat, prefix):
        require(stage in ("m1_h2p", "m2_collect", "d2"), "Unknown teacher stage")
        require(arm == "H2p" or (arm == "H1" and stage == "m2_collect"), "Unexpected teacher arm")
        require(
            integer(task, 0) and task in self.teacher_tasks and integer(trial)
            and trial in self.states["DEV"] and integer(repeat) and integer(prefix, 0)
            and prefix == (self.prefix(repeat) if arm == "H2p" else 0),
            "Unexpected teacher key or prefix budget",
        )
        if stage != "d2":
            inherited = arm == "H2p" and repeat == 1 and (task, trial) in self.acceptance
            require(inherited == (stage == "m1_h2p"), "Invalid use of an acceptance key")
        return self.seed("teacher", stage, arm, task, trial, repeat, prefix)

    def panel(self, model, split):
        require(split in SPLITS and (model != "rft" or split == "DEV"), "Invalid policy panel")
        if model == "rehearsal":
            require(split in ORIGINAL, "Invalid rehearsal suite")
        if split in ORIGINAL:
            group = "rehearsal" if model == "rehearsal" else "retention"
            return ORIGINAL[split], self.states[group], self.repeats[group], self.limits[split]
        return SWAP, self.states[split], self.repeats[split], self.limits["swap"]

    def pure_cases(self, model):
        splits = ORIGINAL if model == "rehearsal" else ("DEV",) if model == "rft" else SPLITS
        for split in splits:
            suite, trials, repeats, limit = self.panel(model, split)
            for repeat in repeats:
                pairs = product(self.tasks, trials)
                ordered = sorted(pairs, key=lambda pair: self.seed("policy-order", split, repeat, *pair))
                for task, trial in ordered:
                    yield split, suite, task, trial, repeat, limit

    def pure_seed(self, model, split, suite, task, trial, repeat, limit):
        expected_suite, trials, repeats, cap = self.panel(model, split)
        require(
            integer(task, 0) and task in self.tasks and integer(trial) and trial in trials
            and integer(repeat, 0) and repeat in repeats and integer(limit) and limit == cap
            and suite == expected_suite,
            "Unexpected policy key or action limit",
        )
        return self.seed("policy", model, split, suite, task, trial, repeat)

    def verify_child(self, env):
        task, trial = int(env["G5_CASE_TASK"]), int(env["G5_CASE_TRIAL"])
        repeat = int(env["G5_REPEAT"])
        if "G5_HARNESS_MODE" in env:
            require(
                env["G5_CASE_SUITE"] == SWAP and env["G5_CASE_SPLIT"] == "DEV", "Wrong teacher suite"
            )
            seed = self.teacher_seed(
                env["G5_STAGE"], env["G5_HARNESS_MODE"], task, trial, repeat, int(env["G5_PREFIX_STEPS"])
            )
        else:
            seed = self.pure_seed(
                env["G5_MODEL"], env["G5_CASE_SPLIT"], env["G5_CASE_SUITE"],
                task, trial, repeat, int(env["G5_ACTION_LIMIT"]),
            )
        require(seed == int(env["G5_EPISODE_SEED"]), "Unexpected child episode seed")

    def check_receipt(self, row):
        require(row.get("collection_sha256") == self.signature, "Collection profile changed")

    def check_teacher(self, stage, row):
        self.check_receipt(row)
        arm, key, repeat = row["harness"], (row["task_id"], row["initial_state_id"]), row["repeat"]
        prefix = row.get("pi05_prefix")
        if arm == "H1":
            require(prefix in (None, {}), "Unexpected prefix for a demonstration")
            budget = 0
        else:
            require(isinstance(prefix, dict) and "limit" in prefix, "Missing student prefix")
            budget = prefix["limit"]
        seed = self.teacher_seed(stage, arm, *key, repeat, budget)
        require(type(row["seed"]) is int and row["seed"] == seed, "Unexpected teacher receipt seed")
        return arm, key, repeat

    def check_teacher_rows(self, stage, rows):
        seen = {self.check_teacher(stage, row) for row in rows}
        require(len(seen) == len(rows), "Duplicate teacher receipt")
        if stage == "m1_h2p":
            require(len(seen) == len(self.acceptance), "Incomplete acceptance grid")

    def check_policy_rows(self, model, rows):
        expected = set(self.pure_cases(model))
        for number, row in enumerate(rows, 1):
            self.check_receipt(row)
            key = tuple(row.get(name) for name in (
                "split", "suite", "task_id", "initial_state_id", "repeat", "action_limit"
            ))
            seed = row.get("episode_seed")
            require(
                row.get("model") == model and type(seed) is int
                and self.pure_seed(model, *key) == seed and key in expected,
                f"{model}:{number}: duplicate or unregistered receipt",
            )
            expected.remove(key)
            steps, success = row.get("steps"), row.get("success")
            first = row.get("first_terminated_step")
            require(
                integer(steps, 1, key[-1]) and type(success) in (bool, int) and success in (0, 1)
                and "first_terminated_step" in row and bool(success) == (first is not None)
                and (first is None or (type(first) is int and first == steps)),
                f"{model}:{number}: inconsistent pure outcome",
            )
        require(not expected, f"{model}: missing {len(expected)} registered receipts")


PLAN = Collection(os.environ.get("PRAXIS_COLLECTION_CONFIG", EXAMPLE))
require(
    os.environ.get("G5_COLLECTION_SHA256", PLAN.signature) == PLAN.signature,
    "Collection profile changed after launch",
)
