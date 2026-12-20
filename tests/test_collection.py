"""Collection profiles are isolated across phases, processes and subsequent replays."""

import itertools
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
CODE = ROOT / "experience/code"
EXAMPLE = ROOT / "configs/collection.example.json"
sys.path.insert(0, str(CODE))
os.environ.pop("PRAXIS_COLLECTION_CONFIG", None)
os.environ.pop("G5_COLLECTION_SHA256", None)

import agent
import g5_collect as collect
import g5_config as config
import g5_export as export
import g5_launch as launch
import g5_pure as pure


class CollectionTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.profile = self.root / "custom.json"
        self.data = json.loads(EXAMPLE.read_text())

    def load(self, **changes):
        self.profile.write_text(json.dumps(self.data | changes))
        return config.Collection(self.profile)

    def test_public_panels(self):
        self.assertEqual(config.PLAN.path, EXAMPLE)
        self.assertEqual(len(list(pure.cases("rft"))), 4)
        self.assertEqual(len(list(pure.cases("rehearsal"))), 8)
        self.assertEqual(len(list(pure.cases("a"))), 14)
        panels = {}
        for name in ("a", "rehearsal"):
            for split, suite, task, trial, repeat, limit in pure.cases(name):
                key = name if name == "rehearsal" else split
                panels.setdefault(key, set()).add((suite, task, trial))
        for left, right in itertools.combinations(panels.values(), 2):
            self.assertTrue(left.isdisjoint(right))

    def test_custom_profile_and_boundaries(self):
        plan = self.load(
            tasks=[9], teacher_tasks=[9], acceptance=[[9, 50]],
            states={"DEV": [50], "SEL": [1], "rehearsal": [1], "retention": [50]},
            selection_gap=1, min_dev_successes=1,
        )
        self.assertEqual(plan.teacher_grid(1), [(9, 50)])
        self.assertEqual(len(list(plan.pure_cases("a"))), 4)
        self.assertEqual(len(list(plan.pure_cases("rft"))), 1)
        self.assertEqual(len(list(plan.pure_cases("rehearsal"))), 2)
        self.assertEqual(plan.prefix(1), plan.prefix(1 + len(plan.prefix_steps)))
        self.assertNotEqual(plan.signature, config.PLAN.signature)

    def test_teacher_dispatch_with_inherited_cases(self):
        plan = config.PLAN

        def receipt(stage, arm, key, repeat, cap, *unused):
            row = dict(
                collection_sha256=plan.signature, harness=arm, task_id=key[0],
                initial_state_id=key[1], repeat=repeat,
                seed=plan.teacher_seed(stage, arm, *key, repeat, cap),
                success=False, wall_s=1, steps=cap + 1, planner_input_tokens=1, planner_output_tokens=1,
            )
            if arm == "H2p":
                row["pi05_prefix"] = {"limit": cap, "terminated": False}
            return row

        initial = [receipt("m1_h2p", "H2p", key, 1, plan.prefix(1)) for key in plan.acceptance]
        target = len(initial) + 1
        with (
            patch.object(collect, "RUN", self.root),
            patch.object(collect, "case_roots", return_value=(self.root,)),
            patch.object(collect, "run_case", side_effect=receipt),
        ):
            text = "".join(json.dumps(r) + "\n" for r in initial)
            (self.root / "m1_h2p_episodes.jsonl").write_text(text)
            report = collect.dispatch("m2_collect", {}, {1: (None, None)}, 0, target)
        self.assertEqual(report["H1"]["episode_count"], target)
        self.assertEqual(report["H2p"]["episode_count"], target)
        self.assertEqual(report["H2p"]["inherited"], len(initial))
        rows = agent.rows(self.root / "m2_collect_episodes.jsonl")
        plan.check_teacher_rows("m2_collect", rows)
        plan.check_receipt(agent.read(self.root / "m2_collect_status.json"))
        first = next(row for row in rows if row["harness"] == "H1")
        plan.check_teacher("m2_collect", first | {"pi05_prefix": {}})
        for changed in (
            {"pi05_prefix": {"limit": 1}}, {"seed": -1}, {"collection_sha256": "other"},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                plan.check_teacher("m2_collect", first | changed)
        for stage, altered in (
            ("m1_h2p", initial[:-1]), ("m1_h2p", initial + initial),
            ("m2_collect", initial), ("d2", [first]),
        ):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                plan.check_teacher_rows(stage, altered)

    def test_child_keys_and_reset_boundary(self):
        plan = config.PLAN
        task, trial = plan.acceptance[0]
        cap = plan.prefix(1)
        env = dict(
            G5_HARNESS_MODE="H2p", G5_CASE_SPLIT="DEV", G5_CASE_SUITE=config.SWAP,
            G5_CASE_TASK=str(task), G5_CASE_TRIAL=str(trial), G5_STAGE="m1_h2p",
            G5_REPEAT="1", G5_PREFIX_STEPS=str(cap),
            G5_EPISODE_SEED=str(plan.teacher_seed("m1_h2p", "H2p", task, trial, 1, cap)),
        )
        plan.verify_child(env)
        for changed in (
            dict(G5_CASE_SPLIT="SEL"), dict(G5_STAGE="m2_collect"), dict(G5_REPEAT="0"),
            dict(G5_EPISODE_SEED="-1"), dict(G5_PREFIX_STEPS=str(cap + 1)),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                plan.verify_child(env | changed)
        key = next(plan.pure_cases("rehearsal"))
        split, suite, task, trial, repeat, limit = key
        pure_env = dict(
            G5_MODEL="rehearsal", G5_CASE_SPLIT=split, G5_CASE_SUITE=suite,
            G5_CASE_TASK=str(task), G5_CASE_TRIAL=str(trial), G5_REPEAT=str(repeat),
            G5_ACTION_LIMIT=str(limit), G5_EPISODE_SEED=str(plan.pure_seed("rehearsal", *key)),
        )
        plan.verify_child(pure_env)
        with self.assertRaises(ValueError):
            plan.verify_child(pure_env | {"G5_CASE_TRIAL": str(plan.states["retention"][0])})
        reset = dict(task=task, trial=50, seed=50, runtime_rid=0, native_trial_count=50,
                     state_vector_sha256="fixture")
        config.check_resets([reset], task, 50)
        self.assertEqual(config.native_id(1, 50), 1)
        for changed in (
            dict(seed=0), dict(runtime_rid=50), dict(native_trial_count=49),
            dict(task=-1), dict(state_vector_sha256="different"),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                config.check_resets([reset, reset | changed], task, 50)

    def test_rehearsal_uses_only_its_registered_states(self):
        plan = config.PLAN
        rows = []
        for key in plan.pure_cases("rehearsal"):
            split, suite, task, trial, repeat, limit = key
            rows.append(dict(
                collection_sha256=plan.signature, model="rehearsal", suite=suite, split=split,
                task_id=task, initial_state_id=trial, repeat=repeat, action_limit=limit,
                episode_seed=plan.pure_seed("rehearsal", *key), steps=4, first_terminated_step=4,
                success=True, initial_state_sha256="fixture", instruction="move", flywheel="synthetic",
            ))
        segment = export.Segment("x", 0, 4, "move", "x")
        with patch.object(export, "segments", return_value=([segment], [])):
            selected, states, quotas = export.rehearsal_selection(rows, 5)
            self.assertEqual(sum(item.length for item in selected), 10)
            self.assertTrue(all(row["initial_state_id"] in plan.states["rehearsal"] for row in states))
            sizes = {split: sum(q.values()) for split, q in quotas.items()}
            self.assertEqual(sizes, {"goal": 5, "spatial": 5})
            for changed in (
                rows[:-1], rows + rows[:1],
                [rows[0] | {"initial_state_id": plan.states["retention"][0]}, *rows[1:]],
            ):
                with self.assertRaises(ValueError):
                    export.rehearsal_selection(changed, 5)
        with self.assertRaises(ValueError):
            export.check_source(dict(suite=config.SWAP, task_id=task, seed=plan.states["SEL"][0],
                                     training_step_count=1), "rft")

    def test_export_only_needs_successes_from_requested_pools(self):
        args = SimpleNamespace(d_mix_base=None, rehearsal=None, acceptance="acceptance",
                               collection="collection", rft="rft", output=self.root)
        inputs = {"acceptance": [{"harness": "H2p"}], "collection": [{"harness": "H1"}], "rft": [{}]}

        def select(row, kind):
            if kind == missing:
                return [], []
            return [export.Segment(kind, 0, 4, "move", kind)], []

        with (
            patch.object(export, "NORM", EXAMPLE),
            patch.object(export, "listing", side_effect=inputs.get),
            patch.object(export.PLAN, "check_policy_rows"),
            patch.object(export.PLAN, "check_teacher_rows"),
            patch.object(export, "segments", side_effect=select),
            patch.object(export, "publish") as publish,
        ):
            for missing, arm in (("rescue", "d_BC"), ("rescue", "f"), ("demonstration", "d_DAg")):
                args.arm = arm
                export.build(args)
                self.assertEqual(publish.call_args.args[1], arm)
            missing = "demonstration"
            for arm in (None, "d_BC", "f"):
                args.arm = arm
                with self.assertRaisesRegex(RuntimeError, "No trainable frames for d_BC"):
                    export.build(args)
            self.assertEqual(publish.call_count, 3)

    def test_parent_uses_configured_rpent_checkout(self):
        source = self.root / "source"
        source.mkdir()
        with (
            patch.object(pure, "require_run_paths"),
            patch.object(agent, "require_loopback"),
            patch.object(agent, "R", source),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(pure, "space", side_effect=RuntimeError("offline")),
        ):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                pure.collect("a", None)
            self.assertIn(str(source), sys.path)

    def test_invalid_settings(self):
        states = self.data["states"]
        for values in (
            dict(tasks=[True]), dict(teacher_tasks=[]), dict(acceptance=[]),
            dict(acceptance=[self.data["acceptance"][0]] * 2),
            dict(acceptance=[[9, 51]]), dict(prefix_steps=[0]), dict(prefix_steps=[1.5]),
            dict(prefix_steps=[self.data["limits"]["teacher"]]),
            dict(states=states | {"SEL": states["DEV"]}),
            dict(states=states | {"retention": states["rehearsal"]}),
            dict(states=states | {"SEL": [0]}), dict(states=states | {"SEL": [51]}),
            dict(states=states | {"SEL": [1, 1]}), dict(states={}),
            dict(repeats=self.data["repeats"] | {"DEV": False}),
            dict(repeats=self.data["repeats"] | {"DEV": [0, 0]}),
            dict(repeats=self.data["repeats"] | {"rehearsal": [-1]}),
            dict(selection_gap=0), dict(min_dev_successes=999), dict(unknown=True),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.load(**values)
        self.profile.write_text('{"tasks": [], "tasks": []}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            config.Collection(self.profile)

    def test_child_process_from_another_directory(self):
        custom = self.load(repeats=self.data["repeats"] | {"DEV": [7, 1, 3]})
        case = self.root / "child"
        case.mkdir()
        with patch.object(agent, "WORK", self.root), patch.object(launch, "PLAN", custom):
            env = launch.environment(0, case)
        self.assertEqual(env["PRAXIS_COLLECTION_CONFIG"], str(self.profile))
        command = [sys.executable, "-S", "-B", str(CODE / "g5_pure.py"), "rft"]
        child = subprocess.run(command, env=env, cwd=case, text=True, capture_output=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn("12 candidate episodes", child.stdout)
        self.load()
        changed = subprocess.run(command, env=env, cwd=case, text=True, capture_output=True)
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("changed", changed.stderr)


if __name__ == "__main__":
    unittest.main()
