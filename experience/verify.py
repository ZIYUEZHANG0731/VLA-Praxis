"""Exercise the live collection rules on synthetic inputs, without models or services."""

import itertools
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
CLOSED = HERE.parent / "methods" / "closed"
sys.path[:0] = [str(CODE), str(CLOSED)]
os.environ.pop("PRAXIS_COLLECTION_CONFIG", None)
os.environ.pop("G5_COLLECTION_SHA256", None)

import agent
import g5_capacity as capacity
import g5_cases as cases
import g5_collect as collect
from g5_config import PLAN, SPLITS
import g5_export as export
import g5_launch as launch
import g5_pure as pure
import g5_select as selection
import handoff
import io_guard
import protocol


class Collection(unittest.TestCase):
    def test_scripts_compile(self):
        for folder in (CODE, CLOSED):
            for source in folder.glob("*.py"):
                compile(source.read_bytes(), str(source), "exec")

    def test_schedule(self):
        accepted = set(cases.KEYS)
        grid = set(itertools.product(PLAN.teacher_tasks, PLAN.states["DEV"]))
        self.assertTrue(accepted <= grid)
        first = list(itertools.islice(collect.candidates("m2_collect"), 2 * len(grid) - len(accepted)))
        self.assertEqual(
            set(first),
            {("H1", key, 1, 0) for key in grid}
            | {("H2p", key, 1, PLAN.prefix(1)) for key in grid - accepted},
        )
        repeats = len(PLAN.prefix_steps) + 1
        second = list(itertools.islice(collect.candidates("d2"), len(grid) * repeats))
        self.assertEqual(
            second,
            [
                ("H2p", key, rep, PLAN.prefix(rep))
                for rep in range(1, repeats + 1)
                for key in PLAN.teacher_grid(rep)
            ],
        )
        with self.assertRaises(ValueError):
            next(collect.candidates("unknown"))

    def test_planner_configuration(self):
        with patch.dict(os.environ, {"PRAXIS_QWEN": str(HERE)}):
            cmd = launch.planner_command(2, 14444)
        for flag, value in {
            "--seed": str(PLAN.seed("planner", 2) % (2**32)),
            "--host": "127.0.0.1",
            "--port": "14444",
            "--max-model-len": "262144",
        }.items():
            self.assertEqual(cmd.count(flag), 1)
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIs(
            json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1])["enable_thinking"],
            False,
        )
        with patch.object(agent.socket, "if_nameindex", return_value=[(1, "lo"), (2, "eth0")]):
            with self.assertRaises(RuntimeError):
                agent.require_loopback()

    def test_model_routing(self):
        with TemporaryDirectory() as root:
            folder = Path(root).resolve()
            base = folder / "RLinf-Pi05-LIBERO-130-fullshot-SFT"
            base.mkdir()
            with patch.dict(os.environ, {"PRAXIS_MODELS": str(folder)}):
                parent = launch.policy_command(15151)
                student = launch.policy_command(15151, folder)
            self.assertEqual(Path(parent[2]).name, "agent_components.py")
            self.assertEqual(Path(student[2]).name, "g5_pi.py")
            self.assertEqual(parent[-1], str(base))
            self.assertEqual(student[-1], str(folder))

    def test_child_environment(self):
        with TemporaryDirectory() as root:
            folder = Path(root).resolve()
            with (
                patch.object(agent, "WORK", folder),
                patch.dict(
                    os.environ, {"PRAXIS_RUN": "runs", "UNRELATED_SETTING": "synthetic"}, clear=True
                ),
            ):
                env = launch.environment(0, folder)
            self.assertNotIn("UNRELATED_SETTING", env)
            self.assertEqual(env["G5_CASE"], str(folder))
            self.assertEqual(env["PRAXIS_RUN"], str(Path("runs").resolve()))
            self.assertEqual(env["VLLM_HOST_IP"], "127.0.0.1")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")

    def test_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            repo, out, memory = root / "repo", root / "case", root / "memory"
            (out / "notes").mkdir(parents=True)
            memory.mkdir()
            for tool, target, expected in (
                ("read_text_file", "robots/libero/guides/a.md", True),
                ("list_dir", None, True),
                ("read_text_file", "config.yaml", False),
                ("read_text_file", "../outside", False),
                ("list_dir", memory, True),
                ("write_text_file", memory / "entry.md", False),
                ("write_text_file", out / "notes" / "local.md", True),
                ("write_text_file", out / "notes" / "../../outside.md", False),
                ("write_text_file", out / "system_prompt.txt", False),
                ("write_text_file", out / "native" / "states.json", False),
            ):
                self.assertEqual(
                    io_guard.check(tool, target, repo, out, memory)[0], expected, target
                )
            if os.name == "posix":
                (out / "notes" / "alias").symlink_to(memory, target_is_directory=True)
                self.assertFalse(
                    io_guard.check(
                        "write_text_file", out / "notes" / "alias" / "a.md", repo, out, memory
                    )[0]
                )

    def test_handoff(self):
        anchor = 'view_env_state({"step": 0})'
        for width, state in ((0.06, "open"), (0.059, "closed")):
            system, user, gripper = handoff.handoff_prompts(anchor * 2, anchor, width)
            self.assertEqual(gripper, state)
            self.assertNotIn(anchor, system + user)
            self.assertEqual((system + user).count(handoff.NEW), 3)
        with self.assertRaises(RuntimeError):
            handoff.handoff_prompts(anchor, anchor, 0.01)

        for terminal, truncated, expected in (
            (None, None, True),
            (7, None, False),
            (None, 3, False),
        ):
            steps = []
            env = SimpleNamespace(terminated=False, truncated=False)

            def step(action):
                steps.append(action)
                env.terminated = len(steps) == terminal
                env.truncated = len(steps) == truncated

            robot = SimpleNamespace(
                env=env,
                _last_obs={"task_descriptions": "move the block"},
                begin_primitive=lambda label: self.assertEqual(label, "pi05_prefix"),
                end_primitive=lambda: None,
                _step_env=step,
                model=SimpleNamespace(predict=lambda obs, options: range(5)),
            )
            toolkit = SimpleNamespace(
                primitives=robot,
                get_env_state=lambda **kwargs: SimpleNamespace(data={"step": len(steps)}),
            )
            result = handoff.run_prefix(toolkit, PLAN.prefix(1), 60, lambda: len(steps))
            self.assertIs(result["handoff"], expected)
            self.assertEqual(result["latest_state_step"], terminal or truncated or PLAN.prefix(1))

    def test_selection_and_frames(self):
        costs = {
            "arms": {
                "H1": {"slot_seconds": 10, "successful": 2},
                "H2p": {"slot_seconds": 8, "successful": 2},
            }
        }
        n = PLAN.panel_size("SEL")
        bc = {"n": n, "success": n}
        for gap, expected in ((PLAN.selection_gap, "d_BC"), (PLAN.selection_gap - 1, "d_DAg")):
            choice = selection.select_arm(bc, {"n": n, "success": n - gap}, costs)
            self.assertEqual(choice[0], expected)
        self.assertEqual(export.balanced_quotas({0: 1, 1: 80, 2: 20}, 12), {0: 1, 1: 6, 2: 5})
        with self.assertRaises(ValueError):
            export.balanced_quotas({0: 2}, 3)
        segment = export.Segment("episode", 4, 10, "test", "rft")
        taken, repeated = export.take_rft([segment], 8)
        self.assertEqual(([seg.length for seg in taken], repeated), ([6, 2], 2))
        self.assertEqual(export.segments({"success": False}, "rescue"), ([], []))
        self.assertEqual(
            export.segments({"success": True, "pi05_prefix": {"terminated": True}}, "rescue"),
            ([], []),
        )

    def test_selection_receipts(self):
        def receipts():
            for split, suite, task, state, repeat, limit in pure.cases("d_BC"):
                yield dict(
                    collection_sha256=PLAN.signature,
                    model="d_BC",
                    split=split,
                    suite=suite,
                    task_id=task,
                    initial_state_id=state,
                    repeat=repeat,
                    action_limit=limit,
                    steps=limit,
                    first_terminated_step=None,
                    success=False,
                    episode_seed=PLAN.pure_seed("d_BC", split, suite, task, state, repeat, limit),
                )

        with TemporaryDirectory() as directory, patch.object(selection, "PUBLIC", Path(directory)):
            path = Path(directory) / "pure_d_BC_episodes.jsonl"

            def load(rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return selection.load("d_BC")[0]

            rows = list(receipts())
            self.assertEqual(len(load(rows)["SEL"]), sum(row["split"] == "SEL" for row in rows))
            for field, wrong in (
                ("model", "a"),
                ("suite", "libero_goal"),
                ("initial_state_id", PLAN.states["SEL"][0]),
                ("collection_sha256", "another-run"),
                ("action_limit", PLAN.limits["swap"] + 1),
                ("episode_seed", 0),
                ("repeat", max(PLAN.repeats["DEV"]) + 1),
                ("first_terminated_step", 0),
                ("success", True),
                ("steps", 0),
            ):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load([rows[0] | {field: wrong}, *rows[1:]])
            with self.assertRaises(ValueError):
                load(rows[:-1])
            with self.assertRaises(ValueError):
                load([rows[1], *rows[1:]])

    def test_mix_comparisons(self):
        panels = {split: {} for split in SPLITS}
        for split, _, task, trial, repeat, _ in pure.cases("a"):
            panels[split][task, trial, repeat] = {"first_terminated_step": None}
        costs = {"slot_seconds": 100, "successful": 5}
        scores = {"delta": 0, "lower_90_one_sided": 0, "p_decrease_one_sided_exact": 1}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "m2_collect_status.json").write_text(
                json.dumps({"arms": {"H1": costs, "H2p": costs}, "collection_sha256": PLAN.signature})
            )
            with (
                patch.object(selection, "PUBLIC", folder),
                patch.object(selection, "load", return_value=(panels, "synthetic")),
                patch.object(selection, "paired", return_value=scores),
            ):
                for final, name, expected in (
                    (False, "M3_selection.json", {"a", "d_BC"}),
                    (True, "M3_statistics.json", {"a", "d_BC", "e"}),
                ):
                    selection.main(["d_mix"], final)
                    report = json.loads((folder / name).read_bytes())
                    self.assertEqual(set(report["d_mix_vs_baselines"]), expected)

    def test_storage_floor(self):
        with patch.object(capacity.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaises(capacity.StorageFloor):
                capacity.check_runtime()
        with (
            patch.dict(os.environ, {"PRAXIS_MIN_FREE_BYTES": "100"}),
            patch.object(capacity.shutil, "disk_usage", return_value=SimpleNamespace(free=100)),
        ):
            capacity.check_runtime()
            with self.assertRaises(capacity.StorageFloor):
                capacity.check_start(peak_bytes=101)
            with patch.dict(os.environ, {"PRAXIS_MIN_FREE_BYTES": "-1"}):
                with self.assertRaises(ValueError):
                    capacity.check_runtime()
        with TemporaryDirectory() as directory:
            destination = Path(directory).resolve()

            def free(path):
                return SimpleNamespace(free=99 if path == destination else 200)

            with (
                patch.dict(os.environ, {"PRAXIS_MIN_FREE_BYTES": "100"}),
                patch.object(capacity.shutil, "disk_usage", side_effect=free),
            ):
                capacity.check_runtime()
                with self.assertRaises(capacity.StorageFloor):
                    capacity.check_runtime(destination / "new-dataset")

    def test_collection_preflight(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "PRAXIS_RUN"):
                capacity.require_run_paths()
            for budget in (0, -1, float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "time budget"):
                    collect.main("m2_collect", None, budget)
        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, {"PRAXIS_RUN": root, "PRAXIS_RUNTIME": root}),
        ):
            capacity.require_run_paths()

    def test_layout_needs_local_baseline(self):
        rows = [
            dict(
                pi05_prefix={"handoff": True},
                start_unix_s=0,
                end_unix_s=60,
                pi_wait_s=[0.2],
                sam_wait_s=[],
                first_location={"latest": True},
                success=True,
                wall_s=60,
                planner_input_tokens=1,
                planner_output_tokens=1,
            )
        ]
        summary = cases.summarize_m1(rows)
        self.assertTrue(summary["handoff_accepted"])
        self.assertFalse(summary["three_engine_layout_passed"])
        self.assertTrue(cases.summarize_m1(rows, 30)["three_engine_layout_passed"])
        self.assertFalse(cases.summarize_m1(rows, 55)["three_engine_layout_passed"])

    def test_closed_schedule(self):
        seeds = set()
        for suite in protocol.SUITES:
            repeats = protocol.repeats_for(protocol.RULES, suite)
            schedule = protocol.schedule(repeats)
            self.assertEqual(len(schedule), sum(repeats.values()))
            self.assertEqual(
                set(schedule), {(arm, r) for arm, count in repeats.items() for r in range(count)}
            )
            for arm, repeat in schedule:
                claim = protocol.claim(suite, arm, 0, 5, repeat)
                self.assertEqual(claim, protocol.claim(suite, arm, 0, 5, repeat))
                self.assertNotIn(claim["episode_seed"], seeds)
                seeds.add(claim["episode_seed"])
                self.assertFalse(claim["flywheel"])

    def test_closed_loop(self):
        claim = protocol.claim(protocol.SUITES[0], "b", 0, 5, 0)
        cap = claim["K"]
        steps = [dict(step=i, terminated=i == cap + 3, truncated=False) for i in range(1, cap + 4)]
        resets = [
            dict(
                task=0,
                trial=5,
                seed=5,
                runtime_rid=5,
                native_trial_count=50,
                state_vector_sha256="fixture",
            )
        ]
        events = [
            dict(first_step=a, last_step=b, source=k)
            for a, b, k in [
                (1, cap, "vla_prefix"), (cap + 1, cap + 1, "planner"), (cap + 2, cap + 3, "vla_tool")
            ]
        ]
        args = [
            claim,
            steps,
            resets,
            dict(steps=cap, handoff=True, terminated=False),
            [dict(native_step=cap)],
            events,
            {},
        ]
        result = protocol.audit(*args)
        self.assertEqual(result["native_action_sources"], {"total": cap + 3, "vla": cap + 2})
        self.assertTrue(result["success"])
        steps[-1].update(terminated=False, truncated=True)
        self.assertFalse(protocol.audit(*args)["success"])
        with self.assertRaises(ValueError):
            protocol.native_provenance(events[1:], cap + 3, cap)

    def test_closed_prefix_budget(self):
        claim = protocol.claim(protocol.SUITES[0], "b", 0, 5, 0)
        cap = claim["K"]
        reset = dict(
            task=0,
            trial=5,
            seed=5,
            runtime_rid=5,
            native_trial_count=50,
            state_vector_sha256="fixture",
        )

        def audit(count, total, handoff=False, stop=None, limit=cap, truncate=None, **timing):
            steps = [
                dict(step=i, terminated=i == stop, truncated=i == truncate)
                for i in range(1, total + 1)
            ]
            prefix = dict(
                limit=limit,
                steps=count,
                handoff=handoff,
                terminated=stop is not None and stop <= count,
                **timing,
            )
            invoked = [dict(native_step=count)] if handoff else []
            events = [dict(first_step=1, last_step=count, source="vla_prefix")]
            if total > count:
                events.append(dict(first_step=count + 1, last_step=total, source="planner"))
            return protocol.audit(claim, steps, [reset], prefix, invoked, events, {})

        self.assertTrue(audit(17, 17, stop=17)["success"])
        self.assertFalse(audit(17, 17, truncate=17)["success"])
        self.assertFalse(audit(cap, cap)["success"])
        self.assertTrue(audit(cap, cap + 1, handoff=True, stop=cap + 1)["success"])
        for count, total in ((cap, cap + 1), (cap + 1, cap + 1), (cap - 1, cap)):
            with self.subTest(count=count, total=total), self.assertRaises(ValueError):
                audit(count, total, stop=total)
        with self.assertRaises(ValueError):
            audit(cap, cap + 1, handoff=True, stop=cap)
        with self.assertRaises(ValueError):
            audit(cap, cap + 1, handoff=True, truncate=cap)
        with self.assertRaises(ValueError):
            audit(18, 18, stop=17)
        with self.assertRaises(ValueError):
            audit(cap, cap, limit=cap + 1)
        wall = claim["wall_limit_s"]
        self.assertFalse(audit(17, 17, elapsed_s=wall + 0.1, remaining_wall_s=0)["success"])
        self.assertTrue(audit(17, 17, stop=17, remaining_wall_s=5)["success"])
        self.assertTrue(audit(cap, cap + 1, True, cap + 1, elapsed_s=wall - 1)["success"])
        for timing in (
            dict(elapsed_s=wall),
            dict(remaining_wall_s=0),
            dict(elapsed_s=wall - 1, remaining_wall_s=2),
            dict(remaining_wall_s=-1),
            dict(elapsed_s=float("nan")),
        ):
            with self.subTest(timing=timing), self.assertRaises(ValueError):
                audit(cap, cap + 1, True, cap + 1, **timing)
        for count in (17, cap):
            for timing in (dict(elapsed_s=0.5), dict(remaining_wall_s=5)):
                with self.subTest(count=count, timing=timing), self.assertRaises(ValueError):
                    audit(count, count, **timing)
        claim["K"] = cap + 1
        with self.assertRaises(ValueError):
            audit(cap + 1, cap + 1, limit=cap + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
