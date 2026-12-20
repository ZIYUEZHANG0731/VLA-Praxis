"""Check paired sampling and the training preflight without external data or a GPU stack."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import fit
from build_indices import Schedule, Shares, construct, geometry
from prepare import build, demo_manifests, export


class SamplingTests(unittest.TestCase):
    def test_balanced_paired_replacements(self):
        slots, plan = build(None)
        count = plan["starts_per_epoch"]
        self.assertEqual(count, 2 * Schedule().global_batch)
        self.assertEqual(plan["updates_per_epoch"], 2)
        self.assertEqual(set(slots), {"00", "01", "10", "11"})
        self.assertEqual(plan["replacements"], dict(teacher=8, goal=3, spatial=1))
        for arm, starts in slots.items():
            self.assertEqual(len(starts), count)
            self.assertEqual(len(set(starts)), count)
            teacher = 8 if arm[0] == "1" else 0
            replay = 4 if arm[1] == "1" else 0
            self.assertEqual(
                Counter(name for name, _ in starts),
                Counter(f=count - teacher - replay, d_BC=teacher, d_mix=replay),
            )
            self.assertEqual(sum(a != b for a, b in zip(starts, slots["00"])), teacher + replay)
            for name, index in starts:
                self.assertIn(index, range(plan["sizes"][name]))
                if name == "d_BC":
                    self.assertLess(index, 13)
            if replay:
                self.assertEqual(sum(index < 39 for _, index in starts[-replay:]), 3)
        for a, b, c, d in zip(*(slots[k] for k in ("00", "01", "10", "11"))):
            self.assertTrue((a == b and c == d) or (a == c and b == d))

    def test_custom_schedule_and_replay_split(self):
        schedule = Schedule(ranks=3, micro_batch=1, accumulation=2, epochs=5)
        slots, plan = build(None, schedule, Shares("0.2", "3/8", "1/3"))
        self.assertEqual(plan["replacements"], dict(teacher=4, goal=3, spatial=6))
        self.assertEqual(plan["updates_per_epoch"], 4)
        self.assertEqual(plan["total_updates"], 20)
        self.assertEqual(Counter(name for name, _ in slots["11"]), Counter(f=11, d_BC=4, d_mix=9))
        for share in ("0", "1"):
            _, plan = build(None, schedule, Shares(goal_share=share))
            self.assertEqual(plan["replacements"]["goal"], 4 * int(share))

    def test_invalid_schedule_and_replacement_budget(self):
        for field in ("ranks", "micro_batch", "accumulation", "epochs"):
            for value in (0, -1, True, 1.5):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    Schedule(**{field: value})
        for shares in (
            Shares("0"), Shares("1/99"), Shares("1/0"), Shares("1", "1"),
            Shares("2/3", "1/9"), Shares(goal_share="1.2"), Shares(replay_share="-0.1"),
        ):
            with self.subTest(shares=shares), self.assertRaises(ValueError):
                build(None, shares=shares)

    def test_different_pool_size(self):
        rows = demo_manifests()
        for group in rows.values():
            for row in group:
                row["end"] = row["begin"] + 7
        _, plan = construct(rows)
        self.assertEqual(plan["starts_per_epoch"], Schedule().global_batch)
        self.assertEqual(plan["updates_per_epoch"], 1)
        for group in rows.values():
            for row in group:
                row["end"] = row["begin"] + 5
        with self.assertRaisesRegex(ValueError, "global batch"):
            construct(rows)

    def test_invalid_pool_relationships(self):
        data = demo_manifests()
        data["f"][0] = dict(data["f"][0], path="libero_goal_swap/task_0/seed_1/unshared")
        with self.assertRaisesRegex(ValueError, "shared"):
            construct(data)
        data = demo_manifests()
        data["f"][0] = dict(data["f"][0], task="different instruction")
        with self.assertRaisesRegex(ValueError, "inconsistent instruction"):
            construct(data)
        data = demo_manifests()
        data["d_mix"][:2] = reversed(data["d_mix"][:2])
        with self.assertRaisesRegex(ValueError, "intact"):
            construct(data)
        data = demo_manifests()
        data["d_mix"].pop()
        with self.assertRaisesRegex(ValueError, "insufficient"):
            construct(data)
        data = demo_manifests()
        data["f"][1]["path"] = data["d_BC"][0]["path"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            construct(data)

    def test_episode_bounds_and_splits(self):
        row = demo_manifests()["f"][0]
        for begin, end in ((False, 1), (0, 1.0), (-1, 1), (1, 1), (2, 1)):
            with self.subTest(begin=begin, end=end), self.assertRaisesRegex(ValueError, "bounds"):
                list(geometry([dict(row, begin=begin, end=end)]))
        for start in (10, 12):
            self.assertEqual(len(list(geometry([dict(row, end=10), dict(row, begin=start)]))), 2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            list(geometry([row, dict(row, path="archive/" + row["path"])]))


class TrainingPreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "plan"
        self.data = self.root / "data"
        self.rows = demo_manifests()
        for name, rows in self.rows.items():
            (self.data / ("g5_" + name)).mkdir(parents=True)
            self.write(name, rows)
        export(self.folder, *build(self.data))

    def write(self, name, rows):
        (self.data / ("g5_" + name) / "g5_segments.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_moving_sources_preserves_identity(self):
        for name, rows in self.rows.items():
            self.write(name, [dict(row, path="moved/" + row["path"]) for row in rows])
        plan, _, names = fit.read_plan(self.folder, "11")
        self.assertEqual(set(names), set(plan["sizes"]))

    def test_replaced_episode_with_identical_frame_counts(self):
        self.rows["f"][1]["path"] = "libero_goal_swap/task_0/seed_1/replaced"
        self.write("f", self.rows["f"])
        with self.assertRaisesRegex(ValueError, "segment metadata"):
            fit.read_plan(self.folder, "11")

    def test_changed_slots_and_export_collision(self):
        with self.assertRaises(FileExistsError):
            export(self.folder, *build(self.data))
        (self.folder / "slots.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "slot table"):
            fit.read_plan(self.folder, "00")

    def test_synthetic_plan_cannot_launch(self):
        folder = self.root / "demo"
        export(folder, *build(None))
        selected = fit.read_plan(folder, "11")
        with self.assertRaisesRegex(ValueError, "synthetic plans"):
            fit.train(self.root / "absent.yaml", "11", *selected)

    def test_cli_plan_with_options(self):
        folder = self.root / "custom"
        subprocess.run(
            [sys.executable, "-I", "-S", "-B", ROOT / "training/prepare.py",
             "--demo", "--ranks", "3", "--micro-batch", "1", "--accumulation", "2",
             "--epochs", "5", "--teacher-share", "0.2", "--replay-share", "3/8",
             "--goal-share", "1/3", "--export", folder],
            check=True, capture_output=True,
        )
        plan, _, _ = fit.read_plan(folder, "11")
        self.assertEqual(plan["total_updates"], 20)
        self.assertEqual(plan["replacements"], dict(teacher=4, goal=3, spatial=6))
        for options in (["--run"], ["--config", "absent"], ["--config", "absent", "--run"]):
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", ROOT / "training/fit.py", folder, "11", *options],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("synthetic plans" if len(options) == 3 else "together", result.stderr)

    def test_device_mask(self):
        fit.check_devices("9,6", 2)
        for mask in ("", "1", "1,1", "1,01", "9,6,3", "1, 2", "1,-2"):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                fit.check_devices(mask, 2)

    def preflight_inputs(self):
        plan, _, names = fit.read_plan(self.folder, "11")
        schedule = Schedule(**plan["schedule"])
        norm = self.root / "norm_stats.json"
        norm.write_text("{}")
        for name in names:
            folder = self.data / ("g5_" + name)
            (folder / "meta").mkdir()
            (folder / "meta/info.json").write_text("{}")
            receipt = dict(
                arm=name, frame_count=plan["sizes"][name],
                episode_count=len(self.rows[name]), reused_rft_frames=0,
                norm_source_sha256=hashlib.sha256(norm.read_bytes()).hexdigest(),
            )
            (folder / "g5_dataset_receipt.json").write_text(json.dumps(receipt))
        cfg = SimpleNamespace(
            actor=SimpleNamespace(
                model=SimpleNamespace(
                    model_path=self.root, openpi_data=SimpleNamespace(norm_stats_path=norm)
                ),
                seed=0,
                micro_batch_size=schedule.micro_batch,
                global_batch_size=schedule.global_batch,
                optim=SimpleNamespace(total_training_steps=plan["total_updates"]),
            ),
            data=SimpleNamespace(train_data_paths=[str(self.data / "g5_f")]),
            cluster=SimpleNamespace(
                num_nodes=1, component_placement={"actor,env,rollout": fit.placement(schedule)}
            ),
            runner=SimpleNamespace(
                max_steps=plan["total_updates"], max_epochs=schedule.epochs,
                logger=SimpleNamespace(log_path=self.root / "logs"),
            ),
        )
        return cfg, plan, names

    def test_external_input_binding(self):
        cfg, plan, names = self.preflight_inputs()
        output = self.root / "logs"
        self.assertEqual(fit.check_inputs(cfg, plan, names), output)
        self.assertFalse(output.exists())
        for obj, key, value in (
            (cfg.runner, "max_steps", 1),
            (cfg.runner, "max_epochs", 1),
            (cfg.actor.optim, "total_training_steps", 1),
            (cfg.actor, "seed", False),
            (cfg.actor, "micro_batch_size", 0),
            (cfg.actor, "global_batch_size", 1),
            (cfg.cluster, "component_placement", {"actor,env,rollout": "all"}),
            (cfg.data, "train_data_paths", []),
            (cfg.runner.logger, "log_path", self.root),
        ):
            original = getattr(obj, key)
            setattr(obj, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                fit.check_inputs(cfg, plan, names)
            setattr(obj, key, original)
        (self.root / "norm_stats.json").write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "normalization"):
            fit.check_inputs(cfg, plan, names)

    def test_receipt_episode_count_and_reuse(self):
        cfg, plan, names = self.preflight_inputs()
        file = self.data / "g5_f/g5_dataset_receipt.json"
        receipt = json.loads(file.read_bytes())
        for key in ("episode_count", "reused_rft_frames"):
            file.write_text(json.dumps(dict(receipt, **{key: 1})))
            with self.assertRaisesRegex(ValueError, "receipt"):
                fit.check_inputs(cfg, plan, names)

    def test_template_bindings(self):
        _, plan, _ = self.preflight_inputs()
        env = fit.plan_environment(plan)
        schedule = Schedule(**plan["schedule"])
        self.assertEqual(int(env["PRAXIS_GLOBAL_BATCH"]), schedule.global_batch)
        self.assertEqual(int(env["PRAXIS_MICRO_BATCH"]), schedule.micro_batch)
        self.assertEqual(int(env["PRAXIS_EPOCHS"]), schedule.epochs)
        self.assertEqual(int(env["PRAXIS_UPDATES"]), plan["updates_per_epoch"] * schedule.epochs)
        self.assertEqual(env["PRAXIS_DATA"], str(self.data))
        template = (ROOT / "configs/sft.example.yaml").read_text(encoding="utf-8")
        for name in ("DATA", "PLACEMENT", "MICRO_BATCH", "GLOBAL_BATCH", "EPOCHS", "UPDATES",
                     "SFT_MODEL", "SFT_NORM", "SFT_LOG", "SFT_SEED"):
            self.assertIn("${oc.env:PRAXIS_" + name + "}", template)
        self.assertIn("total_training_steps: ${runner.max_steps}", template)


if __name__ == "__main__":
    unittest.main()
