"""Exercise rank-log coverage, optimizer accounting and paired order on synthetic files."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from audit import audit, write_demo
from build_indices import Schedule
from prepare import build, export


class RankAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.schedule = Schedule()
        self.starts = 2 * self.schedule.global_batch
        self.runs = write_demo(self.root, self.schedule, self.starts)
        self.file = self.root / "11/native-rank-1.jsonl"
        self.rows = [json.loads(line) for line in self.file.read_bytes().splitlines()]

    def replace(self, rows):
        self.file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def verify(self, runs=None):
        return audit(self.runs if runs is None else runs, self.schedule, self.starts)

    def test_complete_coverage_and_steps(self):
        summary = self.verify()
        self.assertEqual(summary["runs"], 2)
        self.assertEqual(summary["same_seed_comparisons"], 1)
        self.assertEqual(summary["updates_per_rank_per_run"], 2 * self.schedule.epochs)
        self.assertEqual(self.verify(self.runs[:1])["same_seed_comparisons"], 0)
        # Existing native logs can omit the recipe name.
        self.replace([{k: v for k, v in row.items() if k != "arm"} for row in self.rows])
        self.verify()

    def test_slot_order_by_seed_group(self):
        # A swap preserves exact epoch coverage and every microbatch shape.
        self.rows[-1]["micro_batches"][-1].reverse()
        self.replace(self.rows)
        with self.assertRaisesRegex(ValueError, "rank 1: slot order"):
            self.verify()
        self.runs[-1] = ("other", "11", self.file.parent)
        self.assertEqual(self.verify()["same_seed_comparisons"], 0)

    def test_invalid_slots_and_cross_rank_duplicate(self):
        # The first rank already used zero, the second used three in this batch.
        for value in (0, 3, -1, self.starts, 1.0, True, None, "1"):
            self.rows[0]["micro_batches"][0][0] = value
            self.replace(self.rows)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "slot"):
                self.verify()

    def test_update_fields(self):
        for field, value in (
            ("rank", 0), ("rank", True), ("update", 2), ("update", 1.0),
            ("epoch", 1), ("epoch", False), ("optimizer", False), ("optimizer", 1),
            ("arm", "00"), ("grad_norm", True), ("grad_norm", -1),
            ("grad_norm", float("inf")), ("grad_norm", float("nan")),
            ("grad_norm", None), ("grad_norm", "0.5"),
            ("micro_batches", []), ("micro_batches", [[1], [3], [5]]),
            ("micro_batches", ["ab", "cd", "ef"]), ("micro_batches", None),
        ):
            self.replace([dict(self.rows[0], **{field: value}), *self.rows[1:]])
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.verify()
        self.rows[2]["epoch"] = 0
        self.replace(self.rows)
        with self.assertRaisesRegex(ValueError, "wrong epoch"):
            self.verify()

    def test_missing_extra_or_malformed_steps(self):
        self.replace(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "missing optimizer step"):
            self.verify()
        self.replace(self.rows + self.rows[:1])
        with self.assertRaisesRegex(ValueError, "extra optimizer step"):
            self.verify()
        for bad in ("{", "null", "[]", "{}", ""):
            self.file.write_text(bad + "\n", encoding="utf-8")
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify()

    def test_rank_file_set(self):
        extra = self.file.with_name("native-rank-99.jsonl")
        extra.touch()
        with self.assertRaisesRegex(ValueError, "extra rank"):
            self.verify()
        extra.unlink()
        self.file.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.verify()

    def test_duplicate_run_or_missing_pair(self):
        for runs in ([], [*self.runs, self.runs[0]], [*self.runs, ("other", "11", self.file.parent)]):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                self.verify(runs)

    def test_single_step_and_invalid_schedules(self):
        layout = Schedule(ranks=1, micro_batch=1, accumulation=1, epochs=1)
        root = self.root / "single"
        root.mkdir()
        summary = audit(write_demo(root, layout, 1), layout, 1)
        self.assertEqual(summary["updates_per_rank_per_run"], 1)
        for starts in (0, False, self.starts + 1):
            with self.assertRaisesRegex(ValueError, "global batch"):
                audit(self.runs, self.schedule, starts)

    def cli(self, *args, ok=True):
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", ROOT / "training/audit.py", *args],
            capture_output=True, text=True,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Sampling audit passed", result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_cli(self):
        self.assertIn("Synthetic example", self.cli("--demo").stdout)
        plan_dir = self.root / "plan"
        export(plan_dir, *build(None))
        logs = [arg for run in self.runs for arg in ("--logs", *run)]
        self.cli("--plan", plan_dir, *logs)
        self.cli("--starts-per-epoch", str(self.starts), "--ranks", "2", "--micro-batch", "2",
                 "--accumulation", "3", "--epochs", "2", *logs)
        self.cli("--starts-per-epoch", str(self.starts), *logs, ok=False)
        self.cli("--demo", *logs, ok=False)
        self.cli("--plan", plan_dir, ok=False)
        self.replace(self.rows[:-1])
        result = self.cli("--plan", plan_dir, *logs, ok=False)
        self.assertIn("missing optimizer step", result.stderr)


if __name__ == "__main__":
    unittest.main()
