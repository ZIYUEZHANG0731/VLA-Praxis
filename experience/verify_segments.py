"""Optional NumPy integration test of the native trajectory reader and action filter."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
os.environ.pop("PRAXIS_COLLECTION_CONFIG", None)
os.environ.pop("G5_COLLECTION_SHA256", None)
from g5_config import PLAN
import g5_export as export
from g5_export import segments


class Rescue(unittest.TestCase):
    def test_rescue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def write(name, value):
                (root / name).write_text(json.dumps(value))

            task, trial = PLAN.acceptance[0]
            cap = PLAN.prefix(1)
            row = {
                "task_id": task,
                "initial_state_id": trial,
                "success": True,
                "first_terminated_step": cap + 5,
                "flywheel": directory,
                "transcript": str(root / "transcript.json"),
                "pi05_prefix": {
                    "terminated": False,
                    "handoff": True,
                    "limit": cap,
                    "steps": cap,
                    "instruction": "move the block",
                },
            }
            write(
                "episode.json",
                {
                    "suite": "libero_goal_swap",
                    "seed": trial,
                    "task_id": task,
                    "task_language": "move the block",
                    "training_step_count": cap + 5,
                    "step_count": cap + 5,
                    "is_success": True,
                    "primitive_names": ["pi05_prefix", "move", "pi0_pick", "place"],
                },
            )
            write(
                "states.json",
                {"steps": [{"command": {"action": "pi0_pick"}, "result": {"success": False}}]},
            )
            write(
                "transcript.json",
                {"messages": [{"content": [{"type": "tool_use", "name": "pi0_pick"}]}]},
            )
            actions = np.zeros((cap + 5, 7), dtype=np.float32)
            np.savez(
                root / "transitions.npz",
                actions=actions,
                primitive_id=np.array([0] * cap + [1, 2, 2, 3, 3]),
                action_source=np.array([1] * cap + [0] * 5),
                vla_chunk_id=np.array([0] * cap + [-1] * 5),
                proposal_index=np.arange(cap + 5),
                terminated=np.array([False] * (cap + 4) + [True]),
            )
            np.savez(root / "proposals.npz", created_step=np.array([0]), actions=actions[None])
            selected, full = segments(row, "rescue")
            self.assertEqual([(s.begin, s.end) for s in selected], [(cap, cap + 1), (cap + 3, cap + 5)])
            self.assertEqual([(s.begin, s.end) for s in full], [(cap, cap + 5)])
            actions[0, 3] = 1
            np.savez(root / "proposals.npz", created_step=np.array([0]), actions=actions[None])
            with self.assertRaisesRegex(ValueError, "executed action disagree"):
                segments(row, "rescue")

            # A native prefix can also be logged without proposals and is never exported.
            with np.load(root / "transitions.npz") as stored:
                trace = dict(stored)
            trace["action_source"][:] = 0
            trace["vla_chunk_id"][:] = -1
            trace["proposal_index"][:] = -1
            np.savez(root / "transitions.npz", **trace)
            selected, _ = segments(row, "rescue")
            self.assertEqual([(s.begin, s.end) for s in selected], [(cap, cap + 1), (cap + 3, cap + 5)])
            trace["action_source"][cap + 3] = 1
            np.savez(root / "transitions.npz", **trace)
            with self.assertRaises(ValueError):
                segments(row, "rescue")

    def test_policy_frames_require_proposals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(
                task_id=PLAN.tasks[0],
                initial_state_id=PLAN.states["DEV"][0],
                success=True,
                first_terminated_step=5,
                instruction="move the block",
                flywheel=directory,
            )
            actions = np.zeros((5, 7), dtype=np.float32)
            np.savez(root / "proposals.npz", created_step=[0], actions=actions[None])
            trace = dict(
                actions=actions,
                action_source=np.ones(5, dtype=int),
                primitive_id=[0] * 5,
                vla_chunk_id=[0] * 5,
                proposal_index=np.arange(5),
                terminated=[False] * 4 + [True],
            )

            suites = {
                "rft": "libero_goal_swap",
                "rehearsal_goal": "libero_goal",
                "rehearsal_spatial": "libero_spatial",
            }

            def read(kind, **edits):
                row["initial_state_id"] = PLAN.states["DEV" if kind == "rft" else "rehearsal"][0]
                meta = dict(
                    suite=suites[kind],
                    seed=row["initial_state_id"],
                    task_id=PLAN.tasks[0],
                    task_language=row["instruction"],
                    training_step_count=5,
                    step_count=5,
                    is_success=True,
                    primitive_names=["pi05_original"],
                )
                (root / "episode.json").write_text(json.dumps(meta))
                fields = {k: v for k, v in (trace | edits).items() if v is not None}
                np.savez(root / "transitions.npz", **fields)
                return segments(row, kind)[0]

            for kind in suites:
                self.assertEqual([s.length for s in read(kind)], [5])
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    read(kind, vla_chunk_id=[0, 0, -1, 0, 0])
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    read(kind, proposal_index=[0, 1, 1, 3, 4])
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    read(kind, action_source=[0] * 5, vla_chunk_id=[-1] * 5)

            for field, values in (
                ("action_source", None),
                ("vla_chunk_id", None),
                ("proposal_index", None),
                ("vla_chunk_id", [0] * 4),
                ("vla_chunk_id", [1] * 5),
                ("vla_chunk_id", 0),
                ("proposal_index", [5] * 5),
                ("proposal_index", [-1] * 5),
                ("action_source", [2] * 5),
            ):
                with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                    read("rft", **{field: values})

    def test_proposal_order_and_mix_reuse(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            row = dict(
                task_id=PLAN.tasks[0],
                initial_state_id=PLAN.states["DEV"][0],
                success=True,
                first_terminated_step=7,
                instruction="move",
                flywheel=folder,
            )
            meta = dict(
                suite="libero_goal_swap",
                seed=row["initial_state_id"],
                task_id=PLAN.tasks[0],
                task_language="move",
                training_step_count=7,
                step_count=7,
                is_success=True,
                primitive_names=["pi05_original"],
            )
            (root / "episode.json").write_text(json.dumps(meta))
            commands = np.arange(70, dtype=np.float32).reshape(2, 5, 7)
            frames = np.arange(7)

            def write(chunks, starts=(0, 5)):
                np.savez(root / "proposals.npz", created_step=starts, actions=commands)
                np.savez(
                    root / "transitions.npz",
                    actions=commands[chunks, frames % 5],
                    action_source=np.ones(7, dtype=int),
                    primitive_id=[0] * 7,
                    vla_chunk_id=chunks,
                    proposal_index=frames % 5,
                    terminated=frames == 6,
                )

            write(frames // 5)
            self.assertEqual([s.length for s in segments(row, "rft")[0]], [7])
            write([0, 0, 1, 0, 0, 1, 1])
            with self.assertRaises(ValueError):
                segments(row, "rft")
            write(frames // 5, starts=(0, 4))
            with self.assertRaises(ValueError):
                segments(row, "rft")

            # Only the first four frames were kept in d_BC. Recheck the entire source.
            segment = export.Segment(folder, 0, 4, "move", "rft")
            norm = root / "norm_stats.json"
            norm.write_text("{}")
            receipt = dict(
                collection_sha256=PLAN.signature,
                arm="d_BC",
                frame_count=4,
                episode_count=1,
                reused_rft_frames=0,
                norm_source_sha256=sha256(norm.read_bytes()).hexdigest(),
            )
            (root / "g5_dataset_receipt.json").write_text(json.dumps(receipt))
            (root / "g5_segments.jsonl").write_text(json.dumps(vars(segment)))
            (root / "g5_unfiltered_manifest.jsonl").touch()
            rehearsal = root / "rehearsal.jsonl"
            rehearsal.touch()
            with (
                patch.object(export, "NORM", norm),
                patch.object(export, "rehearsal_selection", return_value=([segment], [], {})),
                patch.object(export, "publish") as publish,
            ):
                write(frames // 5)
                export.build_mix(root, rehearsal, root)
                publish.assert_called_once()
                norm.write_text('{"changed": true}')
                with self.assertRaisesRegex(ValueError, "Normalization"):
                    export.build_mix(root, rehearsal, root)
                norm.write_text("{}")
                write([0, 0, 0, 0, 0, 1, 0])
                with self.assertRaises(ValueError):
                    export.build_mix(root, rehearsal, root)
                publish.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
