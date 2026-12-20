"""Exercise the actual indexed loader on synthetic inputs with a stub RLinf base."""

from collections import deque
from itertools import count, islice
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit import audit
from build_indices import Schedule, compact, digest
from prepare import build


class StubWorker:
    def get_train_model_output(self, batch):
        return batch

    def optimizer_step(self):
        return self.norm, []


module = "rlinf.workers.sft.fsdp_vla_sft_worker"
stub = ModuleType(module)
stub.FSDPVlaSftWorker = StubWorker
with patch.dict(sys.modules, {module: stub}):
    worker = runpy.run_path(str(HERE / "p2_indexed_worker.py"))


class IndexReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "slots.json"
        self.slots, self.plan = build(None)
        self.file.write_bytes(compact(self.slots))
        self.schedule = Schedule(**self.plan["schedule"])

    def read(self, arm, expected=None):
        return worker["slots_for"](
            self.file, arm, expected or self.plan["arms"][arm]["sha256"],
            self.plan["sizes"], self.schedule,
        )

    def test_index_and_dataset_routing(self):
        sources = {key: [(key, i) for i in range(n)] for key, n in self.plan["sizes"].items()}
        for arm, expected in self.slots.items():
            slots = self.read(arm)
            self.assertEqual(slots, tuple(expected))
            dataset = worker["SlotDataset"](sources, slots)
            self.assertEqual(len(dataset), len(expected))
            self.assertEqual(list(dataset), expected)

    def test_wrong_arm(self):
        with self.assertRaisesRegex(ValueError, "selected arm"):
            self.read("00", self.plan["arms"]["10"]["sha256"])

    def test_invalid_positions_even_with_matching_digest(self):
        starts = self.slots["00"]
        for row in [
            ("missing", 0),
            ("f", -1),
            ("f", True),
            ("f", self.plan["sizes"]["f"]),
            starts[1],
        ]:
            with self.subTest(row=row):
                changed = [row, *starts[1:]]
                self.file.write_bytes(compact({"00": changed}))
                with self.assertRaises(ValueError):
                    self.read("00", digest(changed))
        for length in (0, self.schedule.global_batch - 1):
            changed = starts[:length]
            self.file.write_bytes(compact({"00": changed}))
            with self.assertRaisesRegex(ValueError, "full global batches"):
                self.read("00", digest(changed))

    def test_segment_boundaries(self):
        check = worker["check_boundaries"]
        expected = digest([(0, 2), (2, 5)])
        raw = SimpleNamespace(episode_data_index={"from": [0, 2], "to": [2, 5]})
        check(raw, expected)
        check(SimpleNamespace(_dataset=raw), expected)
        episodes = [dict(dataset_from_index=a, dataset_to_index=b) for a, b in [(0, 2), (2, 5)]]
        check(SimpleNamespace(meta=SimpleNamespace(episodes=episodes)), expected)
        for index in (None, {"from": [0], "to": [5]}, {"from": [0, 3], "to": [3, 5]}):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "boundaries"):
                check(SimpleNamespace(episode_data_index=index), expected)

    def test_finite_epoch(self):
        epochs = []

        class Batches(list):
            sampler = SimpleNamespace(set_epoch=epochs.append)

        class InfiniteLoader:
            def __iter__(self):
                return count()

        native = InfiniteLoader()
        native._data_loader = SimpleNamespace(_data_loader=Batches(range(3)))
        epoch = worker["FiniteEpoch"](native)
        self.assertEqual(len(epoch), 3)
        self.assertEqual(list(islice(epoch, 4)), [0, 1, 2])
        epoch.set_epoch(1)
        self.assertEqual(epochs, [1])
        self.assertIs(epoch.sampler, native._data_loader._data_loader.sampler)

    def test_worker_writes_auditable_updates(self):
        schedule = Schedule(ranks=1, micro_batch=2, accumulation=2, epochs=1)
        actor = worker["AuditedSftWorker"]()
        actor.schedule = schedule
        actor._world_size, actor._rank = schedule.ranks, 0
        actor.micro_batch_size = schedule.micro_batch
        actor.gradient_accumulation = schedule.accumulation
        actor._data_epoch = actor.update_count = 0
        actor.updates_per_epoch = 1
        logger = SimpleNamespace(log_path=self.file.parent)
        actor.cfg = SimpleNamespace(runner=SimpleNamespace(logger=logger))
        actor.pending_slots, actor.progress_slots = deque(), []
        batches = worker["RecordedBatchSampler"]([[2, 3], [0, 1]], actor.pending_slots)
        for batch in batches:
            self.assertIs(actor.get_train_model_output(batch), batch)
        actor.norm = float("nan")
        with self.assertRaisesRegex(ValueError, "gradient norm"):
            actor.optimizer_step()
        self.assertEqual(actor.update_count, 0)
        actor.norm = 0.5
        with patch.dict(os.environ, PRAXIS_ARM="11"):
            actor.optimizer_step()
        self.assertEqual(actor.progress_slots, [])
        result = audit([("example", "11", self.file.parent)], schedule, schedule.global_batch)
        self.assertEqual(result["updates_per_rank_per_run"], 1)
        with self.assertRaisesRegex(ValueError, "epoch boundary"):
            actor.optimizer_step()

    def test_record_sampler(self):
        batches = [(1, 2), (3, 4)]
        collected = []
        sampler = worker["RecordedBatchSampler"](batches, collected)
        self.assertEqual(list(sampler), batches)
        self.assertEqual(collected, [[1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
