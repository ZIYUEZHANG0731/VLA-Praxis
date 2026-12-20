"""Paired supervised starts for the unchanged OpenPI action-window pipeline."""

from collections import deque
from dataclasses import replace
from itertools import islice
import json
import math
import os
from pathlib import Path

from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

from build_indices import DATASETS, Schedule, digest


def slots_for(plan, arm, expected_sha, sizes, schedule):
    slots = json.loads(Path(plan).read_bytes())[arm]
    if digest(slots) != expected_sha:
        raise ValueError("Slot table does not match the selected arm")
    if not slots or len(slots) % schedule.global_batch:
        raise ValueError("Each epoch requires full global batches")
    for name, index in slots:
        if name not in DATASETS or type(index) is not int or not 0 <= index < sizes[name]:
            raise ValueError("Index outside its physical dataset")
    rows = tuple((name, index) for name, index in slots)
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate supervised start")
    return rows


def check_boundaries(dataset, expected):
    """Require one physical LeRobot episode per exported segment, including cropped tails."""
    # OpenPI can wrap LeRobot in a TransformedDataset for task prompts.
    if not hasattr(dataset, "episode_data_index") and not hasattr(dataset, "meta"):
        dataset = getattr(dataset, "_dataset", dataset)
    index = getattr(dataset, "episode_data_index", None)
    if index is not None:
        pairs = zip(index["from"], index["to"], strict=True)
    else:
        episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
        if episodes is None:
            raise ValueError("Cannot verify LeRobot episode boundaries")
        pairs = ((e["dataset_from_index"], e["dataset_to_index"]) for e in episodes)
    if digest([(int(start), int(stop)) for start, stop in pairs]) != expected:
        raise ValueError("LeRobot episode boundaries differ from the segment manifest")


class SlotDataset:
    def __init__(self, sources, slots):
        self.sources = sources
        self.slots = slots

    def __len__(self):
        return len(self.slots)

    def __getitem__(self, position):
        name, index = self.slots[position]
        return self.sources[name][index]


class RecordedBatchSampler:
    def __init__(self, sampler, stash):
        self.source = sampler
        self.stash = stash

    def __len__(self):
        return len(self.source)

    def __iter__(self):
        for sample in self.source:
            self.stash.append([int(i) for i in sample])
            yield sample

    def __getattr__(self, name):
        return getattr(self.source, name)


class FiniteEpoch:
    def __init__(self, loader):
        self.loader = loader
        # Keep the native hierarchy for RLinf's official batch length check.
        self._data_loader = loader._data_loader
        self.sampler = self._data_loader._data_loader.sampler

    def __len__(self):
        return len(self._data_loader._data_loader)

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __iter__(self):
        # OpenPI loops forever by default. Give RLinf one finite epoch so it
        # reseeds the paired sampler at each epoch boundary.
        return islice(iter(self.loader), len(self))

    def data_config(self):
        return self.loader.data_config()


class AuditedSftWorker(FSDPVlaSftWorker):
    def build_dataloader(self, data_paths, eval_dataset=False):
        if eval_dataset:
            raise ValueError("The paired training sampler cannot load evaluation data")
        import openpi.training.data_loader as native

        self.schedule = Schedule(**json.loads(os.environ["PRAXIS_SCHEDULE"]))
        sizes = json.loads(os.environ["PRAXIS_SIZES"])
        boundaries = json.loads(os.environ["PRAXIS_BOUNDARIES"])
        data = Path(os.environ["PRAXIS_DATA"])
        self.slot_rows = slots_for(
            os.environ["PRAXIS_SLOTS"],
            os.environ["PRAXIS_ARM"],
            os.environ["PRAXIS_ARM_SHA"],
            sizes,
            self.schedule,
        )
        self.updates_per_epoch = self.schedule.updates_per_epoch(len(self.slot_rows))
        source_loader = native.create_torch_dataset

        def build_mixture(config, horizon, model):
            if horizon != self.cfg.actor.model.openpi.action_horizon or horizon <= 0:
                raise ValueError("OpenPI action horizon differs from the model configuration")
            datasets = {}
            for name in sorted({name for name, _ in self.slot_rows}):
                physical = data / ("g5_" + name)
                dataset = source_loader(replace(config, repo_id=str(physical)), horizon, model)
                if len(dataset) != sizes[name]:
                    raise ValueError(f"Dataset size differs from segment manifest: {physical}")
                check_boundaries(dataset, boundaries[name])
                datasets[name] = dataset
            return SlotDataset(datasets, self.slot_rows)

        # The native builder still supplies LeRobot padding, prompt and
        # normalization transforms, collation, and the distributed sampler.
        native.create_torch_dataset = build_mixture
        try:
            loader, cfg = super().build_dataloader(data_paths, eval_dataset)
        finally:
            native.create_torch_dataset = source_loader
        self.pending_slots = deque()
        self.progress_slots = []
        self.update_count = 0
        torch_loader = loader._data_loader._data_loader
        sampler = torch_loader.sampler
        if len(torch_loader) != self.updates_per_epoch * self.schedule.accumulation or (
            sampler.num_replicas,
            sampler.rank,
        ) != (self.schedule.ranks, self._rank):
            raise ValueError("Incorrect slot sharding")
        sampler.seed = int(self.cfg.actor.seed)
        object.__setattr__(
            torch_loader,
            "batch_sampler",
            RecordedBatchSampler(torch_loader.batch_sampler, self.pending_slots),
        )
        return FiniteEpoch(loader), cfg

    def get_train_model_output(self, batch):
        indices = self.pending_slots.popleft()
        if len(indices) != self.schedule.micro_batch:
            raise ValueError("Unexpected native microbatch size")
        result = super().get_train_model_output(batch)
        self.progress_slots.append(indices)
        return result

    def optimizer_step(self):
        if (self._world_size, self.micro_batch_size, self.gradient_accumulation) != (
            self.schedule.ranks,
            self.schedule.micro_batch,
            self.schedule.accumulation,
        ):
            raise ValueError("Unexpected training layout")
        if (
            len(self.progress_slots) != self.schedule.accumulation
            or self.update_count >= self.schedule.epochs * self.updates_per_epoch
            or self._data_epoch != self.update_count // self.updates_per_epoch
        ):
            raise ValueError("Update crossed an unexpected native epoch boundary")
        result = super().optimizer_step()
        norm = float(result[0])
        if not math.isfinite(norm) or norm < 0:
            raise ValueError("Invalid gradient norm")
        self.update_count += 1
        row = {
            "update": self.update_count,
            "epoch": self._data_epoch,
            "micro_batches": self.progress_slots,
            "rank": self._rank,
            "arm": os.environ["PRAXIS_ARM"],
            "optimizer": True,
            "grad_norm": norm,
        }
        path = Path(self.cfg.runner.logger.log_path) / f"native-rank-{self._rank}.jsonl"
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.progress_slots = []
        return result
