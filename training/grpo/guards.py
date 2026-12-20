"""Pure Python checks shared by the offline example and the RLinf driver."""

from hashlib import sha256
from itertools import accumulate
import json
import math
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


class ResetPool:
    """LIBERO uses cumulative offsets, even when tasks have different trial counts."""

    def __init__(self, spec):
        self.suite = spec["suite"]
        require(isinstance(self.suite, str) and self.suite.isidentifier(), "invalid suite")
        self.counts = spec["trial_counts"]
        require(isinstance(self.counts, list) and self.counts and all(map(positive, self.counts)),
                "invalid trial counts")
        self.offsets = list(accumulate(self.counts, initial=0))

        def split(rows):
            require(isinstance(rows, list) and rows, "empty reset split")
            ids = [self.encode(row) for row in rows]
            require(len(ids) == len(set(ids)), "duplicate reset")
            return frozenset(ids)

        self.train = split(spec["train"])
        require(self.train.isdisjoint(split(spec["held_out"])), "reset splits overlap")

    def encode(self, pair):
        require(isinstance(pair, (tuple, list)) and len(pair) == 2, "expected task/trial pair")
        task, trial = pair
        require(type(task) is int and 0 <= task < len(self.counts)
                and type(trial) is int and 0 <= trial < self.counts[task], "reset out of range")
        return self.offsets[task] + trial

    def check(self, ids, group_size, count, actual=None):
        require(positive(group_size) and group_size > 1 and positive(count)
                and len(ids) == count and count % group_size == 0, "incomplete reset batch")
        require(all(type(i) is int and i in self.train for i in ids), "reset outside training pool")
        for start in range(0, count, group_size):
            require(len(set(ids[start:start + group_size])) == 1, "mixed starts within a group")
        if actual is not None:
            require([self.encode(pair) for pair in actual] == ids, "applied reset differs")


class Metrics:
    """Count a step once even if the logger reports its gradient more than once."""

    def __init__(self, limit, patience, streak=0):
        require(type(limit) in (int, float) and math.isfinite(limit) and limit > 0,
                "invalid gradient limit")
        require(positive(patience) and type(streak) is int and 0 <= streak < patience,
                "invalid gradient patience or streak")
        self.limit, self.patience, self.streak = limit, patience, streak
        self.peak = None

    def observe(self, data):
        for key, value in data.items():
            gradient = key.endswith("/grad_norm")
            if not (gradient or key.startswith("train/") or key.endswith("success_once")):
                continue
            if getattr(value, "ndim", None) == 0:
                value = value.item()
            if not isinstance(value, Real) or isinstance(value, bool):
                require(not gradient, "expected scalar gradient norm")
                continue
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite metric: {key}")
            if gradient:
                require(value >= 0, "negative gradient norm")
                self.peak = max(self.peak or 0, value)

    def finish_step(self):
        require(self.peak is not None, "missing gradient norm")
        self.streak = self.streak + 1 if self.peak > self.limit else 0
        self.peak = None
        if self.streak >= self.patience:
            raise FloatingPointError("gradient norm exceeded the limit for consecutive steps")


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Checkpoints:
    """Validate the actor's full weights and distributed checkpoint before publication."""

    def __init__(self, ranks, identity):
        require(positive(ranks), "invalid actor count")
        self.ranks, self.identity = ranks, identity

    def inventory(self, root):
        files = {}
        for path in sorted(root.rglob("*")):
            require(not path.is_symlink(), "symlink in checkpoint")
            if path.is_dir() or path == root / "manifest.json":
                continue
            require(path.is_file() and path.stat().st_size, "empty or invalid checkpoint file")
            files[path.relative_to(root).as_posix()] = file_digest(path)
        require("actor/model_state_dict/full_weights.pt" in files
                and "actor/dcp_checkpoint/.metadata" in files, "incomplete actor checkpoint")
        shards = [path for path in files if Path(path).parent == Path("actor/dcp_checkpoint")
                  and path.endswith(".distcp")]
        require(len(shards) == self.ranks, "incorrect DCP shard count")
        return files

    def save(self, output, step, streak, reason, save_actor):
        require(positive(step), "cannot save an untrained step")
        target = output / "checkpoints" / f"global_step_{step}"
        target.parent.mkdir(exist_ok=True)
        require(not target.parent.is_symlink() and not target.exists() and not target.is_symlink(),
                "unsafe or existing checkpoint path")
        with TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / target.name
            actor = staged / "actor"
            actor.mkdir(parents=True)
            save_actor(actor, step)
            manifest = dict(step=step, streak=streak, reason=reason, identity=self.identity,
                            files=self.inventory(staged))
            (staged / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            staged.rename(target)
        return target

    def verify(self, root):
        path = root / "manifest.json"
        require(not root.is_symlink() and not path.is_symlink() and path.is_file(),
                "missing checkpoint manifest")
        saved = json.loads(path.read_bytes())
        step = saved["step"]
        require(positive(step) and root.name == f"global_step_{step}"
                and saved["identity"] == self.identity, "checkpoint does not match this run")
        require(self.inventory(root) == saved["files"], "checkpoint contents changed")
        require(type(saved["streak"]) is int and saved["streak"] >= 0, "invalid gradient streak")
        return step, saved["streak"]
