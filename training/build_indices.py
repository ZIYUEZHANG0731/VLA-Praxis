"""Select paired starts without splicing or reordering source trajectories."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
from itertools import chain
import json
from pathlib import Path
import re

DATASETS = ("f", "d_BC", "d_mix")
ARMS = ("00", "01", "10", "11")
VERSION = "paired-v2"


def compact(value):
    return json.dumps(value, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(compact(value)).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Schedule:
    """Small example values. One optimizer step consumes one global batch."""

    ranks: int = 2
    micro_batch: int = 2
    accumulation: int = 3
    epochs: int = 2

    def __post_init__(self):
        for key, value in asdict(self).items():
            check(type(value) is int and value > 0, f"{key} must be a positive integer")

    @property
    def global_batch(self):
        return self.ranks * self.micro_batch * self.accumulation

    def updates_per_epoch(self, starts):
        check(
            type(starts) is int and starts > 0 and starts % self.global_batch == 0,
            "need at least one complete global batch and no partial batches",
        )
        return starts // self.global_batch


@dataclass(frozen=True)
class Shares:
    """Fractions of starts, independent of the physical export's pool proportions."""

    teacher_share: str = "1/3"
    replay_share: str = "1/6"
    goal_share: str = "3/4"

    def counts(self, starts):
        try:
            teacher, replay, goal = (Fraction(s) for s in asdict(self).values())
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            raise ValueError("expected fractions or decimal shares") from exc
        check(0 < teacher and 0 < replay and teacher + replay <= 1, "invalid replacement shares")
        check(0 <= goal <= 1, "goal share must be in [0, 1]")
        teachers, replays = int(teacher * starts), int(replay * starts)
        check(teachers and replays, "too few starts for both replacements")
        goals = int(goal * replays)
        return {"teacher": teachers, "goal": goals, "spatial": replays - goals}


def add_options(parser):
    for options in (Schedule(), Shares()):
        for name, default in asdict(options).items():
            parser.add_argument(
                "--" + name.replace("_", "-"), type=type(default), default=default,
                help="example default: %(default)s",
            )


def options_from(args):
    return (
        Schedule(args.ranks, args.micro_batch, args.accumulation, args.epochs),
        Shares(args.teacher_share, args.replay_share, args.goal_share),
    )


def read_manifests(root):
    result = {}
    for name in DATASETS:
        path = Path(root) / ("g5_" + name) / "g5_segments.jsonl"
        with path.open(encoding="utf-8") as stream:
            result[name] = [json.loads(line) for line in stream if line.strip()]
    return result


def geometry(rows):
    """Use the suite/task/state/episode suffix so a storage move preserves identity."""
    last_end = {}
    for row in rows:
        label = "/".join(Path(row["path"].replace("\\", "/")).parts[-4:])
        check(re.fullmatch(r"libero_\w+/task_\d+/seed_\d+/[^/]+", label), "unknown episode label")
        begin, end = row["begin"], row["end"]
        check(type(begin) is type(end) is int and 0 <= begin < end, "invalid frame bounds")
        check(begin >= last_end.get(label, 0), "overlapping or unordered episode frames")
        check(isinstance(row["task"], str) and row["task"].strip(), "missing instruction")
        last_end[label] = end
        yield label, row["task"], begin, end, row["kind"]


def construct(manifests, schedule=Schedule(), shares=Shares()):
    rows = {name: list(geometry(manifests[name])) for name in DATASETS}
    base = rows["d_BC"]
    check(all(r[-1] == "rft" for r in rows["f"]), "expected only self-collected frames in f")
    check(all(r[-1] in {"demonstration", "rft"} for r in base), "invalid d_BC source")
    check(rows["d_mix"][: len(base)] == base, "d_mix must start with the intact d_BC manifest")
    check(
        all(r[-1] in {"rehearsal_goal", "rehearsal_spatial"} for r in rows["d_mix"][len(base) :]),
        "invalid rehearsal source",
    )

    pools = {}
    origins = {}
    sizes = {}
    boundaries = {}
    instructions = {}
    for name, segments in rows.items():
        pos = 0
        bounds = []
        for label, task, begin, end, kind in segments:
            check(instructions.setdefault(label, task) == task, "inconsistent instruction")
            group = pools.setdefault((name, kind), [])
            bounds.append((pos, pos + end - begin))
            for frame in range(begin, end):
                key = (name, pos)
                group.append(key)
                origins[key] = (label, frame)
                pos += 1
        sizes[name] = pos
        boundaries[name] = digest(bounds)

    student = pools.get(("f", "rft"), [])
    shared = {origins[i] for i in pools.get(("d_BC", "rft"), [])}
    demo = pools.get(("d_BC", "demonstration"), [])
    goal = pools.get(("d_mix", "rehearsal_goal"), [])
    spatial = pools.get(("d_mix", "rehearsal_spatial"), [])
    check(shared and shared <= {origins[i] for i in student}, "invalid shared frames in d_BC")
    check(
        len({origins[i] for i in chain(student, demo, goal, spatial)})
        == len(student) + len(demo) + len(goal) + len(spatial),
        "overlapping supervised starts",
    )
    count = len(student) // schedule.global_batch * schedule.global_batch
    updates = schedule.updates_per_epoch(count)
    amounts = shares.counts(count)
    teacher_n = amounts["teacher"]
    replay_n = amounts["goal"] + amounts["spatial"]

    def sample(keys, amount):
        chosen = sorted(keys, key=lambda key: digest((VERSION, *key)))[:amount]
        check(len(chosen) == amount, "insufficient distinct starts for the requested shares")
        return chosen

    # The two interventions occupy disjoint positions. Their alternatives come
    # from the complementary and shared portions of f, respectively.
    other = sample((i for i in student if origins[i] not in shared), teacher_n)
    replaceable = sample((i for i in student if origins[i] in shared), replay_n)
    reserved = set(other + replaceable)
    common = sample((i for i in student if i not in reserved), count - teacher_n - replay_n)
    teacher = sample(demo, teacher_n)
    replay = sample(goal, amounts["goal"]) + sample(spatial, amounts["spatial"])
    arms = {
        t + r: common + (teacher if t == "1" else other) + (replay if r == "1" else replaceable)
        for t in "01"
        for r in "01"
    }
    unique = {arm: set(slots) for arm, slots in arms.items()}
    for a, left in arms.items():
        check(len(left) == len(unique[a]) == count, "invalid arm size")
        for b, right in arms.items():
            delta = (a[0] != b[0]) * teacher_n + (a[1] != b[1]) * replay_n
            check(
                sum(i != j for i, j in zip(left, right)) == delta == len(unique[a] - unique[b]),
                "inconsistent paired replacement",
            )
    return arms, {
        "version": VERSION,
        "schedule": asdict(schedule),
        "shares": asdict(shares),
        "replacements": amounts,
        "sizes": sizes,
        "episode_counts": {name: len(items) for name, items in rows.items()},
        "boundaries_sha256": boundaries,
        "segments_sha256": {name: digest(items) for name, items in rows.items()},
        "slots_sha256": digest(arms),
        "starts_per_epoch": count,
        "updates_per_epoch": updates,
        "total_updates": updates * schedule.epochs,
        "arms": {
            name: {"sha256": digest(slots), "sources": dict(Counter(k for k, _ in slots))}
            for name, slots in arms.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--emit", type=Path, help="new file for arm index arrays")
    add_options(parser)
    args = parser.parse_args()
    slots, summary = construct(read_manifests(args.data_root), *options_from(args))
    if args.emit:
        with args.emit.open("xb") as stream:
            stream.write(compact(slots))
    print(json.dumps(summary, indent=2))
