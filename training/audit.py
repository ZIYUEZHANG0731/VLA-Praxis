"""Audit local rank logs for complete sampling and paired slot order, without loading a model."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_indices import Schedule, check, compact
from prepare import build


def read_batches(stream, schedule, arm, rank, update, epoch):
    where = f"rank {rank}, update {update}"
    line = stream.readline()
    check(line, f"{where}: missing optimizer step")
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: invalid JSON") from exc
    check(isinstance(row, dict), f"{where}: expected an object")
    check(row.get("arm", arm) == arm, f"{where}: wrong arm")
    for key, value in (("rank", rank), ("update", update), ("epoch", epoch)):
        check(type(row.get(key)) is int and row[key] == value, f"{where}: wrong {key}")
    check(row.get("optimizer") is True, f"{where}: missing optimizer step")
    norm = row.get("grad_norm")
    check(
        type(norm) in (float, int) and 0 <= norm <= sys.float_info.max,
        f"{where}: expected a finite, non-negative gradient norm",
    )
    batches = row.get("micro_batches")
    check(
        isinstance(batches, list)
        and len(batches) == schedule.accumulation
        and all(isinstance(b, list) and len(b) == schedule.micro_batch for b in batches),
        f"{where}: wrong microbatch shape",
    )
    return batches


def audit_run(directory, arm, schedule, starts):
    """Stream one update at a time. Only one epoch's coverage bitmap is needed."""
    updates = schedule.updates_per_epoch(starts)
    paths = [directory / f"native-rank-{rank}.jsonl" for rank in range(schedule.ranks)]
    check(set(directory.glob("native-rank-*.jsonl")) == set(paths), "missing or extra rank log")
    orders = [hashlib.sha256() for _ in paths]
    with ExitStack() as stack:
        logs = [stack.enter_context(p.open(encoding="utf-8")) for p in paths]
        for epoch in range(schedule.epochs):
            seen = bytearray(starts)
            for step in range(updates):
                update = epoch * updates + step + 1
                for rank, log in enumerate(logs):
                    batches = read_batches(log, schedule, arm, rank, update, epoch)
                    for batch in batches:
                        for slot in batch:
                            if type(slot) is not int or not 0 <= slot < starts or seen[slot]:
                                raise ValueError(f"rank {rank}, update {update}: invalid or duplicate slot")
                            seen[slot] = 1
                    orders[rank].update(compact(batches))
            check(all(seen), f"epoch {epoch}: incomplete slot coverage")
        for rank, log in enumerate(logs):
            check(not log.readline(), f"rank {rank}: extra optimizer step")
    return tuple(order.digest() for order in orders)


def audit(runs, schedule, starts):
    """Compare rank-local permutations within each caller-declared seed group."""
    updates = schedule.updates_per_epoch(starts)
    directories, pairs = set(), set()
    reference = {}
    for group, arm, folder in runs:
        path = Path(folder).resolve()
        check(group and arm and (group, arm) not in pairs, "missing or duplicate group/arm label")
        check(path not in directories, "duplicate log directory")
        directories.add(path)
        pairs.add((group, arm))
        order = audit_run(path, arm, schedule, starts)
        for rank, (expected, actual) in enumerate(zip(reference.setdefault(group, order), order)):
            check(expected == actual, f"rank {rank}: slot order differs within a seed group")
    check(pairs, "at least one log directory is required")
    return {
        "runs": len(pairs),
        "ranks": schedule.ranks,
        "epochs": schedule.epochs,
        "updates_per_rank_per_run": updates * schedule.epochs,
        "same_seed_comparisons": len(pairs) - len(reference),
    }


def write_demo(root, schedule, starts):
    """Two synthetic recipes use the same rotating permutation in each epoch."""
    updates = schedule.updates_per_epoch(starts)
    runs = []
    for arm in ("00", "11"):
        directory = root / arm
        directory.mkdir()
        runs.append(("example", arm, directory))
        for rank in range(schedule.ranks):
            with (directory / f"native-rank-{rank}.jsonl").open("x", encoding="utf-8") as out:
                for i in range(updates * schedule.epochs):
                    epoch, step = divmod(i, updates)
                    start = step * schedule.global_batch + rank
                    slots = [(start + j * schedule.ranks + epoch) % starts
                             for j in range(schedule.global_batch // schedule.ranks)]
                    width = schedule.micro_batch
                    row = {
                        "arm": arm, "epoch": epoch, "rank": rank, "update": i + 1,
                        "optimizer": True, "grad_norm": 0.5,
                        "micro_batches": [slots[j:j + width] for j in range(0, len(slots), width)],
                    }
                    out.write(json.dumps(row) + "\n")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="audit temporary synthetic logs")
    source.add_argument("--plan", type=Path, help="directory exported by prepare.py")
    source.add_argument("--starts-per-epoch", type=int, help="supply the expected schedule manually")
    parser.add_argument("--logs", nargs=3, action="append", metavar=("SEED_GROUP", "ARM", "DIR"))
    for name in ("ranks", "micro-batch", "accumulation", "epochs"):
        parser.add_argument("--" + name, type=int, help="required with --starts-per-epoch")
    args = parser.parse_args()
    fields = (args.ranks, args.micro_batch, args.accumulation, args.epochs)
    if args.starts_per_epoch is None and any(v is not None for v in fields):
        parser.error("manual schedule arguments require --starts-per-epoch")
    if args.demo and args.logs:
        parser.error("use --demo without --logs")
    if not args.demo and not args.logs:
        parser.error("supply --logs SEED_GROUP ARM DIR for each run")
    try:
        if args.demo:
            _, plan = build(None)
            schedule = Schedule(**plan["schedule"])
            starts = plan["starts_per_epoch"]
            with TemporaryDirectory() as tmp:
                summary = audit(write_demo(Path(tmp), schedule, starts), schedule, starts)
            print("Synthetic example")
        elif args.plan:
            plan = json.loads((args.plan / "plan.json").read_bytes())
            schedule = Schedule(**plan["schedule"])
            starts = plan["starts_per_epoch"]
            updates = schedule.updates_per_epoch(starts)
            check(
                plan["updates_per_epoch"] == updates and plan["total_updates"] == updates * schedule.epochs,
                "inconsistent update counts in plan",
            )
            summary = audit(args.logs, schedule, starts)
        else:
            if None in fields:
                parser.error("supply --ranks, --micro-batch, --accumulation and --epochs")
            summary = audit(args.logs, Schedule(*fields), args.starts_per_epoch)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print("Sampling audit passed", json.dumps(summary))
    if not summary["same_seed_comparisons"]:
        print("No cross-recipe comparison. Supply multiple arms with the same seed group.")


if __name__ == "__main__":
    main()
