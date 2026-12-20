"""Build a paired slot table from synthetic data or local segment manifests."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_indices import Schedule, Shares, add_options, compact, construct, options_from, read_manifests


def demo_manifests():
    """Small, uneven lengths exercise batch rounding and physical index offsets."""

    def segment(name, kind, suite="goal_swap"):
        return dict(
            path=f"libero_{suite}/task_0/seed_1/{name}",
            task="move the block",
            begin=2,
            end=15,
            kind=kind,
        )

    shared = segment("shared", "rft")
    base = [segment("teacher", "demonstration"), shared]
    return {
        "f": [shared, segment("student", "rft")],
        "d_BC": base,
        "d_mix": base
        + [
            segment("goal", "rehearsal_goal", "goal"),
            segment("spatial", "rehearsal_spatial", "spatial"),
        ],
    }


def build(data, schedule=Schedule(), shares=Shares()):
    manifests = demo_manifests() if data is None else read_manifests(data)
    slots, summary = construct(manifests, schedule, shares)
    return slots, dict(summary, data=str(data.resolve()) if data is not None else None)


def export(folder, slots, plan):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "slots.json").write_bytes(compact(slots))
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="synthetic metadata only")
    source.add_argument("--data", type=Path, help="parent folder of g5_f, g5_d_BC and g5_d_mix")
    parser.add_argument("--export", type=Path, help="new directory for slots.json and plan.json")
    add_options(parser)
    args = parser.parse_args()
    try:
        slots, plan = build(args.data, *options_from(args))
    except ValueError as exc:
        parser.error(str(exc))
    if args.export:
        export(args.export, slots, plan)
    print("Synthetic example" if args.demo else "Local manifests")
    print(
        f"{len(slots)} arms, {plan['starts_per_epoch']} starts per arm, "
        f"{plan['updates_per_epoch']} updates per epoch, {plan['total_updates']} total updates"
    )
    for name, spec in plan["arms"].items():
        print(name, spec["sources"])
