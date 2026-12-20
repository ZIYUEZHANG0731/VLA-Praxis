"""Evaluate candidate selection and retention from paired DEV/SEL receipts."""

import argparse
from collections import defaultdict
import hashlib
import json
from fractions import Fraction
from math import comb

from g5_capacity import PUBLIC
from g5_config import ORIGINAL, PLAN

CORE = ("f", "d_BC", "d_DAg")


def select_arm(d_bc, d_dag, collection):
    if not d_bc["n"] == d_dag["n"] == PLAN.panel_size("SEL"):
        raise ValueError("Wrong selection panel size")
    difference = d_bc["success"] - d_dag["success"]
    costs = {}
    for arm, mode in (("d_BC", "H1"), ("d_DAg", "H2p")):
        row = collection["arms"][mode]
        costs[arm] = (
            Fraction(str(row["slot_seconds"])) / row["successful"] if row["successful"] else None
        )
    if abs(difference) >= PLAN.selection_gap:
        winner = "d_BC" if difference > 0 else "d_DAg"
        rule = "sel_success"
    elif costs["d_BC"] != costs["d_DAg"]:
        winner = min((arm for arm, cost in costs.items() if cost is not None), key=costs.get)
        rule = "m2_slot_seconds_per_success"
    else:
        # An exact cost tie falls back to SEL, then to a fixed arm order.
        winner = "d_BC" if difference > 0 else "d_DAg"
        rule = "equal_m2_cost"
    return (
        winner,
        rule,
        {arm: float(cost) if cost is not None else None for arm, cost in costs.items()},
    )


def load(model):
    file = PUBLIC / f"pure_{model}_episodes.jsonl"
    raw = file.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    PLAN.check_policy_rows(model, rows)
    splits = defaultdict(dict)
    for row in rows:
        key = row["task_id"], row["initial_state_id"], row["repeat"]
        splits[row["split"]][key] = row
    return splits, hashlib.sha256(raw).hexdigest()


def endpoint(rows, split, cap):
    data = [row for key, row in rows[split].items() if key[0] in PLAN.teacher_tasks]
    if len(data) != PLAN.panel_size(split):
        raise ValueError(f"Incomplete {split} teacher-task panel")
    return {
        "n": len(data),
        "success": sum(
            row["first_terminated_step"] is not None and row["first_terminated_step"] <= cap
            for row in data
        ),
    }


def paired(parent, child):
    import numpy as np

    if parent.keys() != child.keys():
        raise ValueError("Selection panels have different registered keys")
    improved = regressed = 0
    strata = defaultdict(lambda: defaultdict(list))
    for k, baseline in parent.items():
        if (
            not baseline["initial_state_sha256"]
            or baseline["initial_state_sha256"] != child[k]["initial_state_sha256"]
        ):
            raise ValueError(f"Selection initial states differ at {k}")
        diff = int(child[k]["success"]) - int(baseline["success"])
        improved += diff == 1
        regressed += diff == -1
        strata[k[0]][k[1]].append(diff)
    rng = np.random.default_rng(PLAN.seed("paired-bootstrap"))
    replicates = np.zeros(20000)
    for blocks in strata.values():
        sums = np.array([sum(group) for group in blocks.values()])
        draws = rng.integers(0, len(sums), size=(len(replicates), len(sums)))
        replicates += sums[draws].sum(axis=1)
    discordant = improved + regressed
    p_decrease = sum(comb(discordant, i) for i in range(improved + 1)) / 2**discordant
    return {
        "n": len(parent),
        "improved": improved,
        "regressed": regressed,
        "delta": (improved - regressed) / len(parent),
        "ci95": (np.quantile(replicates, [0.025, 0.975]) / len(parent)).tolist(),
        "lower_90_one_sided": float(np.quantile(replicates, 0.1) / len(parent)),
        "p_decrease_one_sided_exact": p_decrease,
    }


def main(extra, final):
    children = (*CORE, *(("e", "e80") if final else ()), *extra)
    parent, reference_sha = load("a")
    report = {"collection_sha256": PLAN.signature, "parent_sha256": reference_sha, "models": {}}
    evaluated = {"a": parent}
    for label in children:
        rows, row_sha = load(label)
        evaluated[label] = rows
        all_results = {split: paired(parent[split], rows[split]) for split in parent}
        forgotten = [
            split
            for split in ORIGINAL
            if all_results[split]["delta"] < -0.03
            or all_results[split]["p_decrease_one_sided_exact"] < 0.05
        ]
        report["models"][label] = {
            "sha256": row_sha,
            "paired": all_results,
            "forgetting_scope": "retention",
            "sel_hard": endpoint(rows, "SEL", PLAN.limits["swap"]),
            "dev_hard_prefix": endpoint(rows, "DEV", PLAN.prefix(1)),
            "sel_noninferior": all_results["SEL"]["lower_90_one_sided"] > -0.03,
            "forgotten": forgotten,
            "catastrophic": all_results["SEL"]["delta"] < -0.15,
        }
    arms = report["models"]
    d_bc = arms["d_BC"]["sel_hard"]
    d_dag = arms["d_DAg"]["sel_hard"]
    delta = (d_bc["success"] - d_dag["success"]) / d_bc["n"]
    collection = (PUBLIC / "m2_collect_status.json").read_bytes()
    summary = json.loads(collection)
    PLAN.check_receipt(summary)
    chosen, rule, costs = select_arm(d_bc, d_dag, summary)
    stopped = arms[chosen]["catastrophic"]
    dev = arms[chosen]["dev_hard_prefix"]
    report["selection"] = {
        "winner": chosen,
        "d_BC_minus_d_DAg": delta,
        "rule": rule,
        "m2_slot_seconds_per_success": costs,
        "m2_collect_status_sha256": hashlib.sha256(collection).hexdigest(),
        "phase": "stopped" if stopped else "complete",
        "g_enabled": not stopped and dev["success"] >= PLAN.min_dev_successes,
    }
    if "d_mix" in evaluated:
        mix = evaluated["d_mix"]
        groups = {
            "SEL_hard": ("SEL", lambda k: k[0] in PLAN.teacher_tasks),
            **{split: (split, lambda k: k[1] in PLAN.states["retention"]) for split in ORIGINAL},
        }
        report["d_mix_vs_baselines"] = {
            label: {
                name: paired(
                    {k: r for k, r in evaluated[label][split].items() if keep(k)},
                    {k: r for k, r in mix[split].items() if keep(k)},
                )
                for name, (split, keep) in groups.items()
            }
            for label in ("d_BC", "a", "e")
            if label in evaluated
        }
    target = PUBLIC / ("M3_statistics.json" if final else "M3_selection.json")
    with target.open("x") as out:
        out.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--also", nargs="*", default=[], choices=("g", "d2", "d_mix", "dose1", "dose2")
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Include the local e and e80 evaluation panels",
    )
    args = parser.parse_args()
    main(args.also, args.final)
