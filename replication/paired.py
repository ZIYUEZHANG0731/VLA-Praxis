"""Compare paired policies on matched starts. The built-in example is synthetic."""
import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from io import StringIO
from pathlib import Path

HEADER = ["task", "start", "repeat", "baseline", "candidate"]
EXAMPLE = """task,start,repeat,baseline,candidate
sort,A,0,0,1
sort,A,1,1,1
sort,B,0,0,0
sort,B,1,0,1
stack,C,0,1,0
stack,C,1,1,1
stack,D,0,0,1
stack,D,1,0,0
"""


def flip_test(diffs):
    """Count both tails exactly under independent sign flips of start deltas."""
    ways = Counter({0: 1})
    for x in diffs:
        if x:
            plus = Counter({s + x: n for s, n in ways.items()})
            minus = Counter({s - x: n for s, n in ways.items()})
            ways = plus + minus
    threshold = abs(sum(diffs))
    return Fraction(sum(n for s, n in ways.items() if abs(s) >= threshold), sum(ways.values()))


def holm_adjust(p_values):
    """Apply Holm's step-down correction within one family, in input order."""
    raw = list(p_values)
    if not raw or any(not 0 <= p <= 1 for p in raw):
        raise ValueError("Expected a nonempty family of p-values in [0, 1]")
    adjusted = [None] * len(raw)
    running = Fraction(0)
    for i, index in enumerate(sorted(range(len(raw)), key=raw.__getitem__)):
        # Keep exact sign-flip probabilities until display. A later hypothesis
        # cannot be rejected at a smaller level than an earlier one.
        running = min(Fraction(1), max(running, raw[index] * (len(raw) - i)))
        adjusted[index] = running
    return adjusted


def interval(strata, denominator):
    """Enumerate the CDF for a bootstrap resampling starts within each task."""
    dist = {0: 1}
    for values in strata:
        outcomes = Counter(values)
        for _ in values:
            after = defaultdict(int)
            for total, ways in dist.items():
                for x, count in outcomes.items():
                    after[total + x] += ways * count
            dist = after
    size = sum(dist.values())
    acc, low = 0, None
    for x, count in sorted(dist.items()):
        acc += count
        if low is None and acc * 40 >= size:
            low = x
        if acc * 40 >= 39 * size:
            return 100 * low / denominator, 100 * x / denominator


def compare(stream):
    reader = csv.DictReader(stream)
    if reader.fieldnames != HEADER:
        raise ValueError(f"Expected columns {HEADER}")
    keys = defaultdict(dict)
    base = candidate = 0
    for line, row in enumerate(reader, 2):
        if None in row or any(not v or not v.strip() for v in row.values()):
            raise ValueError(f"Missing or extra field at row {line}")
        task, start, repeat, left, right = (row[k].strip() for k in HEADER)
        if left not in ("0", "1") or right not in ("0", "1"):
            raise ValueError(f"Expected binary outcomes at row {line}")
        repeats = keys[task, start]
        if repeat in repeats:
            raise ValueError(f"Duplicate pair at row {line}")
        repeats[repeat] = int(right) - int(left)
        base += int(left)
        candidate += int(right)
    if not keys:
        raise ValueError("No pairs")
    first = next(iter(keys.values()))
    if any(r.keys() != first.keys() for r in keys.values()):
        raise ValueError("Repeat IDs must match across starts")
    strata = defaultdict(list)
    for (task, _), repeats in keys.items():
        strata[task].append(sum(repeats.values()))
    n = len(keys) * len(first)
    deltas = [x for values in strata.values() for x in values]
    return dict(pairs=n, starts=len(keys), baseline=base, candidate=candidate,
                delta_pp=100 * (candidate - base) / n, p=flip_test(deltas),
                interval=interval(strata.values(), n))


def report(result):
    print(f"{result['starts']} starts, {result['pairs']} matched repeats")
    print(f"Successes {result['baseline']} -> {result['candidate']}")
    lo, hi = result["interval"]
    print(f"Difference {result['delta_pp']:+.2f} pp (95% interval {lo:+.2f} to {hi:+.2f})")
    print(f"Two-sided sign-flip p = {float(result['p']):.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="run the synthetic comparisons")
    source.add_argument("--csv", type=Path, action="append",
                        help="one paired comparison, repeat for a single Holm family")
    args = parser.parse_args()
    comparisons = []
    try:
        if args.demo:
            print("Synthetic example")
            # A second invented policy succeeds on every trial of the same panel.
            perfect = "\n".join([EXAMPLE.splitlines()[0]] +
                                [line[:-1] + "1" for line in EXAMPLE.splitlines()[1:]])
            comparisons = [("mixed", compare(StringIO(EXAMPLE))),
                           ("perfect", compare(StringIO(perfect)))]
        else:
            if len({p.resolve() for p in args.csv}) != len(args.csv):
                parser.error("Pass each comparison file only once")
            for path in args.csv:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    comparisons.append((path.name, compare(f)))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    adjusted = holm_adjust(result["p"] for _, result in comparisons)
    for i, ((label, result), corrected) in enumerate(zip(comparisons, adjusted), 1):
        if len(comparisons) > 1:
            print(f"\nComparison {i} of {len(comparisons)} ({label})")
        report(result)
        if len(comparisons) > 1:
            print(f"Holm-adjusted p = {float(corrected):.6g}")


if __name__ == "__main__":
    main()
