"""Filter native RPent segments and publish one local LeRobot dataset per arm."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
import random
import time
from pathlib import Path

from g5_capacity import ROOT, check_runtime
from g5_config import ORIGINAL, PLAN, SWAP

NORM = Path(os.environ.get("PRAXIS_MODELS", ROOT / "models")) / Path(
    "RLinf-Pi05-LIBERO-130-fullshot-SFT/physical-intelligence/libero/norm_stats.json"
)
VIEWS = {"image": "main_images", "wrist_image": "wrist_images"}
FIELDS = {**VIEWS, "state": "states", "actions": "actions"}
KINDS = {
    "script": 0,
    "vla": 1,
    "demonstration": 0,
    "rescue": 1,
    "rft": 2,
    "rehearsal_goal": 3,
    "rehearsal_spatial": 4,
}


@dataclass(frozen=True)
class Segment:
    path: str
    begin: int
    end: int
    task: str
    kind: str

    @property
    def length(self):
        return self.end - self.begin


def read(path):
    return json.loads(Path(path).read_bytes())


def listing(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines() if line]


def runs(mask):
    import numpy as np

    edges = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), (1, 1))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def pick_success(trace):
    states_path = Path(trace).parent / "states.json"
    state = read(states_path)
    picks = [
        record["result"].get("success")
        for record in state["steps"]
        if (record.get("command") or {}).get("action") == "pi0_pick"
    ]
    transcript = read(trace)
    requests = [
        block
        for item in transcript["messages"]
        if isinstance(item["content"], list)
        for block in item["content"]
        if isinstance(block, dict)
        and block.get("type") == "tool_use"
        and block.get("name") == "pi0_pick"
    ]
    if len(picks) > len(requests):
        raise ValueError(f"State log has more executed pi0_pick calls than its transcript: {trace}")
    return picks


def check_proposals(root, trace, actions, pure):
    import numpy as np

    n = len(actions)
    fields = ("action_source", "vla_chunk_id", "proposal_index")
    if not set(fields).issubset(trace.files):
        raise ValueError(f"Missing action source or proposal references: {root}")
    columns = [trace[name] for name in fields]
    if any(a.ndim != 1 or len(a) < n or a.dtype.kind not in "iu" for a in columns):
        raise ValueError(f"Expected one integer source and proposal reference per frame: {root}")
    sources, chunks, indices = (a[:n] for a in columns)
    policy = sources == KINDS["vla"]
    if (pure and not policy.all()) or not (policy | (sources == KINDS["script"])).all():
        raise ValueError(f"Unexpected action source: {root}")
    # Scripted actions and excluded rescue prefixes can have no recorded proposal.
    if (chunks[policy] < 0).any() or (chunks < -1).any():
        raise ValueError(f"Invalid or missing VLA proposal: {root}")
    seen = chunks >= 0
    with np.load(root / "proposals.npz", allow_pickle=False) as proposals:
        if not seen.any():
            return
        commands = proposals["actions"]
        starts = proposals["created_step"]
        if (
            commands.ndim != 3
            or commands.shape[2] != 7
            or starts.shape != (len(commands),)
            or (chunks[seen] >= len(commands)).any()
            or (indices[seen] < 0).any()
            or (indices[seen] >= commands.shape[1]).any()
        ):
            raise ValueError(f"Proposal reference out of range: {root}")
        if pure:
            # g5_pure executes five actions per call, except for the last partial chunk.
            frames = np.arange(n)
            if (
                commands.shape[1] != 5
                or starts.dtype.kind not in "iu"
                or not np.array_equal(starts, frames[::5])
                or not np.array_equal(chunks, frames // 5)
                or not np.array_equal(indices, frames % 5)
            ):
                raise ValueError(f"Pure policy proposals are out of execution order: {root}")
        command = commands[chunks[seen], indices[seen]]
        if not np.allclose(actions[seen], command, rtol=0, atol=2e-6):
            raise ValueError(f"Stored proposal and executed action disagree: {root}")


def check_episode(root, metadata, pure):
    """Validate the whole native training interval before taking any segment."""
    import numpy as np

    n = metadata["training_step_count"]
    if not (0 < n <= metadata["step_count"] and metadata["is_success"]):
        raise ValueError(f"Invalid training interval: {root}")
    with np.load(root / "transitions.npz", allow_pickle=False) as trace:
        actions = trace["actions"]
        primitive_ids = trace["primitive_id"][:n]
        assert actions.shape == (metadata["step_count"], 7) and np.isfinite(actions).all()
        assert trace["terminated"][n - 1] and not trace["terminated"][: n - 1].any()
        check_proposals(root, trace, actions[:n], pure)
    return primitive_ids


def check_source(metadata, kind):
    if kind.startswith("rehearsal_"):
        split = kind.removeprefix("rehearsal_")
        suite, trials, _, limit = PLAN.panel("rehearsal", split)
        tasks = PLAN.tasks
    else:
        suite, trials = SWAP, PLAN.states["DEV"]
        tasks = PLAN.tasks if kind == "rft" else PLAN.teacher_tasks
        limit = PLAN.limits["swap" if kind == "rft" else "teacher"]
    if (
        metadata["suite"] != suite or metadata["seed"] not in trials
        or metadata["task_id"] not in tasks or metadata["training_step_count"] > limit
    ):
        raise ValueError("Native training source is outside the collection grid")


def segments(row, kind):
    if not row["success"]:
        return [], []
    if kind == "rescue" and row["pi05_prefix"]["terminated"]:
        return [], []
    import numpy as np

    root = Path(row["flywheel"])
    metadata = read(root / "episode.json")
    rehearsal_split = kind.removeprefix("rehearsal_") if kind.startswith("rehearsal_") else None
    check_source(metadata, kind)
    assert metadata["task_id"] == row["task_id"] and metadata["seed"] == row["initial_state_id"]
    task = metadata["task_language"]
    n = metadata["training_step_count"]
    assert n == row["first_terminated_step"]
    pure = kind == "rft" or rehearsal_split is not None
    primitive_ids = check_episode(root, metadata, pure)
    keep = np.ones(n, dtype=bool)
    lo = 0
    if kind == "rescue":
        prefix = row["pi05_prefix"]
        assert prefix["handoff"] and prefix["limit"] == prefix["steps"] and prefix["steps"] < n
        lo = prefix["steps"]
        assert task == prefix["instruction"]
        begin = [i for i, name in enumerate(metadata["primitive_names"]) if name == "pi05_prefix"]
        assert len(begin) == 1 and (primitive_ids[:lo] == begin[0]).all()
        assert not (primitive_ids[lo:] == begin[0]).any()
        keep[:lo] = False
    if not pure:
        success = pick_success(row["transcript"])
        picks = [i for i, name in enumerate(metadata["primitive_names"]) if name == "pi0_pick"]
        if len(success) != len(picks):
            raise ValueError(
                f"Cannot align pi0_pick results ({len(success)}) and native segments ({len(picks)}): {root}"
            )
        for pid, good in zip(picks, success):
            if good is not True:
                keep[primitive_ids == pid] = False
    elif row["instruction"] != task:
        raise ValueError(f"RFT training instruction differs from the original: {root}")
    filtered = [Segment(str(root), a, b, task, kind) for a, b in runs(keep)]
    return filtered, [Segment(str(root), lo, n, task, kind)]


def take_rft(items, frames):
    if not items or frames <= 0 or any(item.length <= 0 for item in items):
        raise ValueError("Selection requires positive frame and segment counts")
    ordered = sorted(items, key=lambda x: PLAN.seed("student-pool", Path(x.path).parts[-4:]))
    result = []
    cursor = 0
    while frames > 0:
        candidate = ordered[cursor % len(ordered)]
        length = min(frames, candidate.length)
        result.append(
            Segment(
                candidate.path,
                candidate.begin,
                candidate.begin + length,
                candidate.task,
                candidate.kind,
            )
        )
        frames -= length
        cursor += 1
    repeated = max(0, sum(s.length for s in result) - sum(s.length for s in ordered))
    return result, repeated


def publish(root, arm, selections, unfiltered, repeated, *, receipt_fields=None, files=None):
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    name = f"g5_{arm}"
    final = root / name
    if final.exists():
        raise FileExistsError(f"Preserving existing dataset at {final}")
    check_runtime(root)
    attempts = root / "attempts"
    attempts.mkdir(exist_ok=True, parents=True)
    target = attempts / f"{name}_{time.time_ns()}_{os.getpid()}"
    features = {
        name: {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]}
        for name in VIEWS
    }
    features.update(
        state={"dtype": "float32", "shape": (8,), "names": ["state"]},
        actions={"dtype": "float32", "shape": (7,), "names": ["actions"]},
        g5_source={"dtype": "int64", "shape": (1,), "names": ["g5_source"]},
        g5_segment={"dtype": "int64", "shape": (1,), "names": ["g5_segment"]},
    )
    dataset = LeRobotDataset.create(
        repo_id=name,
        root=target,
        robot_type="panda",
        fps=20,
        features=features,
        use_videos=False,
        image_writer_threads=2,
    )
    norm_bytes = NORM.read_bytes()
    norm = json.loads(norm_bytes)["norm_stats"]["actions"]
    mean, std = np.asarray(norm["mean"])[:7], np.asarray(norm["std"])[:7]
    q01, q99 = np.asarray(norm["q01"])[:7], np.asarray(norm["q99"])[:7]
    distributions = {}
    counts = Counter()
    for seg in selections:
        check_runtime(root)
        with np.load(Path(seg.path) / "transitions.npz", allow_pickle=False) as raw:
            take = slice(seg.begin, seg.end)
            arrays = {k: raw[v][take] for k, v in FIELDS.items()}
            sources = raw["action_source"][take]
        assert all(len(a) == seg.length for a in arrays.values()) and len(sources) == seg.length
        assert all(
            arrays[k].dtype == np.uint8 and arrays[k].shape[1:] == (256, 256, 3) for k in VIEWS
        )
        for k in (0, 1):
            group = arrays["actions"][sources == k]
            if len(group):
                distributions.setdefault(f"{seg.kind}:{k}", []).append(group)
            counts[f"{seg.kind}:{k}"] += len(group)
        for i in range(seg.length):
            frames = {name: array[i] for name, array in arrays.items()}
            frames["g5_source"] = np.asarray([sources[i]], dtype=np.int64)
            frames["g5_segment"] = np.asarray([KINDS[seg.kind]], dtype=np.int64)
            dataset.add_frame(frames, task=seg.task)
        dataset.save_episode()
    expected = sum(s.length for s in selections)
    opened = LeRobotDataset(name, root=target)
    assert len(opened) == expected
    quantiles = {}
    for key, blocks in distributions.items():
        raw = np.concatenate(blocks)
        normalized = 2 * (raw - q01) / (q99 - q01 + 1e-6) - 1
        z_score = (raw - mean) / (std + 1e-6)
        quantiles[key] = {
            "quantile_normalized_q05_50_95": np.quantile(
                normalized, [0.05, 0.5, 0.95], axis=0
            ).tolist(),
            "standardized_q05_50_95": np.quantile(z_score, [0.05, 0.5, 0.95], axis=0).tolist(),
        }
    (target / "g5_segments.jsonl").write_text(
        "".join(json.dumps(asdict(s), ensure_ascii=False) + "\n" for s in selections)
    )
    (target / "g5_unfiltered_manifest.jsonl").write_text(
        "".join(json.dumps(asdict(s), ensure_ascii=False) + "\n" for s in unfiltered)
    )
    summary = {
        "collection_sha256": PLAN.signature,
        "arm": arm,
        "frame_count": expected,
        "episode_count": len(selections),
        "by_source_and_segment": dict(counts),
        "episode_length_q05_50_95": np.quantile(
            [s.length for s in selections], [0.05, 0.5, 0.95]
        ).tolist(),
        "reused_rft_frames": repeated,
        "norm_source_sha256": sha256(norm_bytes).hexdigest(),
        "action_quantiles": quantiles,
        "data_format": {"fps": 20, "views": [256, 256, 3], "state": 8, "action": 7},
    }
    for basename, payload in (files or {}).items():
        assert Path(basename).name == basename
        (target / basename).write_bytes(payload)
    summary.update(receipt_fields or {})
    (target / "g5_dataset_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    target.rename(final)


def balanced_quotas(available, target):
    """Split the frame budget evenly, redistributing any task shortfall."""
    available = dict(available)
    if target < 0 or any(count < 0 for count in available.values()):
        raise ValueError("Frame counts must be non-negative")
    if sum(available.values()) < target:
        raise ValueError("Insufficient successful rehearsal frames")
    assigned = dict.fromkeys(available, 0)
    remaining = target
    while remaining:
        share, extra = divmod(remaining, len(available))
        limited = [task for task, count in available.items() if count <= share]
        if not limited:
            for index, task in enumerate(sorted(available)):
                assigned[task] = share + int(index < extra)
            break
        for task in limited:
            assigned[task] = available.pop(task)
            remaining -= assigned[task]
    assert sum(assigned.values()) == target
    return assigned


def rehearsal_selection(rows, target):
    PLAN.check_policy_rows("rehearsal", rows)
    by_split = {split: {task: [] for task in PLAN.tasks} for split in ORIGINAL}
    for row in rows:
        split = row["split"]
        if not row["success"]:
            assert not row["flywheel"]
            continue
        usable, _ = segments(row, f"rehearsal_{split}")
        assert len(usable) == 1 and usable[0].begin == 0
        by_split[split][row["task_id"]].append((row, usable[0]))

    selected, states = [], []
    frames_by_task = {}
    for split, tasks in by_split.items():
        quotas = balanced_quotas(
            {task: sum(seg.length for _, seg in pairs) for task, pairs in tasks.items()}, target
        )
        frames_by_task[split] = quotas
        for task, quota in quotas.items():
            # Hash the key, not its disk path, so a storage move changes no selection.
            def order(pair):
                row, _ = pair
                return PLAN.seed("rehearsal-pool", split, task, row["initial_state_id"], row["repeat"])

            left = quota
            for row, seg in sorted(tasks[task], key=order):
                if not left:
                    break
                length = min(left, seg.length)
                selected.append(
                    Segment(seg.path, seg.begin, seg.begin + length, seg.task, seg.kind)
                )
                states.append(
                    {
                        key: row[key]
                        for key in (
                            "split",
                            "suite",
                            "task_id",
                            "initial_state_id",
                            "repeat",
                            "episode_seed",
                            "initial_state_sha256",
                            "instruction",
                            "flywheel",
                        )
                    }
                    | {
                        "source_begin": seg.begin,
                        "source_end": seg.begin + length,
                        "selected_frames": length,
                    }
                )
                left -= length
            assert not left
    return selected, states, frames_by_task


def check_base_segments(items):
    # The base manifest points back to native episodes. Their files can change between
    # exports. Validate each source once, including frames beyond a cropped segment.
    checked = {}
    for seg in items:
        root = Path(seg.path)
        if root not in checked:
            meta = read(root / "episode.json")
            check_source(meta, seg.kind)
            pure = seg.kind == "rft"
            if not pure and "pi05_original" in meta["primitive_names"]:
                raise ValueError(f"Pure policy episode labeled as a demonstration: {root}")
            check_episode(root, meta, pure)
            checked[root] = (pure, meta["task_language"], meta["training_step_count"])
        pure, task, length = checked[root]
        if (seg.kind == "rft") != pure or seg.task != task or seg.end > length:
            raise ValueError(f"Base segment differs from its native episode: {root}")


def build_mix(base, rehearsal, output):
    receipt_path = base / "g5_dataset_receipt.json"
    manifest_path = base / "g5_segments.jsonl"
    original_receipt = read(receipt_path)
    PLAN.check_receipt(original_receipt)
    base_frames = original_receipt["frame_count"]
    if (
        original_receipt["arm"] != "d_BC"
        or type(base_frames) is not int
        or base_frames <= 0
        or base_frames % 2
    ):
        raise ValueError("Expected a positive, even frame count in the d_BC receipt")
    if original_receipt["norm_source_sha256"] != sha256(NORM.read_bytes()).hexdigest():
        raise ValueError("Normalization differs from the base dataset")
    original = [Segment(**item) for item in listing(manifest_path)]
    assert (
        len(original) == original_receipt["episode_count"]
        and sum(s.length for s in original) == base_frames
    )
    assert all(s.kind in {"demonstration", "rft"} and 0 <= s.begin < s.end for s in original)
    check_base_segments(original)
    raw = [Segment(**item) for item in listing(base / "g5_unfiltered_manifest.jsonl")]
    extra, states, frames_by_task = rehearsal_selection(listing(rehearsal), base_frames // 2)
    assert sum(seg.length for seg in extra) == base_frames
    keys = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in states).encode()
    publish(
        output,
        "d_mix",
        original + extra,
        raw,
        original_receipt["reused_rft_frames"],
        receipt_fields={
            "base_dataset": str(base),
            "base_frame_count": base_frames,
            "base_episode_count": len(original),
            "base_receipt_sha256": sha256(receipt_path.read_bytes()).hexdigest(),
            "base_segment_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
            "rehearsal_frames_by_suite": {"goal": base_frames // 2, "spatial": base_frames // 2},
            "rehearsal_frames_by_task": frames_by_task,
            "rehearsal_source_receipt_sha256": sha256(rehearsal.read_bytes()).hexdigest(),
            "rehearsal_selected_states_sha256": sha256(keys).hexdigest(),
        },
        files={"g5_rehearsal_states.jsonl": keys},
    )


def build(args):
    if not NORM.is_file():
        raise FileNotFoundError("Set PRAXIS_MODELS to the parent model directory")
    if args.d_mix_base:
        if not args.rehearsal or any(
            (args.arm, args.collection, args.acceptance, args.rft, args.dstar, args.second)
        ):
            raise ValueError("d_mix requires --d-mix-base and --rehearsal only")
        build_mix(args.d_mix_base, args.rehearsal, args.output)
        return
    if not all((args.collection, args.acceptance, args.rft)) or args.rehearsal:
        raise ValueError("RFT, acceptance and collection receipts are required for non-mix arms")
    acceptance = listing(args.acceptance)
    collection = listing(args.collection)
    PLAN.check_teacher_rows("m1_h2p", acceptance)
    PLAN.check_teacher_rows("m2_collect", collection)
    h1 = [r for r in collection if r["harness"] == "H1"]
    h2 = acceptance + [r for r in collection if r["harness"] == "H2p"]
    rft = listing(args.rft)
    PLAN.check_policy_rows("rft", rft)
    # The self-only control matches the demonstration arm's frame count.
    source = args.dstar if args.arm in {"d2", "dose1", "dose2"} else args.arm
    if source == "f":
        source = "d_BC"
    pools = {}
    for key, kind, rows in (
        ("d_BC", "demonstration", h1),
        ("d_DAg", "rescue", h2),
        ("rft", "rft", rft),
    ):
        if source is not None and key not in (source, "rft"):
            continue
        good = []
        full = []
        for row in rows:
            filtered, unfiltered = segments(row, kind)
            good.extend(filtered)
            full.extend(unfiltered)
        if not good:
            raise RuntimeError(f"No trainable frames for {key}")
        pools[key] = (good, full)
    if args.arm in {"d2", "dose1", "dose2"}:
        assert args.dstar in {"d_BC", "d_DAg"}
        good, raw = pools[args.dstar]
        if args.arm == "d2":
            assert args.second
            second = listing(args.second)
            PLAN.check_teacher_rows("d2", second)
            for row in second:
                filtered, unfiltered = segments(row, "rescue")
                good.extend(filtered)
                raw.extend(unfiltered)
        else:
            episode_paths = sorted({s.path for s in good})
            random.Random(PLAN.seed("dose")).shuffle(episode_paths)
            count = max(1, len(episode_paths) * int(args.arm[-1]) // 3)
            group = set(episode_paths[:count])
            good = [seg for seg in good if seg.path in group]
            raw = [seg for seg in raw if seg.path in group]
        matched, repeated = take_rft(pools["rft"][0], sum(x.length for x in good))
        publish(args.output, args.arm, good + matched, raw, repeated)
        return
    for name in ("d_BC", "d_DAg", "f"):
        if args.arm and args.arm != name:
            continue
        if name == "f":
            chosen, repeated = take_rft(
                pools["rft"][0], 2 * sum(x.length for x in pools["d_BC"][0])
            )
            raw = pools["rft"][1]
        else:
            good, raw = pools[name]
            match, repeated = take_rft(pools["rft"][0], sum(x.length for x in good))
            chosen = good + match
        publish(args.output, name, chosen, raw, repeated)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    for arg in ("collection", "acceptance", "rft", "d-mix-base", "rehearsal"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--arm", choices=["d_BC", "d_DAg", "f", "d2", "dose1", "dose2"])
    p.add_argument("--dstar", choices=["d_BC", "d_DAg"])
    p.add_argument("--second", type=Path)
    build(p.parse_args())
