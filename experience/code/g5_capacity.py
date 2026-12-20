"""Paths and capacity checks for a local run."""

import os, shutil
from pathlib import Path

if not __debug__:
    raise RuntimeError("Collection and export require Python assertions. Disable optimization.")

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("PRAXIS_RUNTIME", ROOT / "runtime")).resolve()
PUBLIC = Path(os.environ.get("PRAXIS_RUN", ROOT / "runs/experience")).resolve()


def require_run_paths():
    """Require explicit local storage before starting expensive collection jobs."""
    for name in ("PRAXIS_RUN", "PRAXIS_RUNTIME"):
        if not Path(os.environ.get(name, "")).is_absolute():
            raise ValueError(f"Set {name} to an absolute local directory before collection")


class StorageFloor(RuntimeError):
    pass


def volume():
    return "public"


def output_root():
    return PUBLIC


def case_roots(stage):
    if not stage or not stage.isidentifier():
        raise ValueError(stage)
    return (PUBLIC / "code/cases" / stage,)


def free_bytes(output=None):
    def free(p):
        while not p.exists():
            p = p.parent
        return shutil.disk_usage(p).free

    sizes = {"public": free(PUBLIC), "work": free(WORK)}
    if output is not None:
        sizes["output"] = free(Path(output).resolve())
    return sizes


def check_start(peak_bytes=None, output=None):
    # This is a free-space floor. Actual usage depends on the collection plan.
    floor = int(os.environ.get("PRAXIS_MIN_FREE_BYTES", 4 * 1024**3))
    if floor <= 0:
        raise ValueError("PRAXIS_MIN_FREE_BYTES must be a positive integer")
    required = max(floor, int(peak_bytes or 0))
    sizes = free_bytes(output)
    for location, available in sizes.items():
        if available < required:
            raise StorageFloor(f"{location} has {available} free bytes, {required} required")
    return sizes


def check_runtime(output=None):
    return check_start(output=output)
