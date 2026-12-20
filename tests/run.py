"""Run the offline public checks with no models, simulator, network or GPUs."""
import ast
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, cwd=ROOT, marker=None):
    print(f"\n• {(cwd / script).relative_to(ROOT)}", *args, flush=True)
    # A developer's currently selected run must never replace the sample inputs.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PRAXIS_", "G5_"))}
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-I", "-S", "-B", script, *args],
        cwd=cwd, env=env, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if result.returncode or (marker and marker not in result.stdout):
        print(result.stdout)
        raise SystemExit(f"Failed {script}")
    print(result.stdout.strip() if not marker else marker, flush=True)


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or later")
    for folder in ("replication", "experience", "training", "methods", "scenes", "evaluation", "tools", "tests"):
        for source in (ROOT / folder).rglob("*.py"):
            ast.parse(source.read_bytes(), filename=str(source))
    for test in sorted((ROOT / "tests").glob("test_*.py")):
        run(test.relative_to(ROOT), "-v")
    run("replication/paired.py", "--demo", marker="Holm-adjusted p")
    run("training/prepare.py", "--demo", marker="Synthetic example")
    run("training/audit.py", "--demo", marker="Synthetic example")
    run("training/grpo/run.py", "--demo", marker="Synthetic GRPO example")
    run("training/check_worker.py")
    run("experience/verify.py")
    run("evaluation/verify.py")
    run("scenes/verify.py")
    print("\nAll public offline checks passed. No training or simulator rollouts ran.")


if __name__ == "__main__":
    main()
