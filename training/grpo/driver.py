"""Wrap one native RLinf run. No framework imports are needed for the offline tests."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil

from .guards import Checkpoints, Metrics, require


class StoragePause(RuntimeError):
    """An update must not start until there is space for another checkpoint."""


@dataclass
class Run:
    output: Path
    checkpoints: Checkpoints
    metrics: Metrics
    start: int
    budget: int
    interval: int
    floor: int
    epochs: int
    per_rank: int

    def check_resets(self, step):
        folder = self.output / "resets"
        expected = {folder / f"{step}-{rank}-{epoch}" for rank in range(self.checkpoints.ranks)
                    for epoch in range(self.epochs)}
        require(set(folder.iterdir()) == expected, "missing or unexpected reset receipts")
        for path in expected:
            require(path.read_bytes() == str(self.per_rank).encode(), "wrong reset batch size")
            path.unlink()


class GuardedTimer:
    """Gate native step boundaries and the handoff from rollout to advantage calculation."""

    def __init__(self, runner, plan):
        self.runner, self.plan, self.inner = runner, plan, runner.timer
        self.completed = self.saved = plan.start
        self.active = self.checked = self.requested = False

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def save(self, reason):
        def save_actor(path, step):
            self.runner.actor.save_checkpoint(str(path), step).wait()

        self.plan.checkpoints.save(self.plan.output, self.completed, self.plan.metrics.streak,
                                   reason, save_actor)
        self.saved = self.completed

    def complete(self):
        require(self.active and self.runner.global_step == self.completed + 1, "unexpected step counter")
        require(self.checked, "no reset verification before update")
        self.plan.metrics.finish_step()
        self.completed += 1
        self.active = False
        if self.requested or self.completed % self.plan.interval == 0 or self.completed == self.plan.budget:
            self.save("scheduled")
        self.requested = False

    def begin(self):
        require(not self.active and self.runner.global_step == self.completed, "unexpected step counter")
        require(self.completed < self.plan.budget, "step budget exhausted")
        if shutil.disk_usage(self.plan.output).free < self.plan.floor:
            if self.completed > self.saved:
                self.save("storage_pause")
            raise StoragePause(f"storage floor reached after {self.completed} completed updates")
        self.active, self.checked = True, False

    @contextmanager
    def __call__(self, name, *args, **kwargs):
        if name == "step":
            self.begin()
        elif name == "cal_adv_and_returns":
            require(self.active and not self.checked, "unexpected rollout boundary")
            self.plan.check_resets(self.completed)
            self.checked = True
        elif name == "actor_training":
            require(self.active and self.checked, "unverified rollout before training")
        elif name == "eval":
            raise RuntimeError("evaluation is disabled during training")
        with self.inner(name, *args, **kwargs):
            yield


def guarded_runner(base, plan):
    """Use RLinf's normal training loop, with its timer, logger and save hooks."""

    class Runner(base):
        def run(self):
            require(not self.overlap_env_bootstrap, "disable rollout prefetch for storage checks")
            require(self.global_step == plan.start and self.max_steps == plan.budget,
                    "native step range differs from the verified plan")
            self.timer = GuardedTimer(self, plan)
            log = self.metric_logger.log

            def checked_log(data, step, *args, **kwargs):
                require(self.timer.active and step == self.timer.completed, "unexpected metric step")
                plan.metrics.observe(data)
                return log(data, step, *args, **kwargs)

            self.metric_logger.log = checked_log
            try:
                result = super().run()
                require(self.timer.completed == plan.budget, "runner finished before step budget")
                return result
            except StoragePause:
                self._finish_run()
                raise
            finally:
                self.metric_logger.log = log
                self.timer = self.timer.inner

        def _save_checkpoint(self):
            # RLinf requests a save before it logs the current step's training metrics.
            self.timer.requested = True

        def _log_step_metrics(self, *args, **kwargs):
            super()._log_step_metrics(*args, **kwargs)
            self.timer.complete()

    return Runner
