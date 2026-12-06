"""Revisit failed training tasks without increasing the rollout budget."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Failure:
    task: dict
    coverage: float
    batch: int


class FailureReplay:
    def __init__(self, slots: int):
        self.slots = slots
        self.batch = 0
        self.failures: dict[str, Failure] = {}

    def select(self, tasks: list[dict]) -> tuple[list[dict], list[str]]:
        self.batch += 1
        count = min(self.slots, len(tasks) // 2)
        if not count:
            return tasks, []
        scheduled = {task["id"] for task in tasks}
        candidates = sorted(
            (failure for task_id, failure in self.failures.items()
             if task_id not in scheduled and failure.batch < self.batch),
            key=lambda failure: (-failure.coverage, failure.batch, failure.task["id"]),
        )
        replayed = [failure.task for failure in candidates[:count]]
        if not replayed:
            return tasks, []
        return tasks[:-len(replayed)] + replayed, [task["id"] for task in replayed]

    def record(self, task: dict, passed: bool, coverage: float):
        if passed:
            self.failures.pop(task["id"], None)
        else:
            self.failures[task["id"]] = Failure(task, coverage, self.batch)
