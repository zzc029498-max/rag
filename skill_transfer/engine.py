from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Callable
from uuid import uuid4

MAX_SKILL_LENGTH = 4000
MAX_EDIT_LENGTH = 600


@dataclass(frozen=True)
class Skill:
    id: str
    task_type: str
    requires: tuple[str, ...]
    project: str
    markdown: str
    parent: str | None = None
    validation_gain: float | None = None

    def __post_init__(self):
        if not self.markdown.strip() or len(self.markdown) > MAX_SKILL_LENGTH:
            raise ValueError(f"Skill text must contain 1–{MAX_SKILL_LENGTH} characters.")


class Library:
    def __init__(self, path: Path):
        self.path = path

    def compatible(self, task_type: str, capabilities: set[str]) -> list[Skill]:
        skills = [Skill(**json.loads(path.read_text(encoding="utf-8")))
                  for path in sorted(self.path.glob("*.json"))]
        return [skill for skill in skills
                if skill.task_type == task_type and capabilities.issuperset(skill.requires)]

    def publish(self, skill: Skill) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        path = self.path / f"{skill.id}.json"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path,
                                         delete=False) as handle:
            pending = Path(handle.name)
            try:
                json.dump(asdict(skill), handle, ensure_ascii=False, indent=2)
                handle.close()
                os.link(pending, path)
            finally:
                pending.unlink()
        return path


@dataclass
class Project:
    name: str
    task_type: str
    capabilities: set[str]
    run: Callable[[dict, str], dict]
    score: Callable[[dict, dict], float]


def evaluate(project: Project, tasks: list[dict], markdown: str = "") -> dict:
    if not tasks:
        raise ValueError("Evaluation requires at least one task.")
    rows = []
    for task in tasks:
        result = project.run(task, markdown)
        score = project.score(task, result)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Task scores must be finite values between zero and one.")
        rows.append({"task": task["id"], "score": score, "result": result})
    return {"score": mean(row["score"] for row in rows), "rows": rows}


def select(project: Project, library: Library, tasks: list[dict]) -> tuple[Skill | None, dict]:
    baseline = evaluate(project, tasks)
    best_skill, best_score = None, baseline["score"]
    candidates = []
    for skill in library.compatible(project.task_type, project.capabilities):
        trial = evaluate(project, tasks, skill.markdown)
        candidates.append({"id": skill.id, "project": skill.project,
                           "requires": skill.requires, **trial})
        if trial["score"] > best_score:
            best_skill, best_score = skill, trial["score"]
    return best_skill, {"baseline": baseline, "candidates": candidates,
                        "selected": best_skill.id if best_skill else None}


def apply_edit(markdown: str, edit: dict) -> str:
    """Apply one bounded exact-span edit. An empty old span appends text."""
    old, new = edit.get("old"), edit.get("new")
    if not isinstance(old, str) or not isinstance(new, str):
        raise ValueError("An edit needs string old and new fields.")
    if max(len(old), len(new)) > MAX_EDIT_LENGTH or old == new:
        raise ValueError("The edit is too large or empty.")
    if old and markdown.count(old) != 1:
        raise ValueError("The edited span must occur exactly once.")
    candidate = (markdown.replace(old, new, 1) if old else markdown + "\n\n" + new).strip()
    if candidate == markdown.strip() or not candidate or len(candidate) > MAX_SKILL_LENGTH:
        raise ValueError("The edit must change the skill and leave it within its length limit.")
    return candidate


def optimize(project: Project, library: Library, seed: Skill, train: list[dict],
             validation: list[dict], propose: Callable[[dict], dict],
             steps: int = 3) -> dict:
    if steps < 1 or not train or not validation:
        raise ValueError("Optimization needs a positive step count and both data splits.")
    if {task["id"] for task in train} & {task["id"] for task in validation}:
        raise ValueError("Training and validation task IDs must be disjoint.")
    if seed.task_type != project.task_type or not project.capabilities.issuperset(seed.requires):
        raise ValueError("The seed skill is incompatible with the project.")
    markdown = seed.markdown
    baseline = evaluate(project, validation, markdown)
    incumbent = baseline
    history = []
    for _ in range(steps):
        trajectories = evaluate(project, train, markdown)
        if trajectories["score"] == 1:
            break
        edit = propose({"skill": markdown, "train": trajectories["rows"],
                        "previous_edits": [{"edit": row["edit"], "accepted": row["accepted"]}
                                           for row in history]})
        try:
            candidate = apply_edit(markdown, edit)
        except ValueError as exc:
            history.append({"edit": edit, "accepted": False, "reason": str(exc)})
            continue
        trial = evaluate(project, validation, candidate)
        accepted = trial["score"] > incumbent["score"]
        history.append({"edit": edit, "accepted": accepted, "validation": trial})
        if accepted:
            markdown, incumbent = candidate, trial
    published = None
    if markdown != seed.markdown:
        skill = Skill(uuid4().hex, project.task_type, seed.requires, project.name,
                      markdown, seed.id, incumbent["score"] - baseline["score"])
        published = str(library.publish(skill))
    return {"seed": seed.id, "seed_validation": baseline, "best_validation": incumbent,
            "history": history, "published": published}
