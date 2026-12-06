"""Exercise the actual upstream trainer with deterministic model responses."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rag_agent.core import REVIEW_PROMPT, Retriever, build_index
from rag_agent.official_skillopt import UPSTREAM_REVISION, train_official
from rag_agent.skills import SEED_TEXT, load_cases, project_adapter

EDIT = "Find the missing subquestion and query its distinguishing terms."
FOLLOW_UP = {
    "agent.md": "split rewrite queries evidence round limit",
    "evaluation.md": "retrieval evaluation correctness faithfulness claims",
    "retrieval.md": "BM25 inverse document frequency cosine reciprocal",
}


class FixtureChat:
    calls = 0

    def __init__(self, splits):
        self.by_question = {task["question"]: task for tasks in splits.values() for task in tasks}

    def chat(self, system, payload):
        self.calls += 1
        question, evidence = payload["question"], payload["evidence"]
        if system.startswith(REVIEW_PROMPT):
            query = question + " overview"
            if EDIT in system:
                present = {hit["source"] for hit in evidence}
                required = self.by_question[question]["required_evidence"]
                query = next((FOLLOW_UP[item["source"]] for item in required
                              if item["source"] not in present), query)
            return {"sufficient": False, "queries": [query]}
        return {"abstain": False, "claims": [
            {"text": hit["text"], "citations": [hit["id"]]} for hit in evidence
        ]}


def optimizer_fixture(system, user, stage, **kwargs):
    if stage == "slow_update":
        return json.dumps({"slow_update_content": "Preserve evidence from earlier queries."}), {}
    if stage == "meta_skill":
        return json.dumps({"meta_skill_content": "Prefer edits that address repeated failures."}), {}
    content = EDIT
    if "## Current Skill\n" + SEED_TEXT + "\n\n" + EDIT in user:
        content = "Use short follow-up queries."
    edits = [{"op": "append", "content": content, "support_count": 1, "source_type": "failure"}]
    return json.dumps({"reasoning": "fixture", "edits": edits,
                       "patch": {"reasoning": "fixture", "edits": edits}}), {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--longitudinal", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    suite = root / "examples/official_skillopt"
    splits = {name: load_cases(suite / f"{name}.jsonl") for name in ("train", "val", "test")}
    settings = {
        "optimizer_model": "fixture", "target_model": "fixture",
        "num_epochs": 2, "batch_size": 2, "minibatch_size": 2, "merge_batch_size": 2,
        "analyst_workers": 2, "edit_budget": 4, "min_edit_budget": 1,
        "lr_scheduler": "cosine", "seed": 42, "use_slow_update": args.longitudinal,
        "use_meta_skill": args.longitudinal, "slow_update_gate_with_selection": True,
        "upstream_revision": UPSTREAM_REVISION, "scripted_models": True,
    }
    with TemporaryDirectory() as workdir:
        db = Path(workdir) / "course.db"
        build_index(root / "examples/docs", db)
        project = project_adapter("EvidenceRAG fixture", Retriever(db), FixtureChat(splits))
        with patch("skillopt.model.openai_compatible_backend.chat_optimizer", side_effect=optimizer_fixture):
            summary = train_official(project, splits, SEED_TEXT, args.output, settings)
    history = json.loads((args.output / "history.json").read_text(encoding="utf-8"))
    if not (summary["total_steps"] == 4 and summary["total_accepts"] == 1
            and summary["total_rejects"] == 3 and summary["test_hard"] == 1
            and [step["edit_budget"] for step in history] == [4, 2, 1, 1]):
        raise RuntimeError("The upstream fixture did not exercise the expected updates.")
    if args.longitudinal:
        for artifact in ("slow_update/epoch_02/slow_result.json",
                         "meta_skill/epoch_02/meta_skill_result.json"):
            if not (args.output / artifact).is_file():
                raise RuntimeError(f"The upstream fixture did not generate {artifact}.")


if __name__ == "__main__":
    main()
