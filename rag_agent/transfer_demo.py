"""Run a two-project transfer demo with real BM25 and a scripted chat fixture."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from skill_transfer.engine import Library, Skill, evaluate, optimize, select

from .core import BUDGETED_REVIEW_PROMPT, Retriever, build_index
from .skills import CAPABILITIES, SEED_TEXT, TASK_TYPE, load_cases, project_adapter

EDIT = "List each unanswered subquestion and search for the policy or concept that answers it."
QUERIES = {
    "course-train": "citations support associated claims faithfulness",
    "course-validation": "answer evaluation faithfulness associated claims",
    "product-validation": "download link expiry exactly 24 hours",
    "product-test": "recipient access control access denied",
}


class ScriptedChat:
    """Return controlled planner decisions and quote retrieved text as a fixture answer."""

    calls = 0

    def __init__(self, cases):
        self.by_question = {case["question"]: case["id"] for case in cases}

    def chat(self, system, payload):
        self.calls += 1
        question = payload["question"]
        if system.startswith(BUDGETED_REVIEW_PROMPT):
            query = QUERIES[self.by_question[question]] if EDIT in system else question + " overview"
            return {"sufficient": False, "reason": "A second subquestion needs evidence.",
                    "queries": [query]}
        return {"abstain": False, "claims": [
            {"text": hit["text"], "citations": [hit["id"]]} for hit in payload["evidence"]
        ]}


def summarize(evaluation):
    return {"score": evaluation["score"], "tasks": [
        {"id": row["task"], "queries": [step["query"] for step in row["result"]["trace"]
                                        if step["step"] == "retrieve"],
         "sources": [source["source"] for source in row["result"]["sources"]],
         "missing_evidence": row["result"]["missing_evidence"]}
        for row in evaluation["rows"]
    ]}


def demo(root: Path, workdir: Path):
    dataset = root / "examples/transfer"
    train, validation, product, test = [
        load_cases(dataset / f"{name}.jsonl") for name in
        ("course-train", "course-validation", "product-validation", "product-test")
    ]
    chat = ScriptedChat(train + validation + product + test)
    course_db, product_db = workdir / "course.db", workdir / "product.db"
    build_index(root / "examples/docs", course_db)
    build_index(dataset / "product", product_db)
    course = project_adapter("EvidenceRAG", Retriever(course_db), chat)
    atlas = project_adapter("Atlas Docs", Retriever(product_db), chat)
    library = Library(workdir / "skills")
    seed = Skill("default-review", TASK_TYPE, tuple(sorted(CAPABILITIES)), "builtin", SEED_TEXT)
    trained = optimize(course, library, seed, train, validation,
                       lambda _: {"old": SEED_TEXT, "new": EDIT}, steps=1)
    selected, report = select(atlas, library, product)
    if selected is None:
        raise RuntimeError("The scripted transfer fixture failed to select the learned skill.")
    candidate = next(row for row in report["candidates"] if row["id"] == selected.id)
    return {
        "mode": "scripted chat fixture with real BM25",
        "skill": {"origin": selected.project, "adopted_by": atlas.name,
                  "requires": selected.requires, "markdown": selected.markdown},
        "course_validation": {"seed": summarize(trained["seed_validation"]),
                              "learned": summarize(trained["best_validation"])},
        "product_selection": {"default": summarize(report["baseline"]),
                              "transferred": summarize(candidate)},
        "product_held_out": {"default": summarize(evaluate(atlas, test)),
                             "transferred": summarize(evaluate(atlas, test, selected.markdown))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Show the full per-task report.")
    args = parser.parse_args()
    with TemporaryDirectory() as workdir:
        report = demo(Path(__file__).resolve().parents[1], Path(workdir))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    print("EvidenceRAG → Atlas Docs | 真实 BM25，模型和优化器使用脚本")
    print("迁移技能  逐项找出未回答的子问题，查询对应政策或概念。")
    trial = report["product_held_out"]
    for label, key in (("默认策略", "default"), ("迁移技能", "transferred")):
        task = trial[key]["tasks"][0]
        print(f"{label}  {len(task['queries'])} 次查询 | {', '.join(task['sources'])}"
              f" | 缺 {len(task['missing_evidence'])} 段必需证据")
    print("目标项目的独立测试题  非所有者能否下载导出文件？")
    for passage in trial["default"]["tasks"][0]["missing_evidence"]:
        if passage not in trial["transferred"]["tasks"][0]["missing_evidence"]:
            print(f"技能补到的原文  {passage['text']}")


if __name__ == "__main__":
    main()
