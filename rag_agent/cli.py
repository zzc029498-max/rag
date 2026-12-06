from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .core import Ollama, Retriever, answer, build_index
from .skills import add_commands, read_skill, run_command


def emit(value: dict, output: str | None = None):
    text = json.dumps(value, ensure_ascii=False, indent=2)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def evaluate(args, retriever, client):
    cases = [json.loads(line) for line in Path(args.cases).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise ValueError("The evaluation set must not be empty.")
    rows = []
    for case in cases:
        expected = set(case["expected_sources"])
        if not expected:
            raise ValueError("expected_sources must not be empty for retrieval evaluation; evaluate abstention separately with manual answer assessment.")
        start, calls = time.perf_counter(), client.calls
        if args.mode == "search":
            hits = retriever.search(case["question"], args.k, args.retrieval)
            result = {"sources": hits}
        else:
            result = answer(case["question"], retriever, client, mode=args.mode,
                            retrieval=args.retrieval, k=args.k, max_rounds=args.rounds)
            hits = result["sources"]
        retrieved = {h["source"] for h in hits}
        rows.append({"question": case["question"],
                     "source_recall": len(expected & retrieved) / len(expected),
                     "all_sources_found": expected <= retrieved,
                     "unique_sources": len(retrieved), "chunks_retrieved": len(hits),
                     "seconds": round(time.perf_counter() - start, 4),
                     "model_calls": client.calls - calls, "result": result})
    return {"mode": args.mode, "retrieval": args.retrieval, "k": args.k, "rounds": args.rounds,
            "cases": len(rows), "mean_source_recall": sum(r["source_recall"] for r in rows) / len(rows),
            "all_sources_rate": sum(r["all_sources_found"] for r in rows) / len(rows),
            "note": "search measures top-k document recall; agent measures cumulative evidence recall across rounds with a different budget. This is not answer accuracy.",
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG for course materials: indexing, retrieval, questions, and evaluation")
    parser.add_argument("--db", default="data/index.sqlite3")
    parser.add_argument("--base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Replace the entire index in the current database")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument("--chunk-size", type=int, default=800)
    ingest.add_argument("--overlap", type=int, default=120)
    ingest.add_argument("--embedding-model", default="")
    for name in ("search", "ask", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--retrieval", choices=["bm25", "dense", "hybrid"], default="bm25")
        command.add_argument("--k", type=int, default=5)
        command.add_argument("--output")
        if name != "evaluate":
            command.add_argument("question")
        if name != "search":
            command.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", ""))
            command.add_argument("--rounds", type=int, default=3)
            command.add_argument("--mode", choices=["search", "baseline", "agent"] if name == "evaluate"
                                 else ["extract", "baseline", "agent"], default="search" if name == "evaluate" else "agent")
        if name == "evaluate":
            command.add_argument("--cases", default="evaluation/questions.jsonl")
        if name == "ask":
            command.add_argument("--skill", type=Path)
            command.add_argument("--query-budget", type=int)
    add_commands(sub)
    args = parser.parse_args()
    try:
        client = Ollama(getattr(args, "model", None) or os.environ.get("OLLAMA_MODEL", ""), args.base_url)
        if args.command == "ingest":
            result = build_index(args.folder, Path(args.db), size=args.chunk_size, overlap=args.overlap,
                                 client=client, embedding_model=args.embedding_model)
        else:
            if not 1 <= args.k <= 20 or not 1 <= getattr(args, "rounds", 1) <= 5:
                raise ValueError("k must be 1–20 and rounds must be 1–5.")
            retriever = Retriever(Path(args.db), client)
            if args.command == "search":
                result = {"sources": retriever.search(args.question, args.k, args.retrieval)}
            elif args.command == "ask":
                if args.skill and args.mode != "agent":
                    raise ValueError("--skill requires --mode agent.")
                result = answer(args.question, retriever, client, mode=args.mode,
                                retrieval=args.retrieval, k=args.k, max_rounds=args.rounds,
                                review_skill=read_skill(args.skill) if args.skill else "",
                                query_budget=args.query_budget)
            elif args.command.startswith("skill-"):
                result = run_command(args, retriever, client)
            else:
                result = evaluate(args, retriever, client)
        emit(result, getattr(args, "output", None))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
