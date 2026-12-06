"""Run Microsoft's SkillOpt trainer against EvidenceRAG."""
from __future__ import annotations

import argparse
import json
import os
from itertools import combinations
from pathlib import Path
from uuid import uuid4

from skill_transfer.engine import Library, Skill
from skill_transfer.replay import FailureReplay

from .core import Ollama, Retriever
from .gemini import GEMINI_OPENAI_URL, GeminiChat, load_gemini_key
from .skills import SEED_TEXT, TASK_TYPE, check_disjoint, load_cases, project_adapter, read_skill

UPSTREAM_REVISION = "1729976294d07511131d391063da5fce22353d60"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_official(project, splits, seed_text, output, settings):
    from skillopt.datasets.base import SplitDataLoader
    from skillopt.engine.trainer import ReflACTTrainer
    from skillopt.envs.base import EnvAdapter
    from skillopt.envs.task_output import confined_task_output_dir, is_safe_task_id

    for tasks in splits.values():
        if not tasks or any(not is_safe_task_id(task["id"]) for task in tasks):
            raise ValueError("Each split needs cases with portable SkillOpt task IDs.")
    for first, second in combinations(splits.values(), 2):
        check_disjoint(first, second)

    class Adapter(EnvAdapter):
        def __init__(self):
            self.dataloader = SplitDataLoader(split_dir=str(output / "splits"), split_mode="split_dir")
            self.analyst_workers = settings["analyst_workers"]
            self.failure_only = False
            self.minibatch_size = settings["minibatch_size"]
            self.edit_budget = settings["edit_budget"]
            self.costs = {}
            self.replay = FailureReplay(settings.get("replay_slots", 0))
            self.training_batches = []
            self.test_results = {}
            self.test_reuse = []

        def setup(self, cfg):
            super().setup(cfg)
            self.dataloader.setup(cfg)

        def get_dataloader(self):
            return self.dataloader

        def build_env_from_batch(self, batch, **kwargs):
            return list(batch.payload)

        def build_train_env(self, batch_size, seed, **kwargs):
            return self.build_env_from_batch(self.dataloader.build_train_batch(batch_size, seed))

        def build_eval_env(self, env_num, split, seed, **kwargs):
            return self.build_env_from_batch(self.dataloader.build_eval_batch(env_num, split, seed))

        def get_task_types(self):
            return [project.task_type]

        def rollout(self, env_manager, skill_content, out_dir, **kwargs):
            relative = Path(out_dir).resolve().relative_to(output)
            phase = relative.parts[0]
            training = phase == "steps" and relative.name == "rollout"
            if training:
                scheduled = [task["id"] for task in env_manager]
                env_manager, replayed = self.replay.select(env_manager)
                self.training_batches.append({
                    "stage": str(relative), "scheduled": scheduled,
                    "executed": [task["id"] for task in env_manager], "replayed": replayed,
                })
            costs = self.costs.setdefault(phase, {"tasks": 0, "queries": 0, "model_calls": 0})
            reuse_tests = (settings.get("reuse_identical_test_runs", True)
                           and phase in {"test_eval_baseline", "test_eval", "test_eval_final"})
            rows = []
            for task in env_manager:
                key = (skill_content, task["id"])
                cached = self.test_results.get(key) if reuse_tests else None
                if cached is None:
                    result = project.run(task, skill_content)
                    costs["tasks"] += 1
                    costs["queries"] += result["queries"]
                    costs["model_calls"] += result["model_calls"]
                    if reuse_tests:
                        self.test_results[key] = (result, str(relative))
                else:
                    result, source = cached
                    self.test_reuse.append({
                        "task": task["id"], "source": source, "destination": str(relative),
                        "queries_reused": result["queries"],
                        "model_calls_reused": result["model_calls"],
                    })
                hard = project.score(task, result)
                required = task["required_evidence"]
                missing = result["missing_evidence"]
                soft = 1 - len(missing) / len(required) if required else hard
                if training and self.replay.slots:
                    self.replay.record(task, bool(hard), soft)
                source_by_id = {hit["id"]: hit["source"] for hit in result["sources"]}
                trajectory = []
                for step in result["trace"]:
                    if step["step"] == "retrieve":
                        sources = list(dict.fromkeys(source_by_id[hit] for hit in step["ids"]))
                        trajectory.append({"type": "tool_call", "cmd": step["query"],
                                           "obs": {"round": step["round"], "sources": sources,
                                                   "chunk_ids": step["ids"]}})
                    else:
                        trajectory.append({"role": "agent", "content": json.dumps(step, ensure_ascii=False)})
                path = Path(confined_task_output_dir(out_dir, task["id"]))
                path.mkdir(parents=True, exist_ok=True)
                write_json(path / "conversation.json", [
                    {"role": "user", "content": task["question"]},
                    *trajectory,
                    {"role": "agent", "content": result["answer"]},
                    {"role": "system", "content": json.dumps({
                        "hard": hard, "soft": soft, "missing_evidence": missing,
                        "status": result["status"],
                        "queries_executed": result["queries"],
                        "query_budget": settings.get("rag_query_budget"),
                    }, ensure_ascii=False)},
                ])
                write_json(path / "rag_result.json", result)
                fail_reason = ""
                if missing:
                    fail_reason = "Required passages were not retrieved"
                elif not hard:
                    fail_reason = f"Unexpected answer status: {result['status']}"
                rows.append({"id": task["id"], "task_type": project.task_type,
                             "task_description": task["question"], "hard": hard, "soft": soft,
                             "fail_reason": fail_reason,
                             "n_turns": result["model_calls"]})
            return rows

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, tasks in splits.items():
        folder = output / "splits" / name
        folder.mkdir(parents=True)
        write_json(folder / "cases.json", tasks)
    seed_path = output / "seed.md"
    seed_path.write_text(seed_text, encoding="utf-8")
    config = {
        "env": "evidencerag", "out_root": str(output), "skill_init": str(seed_path),
        "model_backend": "openai_compatible", "optimizer_backend": "openai_compatible",
        "target_backend": "openai_compatible", "accumulation": 1, "train_size": 0,
        "skill_update_mode": "patch", "lr_control_mode": "fixed", "use_gate": True,
        "eval_test": True, "sel_env_num": 0, "test_env_num": 0,
        **settings,
    }
    if config.get("gate_metric") == "mixed":
        # A one-case loss changes hard by 1/N. Give coverage less than that
        # margin even when every validation row changes from zero to one.
        config["gate_mixed_weight"] = 1 / (len(splits["val"]) + 2)
    adapter = Adapter()
    summary = ReflACTTrainer(config, adapter).train()
    summary["rag_rollout_costs"] = adapter.costs
    summary["training_batches"] = adapter.training_batches
    summary["test_reuse"] = adapter.test_reuse
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("train", "val", "test"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed-skill", type=Path)
    parser.add_argument("--publish-library", type=Path)
    parser.add_argument("--project", default="EvidenceRAG")
    parser.add_argument("--target-model")
    parser.add_argument("--provider", choices=("ollama", "gemini"), default="ollama")
    parser.add_argument("--gate", choices=("hard", "coverage-tiebreak"), default="hard")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--optimizer-model", default=os.environ.get("OPTIMIZER_OPENAI_COMPATIBLE_MODEL"))
    parser.add_argument("--optimizer-url", default=os.environ.get("OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL")
                        or os.environ.get("OPENAI_COMPATIBLE_BASE_URL"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=2)
    parser.add_argument("--replay-slots", type=int, default=0,
                        help="Maximum failed training tasks to replay per batch.")
    parser.add_argument("--edit-budget", type=int, default=4)
    parser.add_argument("--min-edit-budget", type=int, default=1)
    parser.add_argument("--scheduler", choices=("constant", "linear", "cosine"), default="cosine")
    parser.add_argument("--slow-update", action="store_true")
    parser.add_argument("--meta-skill", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-budget", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args(argv)
    if not args.target_model:
        args.target_model = ("gemini-3.1-flash-lite" if args.provider == "gemini"
                             else os.environ.get("OLLAMA_MODEL"))
    if not args.target_model:
        parser.error("Set --target-model or OLLAMA_MODEL to an installed Ollama model.")
    if not (1 <= args.min_edit_budget <= args.edit_budget and
            1 <= args.minibatch_size <= args.batch_size and args.epochs >= 1):
        parser.error("Use positive epochs, edit budgets and minibatches within their corresponding limits.")
    if not 0 <= args.replay_slots <= args.batch_size // 2:
        parser.error("--replay-slots must be between zero and half the training batch size.")
    if not (1 <= args.k <= 20 and 1 <= args.rounds <= 5 and args.query_budget >= 1):
        parser.error("Use k=1–20, rounds=1–5 and a positive query budget.")
    try:
        seed = read_skill(args.seed_skill) if args.seed_skill else SEED_TEXT
        splits = {name: load_cases(getattr(args, name)) for name in ("train", "val", "test")}
        optimizer_url = args.optimizer_url or args.ollama_url.rstrip("/") + "/v1"
        if args.provider == "gemini":
            key = load_gemini_key()
            client = GeminiChat(args.target_model, key)
            if not args.optimizer_url or args.optimizer_url.rstrip("/") == GEMINI_OPENAI_URL:
                # The official backend reads credentials from the environment.
                # Keep the key out of the config that it persists to disk.
                os.environ["OPTIMIZER_OPENAI_COMPATIBLE_API_KEY"] = key
                optimizer_url = GEMINI_OPENAI_URL
        else:
            client = Ollama(args.target_model, args.ollama_url)
        project = project_adapter(args.project, Retriever(args.db), client,
                                  rounds=args.rounds, k=args.k, budget=args.query_budget)
        settings = {"optimizer_model": args.optimizer_model or args.target_model,
                    "target_model": args.target_model,
                    "optimizer_openai_compatible_base_url": optimizer_url,
                    "rag_provider": args.provider,
                    "gate_metric": "mixed" if args.gate == "coverage-tiebreak" else "hard",
                    "analyst_workers": 1 if args.provider == "gemini" else 2,
                    "num_epochs": args.epochs, "batch_size": args.batch_size,
                    "minibatch_size": args.minibatch_size, "merge_batch_size": 8,
                    "replay_slots": args.replay_slots,
                    "edit_budget": args.edit_budget,
                    "min_edit_budget": args.min_edit_budget, "lr_scheduler": args.scheduler,
                    "seed": args.seed, "use_slow_update": args.slow_update,
                    "slow_update_gate_with_selection": True, "use_meta_skill": args.meta_skill,
                    "upstream_revision": UPSTREAM_REVISION,
                    "rag_query_budget": args.query_budget, "rag_rounds": args.rounds, "rag_k": args.k}
        summary = train_official(project, splits, seed, args.output, settings)
        before, after = summary["baseline_selection_hard"], summary["best_selection_hard"]
        if args.publish_library:
            if before is not None and after > before:
                markdown = (args.output / "best_skill.md").read_text(encoding="utf-8")
                parent = args.seed_skill.stem if args.seed_skill else "default-review"
                record = Skill(uuid4().hex, TASK_TYPE, ("evidence-review",), args.project,
                               markdown, parent, after - before)
                print(f"Published {Library(args.publish_library).publish(record)}")
            else:
                print("Skill library kept its current versions because validation did not improve.")
    except ModuleNotFoundError as exc:
        if exc.name != "skillopt":
            raise
        parser.exit(1, "Install the pinned official SkillOpt dependency first. See README.md.\n")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
