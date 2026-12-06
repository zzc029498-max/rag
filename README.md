# EvidenceRAG

A local document assistant that searches for missing evidence before answering, with a reproducible [SkillOpt](https://github.com/microsoft/SkillOpt) training and transfer workflow.

- **Retrieval** · BM25, dense vectors, or hybrid RRF over PDF, Markdown, and text.
- **Answers** · Single-pass baseline or multi-round search with numbered citations and a query trace.
- **Skills** · Train retrieval strategies as Markdown, test them on another project, and publish versions that improve validation.

Independent prototype inspired by CMU 11-768. See the [project proposal](PROJECT_PROPOSAL.md) and [references](REFERENCES.md).

## Quick start

Python 3.10+. Keyword retrieval and the transfer demo run without an API key or third-party packages.

```bash
python3 -m rag_agent ingest examples/docs
python3 -m rag_agent search "How do BM25 and vector retrieval differ?" --k 2
python3 -m rag_agent ask "How should citations be evaluated?" --mode extract
python3 -m rag_agent.transfer_demo
```

The transfer demo uses real BM25 with scripted model responses. At the same two-query budget, Atlas Docs uses a skill learned by EvidenceRAG to find a missing download-permissions passage.

### Ask with a model

Start Ollama and set `OLLAMA_MODEL` to an installed chat model. Set `OLLAMA_BASE_URL` if it runs on a different address.

```bash
python3 -m rag_agent ask "How does multi-round RAG find missing evidence?" \
  --mode agent --k 1 --rounds 2 --query-budget 2
```

| Mode | Behavior |
| --- | --- |
| `extract` | Shows retrieved passages |
| `baseline` | Retrieves once and generates an answer |
| `agent` | Checks for gaps, searches again within budget, and answers or abstains |

Responses include `answer`, `sources`, and `trace`. Citation checks validate format and source IDs. Semantic support requires separate evaluation.

### Index your files

```bash
python3 -m rag_agent --db data/course.db ingest /path/to/documents
python3 -m rag_agent --db data/course.db search "Your question" --k 2
```

Ingest replaces the specified SQLite index. Enable PDF support with `pip install -e '.[pdf]'`. For vector search, ingest with `--embedding-model <installed-ollama-model>`, then use `--retrieval dense` or `--retrieval hybrid`. Scanned PDFs require OCR before ingestion.

## Train and transfer skills

### Official SkillOpt

Install the pinned upstream trainer. For Gemini, set `GEMINI_API_KEY` in the environment or in the Git-ignored project `.env`. Gemini handles both the target and optimizer roles in this example.

```bash
python3 -m pip install 'skillopt @ git+https://github.com/microsoft/SkillOpt.git@1729976294d07511131d391063da5fce22353d60'
python3 -m rag_agent --db data/course.db ingest examples/docs
python3 -m rag_agent.official_skillopt \
  --provider gemini --target-model gemini-3.1-flash-lite \
  --db data/course.db --output runs/course-gemini \
  --train examples/official_skillopt/train.jsonl \
  --val examples/official_skillopt/val.jsonl \
  --test examples/official_skillopt/test.jsonl \
  --epochs 2 --batch-size 2 --minibatch-size 2 \
  --publish-library data/skills
```

For local training, use `--provider ollama --target-model <model>`. An independent optimizer can be configured with `--optimizer-model` and `--optimizer-url`. Use a new output directory for each run.

| Option | Effect |
| --- | --- |
| `--gate coverage-tiebreak` | Uses evidence coverage to break ties in complete passes |
| `--replay-slots 1` | Reuses a batch slot for a previously failed training task |
| `--scheduler constant` | Keeps the edit budget fixed instead of using cosine decay |
| `--slow-update` / `--meta-skill` | Enables upstream epoch-level consolidation or optimizer memory |

`best_skill.md` is the deployable strategy. `history.json` records edits and gate decisions. `summary.json` includes test scores, actual calls, replayed tasks, and reused results. Byte-identical skills share held-out results within a run. Publishing requires a lift in the primary validation score.

### Pick a skill for another project

```bash
python3 -m rag_agent --db data/atlas.db ingest examples/transfer/product
python3 -m rag_agent --db data/atlas.db skill-select --project Atlas \
  --validation examples/transfer/product-validation.jsonl \
  --test examples/transfer/product-test.jsonl
```

With Ollama configured, `skill-select` tries compatible library entries against the new project's baseline. If a candidate wins, load the returned `skill_file` with `ask --skill PATH --query-budget 2`. To adapt it, use `skill-learn --seed PATH` for the lightweight trainer or `--seed-skill PATH` with the official trainer.

Skill evaluation uses JSONL cases with `id`, `question`, and `required_evidence`. Each evidence entry names a `source` and an exact `text` snippet. An empty evidence list marks an abstention case. A complete pass on an answerable case requires all labeled passages and a structurally valid cited answer.

## What the experiments show

| Experiment | Observation |
| --- | --- |
| Identical-skill test reuse | Replaying recorded Gemini responses removed a false 1/2 → 2/2 gain and cut test-stage model calls from **8 to 4**. |
| Qwen2.5 3B edit schedules | Fixed and cosine schedules accepted **0 of 4** edits each in the live comparison. |
| Budget-aware retrieval | On two diagnostic test cases, explicit query limits improved **0/2 → 1/2**. A hand-written gap-first skill reached **2/2**. |
| Failure replay | The scripted control improved **0/2 → 2/2** at the same query count. In the Gemini pilot, both arms kept the seed. |
| Coverage tiebreaker | The scripted two-edit case reached **2/2** by retaining an intermediate edit. |

These are small integration and diagnostic experiments. Test reuse demonstrates an evaluation cost and reporting improvement. Accuracy claims require more independent tasks and repeated paired runs.

### Verify locally

```bash
python3 -m unittest discover -s tests -q
python3 -m rag_agent evaluate --mode search --k 1
python3 -m examples.official_skillopt_smoke --output runs/smoke
python3 -m examples.official_skillopt_smoke --coverage-ablation --output runs/coverage
python3 -m examples.official_skillopt_smoke --replay-ablation --output runs/replay
python3 -m examples.official_skillopt_smoke --test-reuse-ablation --output runs/test-reuse
```

The smoke commands use the real upstream trainer with scripted model responses. The retrieval evaluator reports document-level recall and run costs. Match retrieval budgets when comparing single-pass and multi-round runs.

### Code map

- [Retrieval and agent loop](rag_agent/core.py)
- [Official SkillOpt adapter](rag_agent/official_skillopt.py)
- [Skill library and transfer engine](skill_transfer/engine.py)
- [Fixtures and pilot cases](examples/official_skillopt)

Research behind the experiments · [GEPA](https://arxiv.org/abs/2507.19457) · [AtomSearch](https://arxiv.org/abs/2610.19951) · [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952)
