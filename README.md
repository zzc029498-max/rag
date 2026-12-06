# EvidenceRAG: a course-material assistant that retrieves missing evidence

An independent project prototype for exploring agent harnesses, tool use, and evaluation in the context of CMU 11-768.
This is not an official CMU assignment solution or an approved course project topic.

The assistant indexes local PDF / Markdown / TXT files, retrieves evidence, and asks a model to identify evidence gaps.
It rewrites or splits queries when necessary, retrieves additional evidence, and answers with numbered sources. A single-round RAG baseline is also available.

## Quick start: no API key or dependencies required

Requires Python 3.10+. Run from the project root:

```bash
python3 -m rag_agent ingest examples/docs
python3 -m rag_agent search "How do BM25 and vector retrieval differ?" --k 2
python3 -m rag_agent ask "How should citation correctness be evaluated?" --mode extract
python3 -m rag_agent evaluate --k 1 --output runs/retrieval-k1.json
python3 -m unittest discover -s tests -v
```

`extract` shows source text without generating an answer. Generation and autonomous follow-up retrieval require the model configuration below.
The examples contain three original short documents and six original retrieval questions, rather than downloaded CMU lecture notes or a formal benchmark.

## Connect a local model to enable the full agent

Install and start [Ollama](https://docs.ollama.com/), then download a chat model that supports JSON output.
Use `ollama list` to find the installed model name, then set the environment variables:

```bash
export OLLAMA_MODEL='your-installed-chat-model'
export OLLAMA_BASE_URL='http://localhost:11434'

python3 -m rag_agent ask "How can standard RAG use multi-round retrieval and evaluate evidence coverage?" \
  --mode agent --k 2 --rounds 3 --output runs/agent-answer.json

python3 -m rag_agent ask "How can standard RAG use multi-round retrieval and evaluate evidence coverage?" \
  --mode baseline --k 2 --output runs/baseline-answer.json
```

You can also specify the model with `--model`. The implementation uses Ollama's native HTTP API;
adapters for other cloud model providers are not implemented. The chat model should reliably produce English and JSON.
The program does not automatically download large models.

## Import your own documents and enable vector retrieval

The indexer recursively reads UTF-8 TXT, Markdown, and PDFs with extractable text.
Each ingest **replaces the entire index in the specified database**; extraction or embedding failures preserve existing contents.
Use a separate `--db` for each collection. PDFs retain page numbers; text files use page 1, and `start` is a character offset.

```bash
# PDF support is the only optional Python dependency; a virtual environment is recommended.
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[pdf]'

# Keyword index
python3 -m rag_agent --db data/my-course.sqlite3 ingest /path/to/your/documents
python3 -m rag_agent --db data/my-course.sqlite3 search "Your question"

# Download an embedding model in Ollama first, then supply its installed name.
python3 -m rag_agent --db data/hybrid.sqlite3 ingest /path/to/your/documents \
  --embedding-model 'your-installed-embedding-model'
python3 -m rag_agent --db data/hybrid.sqlite3 ask "Your question" --retrieval hybrid
```

Scanned documents without extractable text require OCR first. The index is stored in SQLite; vector retrieval computes cosine similarity locally for each vector.
This suits course prototypes and small collections rather than large-scale vector databases. The embedding model name is stored with the index and reused for queries.
Rebuild the index if model weights change under the same name.

## How it works

```mermaid
flowchart LR
    D[PDF / MD / TXT] --> C[Chunking and source tracking]
    C --> I[SQLite: text and optional vectors]
    Q[User question] --> R[BM25 / vector / RRF hybrid retrieval]
    I --> R
    R --> E[Model reviews evidence]
    E -->|Insufficient and rounds remain| W[Rewrite or split queries]
    W --> R
    E -->|Sufficient or budget reached| A[Answer from evidence or abstain]
    A --> V[Check citation ids and output format]
```

- Chinese uses character unigrams and bigrams; English uses words. BM25 requires no tokenizer downloads.
- The agent proposes up to three follow-up queries per round, removes duplicates, and allows at most five rounds.
- The baseline performs one retrieval and one generation; the agent adds evidence review and follow-up retrieval.
- Output includes `answer`, `sources`, and `trace`. Sources contain filenames, page numbers, character offsets, and chunk ids.
- `[1]` in `answer` corresponds to `sources[0]`, and so on.
- Generated answers are rejected if the model abstains, evidence is absent, or citations are missing or invalid.
- **Citation validation checks only structure and ids; it does not establish semantic support or factual correctness.**
- Documents are marked as data in prompts. The model can propose search queries and answers; it has no shell or arbitrary tool execution access.

## Course experiments

Research question: **Does follow-up retrieval driven by evidence gaps improve cross-document answers over single-round RAG, and at what additional model call cost?**

```bash
# Retrieval baseline without a model
python3 -m rag_agent evaluate --mode search --k 1 --output runs/search.json

# Run after configuring a chat model; vector indexes can also use --retrieval hybrid.
python3 -m rag_agent evaluate --mode baseline --k 2 --output runs/baseline.json
python3 -m rag_agent evaluate --mode agent --k 2 --rounds 3 --output runs/agent.json
```

Evaluation reports document-level evidence recall, complete evidence coverage, retrieved chunks, model calls, and elapsed time.
Single-round evaluation uses the top k chunks; agent evaluation uses cumulative evidence, so budgets differ.
Include a larger-k single-round baseline and plot recall against model calls or elapsed time to distinguish budget increases from algorithmic improvements.
Automatic evaluation does not currently measure answer correctness, semantic citation precision, abstention accuracy, tokens, or monetary cost.

For a formal project, expand to at least several dozen real questions not used for debugging, covering single-document, cross-document, synonymous wording, and unanswerable cases.
Separate development and test sets, record model and document versions and chunking parameters, and manually label unanswerable cases and generation quality.
See [PROJECT_PROPOSAL.md](PROJECT_PROPOSAL.md) for the proposal and experiment suggestions.

## Files

| File | Contents |
| --- | --- |
| `rag_agent/core.py` | Chunking, indexing, BM25, vector fusion, model calls, and agent loop |
| `rag_agent/cli.py` | Command-line interface and evaluation |
| `tests/test_rag.py` | Retrieval, index updates, follow-up retrieval, citations, and budget tests |
| `evaluation/questions.jsonl` | Small retrieval demonstration set |
| `REFERENCES.md` | References and scope of inspiration |

## Validation and limitations

The 13 offline tests cover retrieval, index replacement, agent control flow, citation checks, and PDF text extraction with page tracking.
The English BM25 demo results for six questions at k=1 are recorded in `runs/retrieval-k1.json`.
This demonstration set is too small to support research conclusions.
Generation and embedding tests use controlled substitutes; real-model end-to-end validation has not yet been completed because Ollama was unavailable locally during initial validation.
PDF reading requires the optional dependency. OCR, table structure recovery, and image understanding are not supported.

## Cross-project skill transfer

Run the offline demo from the checkout:

```bash
python3 -m rag_agent.transfer_demo
python3 -m rag_agent.transfer_demo --json
```

EvidenceRAG publishes a cross-document retrieval strategy after a validation pass.
Atlas Docs discovers that strategy in the shared library, passes its own selection
case, then uses it on a separate download-permissions question. Both strategies
get two queries on the held-out case. The transferred strategy finds the missing
permissions passage. The demo uses real BM25 with scripted chat and optimizer
responses, so it demonstrates the integration rather than measuring model quality.

To use Ollama, set `OLLAMA_MODEL` to an installed chat model, then run:

```bash
python3 -m rag_agent --db data/course.db ingest examples/docs
python3 -m rag_agent --db data/atlas.db ingest examples/transfer/product

python3 -m rag_agent --db data/course.db skill-learn --project EvidenceRAG \
  --train examples/transfer/course-train.jsonl \
  --validation examples/transfer/course-validation.jsonl

python3 -m rag_agent --db data/atlas.db skill-select --project Atlas \
  --validation examples/transfer/product-validation.jsonl \
  --test examples/transfer/product-test.jsonl
```

`skill-learn` uses a local implementation of the SkillOpt-style loop with a
bounded text edit per step and a strict held-out improvement gate. The default
skill library is `data/skills`. Use `--library` to share a different directory.
If learning improves validation, the report gives a `published` path to a JSON
record containing the Markdown skill and its lineage. Atlas can pass that path to
`skill-learn --seed` with its own separate training and validation cases to adapt
the skill, or use the winning `skill_file` from `skill-select` with
`ask --skill PATH --k 1 --rounds 2 --query-budget 2`. Markdown files also work
with `ask --skill`. If no candidate beats the baseline, selection keeps the
default policy. Use `--optimizer-model` for a separate Ollama optimizer model.

The reusable `skill_transfer.engine` only needs a project task type, its
capabilities, and two callbacks: run a task with a skill, and score its result
from 0 to 1. EvidenceRAG's JSONL cases use an `id`, a `question`, and
`required_evidence` entries with `source` and an exact `text` snippet from a
single chunk. An empty evidence list marks an abstention case. Answerable cases
pass when all required snippets are retrieved and the answer passes the existing
structural citation checks. Semantic answer quality needs separate assessment.
Selection reports per-case traces and actual query and model-call counts.

## Reproduce the official Microsoft SkillOpt training loop

This optional integration calls Microsoft's `ReflACTTrainer` directly. EvidenceRAG
supplies retrieval rollouts, traces and scores. The upstream trainer runs
minibatch reflection, patch aggregation and selection, edit-budget scheduling,
validation gating and the final held-out evaluation.

Install the pinned upstream revision into a Python 3.10+ environment.

```bash
python3 -m pip install 'skillopt @ git+https://github.com/microsoft/SkillOpt.git@1729976294d07511131d391063da5fce22353d60'
python3 -m examples.official_skillopt_smoke --output runs/official-smoke
python3 -m examples.official_skillopt_smoke --longitudinal --output runs/official-longitudinal
```

The smoke runs exercise the real upstream trainer with scripted model responses.
The second smoke run also exercises the epoch-level slow update and optimizer
memory. Output directories must be new for each run.

For a real-model run, use an installed Ollama model for EvidenceRAG and point the
upstream optimizer at an OpenAI-compatible chat endpoint. This example uses the
same Ollama service for both roles.

```bash
export OLLAMA_MODEL='your-installed-chat-model'
export OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL=http://localhost:11434/v1
export OPTIMIZER_OPENAI_COMPATIBLE_API_KEY=ollama
export OPTIMIZER_OPENAI_COMPATIBLE_TEMPERATURE=0

python3 -m rag_agent --db data/course.db ingest examples/docs

python3 -m rag_agent.official_skillopt \
  --db data/course.db --output runs/official-course \
  --train examples/official_skillopt/train.jsonl \
  --val examples/official_skillopt/val.jsonl \
  --test examples/official_skillopt/test.jsonl \
  --optimizer-model "$OLLAMA_MODEL" --epochs 2 --batch-size 2 --minibatch-size 2 \
  --publish-library data/skills
```

Inspect `history.json` for the edit budget and gate decision at each step,
`summary.json` for seed/best validation and held-out scores, optimizer token usage,
and RAG rollout costs by phase. Load `best_skill.md` through `ask --skill`.
Per-case traces contain query and model-call counts.
With `--publish-library`, the winning skill enters the shared library only when
it strictly improves validation, and can then be tried on another project via
`skill-select`.

To isolate edit scheduling, repeat the real-model run with a fresh output directory
and `--scheduler constant`. To isolate edit batching, vary `--minibatch-size`
while holding `--batch-size` fixed. To try the paper's longer-horizon updates,
enable `--slow-update` or `--meta-skill` one at a time. Compare held-out scores
and model calls with the same model, seed, index and retrieval budget. The bundled
four training, two validation and two test items are a smoke suite. Use a larger
independent set and multiple seeds to estimate which options improve your tasks.

### Observed local run

Both roles used Qwen2.5 3B Instruct Q4_K_M in Ollama 0.40.21 with an 8,192-token
context, optimizer temperature zero and a 1,000-token optimizer output cap.
Both runs used seed 42, two epochs, two trajectories per batch and at most
two queries per task. The held-out score counts complete required evidence
and a structurally valid cited answer.

| Edit budget schedule | Budgets by step | Accepted | Seed → best on held-out | Optimizer calls |
| --- | --- | ---: | --- | ---: |
| Cosine | 4, 2, 1, 1 | 0 / 4 | 0 / 2 → 0 / 2 | 9 |
| Constant | 4, 4, 4, 4 | 0 / 4 | 0 / 2 → 0 / 2 | 8 |

In the validation traces, the planner frequently used its one follow-up query
on an already-covered subquestion. The validation gate retained the seed for
both runs. The benchmark size is suitable for checking the wiring and reading
individual traces. Effects from batching and epoch-level updates remain unmeasured
on real-model runs.
