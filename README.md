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
