# EvidenceRAG: adaptive retrieval driven by evidence gaps

## Objective

Build a course-material assistant that answers questions across lecture notes, papers, and personal notes while returning traceable source passages.
Investigate whether model-based evidence review and targeted follow-up retrieval improve complete evidence coverage.
This is an independently proposed research question; it does not assume that an agent outperforms standard RAG.

## Existing prototype

- PDF / Markdown / TXT directory indexing, overlapping chunks, and file and page tracking.
- Chinese and English BM25; optional Ollama embeddings and RRF hybrid retrieval.
- Single-round RAG, multi-round evidence review and query rewriting, duplicate filtering, and round limits.
- Cited answers, structured logs, and abstention on invalid output formats.
- Retrieval evaluation scripts and offline tests.

## Experiments

Use the same document collection, chat model, embedding model, and chunking strategy to compare:

| Group | Retrieval method | Strategy |
| --- | --- | --- |
| A | BM25 | Single round |
| B | Hybrid | Single round |
| C | Hybrid | Evidence review and up to three rounds of follow-up retrieval |
| D | Hybrid | Single round with larger k as a budget control |

Ablations: `rounds=1/2/3` for C, BM25 versus hybrid, and different chunk sizes.
A future fixed query-rewriting baseline could distinguish the contribution of rewriting from adaptive review.

Prepare 60–100 questions with separate development and held-out test sets.
Label required documents, page numbers, key facts, reference answers, and answerability for each question.
Include cross-document questions, terminology paraphrases, similar but irrelevant passages, and unanswerable questions.

## Metrics

Currently implemented: document recall, complete document coverage, retrieval volume, model calls, and elapsed time.
Manual assessment: answer correctness, citation support for each claim, and abstention accuracy on unanswerable questions.
Measuring token cost requires collecting token statistics from model responses; this is not yet implemented.
The current six demo questions do not establish generalization performance.

## Risks and observations

The reviewer may mistake relevant but incomplete evidence for sufficient support, and query rewriting may drift from the original question.
Multi-round retrieval may improve results merely by increasing context length. Valid citation ids may still support incorrect claims.
Reports should show failure cases and compare results under equal or similar budgets.

## Suggested deliverables

Runnable code, a source inventory for real documents, an independent test set, full experiment configurations, comparison tables, and failure analysis.
Demonstrate a cross-document question by showing the evidence missed by the single-round baseline and how the agent retrieves it.
For a formal course submission, disclose external code references and AI-assisted development according to the course rules in effect.
