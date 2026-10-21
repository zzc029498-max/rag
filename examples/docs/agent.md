# Multi-round evidence retrieval (original demo material, not official CMU lecture notes)

Standard RAG typically retrieves once, places document chunks in context, and generates an answer.
Agentic RAG can add an evidence review step to determine whether the documents cover the question.
When evidence is insufficient, the agent can split the question, rewrite queries, retrieve again, and combine evidence into an answer.
To control costs, set a maximum number of retrieval rounds, deduplicate queries, and record model calls and latency.
If evidence remains insufficient at the round limit, the assistant should abstain or explicitly identify missing information.
Retrieval traces should include query text, returned chunk ids, round numbers, and descriptions of evidence gaps.
