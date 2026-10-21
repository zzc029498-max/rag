# Reference implementations and sources

Accessed: 2026-10-21.

This project is independently implemented. It does not copy source code from the projects below or depend on LangChain/LlamaIndex.
It draws on public tutorials about RAG layers and agent workflows without reproducing their full functionality.

1. **LangChain — RAG From Scratch**
   - https://github.com/langchain-ai/rag-from-scratch
   - Inspiration: teaching indexing, retrieval, and generation as separate layers; query transformation and retrieval fusion examples offer further directions.
   - Project counterpart: separate `build_index`, `Retriever`, and `answer` components support individual ablation experiments.
2. **LlamaIndex — Understanding Agents**
   - https://github.com/run-llama/llama_index/blob/main/docs/src/content/docs/framework/understanding/agent/index.mdx
   - Inspiration: agent workflows combining model decisions and tool execution.
   - Project counterpart: the model determines evidence sufficiency and follow-up queries, while the retriever executes restricted operations.
3. **Ollama native API documentation**
   - Chat: https://docs.ollama.com/api/chat
   - Embedding: https://docs.ollama.com/api/embed
   - Used to check JSON output and non-streaming calls for `/api/chat`, and batch inputs and vector outputs for `/api/embed`.
4. **CMU 11-768 official Assignment 1**
   - https://github.com/cmu-agents/assignment-1/blob/main/ASSIGNMENT.md
   - Course connection: an agent harness that observes and acts. This project is an independently proposed RAG application rather than a replacement implementation of the assignment.

If source code from other repositories is reused in the future, check its license, retain required notices, and document the scope of reuse in the report.
