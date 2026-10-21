# RAG evaluation (original demo material, not official CMU lecture notes)

Retrieval evaluation can measure Recall@k to determine whether relevant documents appear in the top k results.
For cross-document questions, complete evidence coverage measures whether all required documents were retrieved together.
Answer evaluation must check correctness, faithfulness, and whether citations support their associated claims.
An existing citation id only points to a retrieved chunk; it does not mean that the chunk supports the claim.
Hallucination evaluation should include questions with no answer in the documents to measure correct abstention.
Comparisons of standard RAG and Agentic RAG should report retrieval budgets, model calls, and elapsed time.
Recall under different retrieval budgets cannot directly establish an algorithmic advantage at equal cost.
