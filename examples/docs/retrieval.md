# Retrieval methods (original demo material, not official CMU lecture notes)

BM25 is a keyword retrieval method that ranks text using term frequency, inverse document frequency, and document length normalization.
It works well for exact terms, course numbers, and function names, but lacks semantic matching.
Vector retrieval encodes text as embeddings and uses cosine similarity to find semantically related passages.
It can match synonymous expressions, but depends on the embedding model's language coverage and domain fit.
Hybrid retrieval can combine BM25 and vector retrieval rankings using Reciprocal Rank Fusion (RRF).
RRF sums 1/(constant + rank) across rankings without requiring comparable raw scores.
