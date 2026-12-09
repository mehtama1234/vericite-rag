# Retrieval, Provenance, and Evaluation Metrics for RAG Systems

## Hybrid Retrieval and Reciprocal Rank Fusion (RRF)

Lexical retrieval (BM25) excels at exact identifiers, error codes, RFC numbers, and rare acronyms, whereas dense vector retrieval captures paraphrases and conceptual similarity. Because BM25 scores (unbounded positive/negative floats) and cosine similarity scores (bounded in `[-1, 1]`) live on incompatible scales, directly summing raw scores is fragile.

**Reciprocal Rank Fusion (RRF)** merges ranked lists using only rank positions:

`RRF_score(d) = sum over r in rankers of 1 / (k + rank_r(d))`

where `k` is a smoothing constant typically set to `60` (Cormack, Clarke, and Buettcher, 2009). Setting `k = 60` dampens the impact of outlier top-1 rankings from any single retriever while rewarding documents that appear consistently near the top of both lexical and dense lists. A subsequent cross-feature reranker can refine the top RRF candidates using query-term coverage, exact phrase hits, and section-heading alignment.

## Retrieval Ranking Metrics

Evaluating retrieval quality requires a locked holdout benchmark with labeled relevant documents:

- **Recall@k**: The fraction of relevant documents for a query that appear within the top-`k` retrieved results. High Recall@k ensures the downstream generator receives the required evidence.
- **Mean Reciprocal Rank (MRR)**: The average of `1 / rank_first_relevant` across queries, measuring how high the first relevant passage is ranked.
- **Normalized Discounted Cumulative Gain (nDCG@k)**: Evaluates graded relevance across the top-`k` positions using a logarithmic position discount (`1 / log2(i + 1)`), normalized by the ideal DCG (`IDCG@k`).

## Span Provenance and Claim-Level Citation Verification

Document-level citations are too coarse for high-stakes engineering and compliance workflows. True **span provenance** records the exact character offsets `(doc_id, section, start_char, end_char)` and cryptographic SHA-256 hash of each indexed chunk so any cited claim can be deterministically audited back to the exact bytes of the source document.

A **claim-to-span verifier** splits generated responses into atomic claims, aligns each claim against retrieved spans via lexical overlap, entity/numeric verification, and semantic similarity, and computes **citation precision** (the proportion of cited claims that are genuinely supported by their referenced span).

## Calibrated Abstention and CI Eval Gates

When a query asks about facts absent from the corpus, a grounded RAG system must refuse to fabricate an answer and emit a calibrated abstention (e.g., `ABSTAINED: insufficient grounded evidence`). **Abstention accuracy** measures whether the system abstains on unanswerable queries while still answering answerable queries without excessive false refusals. Running the locked holdout suite as an automated **CI evaluation gate** that exits non-zero on metric regressions prevents silent quality degradation across chunking, indexing, or prompt changes.
