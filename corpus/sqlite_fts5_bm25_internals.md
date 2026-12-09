# SQLite FTS5 and Okapi BM25 Internals

## Full-Text Search Architecture

SQLite FTS5 is a virtual table module that maintains an inverted index mapping normalized terms to posting lists of document IDs, column indices, and token offsets. Because the inverted index lives inside the same single-file ACID SQLite database as relational metadata, applications achieve transactional consistency between chunk storage and full-text search without operating a separate search cluster.

## Tokenizers

FTS5 ships with built-in tokenizers that control how raw text is segmented and normalized into index terms:

- **`unicode61`** (default): Splits on Unicode 6.1 separators, performs case folding, and removes diacritics by default.
- **`porter`**: Wraps `unicode61` with the Porter stemming algorithm so morphological variants (e.g., "indexed", "indexing", "indexes") collapse to the same stem ("index"), improving lexical recall.
- **`trigram`**: Indexes 3-character substrings to accelerate arbitrary substring `LIKE` and `GLOB` queries, at the cost of a larger index footprint.

## Okapi BM25 Scoring in SQLite

FTS5 provides a built-in auxiliary function `bm25(table_name)` that computes Okapi BM25 relevance scores for matching rows. BM25 balances three factors: term frequency saturation (controlled by parameter `k1`, typically 1.2), inverse document frequency (IDF, rewarding rare discriminative terms), and document length normalization (controlled by parameter `b`, typically 0.75).

A crucial implementation detail in SQLite FTS5 is the **sign convention**: `bm25()` returns **negative numbers**, where more negative values indicate stronger relevance (for example, `-8.42` is a better match than `-1.15`). This allows queries to sort best matches first using standard ascending order (`ORDER BY bm25(chunks_fts) ASC` or `ORDER BY rank`). Applications combining BM25 with positive dense cosine scores must negate `bm25()` (e.g., `-bm25_val`) or normalize via Reciprocal Rank Fusion before blending.

## Query Syntax and Safety

FTS5 `MATCH` queries support boolean operators (`AND`, `OR`, `NOT`), quoted exact phrases (`"copy on write"`), prefix wildcards (`token*`), and column filters (`section:measure`). However, raw user input containing punctuation such as hyphens (`-`), colons (`:`), parentheses, or unmatched quotes can trigger `sqlite3.OperationalError: fts5: syntax error` or be misinterpreted as column filters or negation operators. Production wrappers sanitize user queries by extracting alphanumeric tokens and wrapping each token in double quotes before joining with `OR` or `AND`.
