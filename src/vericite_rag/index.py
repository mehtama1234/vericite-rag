"""Hybrid retrieval index: SQLite FTS5 BM25 + dense cosine vectors + RRF + cross-feature reranker."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from vericite_rag.chunker import HeadingChunker, compute_sha256
from vericite_rag.embeddings import (
    LocalHybridEmbedder,
    OpenAIEmbedder,
    build_embedder,
    simple_stem,
    tokenize,
)
from vericite_rag.models import Chunk, RetrievedChunk

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]{2,80})"')


def sanitize_fts5_query(query: str) -> str:
    """Convert raw user query text into a safe SQLite FTS5 MATCH expression."""
    phrases = [m.group(1).strip() for m in _QUOTED_PHRASE_RE.finditer(query)]
    tokens = tokenize(query, drop_stopwords=True)
    if not tokens:
        tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query) if len(t) > 1]

    terms: list[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        clean_words = _FTS_TOKEN_RE.findall(phrase)
        if clean_words:
            expr = '"' + " ".join(clean_words) + '"'
            if expr not in seen:
                terms.append(expr)
                seen.add(expr)

    for tok in tokens:
        # Split hyphen/dot identifiers into safe FTS5 tokens so e.g. "if-none-match" or "1.3" work
        parts = _FTS_TOKEN_RE.findall(tok)
        if len(parts) > 1:
            phrase_expr = '"' + " ".join(parts) + '"'
            if phrase_expr not in seen:
                terms.append(phrase_expr)
                seen.add(phrase_expr)
        for part in parts:
            if len(part) >= 2:
                qpart = f'"{part}"'
                if qpart not in seen:
                    terms.append(qpart)
                    seen.add(qpart)

    return " OR ".join(terms[:24])


class HybridIndex:
    """Persistent SQLite-backed Hybrid RAG index with FTS5 BM25, dense vectors, RRF, and reranking."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        embedder_provider: str = "local",
        max_chars: int = 800,
        overlap_chars: int = 120,
    ) -> None:
        self.db_path = str(db_path)
        self.embedder_provider = embedder_provider
        self.chunker = HeadingChunker(max_chars=max_chars, overlap_chars=overlap_chars)
        self.embedder: LocalHybridEmbedder | OpenAIEmbedder = build_embedder(embedder_provider)

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

        # In-memory vector cache synced with SQLite for fast numpy dot-product search
        self._chunk_ids: list[str] = []
        self._chunks_by_id: dict[str, Chunk] = {}
        self._matrix: np.ndarray | None = None
        self._load_state_from_db()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                content TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                section TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                text TEXT NOT NULL,
                vector_blob BLOB,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                doc_id UNINDEXED,
                title,
                section,
                text,
                tokenize = 'porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def _load_state_from_db(self) -> None:
        row = self.conn.execute(
            "SELECT value FROM index_meta WHERE key = 'embedder_state'"
        ).fetchone()
        if row is not None:
            state = json.loads(row["value"])
            if state.get("type") == "local":
                self.embedder = LocalHybridEmbedder.from_state(state)
            elif state.get("type") == "openai" and self.embedder_provider == "openai":
                self.embedder = OpenAIEmbedder.from_state(state)

        rows = self.conn.execute(
            "SELECT chunk_id, doc_id, title, section, start_char, end_char, sha256, text, vector_blob "
            "FROM chunks ORDER BY doc_id, start_char"
        ).fetchall()

        self._chunk_ids = []
        self._chunks_by_id = {}
        vectors: list[np.ndarray] = []
        for r in rows:
            chunk = Chunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                title=r["title"],
                section=r["section"],
                start_char=int(r["start_char"]),
                end_char=int(r["end_char"]),
                sha256=r["sha256"],
                text=r["text"],
            )
            self._chunk_ids.append(chunk.chunk_id)
            self._chunks_by_id[chunk.chunk_id] = chunk
            if r["vector_blob"] is not None:
                vec = np.frombuffer(r["vector_blob"], dtype=np.float32).copy()
                vectors.append(vec)

        if vectors and len(vectors) == len(self._chunk_ids):
            self._matrix = np.vstack(vectors).astype(np.float32)
        else:
            self._matrix = None

    def _save_embedder_and_vectors(self) -> None:
        rows = self.conn.execute(
            "SELECT chunk_id, doc_id, title, section, start_char, end_char, sha256, text "
            "FROM chunks ORDER BY doc_id, start_char"
        ).fetchall()

        if not rows:
            self._chunk_ids = []
            self._chunks_by_id = {}
            self._matrix = None
            return

        texts = [f"{r['title']}\n{r['section']}\n{r['text']}" for r in rows]
        self.embedder.fit(texts)
        mat = self.embedder.embed_documents(texts)

        cur = self.conn.cursor()
        for idx, r in enumerate(rows):
            cur.execute(
                "UPDATE chunks SET vector_blob = ? WHERE chunk_id = ?",
                (mat[idx].astype(np.float32).tobytes(), r["chunk_id"]),
            )

        cur.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('embedder_state', ?)",
            (json.dumps(self.embedder.to_state()),),
        )
        self.conn.commit()
        self._load_state_from_db()

    def stats(self) -> dict[str, Any]:
        doc_count = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_count = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        fts_count = int(self.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
        return {
            "documents": doc_count,
            "chunks": chunk_count,
            "fts5_ready": fts_count == chunk_count,
            "embedder": self.embedder.name,
            "db_path": self.db_path,
        }

    def get_document_content(self, doc_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT content FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return str(row["content"]) if row is not None else None

    def ingest_document(
        self,
        doc_id: str,
        content: str,
        title: str | None = None,
        rebuild_vectors: bool = True,
    ) -> tuple[str, list[Chunk], str]:
        """Chunk and index a single document into SQLite + FTS5 + dense vector store."""
        resolved_title = title or self.chunker.extract_title(content, fallback=doc_id)
        doc_sha = compute_sha256(content)
        chunks = self.chunker.chunk_document(doc_id=doc_id, content=content, title=resolved_title)
        now = datetime.now(timezone.utc).isoformat()

        cur = self.conn.cursor()
        # Remove prior version if re-ingesting same doc_id
        cur.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        cur.execute(
            "INSERT OR REPLACE INTO documents (doc_id, title, sha256, content, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (doc_id, resolved_title, doc_sha, content, now),
        )

        for chunk in chunks:
            cur.execute(
                "INSERT INTO chunks (chunk_id, doc_id, title, section, start_char, end_char, sha256, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.title,
                    chunk.section,
                    chunk.start_char,
                    chunk.end_char,
                    chunk.sha256,
                    chunk.text,
                ),
            )
            cur.execute(
                "INSERT INTO chunks_fts (chunk_id, doc_id, title, section, text) VALUES (?, ?, ?, ?, ?)",
                (chunk.chunk_id, chunk.doc_id, chunk.title, chunk.section, chunk.text),
            )

        self.conn.commit()
        if rebuild_vectors:
            self._save_embedder_and_vectors()
        return resolved_title, chunks, doc_sha

    def ingest_directory(self, corpus_dir: str | Path) -> dict[str, int]:
        """Ingest all markdown/text files from a directory and fit dense vectors once."""
        root = Path(corpus_dir)
        files = sorted(
            p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        )
        total_chunks = 0
        for path in files:
            content = path.read_text(encoding="utf-8")
            _, chunks, _ = self.ingest_document(
                doc_id=path.stem,
                content=content,
                rebuild_vectors=False,
            )
            total_chunks += len(chunks)
        self._save_embedder_and_vectors()
        return {"documents": len(files), "chunks": total_chunks}

    def search_lexical(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        """Run SQLite FTS5 BM25 lexical search. Returns (chunk_id, positive_bm25_score)."""
        fts_expr = sanitize_fts5_query(query)
        if not fts_expr:
            return []
        try:
            rows = self.conn.execute(
                "SELECT chunk_id, bm25(chunks_fts, 1.5, 2.0, 1.0) AS raw_bm25 "
                "FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY raw_bm25 ASC LIMIT ?",
                (fts_expr, top_k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        # SQLite bm25() returns negative scores (more negative = better match)
        return [(str(r["chunk_id"]), max(0.0, -float(r["raw_bm25"]))) for r in rows]

    def search_dense(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        """Run dense cosine similarity search over L2-normalized chunk vectors."""
        if self._matrix is None or not self._chunk_ids:
            return []
        q_vec = self.embedder.embed_query(query)
        if q_vec.shape[0] != self._matrix.shape[1]:
            return []
        sims = self._matrix @ q_vec
        k = min(top_k, len(self._chunk_ids))
        top_indices = np.argpartition(-sims, k - 1)[:k]
        top_sorted = top_indices[np.argsort(-sims[top_indices])]
        return [(self._chunk_ids[int(i)], float(sims[int(i)])) for i in top_sorted]

    def _compute_cross_features(self, query: str, chunk: Chunk) -> tuple[float, float, float]:
        """Compute (query_coverage, phrase_bonus, heading_alignment) for cross-feature reranking."""
        q_tokens = tokenize(query, drop_stopwords=True)
        if not q_tokens:
            return 0.0, 0.0, 0.0

        q_stems = {simple_stem(t) for t in q_tokens}
        full_text = f"{chunk.title} {chunk.section} {chunk.text}"
        c_tokens = tokenize(full_text, drop_stopwords=True)
        c_stems = {simple_stem(t) for t in c_tokens}

        exact_hits = sum(1 for t in set(q_tokens) if t in set(c_tokens))
        stem_hits = len(q_stems & c_stems)
        coverage = min(1.0, (0.6 * stem_hits + 0.4 * exact_hits) / max(1, len(q_stems)))

        # Bigram / exact phrase match bonus
        q_lower = query.lower()
        c_lower = full_text.lower()
        phrase_hits = 0
        if len(q_tokens) >= 2:
            for i in range(len(q_tokens) - 1):
                bg = f"{q_tokens[i]} {q_tokens[i + 1]}"
                if bg in c_lower:
                    phrase_hits += 1
        phrase_bonus = min(1.0, phrase_hits / max(1, len(q_tokens) - 1))

        # Section & title heading alignment
        head_stems = {simple_stem(t) for t in tokenize(f"{chunk.title} {chunk.section}", drop_stopwords=True)}
        heading_align = len(q_stems & head_stems) / max(1, len(q_stems))

        # Exact quoted phrase boost if user quoted a phrase
        for m in _QUOTED_PHRASE_RE.finditer(q_lower):
            if m.group(1) in c_lower:
                phrase_bonus = min(1.0, phrase_bonus + 0.5)

        return coverage, phrase_bonus, heading_align

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[RetrievedChunk]:
        """Hybrid search: FTS5 BM25 + dense cosine -> Reciprocal Rank Fusion -> cross-feature reranker."""
        candidate_k = max(20, top_k * 4)
        lex_hits = self.search_lexical(query, top_k=candidate_k)
        dense_hits = self.search_dense(query, top_k=candidate_k)

        lex_map: dict[str, tuple[int, float]] = {
            cid: (rank + 1, score) for rank, (cid, score) in enumerate(lex_hits)
        }
        dense_map: dict[str, tuple[int, float]] = {
            cid: (rank + 1, score) for rank, (cid, score) in enumerate(dense_hits)
        }

        all_ids = set(lex_map) | set(dense_map)
        if not all_ids:
            return []

        max_bm25 = max((s for _, s in lex_hits), default=1.0) or 1.0
        max_rrf = 2.0 / (rrf_k + 1)

        scored: list[RetrievedChunk] = []
        for cid in all_ids:
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue

            l_rank, bm25 = lex_map.get(cid, (None, 0.0))
            d_rank, d_score = dense_map.get(cid, (None, 0.0))

            rrf = 0.0
            if l_rank is not None:
                rrf += 1.0 / (rrf_k + l_rank)
            if d_rank is not None:
                rrf += 1.0 / (rrf_k + d_rank)

            norm_rrf = rrf / max_rrf
            norm_bm25 = math.log1p(bm25) / math.log1p(max_bm25) if bm25 > 0 else 0.0
            norm_dense = max(0.0, min(1.0, d_score))

            coverage, phrase_bonus, heading_align = self._compute_cross_features(query, chunk)

            # Cross-feature reranker blending rank fusion, normalized signals, and lexical/heading features
            rerank = (
                0.30 * norm_rrf
                + 0.22 * norm_dense
                + 0.16 * norm_bm25
                + 0.18 * coverage
                + 0.08 * phrase_bonus
                + 0.06 * heading_align
            )

            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    lexical_rank=l_rank,
                    dense_rank=d_rank,
                    bm25_score=round(bm25, 4),
                    dense_score=round(d_score, 4),
                    rrf_score=round(rrf, 5),
                    rerank_score=round(rerank, 4),
                    query_coverage=round(coverage, 4),
                )
            )

        scored.sort(key=lambda r: (-r.rerank_score, -r.rrf_score, r.chunk.chunk_id))
        return scored[:top_k]
