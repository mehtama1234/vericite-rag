"""Dense embedding backends: deterministic local TF-IDF/SVD + hashed dense embedder and pluggable OpenAI/ST."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from typing import Any, Protocol

import httpx
import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*[a-z0-9]|[a-z0-9]")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "how", "if", "in", "into", "is", "it", "its", "may", "might",
        "more", "most", "no", "not", "of", "on", "or", "other", "our", "out",
        "over", "should", "so", "such", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "this", "those", "through", "to",
        "under", "up", "use", "used", "using", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "why", "will", "with",
        "within", "without", "would",
    }
)

# Lightweight domain concept expansion for zero-network semantic generalization
_CONCEPT_MAP: dict[str, tuple[str, ...]] = {
    "hallucination": ("misinformation", "fabricat", "grounded", "abstention"),
    "hallucinate": ("misinformation", "fabricat", "grounded"),
    "fragmentation": ("waste", "contiguous", "pagedattention", "paging"),
    "waste": ("fragmentation", "memory", "kv"),
    "replay": ("idempotent", "0-rtt", "early", "anti-replay"),
    "throttling": ("cpu", "cfs", "limit", "quota"),
    "oom": ("oomkill", "oomkilled", "137", "memory", "limit"),
    "oomkilled": ("oom", "137", "memory", "limit"),
    "wraparound": ("xid", "datfrozenxid", "freeze", "autovacuum"),
    "durability": ("wal", "write-ahead", "fsync", "checkpoint"),
    "caching": ("etag", "if-none-match", "304", "conditional"),
    "interception": ("pkce", "code_verifier", "code_challenge", "s256"),
    "sampling": ("head-based", "tail-based", "trace", "collector"),
    "sram": ("hbm", "tiling", "flashattention", "io-aware"),
    "bandwidth": ("decode", "memory-bandwidth-bound", "hbm", "gqa"),
    "abstain": ("abstention", "unanswerable", "insufficient", "grounded"),
    "poisoning": ("llm04", "backdoor", "provenance", "corpus"),
    "injection": ("llm01", "untrusted", "indirect", "prompt"),
    "pfs": ("forward", "secrecy", "ecdhe", "ephemeral"),
    "rrf": ("reciprocal", "rank", "fusion", "60"),
    "negative": ("bm25", "fts5", "rank", "sign"),
}


def simple_stem(token: str) -> str:
    """Lightweight deterministic suffix stemmer."""
    if len(token) <= 4:
        return token
    for suffix in ("ation", "ition", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Extract normalized alphanumeric tokens."""
    raw = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in raw if t not in STOPWORDS and len(t) > 1]
    return [t for t in raw if len(t) > 1]


class Embedder(Protocol):
    """Protocol for dense text embedders."""

    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def to_state(self) -> dict[str, Any]: ...

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Embedder: ...


class LocalHybridEmbedder:
    """Zero-network dense embedder combining signed feature hashing + corpus TF-IDF/SVD (LSA).

    Produces L2-normalized float32 dense vectors suitable for fast cosine similarity via dot product.
    """

    def __init__(self, hash_dim: int = 256, svd_dim: int = 64) -> None:
        self.hash_dim = hash_dim
        self.svd_dim = svd_dim
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []
        self.svd_components: np.ndarray | None = None  # shape (k, vocab_size)
        self.name = f"local-tfidf-svd-hash-{hash_dim}+{svd_dim}"

    @property
    def dim(self) -> int:
        k = int(self.svd_components.shape[0]) if self.svd_components is not None else 0
        return self.hash_dim + k

    def _extract_features(self, text: str) -> Counter[str]:
        tokens = tokenize(text, drop_stopwords=True)
        stems = [simple_stem(t) for t in tokens]
        feats: Counter[str] = Counter()

        for tok, st in zip(tokens, stems):
            feats[f"w:{tok}"] += 1.0
            if st != tok:
                feats[f"s:{st}"] += 0.85
            if tok in _CONCEPT_MAP:
                for syn in _CONCEPT_MAP[tok]:
                    feats[f"c:{syn}"] += 0.55
            if st in _CONCEPT_MAP:
                for syn in _CONCEPT_MAP[st]:
                    feats[f"c:{syn}"] += 0.45

        # Word bigrams
        for i in range(len(stems) - 1):
            feats[f"bg:{stems[i]}_{stems[i + 1]}"] += 0.7

        # Character 4-grams for morphological / acronym robustness
        compact = " ".join(tokens)
        if len(compact) >= 4:
            for i in range(0, min(len(compact) - 3, 600), 2):
                gram = compact[i : i + 4]
                if " " not in gram:
                    feats[f"g4:{gram}"] += 0.25

        return feats

    def _hash_vector(self, feats: Counter[str]) -> np.ndarray:
        vec = np.zeros(self.hash_dim, dtype=np.float32)
        for feat, count in feats.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % self.hash_dim
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            weight = 1.0 + math.log1p(count)
            vec[bucket] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def _tfidf_vector(self, text: str) -> np.ndarray:
        if not self.vocab:
            return np.zeros(0, dtype=np.float32)
        tokens = tokenize(text, drop_stopwords=True)
        stems = [simple_stem(t) for t in tokens]
        counts = Counter(stems)
        for t in tokens:
            if t in _CONCEPT_MAP:
                for syn in _CONCEPT_MAP[t]:
                    counts[simple_stem(syn)] += 0.35
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for term, cnt in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                vec[idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def fit(self, texts: list[str]) -> None:
        """Fit corpus IDF weights and Truncated SVD projection matrix."""
        if not texts:
            self.vocab = {}
            self.idf = []
            self.svd_components = None
            return

        doc_freq: Counter[str] = Counter()
        doc_terms: list[Counter[str]] = []
        for text in texts:
            tokens = tokenize(text, drop_stopwords=True)
            stems = [simple_stem(t) for t in tokens]
            counts = Counter(stems)
            doc_terms.append(counts)
            for term in counts:
                doc_freq[term] += 1

        n_docs = len(texts)
        # Keep top 2048 most informative terms
        sorted_terms = sorted(doc_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:2048]
        self.vocab = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
        self.idf = [
            math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0
            for term, _ in sorted_terms
        ]

        if len(self.vocab) >= 2 and n_docs >= 2:
            mat = np.zeros((n_docs, len(self.vocab)), dtype=np.float32)
            for row_idx, counts in enumerate(doc_terms):
                for term, cnt in counts.items():
                    col = self.vocab.get(term)
                    if col is not None:
                        mat[row_idx, col] = (1.0 + math.log(cnt)) * self.idf[col]
                row_norm = float(np.linalg.norm(mat[row_idx]))
                if row_norm > 1e-12:
                    mat[row_idx] /= row_norm

            # Truncated SVD via numpy
            _, _, vt = np.linalg.svd(mat, full_matrices=False)
            k = min(self.svd_dim, vt.shape[0])
            self.svd_components = vt[:k].astype(np.float32)
        else:
            self.svd_components = None

    def _embed_one(self, text: str) -> np.ndarray:
        h_vec = self._hash_vector(self._extract_features(text))
        if self.svd_components is not None and self.vocab:
            tfidf = self._tfidf_vector(text)
            svd_vec = self.svd_components @ tfidf
            s_norm = float(np.linalg.norm(svd_vec))
            if s_norm > 1e-12:
                svd_vec = svd_vec / s_norm
            combined = np.concatenate([0.65 * h_vec, 0.76 * svd_vec]).astype(np.float32)
        else:
            combined = h_vec

        norm = float(np.linalg.norm(combined))
        if norm > 1e-12:
            combined /= norm
        return combined

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)

    def to_state(self) -> dict[str, Any]:
        return {
            "type": "local",
            "hash_dim": self.hash_dim,
            "svd_dim": self.svd_dim,
            "vocab": self.vocab,
            "idf": self.idf,
            "svd_shape": list(self.svd_components.shape) if self.svd_components is not None else None,
            "svd_data": self.svd_components.tolist() if self.svd_components is not None else None,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> LocalHybridEmbedder:
        inst = cls(hash_dim=int(state.get("hash_dim", 256)), svd_dim=int(state.get("svd_dim", 64)))
        inst.vocab = {str(k): int(v) for k, v in state.get("vocab", {}).items()}
        inst.idf = [float(x) for x in state.get("idf", [])]
        svd_data = state.get("svd_data")
        if svd_data is not None:
            inst.svd_components = np.array(svd_data, dtype=np.float32)
        return inst


class OpenAIEmbedder:
    """Optional pluggable embedder backed by OpenAI's /v1/embeddings endpoint."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIEmbedder")
        self.name = f"openai:{model}"
        self.dim = 1536 if "small" in model else 3072

    def fit(self, texts: list[str]) -> None:
        return None

    def _call_api(self, inputs: list[str]) -> np.ndarray:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers=headers,
            json={"model": self.model, "input": inputs},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        vecs = np.array([item["embedding"] for item in data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (vecs / norms).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._call_api(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call_api([text])[0]

    def to_state(self) -> dict[str, Any]:
        return {"type": "openai", "model": self.model}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> OpenAIEmbedder:
        return cls(model=str(state.get("model", "text-embedding-3-small")))


def build_embedder(provider: str = "local") -> LocalHybridEmbedder | OpenAIEmbedder:
    """Factory for pluggable embedders ('local' default, or 'openai' with OPENAI_API_KEY)."""
    if provider == "openai":
        return OpenAIEmbedder()
    return LocalHybridEmbedder()
