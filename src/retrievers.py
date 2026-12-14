"""Axtarış (retrieval) üsulları: leksik (TF-IDF, BM25), dense embedding və hibrid.

  tfidf        - söz uni/biqram TF-IDF + kosinus oxşarlığı (baza xətti)
  bm25         - BM25Okapi, Azərbaycan dili üçün sadə kök kəsmə (ilk 6 hərf)
  minilm       - sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
  e5_small     - intfloat/multilingual-e5-small
  e5_base      - intfloat/multilingual-e5-base
  hybrid       - BM25 + e5_base, Reciprocal Rank Fusion (RRF)
"""
import hashlib
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"

DENSE_MODELS = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
    "e5_small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5_base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
}
RETRIEVERS = ["tfidf", "bm25", "minilm", "e5_small", "e5_base", "hybrid"]


def az_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


TOKEN_RE = re.compile(r"[a-zəöüğışç0-9]+")
STOP = set("və ilə üçün olan olaraq edilir edilən bu həmin o da də ki isə hər bir onun onların üzrə görə "
           "kimi qədər sonra əvvəl ya yaxud və ya habelə həmçinin nə necə hansı neçə nədir kim".split())


def tokenize(text, stem=6):
    toks = [t for t in TOKEN_RE.findall(az_lower(text)) if t not in STOP]
    return [t[:stem] if stem else t for t in toks]


class TfidfRetriever:
    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=lambda s: tokenize(s, stem=0), lowercase=False,
                                   ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=None)
        self.m = self.vec.fit_transform([c.text for c in chunks])

    def search(self, query, k):
        scores = (self.m @ self.vec.transform([query]).T).toarray().ravel()
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]


class BM25Retriever:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query, k):
        scores = self.bm.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]


_MODEL_CACHE = {}


def get_model(name):
    from sentence_transformers import SentenceTransformer
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = SentenceTransformer(DENSE_MODELS[name][0], device="cpu")
    return _MODEL_CACHE[name]


class DenseRetriever:
    def __init__(self, chunks, name):
        self.name = name
        _, self.q_prefix, p_prefix = DENSE_MODELS[name]
        texts = [p_prefix + c.text for c in chunks]
        key = hashlib.md5(("\x00".join(texts) + name).encode()).hexdigest()[:16]
        path = CACHE / f"emb_{name}_{key}.npy"
        if path.exists():
            self.emb = np.load(path)
        else:
            self.emb = get_model(name).encode(texts, batch_size=16, normalize_embeddings=True,
                                              show_progress_bar=True, convert_to_numpy=True)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(path, self.emb)

    def encode_queries(self, queries):
        return get_model(self.name).encode([self.q_prefix + q for q in queries], batch_size=32,
                                           normalize_embeddings=True, convert_to_numpy=True)

    def search(self, query, k, qvec=None):
        qvec = self.encode_queries([query])[0] if qvec is None else qvec
        scores = self.emb @ qvec
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]


class HybridRetriever:
    """Reciprocal Rank Fusion: score = sum 1/(60 + rank)."""

    def __init__(self, chunks, dense="e5_base"):
        self.lex = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, dense)

    def search(self, query, k, qvec=None, depth=50):
        fused = {}
        for res in (self.lex.search(query, depth), self.dense.search(query, depth, qvec)):
            for rank, (i, _) in enumerate(res):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


def build_retriever(name, chunks):
    if name == "tfidf":
        return TfidfRetriever(chunks)
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "hybrid":
        return HybridRetriever(chunks)
    return DenseRetriever(chunks, name)
