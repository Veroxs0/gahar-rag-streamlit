from typing import List, Tuple, Dict
import numpy as np
from langchain_core.documents import Document
from langchain_chroma import Chroma

from .indexer import BM25Store, _tokenize_ar

def dense_retrieve(vs: Chroma, query: str, topk: int) -> List[Tuple[Document, float]]:
    # returns relevance scores (0..1-ish depending on backend)
    results = vs.similarity_search_with_relevance_scores(query, k=topk)
    return results

def bm25_retrieve(bm25s: BM25Store, query: str, topk: int) -> List[Tuple[Document, float]]:
    q_tokens = _tokenize_ar(query)
    scores = bm25s.bm25.get_scores(q_tokens)
    idx = np.argsort(scores)[::-1][:topk]
    out = []
    for i in idx:
        out.append((bm25s.docs[int(i)], float(scores[int(i)])))
    return out

def _minmax_norm(scores: List[float]) -> List[float]:
    if not scores:
        return scores
    mn, mx = min(scores), max(scores)
    if mx - mn < 1e-9:
        return [1.0 for _ in scores]
    return [(s - mn) / (mx - mn) for s in scores]

def hybrid_candidates(
    vs: Chroma,
    bm25s: BM25Store,
    query: str,
    dense_topk: int,
    bm25_topk: int,
    w_dense: float = 0.5,
    w_bm25: float = 0.5,
) -> List[Tuple[Document, float, Dict]]:
    dense = dense_retrieve(vs, query, dense_topk)           # (doc, score)
    bm25 = bm25_retrieve(bm25s, query, bm25_topk)           # (doc, score)

    dense_scores = _minmax_norm([s for _, s in dense])
    bm25_scores = _minmax_norm([s for _, s in bm25])

    pool: Dict[int, Dict] = {}

    for (doc, _), ns in zip(dense, dense_scores):
        cid = int(doc.metadata.get("chunk_id", -1))
        pool.setdefault(cid, {"doc": doc, "dense": 0.0, "bm25": 0.0})
        pool[cid]["dense"] = max(pool[cid]["dense"], float(ns))

    for (doc, _), ns in zip(bm25, bm25_scores):
        cid = int(doc.metadata.get("chunk_id", -1))
        pool.setdefault(cid, {"doc": doc, "dense": 0.0, "bm25": 0.0})
        pool[cid]["bm25"] = max(pool[cid]["bm25"], float(ns))

    merged = []
    for cid, v in pool.items():
        score = w_dense * v["dense"] + w_bm25 * v["bm25"]
        merged.append((v["doc"], float(score), {"dense": v["dense"], "bm25": v["bm25"]}))

    merged.sort(key=lambda x: x[1], reverse=True)
    return merged
