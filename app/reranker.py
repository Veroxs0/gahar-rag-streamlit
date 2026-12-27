from typing import List, Tuple
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float, dict]],
        topk: int,
        threshold: float,
        max_chars: int = 1200,
    ) -> List[Tuple[Document, float, dict]]:
        pairs = []
        for doc, _, meta in candidates:
            text = doc.page_content[:max_chars]
            pairs.append((query, text))

        scores = self.model.predict(pairs)  # higher = better
        reranked = []
        for (doc, hybrid_score, meta), rscore in zip(candidates, scores):
            meta2 = dict(meta)
            meta2["hybrid_score"] = hybrid_score
            meta2["rerank_score"] = float(rscore)
            reranked.append((doc, float(rscore), meta2))

        reranked.sort(key=lambda x: x[1], reverse=True)
        filtered = [x for x in reranked if x[1] >= threshold]
        return filtered[:topk]
