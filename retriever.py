"""混合检索 + RRF 融合 + Rerank 精排"""
from typing import List, Dict, Any
from sentence_transformers import CrossEncoder


class HybridRetriever:
    """混合检索器：稠密向量 + BM25 + RRF + Rerank"""

    def __init__(self, reranker_model: str = None):
        self.reranker_model = reranker_model
        self.reranker = None

    def _ensure_reranker(self):
        """懒加载 reranker 模型"""
        if self.reranker is None and self.reranker_model:
            try:
                self.reranker = CrossEncoder(self.reranker_model)
            except Exception as e:
                print(f"Reranker 加载失败: {e}")
                self.reranker_model = None

    def rrf_fusion(
        self,
        dense_results: List[Dict],
        sparse_results: List[Dict],
        k: int = 60,
        top_k: int = 20,
    ) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF)
        score(d) = Σ 1 / (k + rank_r(d))
        """
        scores = {}
        chunk_map = {}

        # 稠密结果
        for rank, result in enumerate(dense_results):
            chunk_id = result["id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)
            chunk_map[chunk_id] = result

        # 稀疏结果
        for rank, result in enumerate(sparse_results):
            chunk_id = result["id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)
            if chunk_id not in chunk_map:
                chunk_map[chunk_id] = result

        # 按 RRF 分数降序排序
        sorted_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        fused = []
        for chunk_id, rrf_score in sorted_ids:
            result = chunk_map[chunk_id].copy()
            result["rrf_score"] = rrf_score
            fused.append(result)

        return fused

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        """Cross-encoder 精排，模型不可用时回退到 RRF 分数"""
        if not candidates:
            return []

        self._ensure_reranker()
        if self.reranker is None:
            return candidates[:top_k]

        # 构建 (query, content) 对
        pairs = [(query, c["content"]) for c in candidates]
        scores = self.reranker.predict(pairs)

        # 按 rerank 分数降序
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for result, score in scored[:top_k]:
            result = result.copy()
            result["rerank_score"] = float(score)
            results.append(result)

        return results
