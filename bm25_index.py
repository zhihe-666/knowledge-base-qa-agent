"""BM25 稀疏索引"""
import jieba
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any


class BM25Index:
    """BM25 关键词检索"""

    def __init__(self):
        self.bm25 = None
        self.corpus = []
        self.chunks = []

    def build(self, chunks: List[Dict[str, Any]]):
        """从 chunks 构建 BM25 索引"""
        self.chunks = chunks
        self.corpus = [self._tokenize(chunk["content"]) for chunk in chunks]
        self.bm25 = BM25Okapi(self.corpus)

    def search(self, query: str, top_k: int = 20) -> List[Dict]:
        """BM25 检索"""
        if not self.bm25:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # 按分数降序取 top_k
        scored_indices = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        results = []
        for idx, score in scored_indices:
            if score > 0:
                chunk = self.chunks[idx]
                results.append({
                    "id": chunk["id"],
                    "content": chunk["content"],
                    "metadata": chunk["metadata"],
                    "score": float(score),
                })

        return results

    def _tokenize(self, text: str) -> List[str]:
        """中文分词"""
        return list(jieba.cut(text))
