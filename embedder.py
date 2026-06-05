"""Embedding模型封装"""
from sentence_transformers import SentenceTransformer
from typing import List


class Embedder:
    """文本向量化"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> List[float]:
        """单文本embedding"""
        return self.model.encode(text).tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量embedding"""
        return self.model.encode(texts).tolist()
