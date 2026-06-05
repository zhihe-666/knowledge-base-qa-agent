"""Chroma向量库管理（可迁移）"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
from config import VectorStoreConfig


class VectorStore:
    """向量存储封装"""

    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.client = chromadb.PersistentClient(
            path=config.persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        self._init_collections()

    def _init_collections(self):
        """初始化 Collection — 方案定义 business_kb + ui_interaction_kb"""
        self.business_collection = self.client.get_or_create_collection(
            name=self.config.collection_business,
            metadata={"hnsw:space": "cosine"}
        )
        self.ui_interaction_collection = self.client.get_or_create_collection(
            name=self.config.collection_ui_interaction,
            metadata={"hnsw:space": "cosine"}
        )

    def add_docs(self, chunks: List[Dict[str, Any]], collection_type: str = "business"):
        """添加文档chunks"""
        if not chunks:
            return

        collection = self.business_collection if collection_type == "business" else self.ui_interaction_collection

        ids = [chunk["id"] for chunk in chunks]
        embeddings = [chunk["embedding"] for chunk in chunks]
        documents = [chunk["content"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def search_docs(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """检索文档"""
        results = self.business_collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        return self._format_results(results)

    def _format_results(self, results) -> List[Dict]:
        """格式化检索结果"""
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })
        return formatted
