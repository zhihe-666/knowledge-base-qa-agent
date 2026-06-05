"""问答Agent主入口"""
from pathlib import Path
from config import ProjectConfig
from vector_store import VectorStore
from embedder import Embedder
from markdown_chunker import MarkdownChunker
from metadata_db import MetadataDB
from bm25_index import BM25Index
from retriever import HybridRetriever
from image_pipeline import ImagePipeline
from docx_converter import DocxConverter
from typing import List, Dict


class QAAgent:
    """问答Agent"""

    def __init__(self, config: ProjectConfig = None):
        self.config = config or ProjectConfig()
        self.vector_store = VectorStore(self.config.vector_store)
        self.embedder = Embedder(self.config.vector_store.embedding_model)
        self.chunker = MarkdownChunker(
            max_tokens=self.config.vector_store.chunk_size,
            overlap=self.config.vector_store.chunk_overlap,
            hard_limit=self.config.vector_store.hard_limit,
        )
        self.metadata_db = MetadataDB(self.config.metadata)
        self.bm25_index = BM25Index()
        self.retriever = HybridRetriever(
            reranker_model=self.config.vector_store.reranker_model or None
        )

        # OmniParser 配置转 dict
        omniparser_config = {
            'som_model_path': self.config.omniparser.som_model_path,
            'caption_model_name': self.config.omniparser.caption_model_name,
            'caption_model_path': self.config.omniparser.caption_model_path,
            'BOX_TRESHOLD': self.config.omniparser.BOX_TRESHOLD,
        }
        self.image_pipeline = ImagePipeline(omniparser_config)
        self.all_chunks = []

    def ingest_docs(self, docs_dir: Path = None) -> int:
        """导入文档到向量库（支持 .md + .docx）"""
        docs_dir = docs_dir or self.config.docs_dir
        if not docs_dir.exists():
            print(f"文档目录不存在: {docs_dir}")
            return 0

        md_files = list(docs_dir.glob("**/*.md"))
        docx_files = list(docs_dir.glob("**/*.docx"))

        if not md_files and not docx_files:
            print(f"未找到文档文件: {docs_dir}")
            return 0

        all_chunks = []
        all_ui_elements = []

        # Markdown 文件处理
        for md_file in md_files:
            print(f"处理 markdown: {md_file.name}")
            content = md_file.read_text(encoding="utf-8")
            self._process_content(content, str(md_file), md_file.parent, all_chunks, all_ui_elements)

        # DOCX 文件处理
        docx_converter = DocxConverter()
        for docx_file in docx_files:
            print(f"处理 docx: {docx_file.name}")
            md_content, images = docx_converter.convert(docx_file)
            if not md_content:
                continue

            # 图片处理完整流水线
            for img in images:
                result = self.image_pipeline.process_image(img["path"])
                if "error" not in result:
                    img["vlm_description"] = result.get("vl_description", "")
                    img["ocr_text"] = result.get("ocr_text", "")
                    img["ui_elements"] = result.get("ui_elements", [])

                    # 收集 UI 元素
                    for elem in result.get("ui_elements", []):
                        all_ui_elements.append({
                            "source": str(docx_file.parent),
                            "image_path": img["path"],
                            "element_type": elem.get("type", ""),
                            "element_text": elem.get("text", ""),
                            "bbox": str(elem.get("bbox", [])),
                            "ocr_text": result.get("ocr_text", ""),
                        })

            # chunking
            chunks = self.chunker.parse_content(md_content, str(docx_file))

            # 图片 chunk 加 metadata
            for chunk in chunks:
                if chunk["metadata"].get("chunk_type") == "image":
                    # 匹配图片（按文件名）
                    for img in images:
                        if Path(img["path"]).name in chunk["content"]:
                            chunk["metadata"]["image_base64"] = img["base64"]
                            chunk["metadata"]["vlm_description"] = img.get("vlm_description", "")
                            chunk["metadata"]["ocr_text"] = img.get("ocr_text", "")
                            chunk["metadata"]["ui_elements"] = img.get("ui_elements", [])
                            break

                chunk["embedding"] = self.embedder.embed(chunk["content"])

            all_chunks.extend(chunks)

        self.all_chunks = all_chunks
        self.vector_store.add_docs(all_chunks)

        # 构建 BM25 稀疏索引
        print("构建 BM25 索引...")
        self.bm25_index.build(all_chunks)

        for chunk in all_chunks:
            self.metadata_db.record_chunk(
                chunk_id=chunk["id"],
                source=chunk["metadata"]["source"],
                source_type="prd",
                module=chunk["metadata"].get("module", ""),
            )

        # 记录 UI 元素到 ui_elements 表
        if all_ui_elements:
            self.metadata_db.record_ui_elements(all_ui_elements)
            print(f"记录 {len(all_ui_elements)} 个 UI 元素")

        print(f"导入完成: {len(all_chunks)} chunks")
        return len(all_chunks)

    def _process_content(
        self,
        content: str,
        source: str,
        base_dir: Path,
        all_chunks: List[Dict],
        all_ui_elements: List[Dict]
    ):
        """处理内容：图片流水线 → chunking → embedding"""
        # 图片处理流水线
        augmented_content, ui_elements = self.image_pipeline.process_markdown(
            content, base_dir
        )
        all_ui_elements.extend(ui_elements)

        # chunking
        chunks = self.chunker.parse_content(augmented_content, source)

        for chunk in chunks:
            chunk["embedding"] = self.embedder.embed(chunk["content"])

        all_chunks.extend(chunks)

    def query(self, question: str, top_k: int = 5) -> List[Dict]:
        """混合检索：稠密 + BM25 → RRF → Rerank"""
        print(f"\n问题: {question}\n")

        # 第一轮：宽检索
        query_embedding = self.embedder.embed(question)
        dense_results = self.vector_store.search_docs(query_embedding, top_k=50)
        sparse_results = self.bm25_index.search(question, top_k=20)

        print(f"稠密召回: {len(dense_results)} 条, 稀疏召回: {len(sparse_results)} 条")

        # RRF 融合
        fused = self.retriever.rrf_fusion(dense_results, sparse_results, top_k=20)
        print(f"RRF 融合后: {len(fused)} 条")

        # Rerank 精排
        results = self.retriever.rerank(question, fused, top_k=top_k)
        print(f"Rerank 精排: {len(results)} 条\n")

        for i, result in enumerate(results, 1):
            print(f"--- 结果 {i} (rerank: {result.get('rerank_score', 0):.4f}, rrf: {result.get('rrf_score', 0):.4f}) ---")
            print(f"来源: {result['metadata']['source']}")
            print(f"路径: {result['metadata']['heading_path']}")
            print(f"类型: {result['metadata']['chunk_type']}")
            print(f"内容:\n{result['content'][:500]}...\n")

        return results


if __name__ == "__main__":
    agent = QAAgent()
    agent.ingest_docs()

    results = agent.query("用户权限有哪些角色？")
