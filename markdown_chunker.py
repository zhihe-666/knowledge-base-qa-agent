"""Markdown层级感知分块"""
from pathlib import Path
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from typing import List, Dict, Any
import hashlib

# 尝试使用 tiktoken 精确计数，否则用字符估算
try:
    import tiktoken
    _encoder = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_encoder.encode(text))
except ImportError:
    def count_tokens(text: str) -> int:
        # 中文约 1.5 字符/token，英文约 4 字符/token，取平均 ~2.5
        return int(len(text) / 2.5)


class MarkdownChunker:
    """按heading层级切分markdown"""

    def __init__(self, max_tokens: int = 800, overlap: int = 64, hard_limit: int = 2048):
        """
        max_tokens: 目标 chunk 大小
        overlap: 相邻 chunk 重叠 token 数
        hard_limit: 超过此值强制递归切分
        """
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.hard_limit = hard_limit
        self.md = MarkdownIt()

    def parse_file(self, filepath: Path) -> List[Dict[str, Any]]:
        """解析markdown文件为chunks"""
        content = filepath.read_text(encoding="utf-8")
        return self.parse_content(content, str(filepath))

    def parse_content(self, content: str, source: str = "") -> List[Dict[str, Any]]:
        """解析markdown内容为chunks"""
        tokens = self.md.parse(content)
        tree = SyntaxTreeNode(tokens)

        chunks = []
        heading_stack = []
        current_chunk = {"content": "", "heading_path": []}

        for node in tree.children:
            if node.type == "heading":
                level = int(node.tag[1])
                text = node.children[0].content if node.children else ""
                heading_stack = heading_stack[:level - 1] + [text]

                if current_chunk["content"].strip():
                    chunks.extend(self._split_if_needed(current_chunk, source))

                current_chunk = {"content": "", "heading_path": heading_stack.copy()}

            elif node.type == "table":
                if current_chunk["content"].strip():
                    chunks.extend(self._split_if_needed(current_chunk, source))

                table_text = self._extract_table(node)
                chunks.append(self._build_chunk({
                    "content": table_text,
                    "heading_path": heading_stack.copy()
                }, source, chunk_type="table"))

                current_chunk = {"content": "", "heading_path": heading_stack.copy()}

            elif node.type == "image":
                if current_chunk["content"].strip():
                    chunks.extend(self._split_if_needed(current_chunk, source))

                alt = node.children[0].content if node.children else ""
                src = node.attrs.get("src", "")
                chunks.append(self._build_chunk({
                    "content": f"![{alt}]({src})",
                    "heading_path": heading_stack.copy()
                }, source, chunk_type="image"))

                current_chunk = {"content": "", "heading_path": heading_stack.copy()}

            else:
                text = self._extract_text(node)
                if text.strip():
                    current_chunk["content"] += text + "\n\n"

        if current_chunk["content"].strip():
            chunks.extend(self._split_if_needed(current_chunk, source))

        return chunks

    def _split_if_needed(self, data: Dict, source: str, chunk_type: str = "paragraph") -> List[Dict]:
        """如果 content 超过 hard_limit，递归字符切分"""
        content = data["content"].strip()
        tokens = count_tokens(content)

        if tokens <= self.hard_limit:
            return [self._build_chunk(data, source, chunk_type)]

        # 超大块递归切分
        return self._recursive_split(content, data["heading_path"], source, chunk_type)

    def _recursive_split(self, content: str, heading_path: List[str], source: str, chunk_type: str) -> List[Dict]:
        """按字符递归切分，带重叠"""
        chunks = []
        # 估算字符/token 比，反推目标字符数
        chars_per_token = len(content) / max(count_tokens(content), 1)
        target_chars = int(self.max_tokens * chars_per_token)
        overlap_chars = int(self.overlap * chars_per_token)

        start = 0
        while start < len(content):
            end = start + target_chars
            chunk_text = content[start:end].strip()
            if chunk_text:
                chunks.append(self._build_chunk({
                    "content": chunk_text,
                    "heading_path": heading_path.copy()
                }, source, chunk_type))
            start = end - overlap_chars

        return chunks

    def _extract_text(self, node) -> str:
        """提取节点文本"""
        if hasattr(node, "children") and node.children:
            return " ".join(child.content for child in node.children if hasattr(child, "content"))
        return node.content if hasattr(node, "content") else ""

    def _extract_table(self, node) -> str:
        """提取表格为markdown文本"""
        return self._extract_text(node)

    def _build_chunk(self, data: Dict, source: str, chunk_type: str = "paragraph") -> Dict[str, Any]:
        """构建chunk结构"""
        content = data["content"].strip()
        chunk_id = hashlib.md5(f"{source}:{content[:100]}".encode()).hexdigest()

        return {
            "id": chunk_id,
            "content": content,
            "embedding": None,
            "metadata": {
                "source": str(source),
                "heading_path": " > ".join(data["heading_path"]),
                "chunk_type": chunk_type,
                "doc_source": "local"
            }
        }
