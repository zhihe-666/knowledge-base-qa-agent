"""SQLite 元数据管理"""
import sqlite3
from typing import Optional, List, Dict
from datetime import datetime
from config import MetadataConfig


class MetadataDB:
    """知识条目元数据、版本校验、用户反馈"""

    def __init__(self, config: MetadataConfig):
        self.config = config
        self.conn = sqlite3.connect(config.db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cur = self.conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS knowledge_metadata (
                id TEXT PRIMARY KEY,
                chunk_id TEXT,
                source_type TEXT,
                doc_name TEXT,
                version TEXT,
                module TEXT,
                is_approved INTEGER DEFAULT 1,
                created_at TEXT,
                last_verified TEXT
            );

            CREATE TABLE IF NOT EXISTS version_check_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                check_time TEXT,
                diff_report TEXT,
                status TEXT
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT,
                chunk_id TEXT,
                rating INTEGER,
                comment TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS ui_elements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT,
                image_path TEXT,
                element_type TEXT,
                element_text TEXT,
                bbox TEXT,
                ocr_text TEXT,
                created_at TEXT
            );
        """)
        self.conn.commit()

    def record_chunk(self, chunk_id: str, source: str, source_type: str = "prd",
                     module: str = "", version: str = "1.0"):
        """记录 chunk 元数据（入库时调用）"""
        now = datetime.now().isoformat()
        self.conn.execute("""
            INSERT OR REPLACE INTO knowledge_metadata
            (id, chunk_id, source_type, doc_name, version, module, is_approved, created_at, last_verified)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
        """, (chunk_id, chunk_id, source_type, source, version, module, now, now))
        self.conn.commit()

    def get_metadata(self, chunk_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM knowledge_metadata WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_all(self, approved_only: bool = True) -> List[Dict]:
        sql = "SELECT * FROM knowledge_metadata"
        if approved_only:
            sql += " WHERE is_approved = 1"
        return [dict(r) for r in self.conn.execute(sql).fetchall()]

    def add_feedback(self, query_id: str, chunk_id: str, rating: int, comment: str = ""):
        now = datetime.now().isoformat()
        self.conn.execute("""
            INSERT INTO feedback (query_id, chunk_id, rating, comment, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (query_id, chunk_id, rating, comment, now))
        self.conn.commit()

    def log_version_check(self, diff_report: str, status: str = "ok"):
        now = datetime.now().isoformat()
        self.conn.execute("""
            INSERT INTO version_check_log (check_time, diff_report, status)
            VALUES (?, ?, ?)
        """, (now, diff_report, status))
        self.conn.commit()

    def record_ui_elements(self, elements: List[Dict]):
        """记录 UI 元素到 ui_elements 表"""
        if not elements:
            return
        now = datetime.now().isoformat()
        self.conn.executemany("""
            INSERT INTO ui_elements (source, image_path, element_type, element_text, bbox, ocr_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [
            (e["source"], e["image_path"], e["element_type"], e["element_text"], e["bbox"], e["ocr_text"], now)
            for e in elements
        ])
        self.conn.commit()

    def close(self):
        self.conn.close()
