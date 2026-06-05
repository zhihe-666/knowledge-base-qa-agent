"""知识库配置管理"""
from pathlib import Path
from dataclasses import dataclass


@dataclass
class VectorStoreConfig:
    """向量库配置"""
    persist_dir: str = "./chroma_db"
    collection_business: str = "business_kb"
    collection_ui_interaction: str = "ui_interaction_kb"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    chunk_size: int = 1024  # token，方案目标值
    chunk_overlap: int = 64
    hard_limit: int = 2048


@dataclass
class OmniParserConfig:
    """OmniParser 配置"""
    som_model_path: str = "./OmniParser/weights/icon_detect/model.pt"
    caption_model_name: str = "florence2"
    caption_model_path: str = "./OmniParser/weights/icon_caption_florence"
    BOX_TRESHOLD: float = 0.05


@dataclass
class MetadataConfig:
    """SQLite 元数据配置"""
    db_path: str = "./knowledge_metadata.db"


@dataclass
class ProjectConfig:
    """项目配置"""
    docs_dir: Path = Path("./docs")
    code_dir: Path = Path("./src")
    vector_store: VectorStoreConfig = None
    metadata: MetadataConfig = None
    omniparser: OmniParserConfig = None

    def __post_init__(self):
        if self.vector_store is None:
            self.vector_store = VectorStoreConfig()
        if self.metadata is None:
            self.metadata = MetadataConfig()
        if self.omniparser is None:
            self.omniparser = OmniParserConfig()
