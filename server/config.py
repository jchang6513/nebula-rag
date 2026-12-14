"""設定：讀 .env，路徑一律相對於專案根目錄。必須在載入模型套件之前 import。"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(key: str, default: str) -> Path:
    p = Path(os.getenv(key, default))
    return p if p.is_absolute() else (ROOT / p).resolve()


# 模型快取留在專案內（HF_HOME 必須在 import transformers 前設定）
os.environ["HF_HOME"] = str(_path("HF_HOME", "./.cache/hf"))

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
QDRANT_PATH = _path("QDRANT_PATH", "./data/qdrant")
LAYOUT_DIR = _path("LAYOUT_DIR", "./data/layout")
TRACE_DIR = _path("TRACE_DIR", "./data/traces")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

COLLECTION = "notes"
# bge-zh 系列：短查詢加上檢索指令前綴，文件不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
CHUNK_CHARS = 300  # 切塊長度（字）
