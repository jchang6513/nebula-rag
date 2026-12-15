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

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
HYBRID = os.getenv("HYBRID", "0") == "1"  # 向量＋BM25 混合檢索
QDRANT_PATH = _path("QDRANT_PATH", "./data/qdrant")
LAYOUT_DIR = _path("LAYOUT_DIR", "./data/layout")
TRACE_DIR = _path("TRACE_DIR", "./data/traces")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

COLLECTION = "notes"
SAMPLES_PATH = ROOT / "data" / "samples.json"  # 範例問題（來自資料檔）
GLOSSARY_PATH = ROOT / "data" / "glossary.json"  # 譯名表：中文 → 原文（來自資料檔）
# bge-zh 系列：短查詢要加檢索指令前綴，文件不加；bge-m3 不需要
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章：" if "-zh" in EMBED_MODEL else ""
CHUNK_CHARS = 300  # 切塊長度：以中文為主的文字（字）
CHUNK_CHARS_LATIN = 1000  # 以拉丁字母為主的文字（字元，約 200 個英文字）
MAX_TOKENS = 512  # 嵌入時每段最多讀的 token 數：bge-m3 可讀 8192，但切塊用不到，限制住比較快
