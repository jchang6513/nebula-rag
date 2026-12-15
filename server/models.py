"""嵌入與重排模型（延遲載入，整個程序共用一份）。"""
from functools import lru_cache

import numpy as np

from . import config


def _device() -> str:
    """有 Apple GPU（MPS）就用：bge-m3 嵌入整套書快將近三倍。"""
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(config.EMBED_MODEL, device=_device())
    m.max_seq_length = min(m.max_seq_length, config.MAX_TOKENS)
    return m


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device=_device(), max_length=config.MAX_TOKENS)


def embed_docs(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=len(texts) > 200)


def embed_query(q: str) -> np.ndarray:
    return embedder().encode([config.QUERY_PREFIX + q], normalize_embeddings=True)[0]


def to_unit(raw) -> list[float]:
    """交叉編碼器分數轉成 0–1：有的模型輸出原始 logit，就過 sigmoid。"""
    s = np.asarray(raw, dtype=float)
    if s.size and (s.min() < 0 or s.max() > 1):
        s = 1 / (1 + np.exp(-s))
    return s.tolist()


def rerank(q: str, texts: list[str]) -> list[float]:
    """回傳 0–1 的相關分數。"""
    return to_unit(reranker().predict([(q, t) for t in texts]))
