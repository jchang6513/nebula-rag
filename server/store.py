"""Qdrant 本機嵌入模式。注意：同一個資料夾一次只能有一個程序開啟。"""
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, models as qm

from . import config


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    try:
        return QdrantClient(path=str(config.QDRANT_PATH))
    except RuntimeError as e:  # 資料夾被另一個程序鎖住
        raise SystemExit(f"無法開啟 {config.QDRANT_PATH}：{e}\n（伺服器正在執行時，請先停掉 make dev 再跑 ingest／layout）")


def recreate(dim: int):
    c = client()
    if c.collection_exists(config.COLLECTION):
        c.delete_collection(config.COLLECTION)
    c.create_collection(config.COLLECTION, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))


def all_chunks(with_vectors=True):
    """回傳全部切塊：[{payload..., vector}]"""
    c, out, offset = client(), [], None
    while True:
        pts, offset = c.scroll(config.COLLECTION, limit=256, offset=offset, with_payload=True, with_vectors=with_vectors)
        for p in pts:
            d = dict(p.payload)
            if with_vectors:
                d["vector"] = np.asarray(p.vector, dtype=np.float32)
            out.append(d)
        if offset is None:
            return out


def search(vec: np.ndarray, k: int):
    res = client().query_points(config.COLLECTION, query=vec.tolist(), limit=k, with_payload=True)
    return [(p.payload, float(p.score)) for p in res.points]


def note_vectors():
    """依筆記彙整：每則筆記的向量＝所屬切塊向量平均後正規化。回傳 (notes, matrix)。"""
    by = {}
    for ch in all_chunks():
        n = by.setdefault(ch["note_id"], {k: ch[k] for k in ("note_id", "title", "topic", "theme")} | {"vs": []})
        n["vs"].append(ch["vector"])
    notes = sorted(by.values(), key=lambda n: n["note_id"])
    M = np.stack([np.mean(n.pop("vs"), axis=0) for n in notes])
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    return notes, M


def close():
    """程序結束前明確關閉，避免直譯器關閉時的雜訊例外。"""
    if client.cache_info().currsize:
        client().close()
        client.cache_clear()
