"""讀筆記 JSON → 切塊、嵌入 → 寫入 Qdrant（整批重建）。用法：python -m server.ingest samples/notes.json

切塊與寫入的函式也給 server.write（網頁上的單筆寫入）共用。
"""
import json
import re
import sys
import uuid

from qdrant_client import models as qm

from . import config, models, store


def chunks(text: str, size=config.CHUNK_CHARS) -> list[str]:
    """依句號切句，累積到約 size 字一塊。"""
    sents = [s for s in re.split(r"(?<=[。！？!?])", text) if s.strip()]
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > size:
            out.append(cur)
            cur = ""
        cur += s
    if cur:
        out.append(cur)
    return out or [""]


def note_rows(n: dict) -> list[dict]:
    """一則筆記 → 切塊的 payload（Qdrant 裡每個切塊都帶完整的筆記中繼資料）。"""
    return [{"chunk_id": f"{n['id']}#{i}", "note_id": n["id"], "title": n["title"],
             "topic": n.get("topic", ""), "theme": n.get("theme", ""), "text": c}
            for i, c in enumerate(chunks(n.get("text", "")))]


def embed_rows(rows: list[dict]):
    """嵌入「標題＋切塊內文」，標題也參與語意。"""
    return models.embed_docs([f"{r['title']}\n{r['text']}" for r in rows])


def points(rows: list[dict], vecs) -> list[qm.PointStruct]:
    return [qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])), vector=v.tolist(), payload=r)
            for r, v in zip(rows, vecs)]


def main(path: str):
    notes = json.load(open(path, encoding="utf-8"))
    rows = [r for n in notes for r in note_rows(n)]
    print(f"{len(notes)} 則筆記 → {len(rows)} 個切塊，嵌入中（第一次會下載模型）…")
    vecs = embed_rows(rows)
    store.recreate(vecs.shape[1])
    store.client().upsert(config.COLLECTION, points=points(rows, vecs))
    print(f"已寫入 Qdrant：{config.QDRANT_PATH}（維度 {vecs.shape[1]}）")
    print("注意：ingest 會整批重建，網頁上新增或修改的筆記會被覆蓋（先用 /api/export 匯出）")
    store.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/notes.json")
