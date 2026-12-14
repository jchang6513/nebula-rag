"""讀筆記 JSON → 切塊、嵌入 → 寫入 Qdrant（整批重建）。用法：python -m server.ingest samples/notes.json"""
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


def main(path: str):
    notes = json.load(open(path, encoding="utf-8"))
    rows = []
    for n in notes:
        for i, c in enumerate(chunks(n.get("text", ""))):
            rows.append({"chunk_id": f"{n['id']}#{i}", "note_id": n["id"], "title": n["title"],
                         "topic": n.get("topic", ""), "theme": n.get("theme", ""), "text": c})
    print(f"{len(notes)} 則筆記 → {len(rows)} 個切塊，嵌入中（第一次會下載模型）…")
    vecs = models.embed_docs([f"{r['title']}\n{r['text']}" for r in rows])
    store.recreate(vecs.shape[1])
    store.client().upsert(config.COLLECTION, points=[
        qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])), vector=v.tolist(), payload=r)
        for r, v in zip(rows, vecs)])
    print(f"已寫入 Qdrant：{config.QDRANT_PATH}（維度 {vecs.shape[1]}）")
    store.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/notes.json")
