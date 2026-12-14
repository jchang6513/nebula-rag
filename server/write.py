"""M4 寫入：新增／修改／刪除筆記，以及使用者觸發的版面重建。

一般寫入不重算版面：新的筆記向量用存下的 UMAP transform() 放進同一個 3D 空間，
星團歸屬看嵌入空間裡最近的幾則筆記，所以其他星不會移動。累積很多寫入後，
再由使用者按「重建版面」重跑 UMAP 與分群。

所有函式都在 search._lock 裡執行：模型與 Qdrant 本機模式不保證執行緒安全，
也避免搜尋讀到寫到一半的索引。
"""
import json
import re
import time
from collections import Counter

import numpy as np
from qdrant_client import models as qm

from . import config, ingest, layout, search, store

K_NEAR = 5  # 決定星團歸屬時參考的鄰居數
MIN_NOTES = 5  # 重建版面至少要 5 則（UMAP／HDBSCAN 的下限），刪除也不能少於這個數
LOG = config.ROOT / "data" / "writes.jsonl"


class WriteError(Exception):
    """給使用者看的錯誤（API 轉成 400／404）。"""

    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _log(ev: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": int(time.time()), **ev}, ensure_ascii=False) + "\n")


def _next_id(ix: search.Index) -> str:
    """接續編號，且不重用刪掉的編號：舊的搜尋紀錄還指著它們，重用會讓重播顯示成別則筆記。"""
    used = set(ix.ids)
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            m = re.search(r'"id": "(n\d+)"', line)
            if m:
                used.add(m.group(1))
    nums = [int(m.group(1)) for i in used if (m := re.fullmatch(r"n(\d+)", i))]
    return f"n{(max(nums) + 1) if nums else 1:03d}"


def _delete_points(nid: str):
    store.client().delete(config.COLLECTION, points_selector=qm.FilterSelector(filter=qm.Filter(
        must=[qm.FieldCondition(key="note_id", match=qm.MatchValue(value=nid))])))


def _place(ix: search.Index, v: np.ndarray) -> tuple[list[float], str, float, list[str]]:
    """新向量在版面上的位置：xyz 用 UMAP transform()；星團取最近 K 則的多數（同票取較近者）。"""
    sims = ix.M @ v
    near = [int(j) for j in np.argsort(-sims)[:K_NEAR]]
    cl = [ix.point(ix.ids[j])["cluster"] for j in near]
    votes = Counter(cl)
    best = max(votes.values())
    cluster = next(c for c in cl if votes[c] == best)  # near 已依相似度排序，第一個達標的就是最近的
    same = [j for j, c in zip(near, cl) if c == cluster]
    w = np.clip(sims[same], 0, None) + 1e-6
    ax = float(np.dot(w, [ix.point(ix.ids[j])["ax"] for j in same]) / w.sum())
    return ix.to_xyz(v), cluster, round(ax, 3), [ix.ids[j] for j in near]


def upsert(ix: search.Index, nid: str | None, title: str, text: str,
           topic: str | None = None, theme: str | None = None) -> dict:
    title, text = title.strip(), text.strip()
    if not title:
        raise WriteError("標題不能空白")
    with search._lock:
        prev = None
        if nid is None:
            nid = _next_id(ix)
        else:
            old = ix.docs.get(nid)
            if not old:
                raise WriteError("找不到這則筆記", 404)
            prev = ix.point(nid)["cluster"]
            # 沒有給 topic／theme 就沿用原本的（網頁表單不編輯這兩個欄位）
            topic = old["topic"] if topic is None else topic
            theme = old["theme"] if theme is None else theme
        note = {"id": nid, "title": title, "topic": topic or "", "theme": theme or "", "text": text}
        rows = ingest.note_rows(note)
        vecs = ingest.embed_rows(rows)
        _delete_points(nid)  # 修改後切塊數可能變少，先清掉舊切塊
        store.client().upsert(config.COLLECTION, points=ingest.points(rows, vecs))
        v = vecs.mean(0)
        v /= np.linalg.norm(v)
        ix.drop(nid)  # 自己不能當自己的鄰居
        xyz, cluster, ax, near = _place(ix, v)
        point = {"id": nid, "title": title, "xyz": xyz, "cluster": cluster, "ax": ax}
        doc = {"title": title, "topic": note["topic"], "theme": note["theme"],
               "chunks": {r["chunk_id"]: r["text"] for r in rows}}
        ix.put(nid, v, point, doc)
        ix.save()
    ev = {"type": "doc.upserted", **point, "prev_cluster": prev, "chunks": len(rows), "neighbors": near}
    _log(ev)
    return ev


def delete(ix: search.Index, nid: str) -> dict:
    with search._lock:
        if nid not in ix.docs:
            raise WriteError("找不到這則筆記", 404)
        if len(ix.ids) <= MIN_NOTES:
            raise WriteError(f"至少要保留 {MIN_NOTES} 則筆記，版面才能重建")
        _delete_points(nid)
        p = ix.drop(nid)
        ix.save()
    ev = {"type": "doc.deleted", "id": nid, "cluster": p and p["cluster"]}
    _log(ev)
    return ev


def rebuild() -> tuple[search.Index, dict]:
    """重跑 UMAP 與兩層分群，回傳新的索引。整張星圖的位置都會改變。"""
    with search._lock:
        out = layout.build()
        ix = search.Index()
    ev = {"type": "layout.rebuilt", "version": out["version"], "n_points": len(out["points"]),
          "n_clusters": sum(c["level"] == 1 for c in out["clusters"])}
    _log(ev)
    return ix, ev


def export(ix: search.Index) -> list[dict]:
    """格式同 samples/notes.json，可直接 python -m server.ingest <檔案>。"""
    return [{"id": nid, "title": d["title"], "topic": d["topic"], "theme": d["theme"],
             "text": "".join(d["chunks"].values())} for nid, d in sorted(ix.docs.items())]


def listing(ix: search.Index) -> list[dict]:
    out = []
    for p in ix.layout["points"]:
        d = ix.docs.get(p["id"])
        if d:
            out.append({"id": p["id"], "title": p["title"], "cluster": p["cluster"],
                        "chars": sum(len(t) for t in d["chunks"].values()), "chunks": len(d["chunks"])})
    return sorted(out, key=lambda r: r["id"])
