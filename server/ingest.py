"""讀筆記 JSON → 切塊、嵌入 → 寫入 Qdrant（整批重建）。用法：python -m server.ingest samples/notes.json

切塊與寫入的函式也給 server.write（網頁上的單筆寫入）共用。
"""
import json
import re
import sys
import uuid

from qdrant_client import models as qm

from . import config, models, store


# 由粗到細的切點：Markdown 標題前、空行後、換行後、句末標點後、逗號後。全是零寬切點，切完串起來等於原文
_SPLITS = [r"(?=\n#{1,6} )", r"(?<=\n\n)", r"(?<=\n)",
           # 句末：中文標點直接切；英文 . ! ? （可帶右引號）後面接空白才切，避免切開 3.14 或網址
           r"(?<=[。！？；;])|(?<=[.!?])(?=\s)|(?<=[.!?][\"'”’])(?=\s)",
           r"(?<=[，,、])|(?<=[,:])(?=\s)"]
_HEAD = re.compile(r"^\s*(#{1,6}) +(.+)", re.M)


def _pieces(text: str, size: int, level: int = 0) -> list[str]:
    """遞迴切成不超過 size 的片段；這一層切不開就換更細的切點，最後硬切。"""
    if len(text) <= size:
        return [text]
    if level == len(_SPLITS):
        return [text[i:i + size] for i in range(0, len(text), size)]
    parts = [p for p in re.split(_SPLITS[level], text) if p]
    if len(parts) == 1:
        return _pieces(text, size, level + 1)
    return [q for p in parts for q in _pieces(p, size, level + 1)]


def chunk_size(text: str) -> int:
    """以拉丁字母為主的文字一個字元的資訊量少很多：300 字中文≈1000 字元英文（約 200 個英文字）。"""
    sample = text[:5000]
    cjk = len(re.findall(r"[\u3400-\u9fff]", sample))
    latin = len(re.findall(r"[A-Za-z]", sample))
    return config.CHUNK_CHARS_LATIN if latin > 3 * cjk else config.CHUNK_CHARS


def chunks(text: str, size: int | None = None) -> list[str]:
    """片段依序合併到約 size 字一塊；遇到 Markdown 標題一定開新塊，讓每塊盡量是同一節。"""
    size = size or chunk_size(text)
    out, cur = [], ""
    for p in _pieces(text, size):
        if not p.strip():  # 純空白（空行）併進目前這塊，不單獨成塊
            cur += p
            continue
        # 標題前開新塊；但目前這塊太短（例如只有上一層標題）就留著，標題和下一節放在一起
        if cur.strip() and (len(cur) + len(p) > size or (_HEAD.match(p) and len(cur.strip()) >= 40)):
            out.append(cur)
            cur = ""
        cur += p
    if cur.strip() or not out:
        out.append(cur)
    elif out:
        out[-1] += cur
    return out


def sections(parts: list[str]) -> list[str]:
    """每塊開頭所在的標題路徑，例如「核心要點 > 1. NVIDIA GTC」；嵌入時加在內文前，補足上下文。"""
    stack, out = [], []
    for c in parts:
        m = _HEAD.match(c)
        if m:  # 這塊以標題開頭：同層與更深的舊標題已經結束（這塊自己的標題在內文裡，不重複）
            stack = [(l, t) for l, t in stack if l < len(m.group(1))]
        out.append(" > ".join(t for _, t in stack))
        for m in _HEAD.finditer(c):
            lv = len(m.group(1))
            stack = [(l, t) for l, t in stack if l < lv] + [(lv, m.group(2).strip().strip("*#").strip())]
    return out


def note_rows(n: dict) -> list[dict]:
    """一則筆記 → 切塊的 payload（Qdrant 裡每個切塊都帶完整的筆記中繼資料）。"""
    parts = chunks(n.get("text", ""))
    return [{"chunk_id": f"{n['id']}#{i}", "note_id": n["id"], "title": n["title"],
             "topic": n.get("topic", ""), "theme": n.get("theme", ""), "section": sec, "text": c}
            for i, (c, sec) in enumerate(zip(parts, sections(parts)))]


def embed_rows(rows: list[dict]):
    """嵌入「筆記標題＋標題路徑＋切塊內文」：長文件的切塊單看內文常缺上下文。"""
    return models.embed_docs([embed_text(r) for r in rows])


def embed_text(r: dict) -> str:
    head = r["title"] + (f"\n{r['section']}" if r.get("section") else "")
    return f"{head}\n{r['text'].strip()}"


def points(rows: list[dict], vecs) -> list[qm.PointStruct]:
    return [qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["chunk_id"])), vector=v.tolist(), payload=r)
            for r, v in zip(rows, vecs)]


def main(path: str):
    data = json.load(open(path, encoding="utf-8"))
    notes = data["notes"] if isinstance(data, dict) else data
    # 範例問題與譯名表跟著資料檔走：換資料時一起換掉，沒有就刪除
    for key, path in (("samples", config.SAMPLES_PATH), ("glossary", config.GLOSSARY_PATH)):
        val = data.get(key) if isinstance(data, dict) else None
        path.parent.mkdir(parents=True, exist_ok=True)
        if val:
            path.write_text(json.dumps(val, ensure_ascii=False), encoding="utf-8")
        else:
            path.unlink(missing_ok=True)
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
