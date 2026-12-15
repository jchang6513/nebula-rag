"""一次搜尋＝一串事件。每一步都記下當下已知的資訊，存成 data/traces/<id>.jsonl 供前端重播。

事件（皆含 trace_id、seq、t_ms）：
  trace.start        {q, mode, n_points}
  query.embedded     {xyz, dim, model, expanded}     查詢向量用 UMAP transform() 放進同一個 3D 空間；expanded＝依譯名表補上的原文詞
  index.hop          {from, to, layer, sim, simulated:true}  HNSW 導航示意（Qdrant 不公開走訪路徑）
  retrieve.candidates{items:[{id, score, chunk_id, via}]} 混合檢索（向量＋BM25，RRF 融合）取回的候選筆記；score 以第一名為 1，via 標出哪一路找到
  rerank.done        {items:[{id, score, chunk_id}], model}    交叉編碼器重排後的前 K 則
  answer.cited       {text, cites:[id], generator}   回答與被引用的筆記
  agent 模式另有：llm.rewrite {queries, lang, model, ms}、每個子查詢的 query.embedded／retrieve.candidates（帶 sub）、
  retrieve.merged {items}、llm.error {stage, message}
  trace.end          {ms}
"""
import json
import re
import threading
import time
import uuid

import numpy as np

from . import config, lexical, llm, models, store

N_CAND, N_TOP = 20, 5
CITE_MIN, CITE_REL = 0.2, 0.4  # 被引用：重排分數 ≥0.2 且 ≥ 第一名的 40%
_lock = threading.Lock()  # 模型與 Qdrant 本機模式都不保證執行緒安全


def _chunk_key(c: dict) -> tuple[str, int]:
    """依筆記、再依切塊序號排序（字串排序會把 #10 排在 #2 前面）。"""
    nid, _, i = c["chunk_id"].rpartition("#")
    return nid, int(i) if i.isdigit() else 0


class Index:
    """伺服器啟動時載入：版面、UMAP 模型、每則筆記的向量與內文。"""

    def __init__(self):
        import joblib
        self.layout = json.loads((config.LAYOUT_DIR / "layout.json").read_text(encoding="utf-8"))
        u = joblib.load(config.LAYOUT_DIR / "umap.joblib")
        self.umap, self.center, self.scale = u["umap"], u["center"], u["scale"]
        self.rot, self.shift = u.get("rot", np.eye(3)), u.get("shift", np.zeros(3))  # 重建時對齊上一版的旋轉與平移
        notes, self.M = store.note_vectors()
        self.ids = [n["note_id"] for n in notes]
        self.row = {i: k for k, i in enumerate(self.ids)}
        self.xyz = {p["id"]: np.array(p["xyz"]) for p in self.layout["points"]}
        self.docs = {}
        for ch in sorted(store.all_chunks(with_vectors=False), key=_chunk_key):
            d = self.docs.setdefault(ch["note_id"], {k: ch[k] for k in ("title", "topic", "theme")} | {"chunks": {}})
            d["chunks"][ch["chunk_id"]] = ch["text"]
        self._lex = None
        # 知識庫主要語言：LLM 改寫查詢時要翻成這個語言
        from .ingest import chunk_size
        sample = "".join(t for d in list(self.docs.values())[:50] for t in list(d["chunks"].values())[:3])
        self.lang = "English" if chunk_size(sample) == config.CHUNK_CHARS_LATIN else "Traditional Chinese"

    @property
    def lex(self) -> lexical.BM25:
        """BM25 索引：第一次搜尋時建立，寫入後作廢重建（7 千段約 1 秒）。"""
        if self._lex is None:
            keys = [cid for d in self.docs.values() for cid in d["chunks"]]
            texts = [f"{d['title']}\n{t}" for d in self.docs.values() for t in d["chunks"].values()]
            self._lex = lexical.BM25(keys, texts)
        return self._lex

    # ── M4 單筆寫入：只改記憶體裡的索引與 layout.json，不重算 UMAP ──
    def point(self, nid: str) -> dict | None:
        return next((p for p in self.layout["points"] if p["id"] == nid), None)

    def _resize(self, cid: str, d: int):
        cl = {c["id"]: c for c in self.layout["clusters"]}
        c = cl.get(cid)
        while c:  # 概念星團與所屬領域一起加減
            c["size"] = max(0, c.get("size", 0) + d)
            c = cl.get(c.get("parent"))

    def drop(self, nid: str) -> dict | None:
        """從索引移除一則筆記，回傳它原本的版面點。"""
        p = self.point(nid)
        if nid in self.row:
            k = self.row[nid]
            self.M = np.delete(self.M, k, axis=0)
            self.ids.pop(k)
            self.row = {i: j for j, i in enumerate(self.ids)}
        self.xyz.pop(nid, None)
        self.docs.pop(nid, None)
        self._lex = None
        if p:
            self.layout["points"].remove(p)
            self._resize(p["cluster"], -1)
        return p

    def put(self, nid: str, v: np.ndarray, point: dict, doc: dict):
        self.M = np.vstack([self.M, v[None, :]]) if len(self.ids) else v[None, :]
        self.ids.append(nid)
        self.row[nid] = len(self.ids) - 1
        self.xyz[nid] = np.array(point["xyz"])
        self.docs[nid] = doc
        self._lex = None
        self.layout["points"].append(point)
        self._resize(point["cluster"], +1)

    def save(self):
        """先寫暫存檔再改名，寫到一半中斷也不會留下壞掉的 layout.json。"""
        p = config.LAYOUT_DIR / "layout.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.layout, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def to_xyz(self, v: np.ndarray) -> list[float]:
        y = self.umap.transform(v[None, :])[0]
        return [round(float(a), 2) for a in ((y - self.center) * self.scale) @ self.rot + self.shift]  # 先轉 Python float 再取兩位，避免 float32 尾數

    def doc(self, nid: str) -> dict | None:
        d = self.docs.get(nid)
        if not d:
            return None
        ids, parts = list(d["chunks"]), list(d["chunks"].values())
        from .ingest import sections  # 延遲載入：ingest 會載入 search 用不到的東西
        return {"id": nid, "title": d["title"], "topic": d["topic"], "theme": d["theme"],
                "text": "".join(parts),
                "chunks": [{"id": i, "section": s, "text": t} for i, s, t in zip(ids, sections(parts), parts)]}


def _hops(ix: Index, qv: np.ndarray) -> list[dict]:
    """示意 HNSW：上層稀疏、下層完整的近鄰圖上，貪婪地走向和查詢更相似的鄰居。"""
    sims = ix.M @ qv
    n = len(ix.ids)
    layers = [list(range(0, n, 11)), list(range(0, n, 3)), list(range(n))]
    cur, out = layers[0][0], []
    for li, L in enumerate(layers):
        for _ in range(6):
            nb = sorted((j for j in L if j != cur), key=lambda j: -float(ix.M[j] @ ix.M[cur]))[:4]
            better = [j for j in nb if sims[j] > sims[cur]]
            if not better:
                break
            nxt = max(better, key=lambda j: sims[j])
            out.append({"from": ix.ids[cur], "to": ix.ids[nxt], "layer": li, "sim": round(float(sims[nxt]), 4)})
            cur = nxt
    if not out:  # 入口就是最近點：至少留一筆，讓前端知道從哪裡開始
        out.append({"from": ix.ids[cur], "to": ix.ids[cur], "layer": 2, "sim": round(float(sims[cur]), 4)})
    return out


def _snippet(text: str, limit: int = 100) -> str:
    """切塊的第一句有內容的話：先跳過 Markdown 標題行（標題只是主題，內文才回答問題），
    去掉 Markdown 記號，在句末標點或換行處斷開，最多 limit 字。"""
    body = "\n".join(l for l in text.splitlines() if not re.match(r"\s*#{1,6} ", l))
    for src in (body, text):
        for line in re.split(r"[。！？!?\n]", src):
            line = re.sub(r"^[\s#>*\-|+\d.、)]+|\*\*|__|`", "", line).strip()
            if len(line) >= 6:
                return line if len(line) <= limit else line[:limit] + "…"
    return text.strip()[:limit]


def _answer(ix: Index, top: list[dict]) -> dict:
    """離線回答：摘錄被引用筆記中「被比對到的那個切塊」的第一句（M5 有 API 金鑰時改由 LLM 生成）。"""
    floor = max(CITE_MIN, top[0]["score"] * CITE_REL)
    cites = [t for t in top if t["score"] >= floor] or [top[0]]
    parts = []
    for t in cites[:3]:
        d = ix.docs[t["id"]]
        parts.append(f"〈{d['title']}〉提到：{_snippet(d['chunks'][t['chunk_id']])}。")
    return {"text": "從你的筆記來看，" + "".join(parts), "cites": [t["id"] for t in cites], "generator": "rule"}


def _glossary() -> dict[str, str]:
    """譯名表（中文 → 原文），來自資料檔；檔案改了就重讀。"""
    try:
        mt = config.GLOSSARY_PATH.stat().st_mtime
    except OSError:
        return {}
    if _gl.get("mt") != mt:
        _gl.update(mt=mt, map=json.loads(config.GLOSSARY_PATH.read_text(encoding="utf-8")))
    return _gl["map"]


_gl: dict = {}


def expand(q: str) -> list[str]:
    """問題裡的中文譯名換成原文補在後面：多語模型認得「Dumbledore」，不一定認得台灣譯名「鄧不利多」。
    長的詞先比對，避免「死神的聖物」裡又比對到別的短詞。"""
    out, rest = [], q
    for zh, en in sorted(_glossary().items(), key=lambda kv: -len(kv[0])):
        if zh in rest:
            rest = rest.replace(zh, " ")
            if en not in out:
                out.append(en)
    return out


def retrieve(ix: Index, qx: str, qv: np.ndarray, hybrid: bool | None = None, k: int = N_CAND) -> list[dict]:
    """切塊層級的混合檢索：向量與 BM25 各取前 3k 段，用 RRF 合併，再依筆記取最高分的那段。
    向量擅長意思相近的說法，BM25 擅長專有名詞；兩路都排前面的段落分數最高。"""
    hybrid = config.HYBRID if hybrid is None else hybrid
    vec = [p["chunk_id"] for p, _ in store.search(qv, k * 3)]
    lex = [c for c, _ in ix.lex.top(qx, k * 3)] if hybrid else []
    fused = lexical.rrf(vec, lex)
    vs, ls = set(vec), set(lex)
    best: dict[str, dict] = {}
    for cid, s in sorted(fused.items(), key=lambda kv: -kv[1]):
        nid = cid.rpartition("#")[0]
        if nid in ix.docs and nid not in best:
            best[nid] = {"id": nid, "score": s, "chunk_id": cid,
                         "via": [v for v, S in (("vec", vs), ("bm25", ls)) if cid in S]}
    cand = list(best.values())[:k]
    top = cand[0]["score"] if cand else 1
    for c in cand:
        c["score"] = round(c["score"] / top, 4)
    return cand


def rerank(ix: Index, qx: str, cand: list[dict], model=None) -> list[dict]:
    """交叉編碼器逐一比對查詢與候選切塊（附筆記標題），依分數重排。"""
    texts = [f"{ix.docs[c['id']]['title']}\n{ix.docs[c['id']]['chunks'][c['chunk_id']]}" for c in cand]
    scores = (model or models.rerank)(qx, texts)
    return sorted(({"id": c["id"], "score": round(s, 4), "chunk_id": c["chunk_id"]} for c, s in zip(cand, scores)),
                  key=lambda r: -r["score"])


class Tracer:
    """收集一次搜尋的事件；on_event 讓 M3 的 WebSocket 邊產生邊推送。"""

    def __init__(self, on_event=None):
        self.tid = uuid.uuid4().hex[:12]
        self.t0 = time.perf_counter()
        self.events: list[dict] = []
        self.on_event = on_event

    def __call__(self, type_: str, **data):
        e = {"trace_id": self.tid, "seq": len(self.events), "t_ms": round((time.perf_counter() - self.t0) * 1000, 1),
             "type": type_, **data}
        self.events.append(e)
        if self.on_event:
            self.on_event(e)

    def save(self):
        config.TRACE_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.TRACE_DIR / f"{self.tid}.jsonl", "w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")


def _qx(q: str, terms: list[str]) -> str:
    return f"{q}（{', '.join(terms)}）" if terms else q


def _direct(ix: Index, q: str, emit: Tracer):
    with _lock:
        terms = expand(q)
        qx = _qx(q, terms)
        qv = models.embed_query(qx)
        emit("query.embedded", xyz=ix.to_xyz(qv), dim=int(qv.shape[0]), model=config.EMBED_MODEL, expanded=terms, sub=None)
        for h in _hops(ix, qv):
            emit("index.hop", simulated=True, **h)
        cand = retrieve(ix, qx, qv)
        emit("retrieve.candidates", items=cand, sub=None)
        top = rerank(ix, qx, cand)[:N_TOP]
        emit("rerank.done", items=top, model=config.RERANK_MODEL)
        emit("answer.cited", **_answer(ix, top))


def _agent(ix: Index, q: str, emit: Tracer):
    """LLM 改寫 → 每個子查詢各自檢索 → RRF 合併 → 重排 → LLM 回答。LLM 呼叫時不持有鎖，免得擋住別的搜尋。"""
    terms = expand(q)
    try:
        qs, ms = llm.rewrite(q, ix.lang, terms)
        emit("llm.rewrite", queries=qs, lang=ix.lang, model=llm.status()["model"], ms=ms)
    except llm.LLMError as e:
        emit("llm.error", stage="rewrite", message=str(e))
        qs = [q]
    with _lock:
        lists = []
        for k, sq in enumerate(qs):
            sx = _qx(sq, terms) if sq == q else sq  # 改寫失敗時退回原問題，照 direct 補上譯名
            qv = models.embed_query(sx)
            emit("query.embedded", xyz=ix.to_xyz(qv), dim=int(qv.shape[0]), model=config.EMBED_MODEL,
                 expanded=terms if sx != sq else [], sub=k, q=sq)
            if k == 0:
                for h in _hops(ix, qv):
                    emit("index.hop", simulated=True, **h)
            cand = retrieve(ix, sx, qv)
            emit("retrieve.candidates", items=cand, sub=k)
            lists.append(cand)
        if len(lists) > 1:
            fused = lexical.rrf(*[[c["id"] for c in L] for L in lists])
            first = {}
            for L in lists:
                for c in L:
                    first.setdefault(c["id"], c)
            order = sorted(fused, key=lambda i: -fused[i])[:N_CAND]
            top_s = fused[order[0]]
            merged = [{**first[i], "score": round(fused[i] / top_s, 4)} for i in order]
            emit("retrieve.merged", items=merged)
        else:
            merged = lists[0]
        rq = f"{q}\n{qs[0]}" if qs and qs[0] != q else _qx(q, terms)
        top = rerank(ix, rq, merged)[:N_TOP]
        emit("rerank.done", items=top, model=config.RERANK_MODEL)
        passages = [{"title": ix.docs[t["id"]]["title"], "text": ix.docs[t["id"]]["chunks"][t["chunk_id"]]} for t in top]
    try:
        text, used = llm.answer(q, passages)
        emit("answer.cited", text=text, cites=[top[n - 1]["id"] for n in used], generator="llm",
             model=llm.status()["model"])
    except llm.LLMError as e:
        emit("llm.error", stage="answer", message=str(e))
        emit("answer.cited", **_answer(ix, top))


def run(ix: Index, q: str, mode: str = "direct", on_event=None) -> tuple[str, list[dict]]:
    if mode == "agent" and not llm.backend():
        raise ValueError("沒有可用的 LLM，代理模式無法使用")
    emit = Tracer(on_event)
    emit("trace.start", q=q, mode=mode, n_points=len(ix.ids))
    (_agent if mode == "agent" else _direct)(ix, q, emit)
    emit("trace.end", ms=round((time.perf_counter() - emit.t0) * 1000, 1))
    emit.save()
    return emit.tid, emit.events


def load_trace(tid: str) -> list[dict] | None:
    if not tid.isalnum():
        return None
    p = config.TRACE_DIR / f"{tid}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else None


def list_traces(limit: int = 30) -> list[dict]:
    if not config.TRACE_DIR.exists():
        return []
    files = sorted(config.TRACE_DIR.glob("*.jsonl"), key=lambda p: -p.stat().st_mtime)[:limit]
    out = []
    for p in files:
        first = json.loads(p.open(encoding="utf-8").readline())
        out.append({"trace_id": p.stem, "q": first.get("q"), "mode": first.get("mode"), "mtime": int(p.stat().st_mtime)})
    return out
