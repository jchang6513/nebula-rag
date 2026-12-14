"""FastAPI：/api/layout、/api/search、/api/traces、/api/docs，並提供 web/ 靜態檔。

WebSocket /ws 屬於 M3；M2 由前端以 GET /api/traces/<id> 取回事件後重播。
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, models, search, store

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (config.LAYOUT_DIR / "layout.json").exists():
        raise SystemExit("找不到版面，請先執行 make ingest 與 make layout")
    STATE["ix"] = search.Index()
    # 預先載入模型並暖機 UMAP transform（numba 第一次要編譯），第一次搜尋不用等
    STATE["ix"].to_xyz(models.embed_query("暖機"))
    models.rerank("暖機", ["暖機"])
    yield
    store.close()


app = FastAPI(title="星雲 RAG", lifespan=lifespan)


class SearchReq(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    mode: str = "direct"


@app.get("/api/layout")
def get_layout():
    return STATE["ix"].layout


@app.post("/api/search")
def post_search(req: SearchReq):
    if req.mode != "direct":
        raise HTTPException(400, "代理模式（agent）屬於 M5，尚未實作")
    tid, _ = search.run(STATE["ix"], req.q.strip(), req.mode)
    return {"trace_id": tid}


@app.get("/api/traces")
def get_traces():
    return search.list_traces()


@app.get("/api/traces/{tid}")
def get_trace(tid: str):
    ev = search.load_trace(tid)
    if ev is None:
        raise HTTPException(404, "找不到這次搜尋紀錄")
    return ev


@app.get("/api/docs/{nid}")
def get_doc(nid: str):
    d = STATE["ix"].doc(nid)
    if not d:
        raise HTTPException(404, "找不到這則筆記")
    return d


app.mount("/", StaticFiles(directory=config.ROOT / "web", html=True), name="web")
