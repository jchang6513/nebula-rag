"""FastAPI：/api/layout、/api/search、/api/traces、/api/docs（含 M4 寫入）、/api/export，並提供 web/ 靜態檔。

WebSocket /ws 屬於 M3；M2 由前端以 GET /api/traces/<id> 取回事件後重播。
"""
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, llm, models, search, store, write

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


@app.exception_handler(write.WriteError)
def write_error(_: Request, e: write.WriteError):
    return JSONResponse({"detail": str(e)}, status_code=e.status)


class DocReq(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(default="", max_length=100000)
    topic: str | None = Field(default=None, max_length=50)
    theme: str | None = Field(default=None, max_length=50)


class SearchReq(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    mode: str = "direct"


@app.get("/api/layout")
def get_layout():
    try:
        samples = json.loads(config.SAMPLES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        samples = []
    return {**STATE["ix"].layout, "samples": samples}


@app.post("/api/search")
def post_search(req: SearchReq):
    if req.mode not in ("direct", "agent"):
        raise HTTPException(400, "mode 只能是 direct 或 agent")
    try:
        tid, _ = search.run(STATE["ix"], req.q.strip(), req.mode)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"trace_id": tid}


@app.get("/api/status")
def get_status():
    return {"llm": llm.status()}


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


@app.get("/api/docs")
def list_docs():
    return write.listing(STATE["ix"])


@app.post("/api/docs")
def create_doc(req: DocReq):
    return write.upsert(STATE["ix"], None, req.title, req.text, req.topic, req.theme)


@app.put("/api/docs/{nid}")
def update_doc(nid: str, req: DocReq):
    return write.upsert(STATE["ix"], nid, req.title, req.text, req.topic, req.theme)


@app.delete("/api/docs/{nid}")
def delete_doc(nid: str):
    return write.delete(STATE["ix"], nid)


@app.post("/api/layout/rebuild")
def rebuild_layout():
    STATE["ix"], ev = write.rebuild()
    return ev


@app.get("/api/export")
def export_docs():
    return JSONResponse(write.export(STATE["ix"]),
                        headers={"Content-Disposition": 'attachment; filename="notes-export.json"'})


app.mount("/", StaticFiles(directory=config.ROOT / "web", html=True), name="web")
