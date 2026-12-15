"""FastAPI：/api/layout、/api/search、/api/traces、/api/docs（含 M4 寫入）、/api/export，並提供 web/ 靜態檔。

WebSocket /ws 屬於 M3；M2 由前端以 GET /api/traces/<id> 取回事件後重播。
"""
import asyncio
import json
from contextlib import asynccontextmanager

import anyio

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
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
def create_doc(req: DocReq, request: Request):
    return _announce(write.upsert(STATE["ix"], None, req.title, req.text, req.topic, req.theme), request)


@app.put("/api/docs/{nid}")
def update_doc(nid: str, req: DocReq, request: Request):
    return _announce(write.upsert(STATE["ix"], nid, req.title, req.text, req.topic, req.theme), request)


@app.delete("/api/docs/{nid}")
def delete_doc(nid: str, request: Request):
    return _announce(write.delete(STATE["ix"], nid), request)


@app.post("/api/layout/rebuild")
def rebuild_layout(request: Request):
    STATE["ix"], ev = write.rebuild()
    return _announce(ev, request)


# ── M3：WebSocket。搜尋事件邊產生邊推送；寫入事件廣播給所有分頁 ──
CLIENTS: set[WebSocket] = set()


async def _broadcast(ev: dict):
    for ws in list(CLIENTS):
        try:
            await ws.send_json(ev)
        except Exception:  # 連線已斷
            CLIENTS.discard(ws)


def _announce(ev: dict, request: Request) -> dict:
    """同步端點（在 anyio 的工作執行緒裡）寫入成功後廣播；附上發起分頁的代號，讓它略過自己的事件。"""
    if CLIENTS:
        anyio.from_thread.run(_broadcast, {**ev, "client": request.headers.get("x-client-id")})
    return ev


async def _stream_search(ws: WebSocket, q: str, mode: str):
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    fut = loop.run_in_executor(None, lambda: search.run(STATE["ix"], q, mode,
                                                       lambda e: loop.call_soon_threadsafe(queue.put_nowait, e)))
    while not (fut.done() and queue.empty()):
        try:
            e = await asyncio.wait_for(queue.get(), 0.2)
        except asyncio.TimeoutError:
            continue
        await ws.send_json(e)
    if fut.exception():
        await ws.send_json({"type": "error", "message": str(fut.exception())})


@app.websocket("/ws")
async def websocket(ws: WebSocket):
    await ws.accept()
    CLIENTS.add(ws)
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") != "search":
                continue
            q, mode = str(msg.get("q", "")).strip()[:500], msg.get("mode", "direct")
            if not q or mode not in ("direct", "agent"):
                await ws.send_json({"type": "error", "message": "需要問題，mode 只能是 direct 或 agent"})
                continue
            await _stream_search(ws, q, mode)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        CLIENTS.discard(ws)


@app.get("/api/export")
def export_docs():
    return JSONResponse(write.export(STATE["ix"]),
                        headers={"Content-Disposition": 'attachment; filename="notes-export.json"'})


app.mount("/", StaticFiles(directory=config.ROOT / "web", html=True), name="web")
