# 星雲 RAG

把 RAG 知識庫畫成 3D 星雲，並能一步步慢速重播搜尋與 LLM 檢索。完整規格見交接文件：
https://claude.ai/artifact/MCWVTfJ8BqAvhAN1ecbXNZ （可匯出成 Markdown，覆蓋本檔或存成 docs/HANDOFF.md）

## 環境界線（必守）
- 所有套件、資料、模型快取都留在本資料夾：`.venv/`、`data/`、`.cache/`。
- 不用 sudo、不全域 pip install、不裝 Docker 或系統服務。依賴寫進 requirements.txt。
- `make setup` / `make ingest` / `make layout` / `make dev` / `make uninstall`。
- 新產生的資料夾要同時加進 .gitignore 與 `make uninstall`。
- 注意：sentence-transformers 會裝 PyTorch，.venv 可能數 GB，屬正常。

## 技術選擇
Qdrant 本機嵌入模式（QdrantClient(path=QDRANT_PATH)）、bge-small-zh-v1.5 嵌入、bge-reranker-base 重排、
umap-learn + scikit-learn HDBSCAN、FastAPI + WebSocket、Claude API（選用，金鑰在 .env）。
前端先沿用 prototype/ 的無建置純 JS（canvas 2D）；超過約 3,000 點再換 Three.js。

## 契約（先改契約再改程式）
- GET /api/layout → {version, points:[{id,title,xyz,cluster}], clusters:[{id,name,parent,centroid,axis}]}
- POST /api/search {q, mode:"direct"|"agent"} → {trace_id}；事件經 WS /ws 推送，並存 data/traces/<id>.jsonl
- 事件（皆含 trace_id、seq、t_ms）：trace.start、llm.rewrite、query.embedded、index.hop(simulated:true)、
  retrieve.candidates、rerank.done、answer.cited、trace.end；寫入：doc.upserted、doc.deleted、layout.rebuilt

## 原則
- 視覺化是事件重播：每一格只用當下已知的資訊；候選出現前不得暗示答案。示意步驟標 simulated。
- 一般寫入用存下的 UMAP 模型 transform() 放新點，不重算版面；重建版面由使用者手動觸發。
- 沒有 API 金鑰也要能完整離線跑。介面文字為繁體中文。
- prototype/index.html 是外觀與互動規格：保留動畫順序、冷光全像配色、樣式圖層。

## 里程碑
M0 環境 → M1 真實版面 → M2 搜尋與重播（播放控制列）→ M3 WebSocket 即時 → M4 寫入同步 →
M5 LLM 代理模式（Q1/Q2、取回未引用 vs 被引用）→ M6 Three.js → M7 外部 RAG 轉接器
