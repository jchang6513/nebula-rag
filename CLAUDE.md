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
- GET /api/layout → {version, points:[{id,title,xyz,cluster,ax}], clusters:[{id,level,name,parent,centroid,axis,size}]}
  - level 1＝概念星團（id `c*`，parent 指向領域）、level 2＝領域（id `g*`，parent null）
  - axis：概念星團的主軸兩端標籤 [左, 右]（成員在嵌入空間第一主成分的兩端筆記）；point.ax 是該點在主軸上的位置 0–1，供「展開星團」排列
- POST /api/search {q, mode:"direct"|"agent"} → {trace_id}；M2 先同步跑完，事件存 data/traces/<id>.jsonl，前端以 GET /api/traces/<id> 取回重播（M3 改經 WS /ws 即時推送）
- GET /api/traces → 最近的搜尋 [{trace_id,q,mode,mtime}]；GET /api/docs/<id> → {id,title,topic,theme,text}
- 事件（皆含 trace_id、seq、t_ms、type）：
  - trace.start {q,mode,n_points}
  - llm.rewrite（M5）
  - query.embedded {xyz,dim,model}：xyz 由存下的 UMAP transform() 算出
  - index.hop {from,to,layer,sim,simulated:true}：Qdrant 不公開 HNSW 走訪路徑，以真實相似度在分層近鄰圖上貪婪走訪示意
  - retrieve.candidates {items:[{id,score,chunk_id}]}：切塊檢索後依筆記取最高分，前 20
  - rerank.done {items:[{id,score}],model}：交叉編碼器分數 0–1，前 5
  - answer.cited {text,cites:[id],generator:"rule"|"llm"}：重排分數 ≥0.2 且 ≥ 第一名 40% 才算引用
  - trace.end {ms}
  - 寫入（M4）：doc.upserted、doc.deleted、layout.rebuilt

## 原則
- 視覺化是事件重播：每一格只用當下已知的資訊；候選出現前不得暗示答案。示意步驟標 simulated。
- 一般寫入用存下的 UMAP 模型 transform() 放新點，不重算版面；重建版面由使用者手動觸發。
- 沒有 API 金鑰也要能完整離線跑。介面文字為繁體中文。
- prototype/index.html 是外觀與互動規格：保留動畫順序、冷光全像配色、樣式圖層。

## 執行
```
make setup     # 第一次：建 .venv（Python 3.12）、複製 .env
make ingest    # 筆記 → 切塊、嵌入 → Qdrant（第一次會下載模型）
make layout    # UMAP 3D ＋ 兩層星團 → data/layout/
make dev       # http://127.0.0.1:8000
```
- Qdrant 本機模式一個資料夾只能被一個程序開啟：跑 ingest／layout 前先停掉 make dev。
- 網址加 `?t=<trace_id>` 可重播存下的搜尋；重播時空白鍵播放／暫停，左右鍵逐步。
- 範例資料 bge-small 的近鄰只有約三成同主題（bge-base 約四成），分群不會和人工標的 topic 完全一致，這是嵌入本身的特性，不要硬調。
- Hugging Face 新版把模型檔存在共用的 `.cache/hf/hub/blobs/`，刪 models-- 資料夾不會釋放空間。

## 里程碑
M0 環境 ✅ → M1 真實版面 ✅ → M2 搜尋與重播（播放控制列）✅ → M3 WebSocket 即時 → M4 寫入同步 →
M5 LLM 代理模式（Q1/Q2、取回未引用 vs 被引用）→ M6 Three.js → M7 外部 RAG 轉接器
