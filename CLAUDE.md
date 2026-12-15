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
Qdrant 本機嵌入模式（QdrantClient(path=QDRANT_PATH)）、bge-m3 嵌入（多語，1024 維；中文問題能找到英文內容）、bge-reranker-v2-m3 重排（多語）、
umap-learn + scikit-learn HDBSCAN、FastAPI + WebSocket、Claude API（選用，金鑰在 .env）。
前端先沿用 prototype/ 的無建置純 JS（canvas 2D）；超過約 3,000 點再換 Three.js。

## 契約（先改契約再改程式）
- GET /api/layout → {version, points:[{id,title,xyz,cluster,ax}], clusters:[{id,level,name,parent,centroid,axis,size}], samples:[q]}
  - samples：搜尋框下的範例問題，來自資料檔（見下方「資料檔格式」）；沒有就由前端用預設
  - level 1＝概念星團（id `c*`，parent 指向領域）、level 2＝領域（id `g*`，parent null）
  - axis：概念星團的主軸兩端標籤 [左, 右]（成員在嵌入空間第一主成分的兩端筆記）；point.ax 是該點在主軸上的位置 0–1，供「展開星團」排列
- POST /api/search {q, mode:"direct"|"agent"} → {trace_id}：同步跑完，事件存 data/traces/<id>.jsonl，以 GET /api/traces/<id> 取回重播（WS 連不上時的退路）
- WS /ws（M3）：
  - 用戶端送 {type:"search", q, mode} → 伺服器邊產生邊推送該次搜尋的事件（格式同 trace），以 trace.end 結束；失敗送 {type:"error", message}
  - 伺服器向所有連線廣播寫入事件（doc.upserted／doc.deleted／layout.rebuilt），附 client＝發起寫入的分頁（HTTP 標頭 X-Client-Id），分頁據此略過自己的寫入
  - 前端邊收邊播：播到最新一筆就等下一筆；斷線 3 秒後重連，連不上就改用 POST＋GET
- GET /api/status → {llm:{backend:"api"|"cli"|null, model}}：前端據此決定能不能開代理模式
- 兩種模式（M5）：
  - direct：完全離線。嵌入 → 檢索 → 重排 → 規則摘錄（generator "rule"）
  - agent：LLM 先把問題改寫成知識庫語言的查詢（Q1、Q2），各自檢索後合併，重排，再由 LLM 依前 5 段用繁體中文回答並標注引用（generator "llm"）。
    沒有可用的 LLM 時 POST /api/search 回 400；過程中 LLM 失敗則發 llm.error 並退回離線做法（改寫失敗→只用原問題；回答失敗→規則摘錄）
  - LLM 後端：有 ANTHROPIC_API_KEY 用 Anthropic API（anthropic SDK），否則若有 claude CLI 用 `claude -p`；LLM=off 關閉。模型 LLM_MODEL（預設 claude-opus-5-5）
- GET /api/traces → 最近的搜尋 [{trace_id,q,mode,mtime}]；GET /api/docs/<id> → {id,title,topic,theme,text,chunks:[{id,section,text}]}（chunks 依序，串起來等於 text）
- 寫入（M4）：
  - GET /api/docs → 筆記清單 [{id,title,cluster,chars,chunks}]
  - POST /api/docs {title(1–200), text(≤100000), topic?, theme?} → doc.upserted 事件；id 由伺服器配（n### 接續編號）
  - PUT /api/docs/<id> {title, text, topic?, theme?} → doc.upserted 事件（prev_cluster 為修改前的星團）
  - DELETE /api/docs/<id> → doc.deleted 事件
  - POST /api/layout/rebuild → layout.rebuilt 事件；前端接著重新取 /api/layout
  - GET /api/export → 全部筆記 [{id,title,topic,theme,text}]，格式同 samples/notes.json，可再 ingest
  - 寫入事件另附加到 data/writes.jsonl，並經 WS /ws 廣播
  - 放置規則：xyz＝存下的 UMAP transform()；星團＝嵌入空間最近 5 則筆記的多數星團（同票取最近者）；
    ax＝同星團鄰居 ax 的相似度加權平均。星團的中心與名稱在重建前不變，size 會更新。
- 事件（皆含 trace_id、seq、t_ms、type）：
  - trace.start {q,mode,n_points}
  - llm.rewrite {queries:[Q1,Q2], lang, model, ms}（agent）：Q1＝問題忠實翻成知識庫語言（lang），Q2＝描述「答案所在段落」的查詢；重排用「原問題＋Q1」
  - llm.error {stage:"rewrite"|"answer", message}（agent）：LLM 失敗，改走離線做法
  - query.embedded {xyz,dim,model,expanded:[原文詞],sub}：sub＝agent 模式的子查詢序號（0 起；direct 為 null）；xyz 由存下的 UMAP transform() 算出；expanded＝依譯名表補在問題後面的原文詞（嵌入與重排都用補過的問題）
  - index.hop {from,to,layer,sim,simulated:true}：Qdrant 不公開 HNSW 走訪路徑，以真實相似度在分層近鄰圖上貪婪走訪示意
  - retrieve.candidates {items:[{id,score,chunk_id,via:["vec"|"bm25"]}],sub}：agent 模式每個子查詢各發一次；之後 retrieve.merged {items}＝各子查詢以 RRF 合併的前 20。切塊檢索（HYBRID=1 時向量＋BM25 以 RRF 融合）後依筆記取最高分，前 20；score 以第一名為 1
  - rerank.done {items:[{id,score,chunk_id}],model}：交叉編碼器分數 0–1，前 5；chunk_id 是該筆記被比對的切塊
  - answer.cited {text,cites:[id],generator:"rule"|"llm",model?}：llm 版的 text 內以 [1]…[5] 標注引用（對應 rerank.done 的順序），cites 是實際被標注的筆記；前 5 名中沒被引用的即「取回未引用」。rule 版摘錄被引用切塊的第一句（≤100 字）；重排分數 ≥0.2 且 ≥ 第一名 40% 才算引用
  - trace.end {ms}
  - 寫入（M4，不含 seq／t_ms）：
    - doc.upserted {id,title,xyz,cluster,ax,prev_cluster|null,chunks,neighbors:[id]}
    - doc.deleted {id,cluster}
    - layout.rebuilt {version,n_points,n_clusters}

## 資料檔格式（make ingest 讀的 JSON）
- 筆記陣列 [{id,title,topic?,theme?,text}]，或 {notes:[…], samples:[範例問題], glossary:{中文譯名:原文}}；samples、glossary 存到 data/samples.json、data/glossary.json
- 譯名表的用途：多語模型認得 Dumbledore，不一定認得台灣譯名「鄧不利多」；問題裡出現譯名就把原文補在後面（長詞優先比對）
- theme＝領域層的命名依據（例如書名）；topic＝概念星團的命名依據。沒有 topic 時，概念星團用 c-TF-IDF 從切塊內文抓兩個最具代表性的專有名詞命名（例如「Dobby・Lockhart」），再沒有就用最靠近中心的筆記標題
- 書籍 txt → 資料檔：python -m server.books <txt> data/books.json（一章一則筆記；書的全文只放 data/，不進 git）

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
- 嵌入模型有 GPU（Apple MPS）就用，否則用 CPU；bge-m3 處理哈利波特七集（約 6,400 段）在 M4 的 GPU 上約 9 分鐘、CPU 約 26 分鐘。查詢不加指令前綴（只有 bge-zh 系列需要）。
- 檢索評測：`python -m server.evaluate samples/eval-hp.json [重排模型…]`（先停 make dev）。2026-12-15 哈利波特 22 題中文問題：
  只有向量＋v2-m3 命中@5 77%、MRR 0.51；bge-reranker-base 只有 73%／0.37（第一名命中比不重排還差）；
  加 BM25 混合反而降到 68%（譯名表補上的 Harry、Dumbledore 幾乎每段都有，擠掉向量候選），所以 HYBRID 預設關閉；
  每則筆記重排 2–3 段沒有更好。剩下答錯的多是抽象問題（疤痕怎麼來、佛地魔怎麼復活），要靠 M5 的 LLM 改寫查詢。
- 舊紀錄：範例資料 bge-small 的近鄰只有約三成同主題（bge-base 約四成），分群不會和人工標的 topic 完全一致，這是嵌入本身的特性，不要硬調。
- 切塊（server/ingest.py chunks）：依序在 Markdown 標題、空行、換行、句末標點（含英文 . ! ?）、逗號切開，再合併到約 300 字（以中文為主）或 1000 字元（以拉丁字母為主，約 200 個英文字）；標題處一定開新塊；仍過長就硬切。切塊串起來等於原文。嵌入時在內文前加上「筆記標題＋所在的標題路徑」（payload.section）。
- 網頁上的新增／修改／刪除直接寫進 Qdrant 與 layout.json，不需停機。**`make ingest` 會整批重建、覆蓋網頁上的變動**，要保留就先從清單頁「匯出 JSON」（/api/export），再 `python -m server.ingest <匯出檔>`。
- 筆記編號不重用：刪掉的編號記在 data/writes.jsonl，舊的搜尋紀錄才不會指到別則筆記。
- 重建版面（網頁按鈕或 make layout）會把新版面旋轉、平移對齊上一版：只多一則筆記時星的位移中位數約 40（半徑 300），沒變動時完全不動。星團與領域的分法仍可能改變——範例只有幾十則，分群本來就敏感。
- Hugging Face 新版把模型檔存在共用的 `.cache/hf/hub/blobs/`，刪 models-- 資料夾不會釋放空間。

## 里程碑
M0 環境 ✅ → M1 真實版面 ✅ → M2 搜尋與重播（播放控制列）✅ → M3 WebSocket 即時 ✅ → M4 寫入同步 ✅ →
M5 LLM 代理模式（Q1/Q2、取回未引用 vs 被引用）✅（已用模擬 LLM 驗證流程；真實 LLM 待登入後跑 evaluate --agent）→ M6 Three.js → M7 外部 RAG 轉接器
