# 星雲 RAG

把 RAG 知識庫畫成可旋轉的 3D 星雲：每則筆記是一顆星，語意相近的聚成星團。
搜尋時可以一步步慢速重播檢索過程——問題被嵌入成哪一點、取回了哪些候選、重排後誰勝出、答案引用了哪幾則。

自己做的簡易 RAG 伺服器（FastAPI＋Qdrant 本機模式）加上無建置的純 JS 前端。**完全離線可用、不需要 API 金鑰**；
有 Anthropic API 金鑰或登入的 `claude` 指令時，可以再開「LLM 代理模式」。

https://github.com/user-attachments/assets/fe5167c2-f909-4744-b3c8-5628da1fbc23

| 星雲（筆記層） | 概念星團 |
|---|---|
| ![星雲](docs/screenshots/desktop-nebula.jpg) | ![概念星團](docs/screenshots/desktop-concepts.jpg) |

| 搜尋與重播（桌面） | 手機 |
|---|---|
| ![搜尋](docs/screenshots/desktop-search.jpg) | <img src="docs/screenshots/mobile-search.jpg" width="300" alt="手機版搜尋"> |

影片與截圖用的資料是《哈利波特》1–7 集英文原文（一章一則、共 227 則），用中文提問。

## 功能

- **三層星雲**：筆記 → 概念星團 → 領域；UMAP 降到 3D、HDBSCAN 分群，星團名稱由 c-TF-IDF 自動取。
- **搜尋重播**：嵌入、HNSW 導航（示意）、取回候選、重新排序、生成答案，每一步都畫在星雲上，可暫停、逐步、調速、拖動進度。
- **跨語言檢索**：bge-m3 多語嵌入＋bge-reranker-v2-m3 多語重排，中文問題能找到英文段落；可另附譯名表（例如 分靈體 → Horcrux）補強專有名詞。
- **LLM 代理模式（選用）**：LLM 把問題改寫成知識庫語言的兩句查詢（Q1 直譯、Q2 描述答案所在段落），各自檢索後合併，再用繁體中文回答並以 [n] 標注引用。
- **即時**：WebSocket 邊算邊播；多個分頁的新增、修改、刪除即時同步。
- **增刪改**：新增筆記、匯入 Markdown／文字檔，長文自動切段（中文約 300 字、英文約 1000 字一段），單筆寫入不重排整個星雲。

## 快速開始

需要 Python 3.12（有 [uv](https://github.com/astral-sh/uv) 會優先用）。所有套件、模型快取、資料都留在本資料夾（`.venv/`、`.cache/`、`data/`），`make uninstall` 全部移除。

```sh
make setup            # 建 .venv、裝套件、複製 .env.example → .env（PyTorch 會讓 .venv 有數 GB）
make ingest           # 匯入範例筆記 samples/notes.json；第一次會下載嵌入與重排模型
make layout           # 算 3D 版面與星團
make dev              # http://127.0.0.1:8000
```

Qdrant 本機模式一次只能一個程序開啟：`ingest`、`layout`、`evaluate` 之前先停掉 `make dev`。

### 用自己的資料

- 筆記：JSON 陣列 `[{id, title, text, topic?, theme?}]`，或 `{notes, samples, glossary}`（samples＝搜尋框下的範例問題，glossary＝中文譯名 → 原文）。`make ingest NOTES=路徑`。
- 書籍：`make books TXT=書.txt` 會把一本 txt 切成一章一則（`server/books.py` 目前針對哈利波特 1–7 英文合輯的章節格式），再 `make ingest NOTES=data/books.json && make layout`。書籍原文有版權，**不隨本 repo 提供**，請自備；`.gitignore` 已排除 `data/` 與 `*.txt`。

### LLM 代理模式（選用）

在 `.env` 設 `ANTHROPIC_API_KEY`，或沒有金鑰但本機有登入的 `claude` 指令（Claude Code），搜尋框旁的「LLM」按鈕就會啟用。
`LLM=off` 關閉；`LLM_MODEL` 預設 `claude-opus-5-5`。LLM 失敗時自動退回離線做法。

## 檢索評測

`samples/eval-hp.json` 是 22 題中文問題＋正確章節：

```sh
.venv/bin/python -m server.evaluate samples/eval-hp.json            # 比較檢索與重排設定
.venv/bin/python -m server.evaluate samples/eval-hp.json --agent    # 比較 direct 與 LLM 代理模式
```

目前（離線、向量＋v2-m3 重排）：命中@5 77%、MRR 0.51。

## 進度

M0 環境 ✅ · M1 真實版面 ✅ · M2 搜尋與重播 ✅ · M3 WebSocket 即時 ✅ · M4 寫入同步 ✅ · M5 LLM 代理模式 ✅（真實 LLM 評測待跑）
· M6 Three.js（超過約 3,000 點再換）· M7 外部 RAG 轉接器

架構與 API 契約見 [CLAUDE.md](CLAUDE.md)、[server/README.md](server/README.md)、[web/README.md](web/README.md)。
