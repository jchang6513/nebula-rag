後端程式（FastAPI）。
- config.py：讀 .env；HF_HOME 指到專案內 .cache/
- models.py：bge-m3 多語嵌入、bge-reranker 重排（延遲載入；有 Apple GPU 就用 MPS）
- store.py：Qdrant 本機嵌入模式（一次只能一個程序開啟）
- ingest.py：讀資料檔（預設 samples/notes.json，`make ingest NOTES=…` 換檔）→ 切塊、嵌入 → 寫入 Qdrant（整批重建；切塊與寫入函式也給 write.py 用）
- books.py：書籍 txt → data/books.json，一章一則筆記（目前針對哈利波特 1–7 英文版合輯：GB18030 編碼、各集章節標記格式不同、第 2 集 OCR 缺標記的章依長度拆開）；`make books TXT=…`
- layout.py：讀全部向量 → UMAP 3D、HDBSCAN 兩層星團 → data/layout/layout.json 與 umap.joblib；重算後旋轉對齊上一版
- write.py（M4）：單筆新增／修改／刪除（UMAP transform 放點、最近 5 則多數決定星團，不動其他星）、重建版面、匯出；寫入事件記在 data/writes.jsonl
- search.py：一次搜尋＝一串事件（契約見 ../CLAUDE.md），存 data/traces/<id>.jsonl
- main.py：/api/layout、/api/search、/api/traces、/api/docs（GET／POST／PUT／DELETE）、/api/layout/rebuild、/api/export，並提供 web/ 靜態檔（/ws 屬於 M3）
