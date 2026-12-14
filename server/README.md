後端程式（FastAPI）。
- config.py：讀 .env；HF_HOME 指到專案內 .cache/
- models.py：bge-small-zh 嵌入、bge-reranker 重排（延遲載入）
- store.py：Qdrant 本機嵌入模式（一次只能一個程序開啟）
- ingest.py：讀 samples/notes.json → 切塊、嵌入 → 寫入 Qdrant（整批重建；切塊與寫入函式也給 write.py 用）
- layout.py：讀全部向量 → UMAP 3D、HDBSCAN 兩層星團 → data/layout/layout.json 與 umap.joblib；重算後旋轉對齊上一版
- write.py（M4）：單筆新增／修改／刪除（UMAP transform 放點、最近 5 則多數決定星團，不動其他星）、重建版面、匯出；寫入事件記在 data/writes.jsonl
- search.py：一次搜尋＝一串事件（契約見 ../CLAUDE.md），存 data/traces/<id>.jsonl
- main.py：/api/layout、/api/search、/api/traces、/api/docs（GET／POST／PUT／DELETE）、/api/layout/rebuild、/api/export，並提供 web/ 靜態檔（/ws 屬於 M3）
