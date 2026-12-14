後端程式（FastAPI）。
- config.py：讀 .env；HF_HOME 指到專案內 .cache/
- models.py：bge-small-zh 嵌入、bge-reranker 重排（延遲載入）
- store.py：Qdrant 本機嵌入模式（一次只能一個程序開啟）
- ingest.py：讀 samples/notes.json → 切塊、嵌入 → 寫入 Qdrant
- layout.py：讀全部向量 → UMAP 3D、HDBSCAN 兩層星團 → data/layout/layout.json 與 umap.joblib
- search.py：一次搜尋＝一串事件（契約見 ../CLAUDE.md），存 data/traces/<id>.jsonl
- main.py：/api/layout、/api/search、/api/traces、/api/docs，並提供 web/ 靜態檔（/ws 屬於 M3）
