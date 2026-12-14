後端程式（FastAPI）。M0–M2 由 Claude Code 建立：
- ingest.py：讀 samples/notes.json → 切塊、嵌入 → 寫入 Qdrant
- layout.py：讀全部向量 → UMAP 3D、HDBSCAN 兩層星團 → data/layout/layout.json 與 UMAP 模型
- main.py：/api/layout、/api/search、/api/traces、/api/docs、/ws，並提供 web/ 靜態檔
