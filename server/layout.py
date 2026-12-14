"""全部向量 → UMAP 3D ＋ HDBSCAN 兩層星團 → data/layout/layout.json 與 UMAP 模型。用法：python -m server.layout"""
import json
import math
import re
import time
from collections import Counter

import joblib
import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering

from . import config, store

RADIUS = 300  # 世界座標：95% 的星落在這個半徑內（前端原型的尺度）


def _assign_noise(labels: np.ndarray, X: np.ndarray) -> np.ndarray:
    """HDBSCAN 的雜訊點（-1）歸到最近的星團中心；全是雜訊時整批算一群。"""
    labels = labels.copy()
    ids = sorted(set(labels) - {-1})
    if not ids:
        return np.zeros(len(labels), dtype=int)
    C = np.stack([X[labels == i].mean(0) for i in ids])
    for j in np.where(labels == -1)[0]:
        labels[j] = ids[int(np.argmin(np.linalg.norm(C - X[j], axis=1)))]
    remap = {old: new for new, old in enumerate(sorted(set(labels)))}
    return np.array([remap[l] for l in labels])


def _name(members: list[dict], key: str, fallback: str, mix: bool = False) -> str:
    """有 topic／theme 中繼資料且過半一致就用它；mix=True（領域層）時沒有過半就列前兩名，
    例如「科技／寫作」，比單一筆記標題更看得出領域涵蓋什麼；其餘用最靠近中心那則的標題。"""
    vals = [m.get(key) for m in members if m.get(key)]
    if vals:
        top = Counter(vals).most_common(2)
        if top[0][1] * 2 >= len(members):
            return top[0][0]
        if mix and len(top) > 1:
            return f"{top[0][0]}／{top[1][0]}"
    return fallback


def _keywords(groups: list[str], k: int = 2) -> list[str]:
    """每群內文的代表詞（c-TF-IDF）：只看專有名詞——大寫開頭、且全文中幾乎不以小寫出現的字，
    排除 The、But 這類句首字；在每一群都常見的（Harry、Ron）idf 趨近 0，自然排到後面。
    沒有英文專有名詞（中文筆記）就回傳空字串，由呼叫端退回其他命名方式。"""
    word = re.compile(r"\b[A-Z][a-z]{2,}(?:['’-][A-Za-z]+)?\b")
    allt = "\n".join(groups)
    caps = Counter(word.findall(allt))
    lower = Counter(re.findall(r"\b[a-z][a-z'’-]{2,}\b", allt))
    proper = {w for w, c in caps.items() if c >= 5 and c >= 9 * lower[w.lower()] and not w.endswith(("'s", "’s"))}
    tfs = [Counter(w for w in word.findall(g) if w in proper) for g in groups]
    df = Counter(w for tf in tfs for w in tf)
    out = []
    for tf in tfs:
        tot = sum(tf.values()) or 1
        sc = {w: c / tot * math.log(len(groups) / df[w]) for w, c in tf.items()}
        out.append("・".join(sorted((w for w in sc if sc[w] > 0), key=sc.get, reverse=True)[:k]))
    return out


def _align(ids: list[str], xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把新版面旋轉、平移到和上一版對齊（Procrustes），回傳 (旋轉矩陣 R, 平移 t)：對齊後＝xyz @ R + t。
    UMAP 每次重算的方向是任意的，範例資料只有幾十則，多一則就可能整張圖翻轉；
    對齊後星會留在原本的方位附近，使用者才認得出重建前後的對應。"""
    try:
        prev = {p["id"]: p["xyz"] for p in json.loads((config.LAYOUT_DIR / "layout.json").read_text(encoding="utf-8"))["points"]}
    except (OSError, ValueError, KeyError):
        prev = {}
    common = [i for i, nid in enumerate(ids) if nid in prev]
    if len(common) < 5:
        return np.eye(3), np.zeros(3)
    from scipy.linalg import orthogonal_procrustes
    A, B = xyz[common], np.array([prev[ids[i]] for i in common])
    R, _ = orthogonal_procrustes(A - A.mean(0), B - B.mean(0))
    return R, B.mean(0) - A.mean(0) @ R


def build():
    notes, M = store.note_vectors()
    n = len(notes)
    if n < 5:
        raise SystemExit("筆記太少（至少 5 則）")
    print(f"{n} 則筆記，UMAP 3D 中…")
    import umap  # 匯入很慢，放進函式裡
    reducer = umap.UMAP(n_components=3, n_neighbors=min(8, n - 1), min_dist=0.1,
                        metric="cosine", random_state=42, compatibility_layout=True)
    Y = reducer.fit_transform(M)
    center = Y.mean(0)
    scale = RADIUS / np.percentile(np.linalg.norm(Y - center, axis=1), 95)
    xyz = ((Y - center) * scale).astype(np.float64)
    R, t = _align([m["note_id"] for m in notes], xyz)
    xyz = xyz @ R + t

    # 第一層（概念）：在 3D 版面上分群，讓看到的群聚和星團一致
    fine = _assign_noise(HDBSCAN(min_cluster_size=3, min_samples=2).fit_predict(xyz), xyz)
    kf = fine.max() + 1
    # 第二層（領域）：用各概念星團在嵌入空間的中心再分群
    FC = np.stack([M[fine == i].mean(0) for i in range(kf)])
    coarse = np.zeros(kf, dtype=int)
    if kf >= 4:
        coarse = HDBSCAN(min_cluster_size=2, min_samples=1, metric="cosine").fit_predict(FC)
        if not 2 <= len(set(coarse) - {-1}) <= kf // 2:  # 星團太少時 HDBSCAN 常分不開，退回階層式分群
            coarse = AgglomerativeClustering(n_clusters=max(2, round(kf ** 0.5) + 1), metric="cosine",
                                             linkage="average").fit_predict(FC)
        coarse = _assign_noise(coarse, FC)

    # 沒有 topic 中繼資料時，概念星團用內文的代表專有名詞命名
    kw = [""] * kf
    if not any(m.get("topic") for m in notes):
        text = {}
        for ch in store.all_chunks(with_vectors=False):
            text.setdefault(ch["note_id"], []).append(ch["text"])
        kw = _keywords(["\n".join(t for i in np.where(fine == f)[0] for t in text.get(notes[i]["note_id"], []))
                        for f in range(kf)])

    clusters = []
    for g in range(coarse.max() + 1):
        idx = np.where(np.isin(fine, np.where(coarse == g)[0]))[0]
        mem = [notes[i] for i in idx]
        cen = xyz[idx].mean(0)
        central = mem[int(np.argmin(np.linalg.norm(xyz[idx] - cen, axis=1)))]["title"]
        clusters.append({"id": f"g{g}", "level": 2, "name": _name(mem, "theme", central, mix=True), "parent": None, "central": central,
                         "centroid": cen.round(2).tolist(), "axis": None, "size": len(idx)})
    ax = np.zeros(n)
    for f in range(kf):
        idx = np.where(fine == f)[0]
        mem = [notes[i] for i in idx]
        cen = xyz[idx].mean(0)
        central = mem[int(np.argmin(np.linalg.norm(xyz[idx] - cen, axis=1)))]["title"]
        # 展開星團用的主軸：成員在嵌入空間的第一主成分，兩端標上最極端的筆記
        V = M[idx] - M[idx].mean(0)
        p = V @ np.linalg.svd(V, full_matrices=False)[2][0] if len(idx) > 1 else np.zeros(1)
        span = p.max() - p.min()
        ax[idx] = (p - p.min()) / span if span > 0 else 0.5
        clusters.append({"id": f"c{f}", "level": 1, "name": _name(mem, "topic", kw[f] or central), "parent": f"g{coarse[f]}", "central": central,
                         "centroid": cen.round(2).tolist(),
                         "axis": [mem[int(np.argmin(p))]["title"], mem[int(np.argmax(p))]["title"]] if len(idx) > 1 else None,
                         "size": len(idx)})

    # 同名星團（同層）加上中心筆記標題區分，例如「資訊視覺化・降維視覺化」
    for lv in (1, 2):
        names = Counter(c["name"] for c in clusters if c["level"] == lv)
        for c in clusters:
            if c["level"] == lv and names[c["name"]] > 1 and c.get("central") and c["central"] != c["name"]:
                c["name"] = f"{c['name']}・{c['central']}"
    for c in clusters:
        c.pop("central", None)

    out = {"version": int(time.time()),
           "points": [{"id": m["note_id"], "title": m["title"], "xyz": xyz[i].round(2).tolist(),
                       "cluster": f"c{fine[i]}", "ax": round(float(ax[i]), 3)} for i, m in enumerate(notes)],
           "clusters": clusters}
    config.LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.LAYOUT_DIR / "layout.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    # 存下 UMAP 模型與縮放參數：新點／查詢用 transform() 放進同一個空間
    # 世界座標＝((y - center) * scale) @ rot + shift
    joblib.dump({"umap": reducer, "center": center, "scale": scale, "rot": R, "shift": t}, config.LAYOUT_DIR / "umap.joblib")
    print(f"{kf} 個概念星團、{coarse.max() + 1} 個領域 → {config.LAYOUT_DIR / 'layout.json'}")
    for c in clusters:
        print(f"  {c['id']:>4} {c['name']}（{c['size']}）" + (f" ← {c['parent']}" if c["parent"] else ""))
    return out


if __name__ == "__main__":
    build()
    store.close()
