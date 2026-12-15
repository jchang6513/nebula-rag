"""檢索評測：用一組「問題＋正確章節」量命中率，比較檢索與重排的設定。

用法（先停掉 make dev，Qdrant 本機模式一次只能一個程序開）：
  python -m server.evaluate samples/eval-hp.json [重排模型 …]
  python -m server.evaluate samples/eval-hp.json --agent   # 比較 direct 與 agent（LLM 改寫查詢）的整條流程
指標：
  候選@20＝正確筆記有沒有進入前 20 名候選（重排救不回沒進候選的）
  命中@1、命中@5＝重排後第一名／前五名有沒有正確筆記；MRR＝第一個正確答案名次的倒數平均
"""
import json
import sys

from . import config, models, search, store


def _metrics(rows: list[tuple[list[str], set[str]]]) -> dict:
    n = len(rows)
    rr = [next((1 / (i + 1) for i, x in enumerate(r) if x in g), 0) for r, g in rows]
    return {"@1": sum(r[:1] != [] and r[0] in g for r, g in rows) / n,
            "@5": sum(bool(set(r[:5]) & g) for r, g in rows) / n, "MRR": sum(rr) / n}


def agent_vs_direct(path: str):
    """跑整條搜尋流程（含 LLM），比較重排後的名次。會呼叫 LLM：每題兩次。"""
    import tempfile
    config.TRACE_DIR = config.Path(tempfile.mkdtemp())  # 評測的搜尋紀錄不混進 data/traces
    cases = json.load(open(path, encoding="utf-8"))
    ix = search.Index()
    for mode in ("direct", "agent"):
        rows, errs = [], 0
        for c in cases:
            _, ev = search.run(ix, c["q"], mode)
            errs += sum(e["type"] == "llm.error" for e in ev)
            top = next(e for e in ev if e["type"] == "rerank.done")["items"]
            rows.append(([x["id"] for x in top], set(c["gold"])))
            if mode == "agent":
                rw = next((e["queries"] for e in ev if e["type"] == "llm.rewrite"), [])
                ans = next(e for e in ev if e["type"] == "answer.cited")
                hit = next((i + 1 for i, x in enumerate(rows[-1][0]) if x in rows[-1][1]), "-")
                print(f"  {c['q']}（第 {hit} 名）｜{' ／ '.join(rw)}\n    {ans['text'][:120]}")
        m = _metrics(rows)
        print(f"【{mode}】命中@1 {m['@1']:.0%}  命中@5 {m['@5']:.0%}  MRR {m['MRR']:.2f}" + (f"  LLM 錯誤 {errs} 次" if errs else ""))
    store.close()


def main(path: str, rerankers: list[str]):
    cases = json.load(open(path, encoding="utf-8"))
    ix = search.Index()
    from sentence_transformers import CrossEncoder
    rms = {"（不重排）": None}
    for name in rerankers:
        ce = CrossEncoder(name, device=models._device(), max_length=config.MAX_TOKENS)
        rms[name] = lambda q, t, ce=ce: models.to_unit(ce.predict([(q, x) for x in t]))
    print(f"{len(cases)} 題")
    detail = {}
    for hybrid in (False, True):
        cands = []
        for c in cases:
            terms = search.expand(c["q"])
            qx = f"{c['q']}（{', '.join(terms)}）" if terms else c["q"]
            qv = models.embed_query(qx)
            cands.append((qx, search.retrieve(ix, qx, qv, hybrid=hybrid), set(c["gold"])))
        recall = sum(bool({x["id"] for x in cd} & g) for _, cd, g in cands) / len(cases)
        label = "向量＋BM25" if hybrid else "只有向量"
        print(f"\n【{label}】候選@20 {recall:.0%}")
        for name, fn in rms.items():
            rows = []
            for (qx, cd, g), c in zip(cands, cases):
                ranked = cd if fn is None else search.rerank(ix, qx, cd, model=fn)
                rows.append(([x["id"] for x in ranked], g))
                detail.setdefault(c["q"], {})[f"{label}/{name.split('/')[-1]}"] = next(
                    (i + 1 for i, x in enumerate(ranked) if x["id"] in g), "-")
            m = _metrics(rows)
            print(f"  {name:<28} 命中@1 {m['@1']:.0%}  命中@5 {m['@5']:.0%}  MRR {m['MRR']:.2f}")
    print("\n各題正確答案的名次（- 表示沒進候選）")
    keys = list(next(iter(detail.values())))
    print("  " + " | ".join(keys))
    for q, d in detail.items():
        print(f"  {q}：" + " ".join(str(d[k]) for k in keys))
    store.close()


if __name__ == "__main__":
    if "--agent" in sys.argv:
        agent_vs_direct(next((a for a in sys.argv[1:] if not a.startswith("--")), "samples/eval-hp.json"))
        sys.exit()
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/eval-hp.json", sys.argv[2:] or [config.RERANK_MODEL])
