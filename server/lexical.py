"""BM25 關鍵字檢索：補向量檢索的弱點——專有名詞、罕見詞、數字與代號（Horcrux、EP722、LP 40）。

與向量檢索的結果用 RRF（倒數排名融合）合併，見 search.retrieve。
英文取單字（簡單去掉複數 s／es 與所有格 's），中文取相鄰兩字（bigram），不需要斷詞套件。
"""
import re

import numpy as np
from scipy import sparse

K1, B = 1.2, 0.75
_EN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_CJK = re.compile(r"[㐀-鿿]+")
# 只排除最常見的功能詞：BM25 的 idf 本來就會壓低它們，排除是為了讓問句（who／what）不佔分
_STOP = set("a an and are as at be but by do does did for from has have he her him his how i in is it its of on or "
            "she so that the their them they this to was were what when where which who whom why will with you".split())


def _stem(w: str) -> str:
    if w.endswith("'s"):
        w = w[:-2]
    if (len(w) > 4 and w.endswith("es") and w[-3] in "xsz") or w.endswith(("ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokens(text: str) -> list[str]:
    t = text.lower().replace("’", "'")
    out = [_stem(w) for w in _EN.findall(t) if w not in _STOP]
    for run in _CJK.findall(text):
        out += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return out


class BM25:
    def __init__(self, keys: list[str], texts: list[str]):
        self.keys = keys
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lens = np.zeros(len(texts))
        for i, t in enumerate(texts):
            toks = tokens(t)
            lens[i] = len(toks)
            counts: dict[int, int] = {}
            for w in toks:
                j = vocab.setdefault(w, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            rows += [i] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
        self.vocab = vocab
        tf = sparse.csc_matrix((vals, (rows, cols)), shape=(len(texts), len(vocab)), dtype=np.float32)
        n = len(texts)
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        self.tf = tf
        self.norm = K1 * (1 - B + B * lens / max(lens.mean(), 1))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.keys), dtype=np.float32)
        for w in set(tokens(query)):
            j = self.vocab.get(w)
            if j is None:
                continue
            col = self.tf[:, j]
            idx, f = col.indices, col.data
            s[idx] += self.idf[j] * f * (K1 + 1) / (f + self.norm[idx])
        return s

    def top(self, query: str, k: int) -> list[tuple[str, float]]:
        s = self.scores(query)
        nz = np.flatnonzero(s)
        best = nz[np.argsort(-s[nz])[:k]]
        return [(self.keys[i], float(s[i])) for i in best]


def rrf(*rankings: list[str], k: int = 60) -> dict[str, float]:
    """倒數排名融合：每個清單裡排第 r 名得 1/(k+r)，加總。不需要把兩種分數換成同一個尺度。"""
    out: dict[str, float] = {}
    for ranking in rankings:
        for r, key in enumerate(ranking):
            out[key] = out.get(key, 0.0) + 1.0 / (k + r + 1)
    return out

