"""M5 的 LLM：把問題改寫成檢索查詢、依取回的段落用繁體中文回答。

後端依序找（LLM=auto）：
  api   有 ANTHROPIC_API_KEY → Anthropic API（anthropic SDK）
  cli   有 claude 指令 → `claude -p`（用 Claude Code 自己的登入，不需要金鑰）
  None  都沒有 → 代理模式不可用，搜尋仍可走完全離線的 direct 模式
LLM=api／cli／off 可強制指定；LLM=mock 是測試用的假 LLM（不連網，回固定格式）。
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

from . import config

MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "90"))


class LLMError(Exception):
    pass


def backend() -> str | None:
    want = os.getenv("LLM", "auto").lower()
    if want in ("off", "none", "0"):
        return None
    if want in ("api", "cli", "mock"):
        return want
    if config.ANTHROPIC_API_KEY:
        return "api"
    if shutil.which("claude"):
        return "cli"
    return None


def status() -> dict:
    b = backend()
    return {"backend": b, "model": MODEL if b in ("api", "cli") else ("mock" if b == "mock" else None)}


def _api(system: str, prompt: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY or None, timeout=TIMEOUT, max_retries=1)
    try:
        r = client.messages.create(model=MODEL, max_tokens=max_tokens, system=system,
                                   output_config={"effort": "low"},  # 改寫與短答不需要深度推理，延遲比較重要
                                   messages=[{"role": "user", "content": prompt}])
    except anthropic.APIStatusError as e:
        raise LLMError(f"API 錯誤 {e.status_code}：{e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("連不上 Anthropic API") from e
    if r.stop_reason == "refusal":
        raise LLMError("模型拒絕回答")
    return "".join(b.text for b in r.content if b.type == "text")


def _cli(system: str, prompt: str) -> str:
    # 在暫存資料夾執行：避免 claude 讀到本專案的 CLAUDE.md 而把自己當成開發助手
    try:
        p = subprocess.run(["claude", "-p", "--model", MODEL, "--output-format", "text"],
                           input=f"{system}\n\n{prompt}", capture_output=True, text=True,
                           timeout=TIMEOUT, cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired as e:
        raise LLMError(f"claude 指令超過 {TIMEOUT:.0f} 秒沒有回應") from e
    out = (p.stdout or "").strip()
    if p.returncode != 0 or not out:
        msg = (p.stderr or p.stdout or "").strip().splitlines()
        raise LLMError("claude 指令失敗：" + (msg[-1] if msg else f"結束碼 {p.returncode}"))
    if re.search(r"authenticate|log ?in|OAuth", out, re.I) and len(out) < 200:
        raise LLMError("claude 指令沒有登入：" + out)
    return out


def complete(system: str, prompt: str, max_tokens: int = 2000) -> str:
    b = backend()
    if b == "api":
        return _api(system, prompt, max_tokens)
    if b == "cli":
        return _cli(system, prompt)
    raise LLMError("沒有可用的 LLM")


# ── 改寫 ──
REWRITE_SYS = """You turn a user's question into search queries for a retrieval system over a personal knowledge base.
The knowledge base is written in {lang}. Reply with JSON only, no other text:
{{"queries": ["<Q1>", "<Q2>"]}}
Q1: a faithful translation of the question into {lang}. Use the names and terms the source text itself uses
(original names, not translated ones).
Q2: a short description, in {lang}, of the passage that would contain the answer — the scene, event or explanation,
with the key names and terms. Do not answer the question in Q2 unless the answer is needed to find the passage."""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise LLMError("LLM 沒有回傳 JSON")
    try:
        return json.loads(m.group())
    except ValueError as e:
        raise LLMError("LLM 回傳的 JSON 格式錯誤") from e


def rewrite(q: str, lang: str, terms: list[str]) -> tuple[list[str], float]:
    """回傳 ([Q1, Q2], 耗時毫秒)。terms 是譯名表找到的原文詞，提示 LLM 用原文名稱。"""
    t0 = time.perf_counter()
    if backend() == "mock":
        qs = [f"{q} {' '.join(terms)}".strip(), " ".join(terms) or q]
    else:
        hint = f"\nKnown original terms for names in the question: {', '.join(terms)}" if terms else ""
        out = _json(complete(REWRITE_SYS.format(lang=lang), f"Question: {q}{hint}", 800))
        qs = [s.strip() for s in out.get("queries", []) if isinstance(s, str) and s.strip()][:2]
        if not qs:
            raise LLMError("LLM 沒有給出查詢")
    return qs, round((time.perf_counter() - t0) * 1000, 1)


# ── 回答 ──
ANSWER_SYS = """你根據使用者知識庫裡取回的段落回答問題。
- 只用段落裡的資訊；段落不足以回答就直說「取回的段落裡找不到」，並說明缺了什麼。
- 用繁體中文（台灣用語）回答，3 句以內，直接講答案。
- 人名、地名等專有名詞用台灣常見譯名；沒有常見譯名就保留原文。
- 每句話後面用 [編號] 標出依據的段落，例如「……[2]」；沒有依據的句子不要寫。"""


def answer(q: str, passages: list[dict]) -> tuple[str, list[int]]:
    """passages：[{title, text}]，依重排順序。回傳 (回答, 被引用的段落序號 1 起)。"""
    if backend() == "mock":
        text = f"（模擬 LLM）關於「{q}」，最相關的是〈{passages[0]['title']}〉[1]。" if passages else "取回的段落裡找不到。"
    else:
        body = "\n\n".join(f"[{i + 1}]〈{p['title']}〉\n{p['text'].strip()}" for i, p in enumerate(passages))
        text = complete(ANSWER_SYS, f"段落：\n{body}\n\n問題：{q}", 1500).strip()
    used = []
    for m in re.finditer(r"\[(\d+)\]", text):
        n = int(m.group(1))
        if 1 <= n <= len(passages) and n not in used:
            used.append(n)
    return text, used
