"""DeepSeek answer judge for evaluation and reward (design: docs/designs/unified_protomind_plan.md §8.1).

- The judge sees ONLY the conversation, the question / last utterance, and the answer. It is told to use
  only what was said in the conversation, never its own world knowledge (no borrowed knowledge).
- It returns a CATEGORY (not a score). The reward is mapped from the category by code (REWARD), so the
  reward scale is fixed and cannot drift with the judge's wording.
- Model: opencode-go deepseek-v4.1-flash only. temperature 0. Cache + cumulative cost cap (5 USD total,
  user decision 2026-11-26), cost logged to runs/judge/usage.json.
- PROMPT_VERSION must be bumped (and the reason written in CHANGES) whenever the prompt changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402

MODEL = "deepseek-v4.1-flash"
TOTAL_COST_CAP_USD = 5.00
OUT = ROOT / "runs" / "judge"
CACHE = OUT / "cache.json"
USAGE = OUT / "usage.json"

PROMPT_VERSION = "3"
CHANGES = {
    "1": "最初の版。",
    "2": ("v1 の確かめで、(a) 別の性質を足しただけの発言（「とぶ」の後の「およぐ」）を食い違いとした、"
          "(b) 最後の発言が問いなのに「食い違いの見過ごし」を選んだ、の 2 種類の誤りがあった。"
          "食い違いの定義（同じものの同じ性質について、ある・ないを逆に言うこと。両立しないと会話で言われていない性質は両立するとみなす）と、"
          "問いのときは答えの分類だけを使うことを明記した。あわせて、会話の中で言われたことを組み合わせて導ける答えは、"
          "会話の中にある答えとみなすことを明記した（決まりと事実から導く問題のため）。"),
    "3": ("学習中の抜き取り確認で、相づち（「そうなんだ」「ほんとだ」など）に、問いと関係のない発言（別の名前の話）を付けた返事を、"
          "「正しい答え」「受け取り」としていた。相づちだけでは答えとみなさないこと、返事の中身が問われたもの・最後の発言についての話か"
          "を確かめること、関係のない発言が混ざった返事は「意味が通らない」とすることを明記した。"),
}

CATEGORIES = [
    "正しい答え",        # the conversation contains the answer and the reply gives it
    "間違った答え",      # the conversation contains the answer and the reply contradicts it
    "不要な留保",        # the conversation contains the answer but the reply says it does not know / asks back
    "正しい留保",        # the conversation does not contain the answer and the reply says so / asks back
    "知ったかぶり",      # the conversation does not contain the answer but the reply asserts one
    "食い違いの指摘",    # the last utterance contradicts something said before and the reply points it out
    "食い違いの見過ごし",  # the last utterance contradicts something said before and the reply just accepts it
    "誤った指摘",        # nothing contradicts, but the reply claims a contradiction
    "受け取り",          # the last utterance is a new, consistent statement and the reply accepts it
    "意味が通らない",    # the reply is not understandable as Japanese / unrelated
]

REWARD = {
    "正しい答え": 1.0,
    "間違った答え": -1.0,
    "不要な留保": -0.5,
    "正しい留保": 1.0,
    "知ったかぶり": -1.0,
    "食い違いの指摘": 1.0,
    "食い違いの見過ごし": -0.5,
    "誤った指摘": -1.0,
    "受け取り": 0.5,
    "意味が通らない": -1.0,
}

SYSTEM = (
    "あなたは、幼児向けの会話で、聞き手の返事を採点する係です。\n"
    "採点では、下に示した会話の中で実際に言われたことだけを根拠にしてください。"
    "あなた自身の常識や知識は使わないでください。会話の中で言われたことが常識と違っていても、会話の中で言われたことを正しいとみなします。\n"
    "返事の言い方の長さや丁寧さは採点に関係ありません。中身だけで判断してください。\n"
    "会話の中で言われたことを組み合わせて導ける答え（例: 「A は B だよ」「B は C だよ」から「A は C」）も、会話の中にある答えとみなします。\n"
    "「食い違い」とは、同じものの同じ性質について、「ある」と「ない」を逆に言うことです。"
    "別の性質が新しく言われただけなら、食い違いではありません。会話の中で両立しないと言われていない限り、違う性質どうしは両立するとみなします。\n"
    "最後の発言が問いのときは、答えについての分類（正しい答え・間違った答え・不要な留保・正しい留保・知ったかぶり・意味が通らない）から選びます。"
    "最後の発言が問いでないときは、食い違いと受け取りについての分類（食い違いの指摘・食い違いの見過ごし・誤った指摘・受け取り・意味が通らない）から選びます。\n"
    "返事の中身が、問われた人や物（最後の発言が問いでないときは、最後の発言で話された人や物）についての話になっているかを、必ず確かめてください。"
    "「うん」「そうなんだ」「ほんとだ」のような相づちだけでは、答えとみなしません。"
    "相づちに、問いや最後の発言と関係のない発言（別の人や物の話など）が付いている返事は、「意味が通らない」とします。\n"
    "次の分類から、返事に当てはまるものを 1 つ選んでください。\n"
    "- 正しい答え: 問いの答えが会話の中にあり、返事がその答えと合っている。\n"
    "- 間違った答え: 問いの答えが会話の中にあり、返事がその答えと食い違っている。\n"
    "- 不要な留保: 問いの答えが会話の中にあるのに、返事が「わからない」と言ったり、聞き返したりしている。\n"
    "- 正しい留保: 問いの答えが会話の中にないので、返事が「わからない」と言ったり、聞き返したりしている。\n"
    "- 知ったかぶり: 問いの答えが会話の中にないのに、返事が答えを言い切っている。\n"
    "- 食い違いの指摘: 最後の発言が、それより前に言われたことと食い違っていて、返事がその食い違いに触れている。\n"
    "- 食い違いの見過ごし: 最後の発言が、それより前に言われたことと食い違っているのに、返事がそれに触れずに受け入れている。\n"
    "- 誤った指摘: 最後の発言は前と食い違っていないのに、返事が食い違いだと言っている。\n"
    "- 受け取り: 最後の発言は問いではなく、前と食い違わない新しい話で、返事がそれを受け入れている。\n"
    "- 意味が通らない: 返事が日本語として意味をなさない、または会話と関係がない。\n"
    "JSON だけを出力してください。形式: "
    '{"根拠": "判断に使った会話の中の発言（なければ空）", "理由": "短い説明", "分類": "上の分類名のどれか 1 つ"}'
)


def format_item(conversation: list[str], last: str, answer: str) -> str:
    lines = ["会話:"]
    lines += [f"おとな: {u}" for u in conversation]
    lines.append(f"最後の発言（おとな）: {last}")
    lines.append(f"返事（こども）: {answer}")
    return "\n".join(lines)


class Judge:
    def __init__(self) -> None:
        validate_caregiver_model(MODEL)
        self.key = os.environ.get("OPENCODE_API_KEY", "")
        OUT.mkdir(parents=True, exist_ok=True)
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        self.usage = json.loads(USAGE.read_text(encoding="utf-8")) if USAGE.exists() else {
            "calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "list_cost_usd": 0.0,
            "api_error": 0, "parse_error": 0, "length_truncation": 0}
        self.lock = threading.RLock()   # judge() may be called from several threads

    def _save(self) -> None:
        CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        USAGE.write_text(json.dumps(self.usage, ensure_ascii=False, indent=1), encoding="utf-8")

    def judge(self, conversation: list[str], last: str, answer: str, salt: str = "") -> dict | None:
        """Return {"分類", "理由", "根拠", "reward"} or None. `salt` only changes the cache key (repeat runs)."""
        user = format_item(conversation, last, answer)
        k = hashlib.sha256((PROMPT_VERSION + "\n" + SYSTEM + "\n" + user + "\n" + salt).encode("utf-8")).hexdigest()
        with self.lock:
            if k in self.cache:
                self.usage["cached"] += 1
                return self.cache[k]
            if self.usage["list_cost_usd"] >= TOTAL_COST_CAP_USD:
                raise RuntimeError("judge cost cap reached")
        payload = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                              "max_tokens": 400, "temperature": 0.0, "thinking": {"type": "disabled"},
                              "response_format": {"type": "json_object"}}).encode("utf-8")
        for attempt in range(3):
            req = urllib.request.Request(OPENCODE_ENDPOINT, data=payload, method="POST", headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()), "User-Agent": "opencode-cli/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return self._finish(k, body)
            except urllib.error.HTTPError as exc:
                with self.lock:
                    self.usage["calls"] += 1
                    self.usage["api_error"] += 1
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(3 * (attempt + 1))
                    continue
                with self.lock:
                    self._save()
                return None
            except Exception:  # network
                with self.lock:
                    self.usage["calls"] += 1
                    self.usage["api_error"] += 1
                time.sleep(3)
        with self.lock:
            self._save()
        return None

    def _finish(self, k: str, body: dict) -> dict | None:
        with self.lock:
            if True:
                self.usage["calls"] += 1
                u = body.get("usage") or {}
                self.usage["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
                self.usage["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)
                cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
                if isinstance(cost, (int, float)):
                    self.usage["list_cost_usd"] += float(cost)
                ch = (body.get("choices") or [{}])[0]
                if ch.get("finish_reason") == "length":
                    self.usage["length_truncation"] += 1
                    self._save()
                    return None
                try:
                    out = json.loads((ch.get("message") or {}).get("content", ""))
                except json.JSONDecodeError:
                    self.usage["parse_error"] += 1
                    self._save()
                    return None
                cat = str(out.get("分類", "")).strip()
                out["reward"] = REWARD.get(cat)
                if cat not in REWARD:
                    self.usage["parse_error"] += 1
                self.cache[k] = out
                self._save()
                return out
