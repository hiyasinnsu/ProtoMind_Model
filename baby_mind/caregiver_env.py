"""External Caregiver / Tutor Environments (`baby_mind/caregiver_env.py`).

Governance & Budget Enforcement (Design Doc v2.0 §2.3):
- Strictly EXTERNAL to `baby_mind/` core cognitive modules (`BabyMind` never calls an LLM).
- `ALLOWED_OPENCODE_MODELS = frozenset({"deepseek-v4.1-flash"})` ONLY. Requesting `deepseek-v4-pro`
  or any unlisted model raises `ValueError` immediately before network I/O.
- Hard cost cap: `MAX_CAREGIVER_COST_USD = 0.20` (raises `CostLimitExceeded` when exceeded).
- Thread-safe global RPM pacer (>= 0.75s between calls) + exponential backoff on HTTP 429.
- Zero PII transmitted; error types (`api_error`, `parse_error`, `length_truncation`) logged separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Iterator

OPENCODE_ENDPOINT = os.environ.get("OPENCODE_BASE_URL", "https://opencode.ai/zen/go/v1/chat/completions")
ALLOWED_OPENCODE_MODELS: frozenset[str] = frozenset({"deepseek-v4.1-flash"})
MAX_CAREGIVER_COST_USD: float = 0.20

_PACE_LOCK = threading.Lock()
_NEXT_CALL_TS = 0.0
_MIN_INTERVAL_SEC = 0.75

# Conservative list pricing for deepseek-v4.1-flash fallback accounting ($/1M tokens)
_INPUT_USD_PER_M = 0.30
_OUTPUT_USD_PER_M = 1.20


class CostLimitExceeded(RuntimeError):
    """Raised when live caregiver interaction exceeds `MAX_CAREGIVER_COST_USD`."""


def validate_caregiver_model(model: str) -> str:
    """Reject any model outside `ALLOWED_OPENCODE_MODELS` (including `deepseek-v4-pro`)."""
    m = model.strip()
    if m not in ALLOWED_OPENCODE_MODELS:
        raise ValueError(
            f"Disallowed Caregiver model {m!r}. Only {sorted(ALLOWED_OPENCODE_MODELS)} is permitted; "
            "'deepseek-v4-pro' and unlisted models are strictly prohibited."
        )
    return m


@dataclass
class CaregiverTurn:
    text: str
    speaker_id: str = "caregiver"
    pos_events: list[str] = field(default_factory=list)
    neg_events: list[str] = field(default_factory=list)
    error_type: str | None = None  # None | "api_error" | "parse_error" | "length_truncation"
    error_msg: str | None = None


@dataclass
class CaregiverUsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    list_cost_usd: float = 0.0
    api_error: int = 0
    parse_error: int = 0
    length_truncation: int = 0
    aborted_reason: str | None = None
    last_error_msg: str | None = None


class OfflineCurriculumEnv:
    """Deterministic offline caregiver curriculum replay."""

    def __init__(self, turns: list[dict]) -> None:
        self.turns = list(turns)

    def iter_turns(self) -> Iterator[CaregiverTurn]:
        for t in self.turns:
            yield CaregiverTurn(
                text=str(t["text"]),
                speaker_id=str(t.get("speaker_id", "caregiver")),
                pos_events=list(t.get("pos_events", [])),
                neg_events=list(t.get("neg_events", [])),
            )


class OpenCodeCaregiverEnv:
    """Live external Japanese caregiver/tutor powered strictly by `deepseek-v4.1-flash` (non-gate Demo)."""

    def __init__(
        self,
        model: str = "deepseek-v4.1-flash",
        *,
        api_key: str | None = None,
        endpoint: str = OPENCODE_ENDPOINT,
        max_cost_usd: float = MAX_CAREGIVER_COST_USD,
        min_interval_sec: float = _MIN_INTERVAL_SEC,
    ) -> None:
        self.model = validate_caregiver_model(model)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENCODE_API_KEY", "")
        self.endpoint = endpoint
        self.max_cost_usd = float(min(max_cost_usd, MAX_CAREGIVER_COST_USD))
        self.min_interval_sec = float(min_interval_sec)
        self.stats = CaregiverUsageStats()

    def _pace(self) -> None:
        global _NEXT_CALL_TS
        with _PACE_LOCK:
            now = time.monotonic()
            if now < _NEXT_CALL_TS:
                time.sleep(_NEXT_CALL_TS - now)
            _NEXT_CALL_TS = time.monotonic() + self.min_interval_sec

    def _charge_usage(self, usage: dict) -> float:
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        self.stats.prompt_tokens += pt
        self.stats.completion_tokens += ct
        raw_cost = (usage.get("opencode") or {}).get("list_cost")
        if not isinstance(raw_cost, (int, float)) or raw_cost < 0:
            raw_cost = usage.get("cost")
        if isinstance(raw_cost, (int, float)) and raw_cost >= 0:
            delta = float(raw_cost)
        else:
            delta = (pt / 1_000_000.0) * _INPUT_USD_PER_M + (ct / 1_000_000.0) * _OUTPUT_USD_PER_M
        self.stats.list_cost_usd += delta
        return delta

    def next_utterance(
        self,
        baby_reply: str,
        *,
        topic_hint: str,
        turn_index: int,
        speaker_id: str = "caregiver_mother",
    ) -> CaregiverTurn:
        """Request one natural short Japanese caregiver turn with strict cost & error guards (zero PII)."""
        validate_caregiver_model(self.model)
        if self.stats.list_cost_usd >= self.max_cost_usd:
            self.stats.aborted_reason = f"cost_cap_reached:{self.stats.list_cost_usd:.4f}>={self.max_cost_usd:.4f}"
            raise CostLimitExceeded(self.stats.aborted_reason)
        if not self.api_key:
            self.stats.api_error += 1
            self.stats.last_error_msg = "Missing OPENCODE_API_KEY"
            return CaregiverTurn(text="", speaker_id=speaker_id, error_type="api_error", error_msg=self.stats.last_error_msg)

        sys_prompt = (
            "あなたは日本語を話す優しい養育者です。言葉を持たない赤ちゃんに、"
            "身近な果物や道具・動物について短い単文（6〜15文字、1文のみ、解説なし）で話しかけてください。"
            "出力は次のJSON1行のみ: {\"text\": \"...\", \"pos_events\": [\"ev_00\"], \"neg_events\": []}"
        )
        user_msg = f"turn={turn_index}, topic={topic_hint}, baby_said={baby_reply[:40]!r}"
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 160,
            "temperature": 0.4,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        }).encode("utf-8")

        backoff = 2.0
        last_err = ""
        for attempt in range(3):
            self._pace()
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "x-opencode-session": str(uuid.uuid4()),
                    "User-Agent": "opencode-cli/1.0",
                },
                method="POST",
            )
            try:
                self.stats.calls += 1
                with urllib.request.urlopen(req, timeout=25) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self._charge_usage(body.get("usage") or {})
                if self.stats.list_cost_usd > self.max_cost_usd:
                    self.stats.aborted_reason = f"cost_cap_exceeded:{self.stats.list_cost_usd:.4f}"
                    raise CostLimitExceeded(self.stats.aborted_reason)
                choice = (body.get("choices") or [{}])[0]
                if choice.get("finish_reason") == "length":
                    self.stats.length_truncation += 1
                    return CaregiverTurn(text="", speaker_id=speaker_id, error_type="length_truncation")
                content = (choice.get("message") or {}).get("content", "")
                return self._parse_caregiver_json(content, speaker_id=speaker_id)
            except CostLimitExceeded:
                raise
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")[:180]
                last_err = f"HTTP {exc.code}: {err_txt}"
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                self.stats.last_error_msg = last_err
                self.stats.api_error += 1
                return CaregiverTurn(text="", speaker_id=speaker_id, error_type="api_error", error_msg=last_err)
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(backoff)
                    backoff *= 2.0
                    continue
                self.stats.last_error_msg = last_err
                self.stats.api_error += 1
                return CaregiverTurn(text="", speaker_id=speaker_id, error_type="api_error", error_msg=last_err)

        self.stats.last_error_msg = last_err
        self.stats.api_error += 1
        return CaregiverTurn(text="", speaker_id=speaker_id, error_type="api_error", error_msg=last_err)

    def _parse_caregiver_json(self, content: str, *, speaker_id: str) -> CaregiverTurn:
        try:
            s = content.strip()
            if "{" in s and "}" in s:
                s = s[s.find("{") : s.rfind("}") + 1]
            obj = json.loads(s)
            txt = str(obj.get("text", "")).strip()
            if not txt:
                self.stats.parse_error += 1
                return CaregiverTurn(text="", speaker_id=speaker_id, error_type="parse_error")
            pe = [str(x) for x in (obj.get("pos_events") or []) if isinstance(x, str)]
            ne = [str(x) for x in (obj.get("neg_events") or []) if isinstance(x, str)]
            return CaregiverTurn(text=txt, speaker_id=speaker_id, pos_events=pe, neg_events=ne)
        except Exception:
            self.stats.parse_error += 1
            return CaregiverTurn(text="", speaker_id=speaker_id, error_type="parse_error")
