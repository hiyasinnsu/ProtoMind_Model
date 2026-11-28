"""Language Codec (`language_codec.py`): Ear, Mouth, and Inhibitory Verifier for Phase 11.

Strict Governance & Model Allowlist:
- OpenCode Go endpoint: ONLY `deepseek-v4.1-flash` (`ALLOWED_OPENCODE_MODELS`).
- Local Ollama endpoint: ONLY `qwen3.5:4b` (`ALLOWED_OLLAMA_MODELS`).
- Any other model identifier raises `ValueError` immediately before any network call.
- Error states (`api_error`, `parse_error`, `length_truncation`) are kept strictly distinct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Protocol

from concept_mind.metacog_engine import CognitiveDecision
from concept_mind.mock_parser_spec import ExtractedUtterance, frozen_mock_parse
from concept_mind.ontology_ref import FEATURE_NAMES, SEED_CONCEPT_BY_ID

OPENCODE_ENDPOINT = "https://opencode.ai/zen/go/v1/chat/completions"
OLLAMA_CHAT_ENDPOINT = "http://127.0.0.1:11434/api/chat"

ALLOWED_OPENCODE_MODELS: frozenset[str] = frozenset({"deepseek-v4.1-flash"})
ALLOWED_OLLAMA_MODELS: frozenset[str] = frozenset({"qwen3.5:4b"})

# Global thread-safe rate-limit pacer for OpenCode Go (~80 RPM default, adapts on HTTP 429)
_OPENCODE_RL_LOCK = threading.Lock()
_OPENCODE_NEXT_TS = 0.0
_OPENCODE_MIN_INTERVAL = 0.75


def validate_model_name(backend: str, model: str) -> str:
    """Enforce model allowlists and reject unauthorized models (including deepseek-v4-pro)."""
    b = backend.lower().strip()
    m = model.strip()
    if b == "opencode":
        if m not in ALLOWED_OPENCODE_MODELS:
            raise ValueError(
                f"Disallowed OpenCode model {m!r}. Only {sorted(ALLOWED_OPENCODE_MODELS)} are permitted."
            )
        return m
    if b == "ollama":
        if m not in ALLOWED_OLLAMA_MODELS:
            raise ValueError(
                f"Disallowed Ollama model {m!r}. Only {sorted(ALLOWED_OLLAMA_MODELS)} are permitted."
            )
        return m
    if b == "mock":
        return m
    raise ValueError(f"Unknown codec backend: {backend!r}")


_FEAT_HINTS: tuple[tuple[str, str], ...] = (
    ("living", "生き物・生物である"),
    ("plant_origin", "植物・果物・木の実・豆由来"),
    ("animal_origin", "動物由来"),
    ("human_made", "人工物・製品・道具"),
    ("natural_form", "自然現象・地形・天然物"),
    ("abstract_org", "組織・社会制度・抽象概念"),
    ("edible", "食べられる・飲める・食材"),
    ("liquid", "液体・飲み物"),
    ("round_shape", "丸い・球形に近い"),
    ("elongated_shape", "細長い・棒状・平たい帯状"),
    ("small_handheld", "小さい・手に持てるサイズ"),
    ("large_scale", "人間より大きい・大型・巨大"),
    ("metallic", "金属製・鉄・アルミ"),
    ("wooden_paper", "木・紙・繊維由来"),
    ("hard_rigid", "硬い・頑丈"),
    ("soft_flexible", "柔らかい・ゴム・しなやか・ふわふわ"),
    ("color_red", "赤色・赤い"),
    ("color_yellow_warm", "黄色・茶色・オレンジ・暖色系"),
    ("color_green", "緑色・緑"),
    ("color_blue_white", "青・白・無色透明系"),
    ("sweet_taste", "甘い・甘酸っぱい"),
    ("sour_bitter_savory", "酸っぱい・苦い・ほろ苦・旨味"),
    ("crisp_juicy", "シャキシャキ・みずみずしい・ジューシー"),
    ("aromatic_fragrant", "良い香り・芳香・匂い"),
    ("grows_on_tree", "木になる・樹木"),
    ("grows_in_ground", "土・蔓・地中で育つ"),
    ("peel_before_eat", "食べる前に皮をむく"),
    ("has_seeds_core", "種や芯がある"),
    ("four_legged", "四足歩行・4本脚"),
    ("has_wings_flies", "翼・羽・プロペラで飛ぶ"),
    ("aquatic", "水生・海・川・水上・水辺"),
    ("wild_animal", "野生（非家畜）"),
    ("motorized_powered", "動力・電気・エンジンで動く"),
    ("has_wheels", "車輪・タイヤがある"),
    ("moves_people", "人や荷物を運ぶ・移動手段"),
    ("on_rails", "線路上・軌道上を走る"),
    ("in_air", "空にある・空中に浮く・飛ぶ"),
    ("cuts_slices", "切る・刻む・刃がある"),
    ("for_eating", "食事・料理に使う道具・食器"),
    ("for_writing_info", "書く・記録・情報通信・学習用"),
    ("electronic_digital", "電子機器・IT・デジタル・電動制御"),
    ("wearable", "身につける・衣服"),
    ("indoor_household", "室内・家庭・台所で使う"),
    ("outdoor_urban", "屋外・街・道路・交通インフラ"),
    ("commercial_entity", "企業・商業・金融サービス・販売"),
    ("weather_phenom", "天気・気象現象"),
    ("falls_from_sky", "空から降る・落下"),
    ("body_part_assoc", "身体部位に関連"),
    ("seasonal_autumn", "秋・紅葉など季節性が高い"),
    ("fragile_breakable", "壊れやすい・割れやすい"),
    ("warm_hot", "温かい・熱い・湯気"),
    ("cold_cool", "冷たい・涼しい・極地"),
    ("shiny_lustrous", "光沢・つや・輝く"),
    ("paired_set", "2本1組・対で使われやすい"),
    ("high_value_asset", "金銭・資産・高価"),
    ("poisonous_hazard", "毒・トゲ・悪臭・危険・害"),
)
assert tuple(k for k, _ in _FEAT_HINTS) == FEATURE_NAMES


def _build_ear_system_prompt() -> str:
    feat_lines = "\n".join(f"- {k}: {ja}" for k, ja in _FEAT_HINTS)
    return (
        "あなたは日本語自然文を非言語概念システム向けの厳密JSONへ構造化する Language Ear です。\n"
        "出力は必ず単一の有効なJSONオブジェクトのみとし、説明文は書かないでください。\n\n"
        "スキーマ:\n"
        '{\n'
        '  "intent": "FAST_CHAT" | "CONCEPT_PROPERTY" | "EPISODIC_CLAIM" | "QUERY_AMBIG" | "ANALOGY" | "REPLY_ANSWER",\n'
        '  "mentions": ["主語や話題の中心となる名詞・未知語のみ。比較対象の否定例(〜と違って等)は入れない。「...」付き未知語があれば先頭にする"],\n'
        '  "subject_actor": "行為・好き嫌いの主体（例: 私, 佐藤さん, 鈴木さん, 高橋さん, 田中さん, 伊藤さん, 中村さん, ユーザー）",\n'
        '  "predicate": "chat" | "eat" | "like" | "use" | "buy" | "have" | "property" | "state",\n'
        '  "polarity": 1 | -1 | 0,\n'
        '  "time_scope": "PAST" | "PRESENT" | "HABITUAL" | "FUTURE" | "TIMELESS",\n'
        '  "certainty": 1.0,\n'
        '  "observed_features": {"feature_name": 1.0 or -1.0},\n'
        '  "context_register": "ja_casual" | "ja_catalog" | "ja_literary" | "en_std",\n'
        '  "goal_requires_disambig": true | false,\n'
        '  "reply_value": null | "YES" | "NO" | "PARTIAL" | "UNKNOWN"\n'
        "}\n\n"
        "重要規則:\n"
        "1. 挨拶・お礼・天気の世間話のみ -> intent='FAST_CHAT', mentions=[], polarity=0。\n"
        "2. 特定人物の過去の行動/習慣/好み（食べない/食べた/好き/嫌い等） -> intent='EPISODIC_CLAIM'。\n"
        "   - 「〜ない」「嫌い」「苦手」「受け付けない」「アレルギー」 -> polarity=-1。\n"
        "   - 「食べた」「食べる」「好き」「好む」「お気に入り」 -> polarity=1。\n"
        "   - 「昔」「子供のころ」「学生時代」「以前」「さっき」「昨日」 -> time_scope='PAST'。\n"
        "   - 「今は」「現在」「最近」 -> time_scope='PRESENT'。\n"
        "   - 「普段」「絶対に〜しない」「いつも」「決して」 -> time_scope='HABITUAL'。\n"
        "3. 「〇〇と△△は似ている」「共通点」 -> intent='ANALOGY', mentions=['〇〇','△△']。\n"
        "4. 文中の「車輪がない」「飛ぶ」「赤い」「甘くない」「トゲがあり危険」等の属性手がかりは下記56特徴へ正確に符号付き(+1.0/-1.0)で抽出すること。"
        "「Aと違って〜」のような比較対象A自体の属性ではなく、主語/未知語そのものの属性のみ抽出すること。\n\n"
        "56特徴語彙:\n"
        f"{feat_lines}"
    )


EAR_SYSTEM_PROMPT = _build_ear_system_prompt()


@dataclass
class LLMCallStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    wall_sec: float = 0.0
    list_cost: float = 0.0
    api_error: int = 0
    parse_error: int = 0
    length_truncation: int = 0


@dataclass
class CodecRawResult:
    ok: bool
    data: dict | None = None
    text: str = ""
    error_type: str | None = None  # None | "api_error" | "parse_error" | "length_truncation"
    error_msg: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    wall_sec: float = 0.0
    list_cost: float = 0.0


def extract_json_dict(raw_text: str) -> dict | None:
    """Robustly extract a JSON dict from direct JSON or fenced blocks."""
    if not raw_text:
        return None
    s = raw_text.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    for m in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    for m in reversed(list(re.finditer(r"\{", raw_text))):
        start = m.start()
        depth = 0
        for end in range(start, len(raw_text)):
            if raw_text[end] == "{":
                depth += 1
            elif raw_text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(raw_text[start : end + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
    return None


def _coerce_extracted(obj: dict) -> ExtractedUtterance:
    valid_feats = set(FEATURE_NAMES)
    raw_feats = obj.get("observed_features") or obj.get("features") or {}
    clean_feats: dict[str, float] = {}
    if isinstance(raw_feats, dict):
        for k, v in raw_feats.items():
            if k in valid_feats and isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if abs(fv) >= 0.2:
                    clean_feats[k] = 1.0 if fv > 0 else -1.0
    elif isinstance(raw_feats, list):
        for item in raw_feats:
            if isinstance(item, str) and item in valid_feats:
                clean_feats[item] = 1.0

    mentions = [str(m).strip("「」『』\"' \t\n") for m in (obj.get("mentions") or []) if str(m).strip("「」『』\"' \t\n")]
    pol_raw = obj.get("polarity", 0)
    pol = 1 if isinstance(pol_raw, (int, float)) and pol_raw > 0 else (-1 if isinstance(pol_raw, (int, float)) and pol_raw < 0 else 0)
    intent = str(obj.get("intent", "CONCEPT_PROPERTY")).upper()
    if intent not in {"FAST_CHAT", "CONCEPT_PROPERTY", "EPISODIC_CLAIM", "QUERY_AMBIG", "ANALOGY", "REPLY_ANSWER"}:
        intent = "CONCEPT_PROPERTY"
    ts = str(obj.get("time_scope", "TIMELESS")).upper()
    if ts not in {"PAST", "PRESENT", "HABITUAL", "FUTURE", "TIMELESS"}:
        ts = "TIMELESS"
    reg = str(obj.get("context_register", "ja_casual"))
    if reg not in {"ja_casual", "ja_catalog", "ja_literary", "en_std"}:
        reg = "ja_casual"

    return ExtractedUtterance(
        intent=intent,
        mentions=mentions,
        subject_actor=str(obj.get("subject_actor") or "ユーザー").strip() or "ユーザー",
        predicate=str(obj.get("predicate") or "state").strip() or "state",
        polarity=pol,
        time_scope=ts,
        certainty=float(obj.get("certainty", 1.0)) if isinstance(obj.get("certainty"), (int, float)) else 1.0,
        observed_features=clean_feats,
        context_register=reg,
        goal_requires_disambig=bool(obj.get("goal_requires_disambig", True)),
        reply_value=obj.get("reply_value"),
        reply_axis=obj.get("reply_axis"),
    )


def deterministic_mouth_render(decision: CognitiveDecision, user_text: str = "") -> str:
    """Safe verified deterministic Japanese rendering from CognitiveDecision alone."""
    st = decision.status
    if st == "FAST_CHAT":
        if "ありがとう" in user_text or "助かり" in user_text:
            return "こちらこそありがとうございます。いつでもお話しください。"
        if "おはよう" in user_text:
            return "おはようございます。今日もよろしくお願いします。"
        if "おやすみ" in user_text:
            return "おやすみなさい。またゆっくりお話ししましょう。"
        return "こんにちは。何か気になることがあればぜひ教えてください。"

    if st == "CONTRADICTORY":
        c0 = decision.conflicts[0] if decision.conflicts else None
        surf = decision.selected_surfaces[0] if decision.selected_surfaces else "その対象"
        if c0 is not None:
            r_txt = ", ".join(f"{k}:{w:.1f}" for k, w in c0.reasons) if c0.reasons else c0.kind
            return f"少し確認したいのですが、{surf}について先ほどの発言内容と現在の主張が矛盾しているようです（{c0.kind}: {r_txt}）。どちらが意図に近いでしょうか？"
        return f"先ほどまでの内容と{surf}に関する主張に矛盾が見られます。意図を確認させてください。"

    if st == "AMBIGUOUS":
        s_opts = "」と「".join(decision.selected_surfaces[:2]) if decision.selected_surfaces else "複数の意味"
        ax_hint = f"（確認軸: {decision.eig_axis}）" if decision.eig_axis else ""
        return f"「{s_opts}」のどちらの意味でお話しされていますか？{ax_hint}確認させてください。"

    if st == "CLARIFY_EIG":
        ax = decision.eig_axis or "特徴"
        return f"対象を正確に特定するため、一点確認させてください。「{ax}」という特徴は当てはまりますか？"

    if st == "SMOOTH_CONTINUATION":
        shared = ", ".join(decision.shared_schema.shared_pos[:4]) if decision.shared_schema else ""
        return f"共通の性質（{shared}など）を持つ対象として話を続けて問題なさそうです。さらに詳しく伺えますか？"

    if st == "TENTATIVE_DOUBT":
        sf = decision.selected_surfaces[0] if decision.selected_surfaces else "その語"
        ax = decision.eig_axis
        if ax:
            return f"「{sf}」はまだ候補を確定できない段階ですので、仮説として保持しています。ちなみに「{ax}」に当てはまりますか？"
        return f"「{sf}」の意味はまだ確定していないため、追加の手がかりを待ちながら確認させてください。"

    if st == "CONFIRMED_ALIAS":
        sf = decision.selected_surfaces[0] if decision.selected_surfaces else "その語"
        cid = decision.target_concepts[0] if decision.target_concepts else ""
        ja_name = SEED_CONCEPT_BY_ID.get(cid, {}).get("label_ja", cid)
        return f"これまでの文脈が揃いましたので、「{sf}」は既存の概念「{ja_name}」を指す別名・表現として結び付けました。"

    if st == "NOVEL_CONCEPT":
        sf = decision.selected_surfaces[0] if decision.selected_surfaces else "その語"
        return f"既存の概念とは明確に異なる特徴が確認されたため、「{sf}」を新しい独立概念として新しく登録しました。"

    # CERTAIN
    surfs = "・".join(decision.selected_surfaces[:2]) if decision.selected_surfaces else "対象"
    if decision.shared_schema and len(decision.target_concepts) >= 2:
        shared_p = "・".join(decision.shared_schema.shared_pos[:4])
        return f"{surfs}には「{shared_p}」といった共通点があり、同じ概念枠組みで捉えられます。"
    return f"{surfs}についての内容として一貫して把握しました。"


class LanguageCodec(Protocol):
    backend_name: str
    model_name: str
    stats: LLMCallStats

    def parse_ear(self, text: str, known_surfaces: set[str] | None = None) -> tuple[ExtractedUtterance, CodecRawResult]: ...
    def render_mouth(self, decision: CognitiveDecision, user_text: str, repair_hint: str | None = None) -> tuple[str, CodecRawResult]: ...


class MockLanguageCodec:
    """Offline zero-network codec wrapping frozen_mock_parse & deterministic Mouth."""

    def __init__(self) -> None:
        self.backend_name = "mock"
        self.model_name = "frozen_mock_v1"
        self.stats = LLMCallStats()

    def parse_ear(self, text: str, known_surfaces: set[str] | None = None) -> tuple[ExtractedUtterance, CodecRawResult]:
        t0 = time.perf_counter()
        ext = frozen_mock_parse(text, known_surfaces=known_surfaces)
        res = CodecRawResult(ok=True, text=text, wall_sec=time.perf_counter() - t0)
        self.stats.calls += 1
        self.stats.wall_sec += res.wall_sec
        return ext, res

    def render_mouth(self, decision: CognitiveDecision, user_text: str, repair_hint: str | None = None) -> tuple[str, CodecRawResult]:
        t0 = time.perf_counter()
        out = deterministic_mouth_render(decision, user_text)
        res = CodecRawResult(ok=True, text=out, wall_sec=time.perf_counter() - t0)
        self.stats.calls += 1
        self.stats.wall_sec += res.wall_sec
        return out, res


def _pace_opencode() -> None:
    global _OPENCODE_NEXT_TS
    with _OPENCODE_RL_LOCK:
        now = time.monotonic()
        wait = max(0.0, _OPENCODE_NEXT_TS - now)
        _OPENCODE_NEXT_TS = max(now, _OPENCODE_NEXT_TS) + _OPENCODE_MIN_INTERVAL
    if wait > 0:
        time.sleep(wait)


def _on_opencode_429(backoff: float) -> None:
    global _OPENCODE_NEXT_TS, _OPENCODE_MIN_INTERVAL
    with _OPENCODE_RL_LOCK:
        _OPENCODE_MIN_INTERVAL = min(1.50, _OPENCODE_MIN_INTERVAL + 0.10)
        now = time.monotonic()
        _OPENCODE_NEXT_TS = max(_OPENCODE_NEXT_TS, now + backoff)


class OpenCodeDeepSeekCodec:
    """OpenCode Go DeepSeek codec strictly pinned to `deepseek-v4.1-flash`."""

    def __init__(
        self,
        model: str = "deepseek-v4.1-flash",
        api_key: str | None = None,
        timeout_sec: int = 60,
        use_llm_mouth: bool = False,
    ) -> None:
        self.backend_name = "opencode"
        self.model_name = validate_model_name("opencode", model)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENCODE_API_KEY", "")
        self.timeout_sec = timeout_sec
        self.use_llm_mouth = use_llm_mouth
        self.stats = LLMCallStats()

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 700,
    ) -> CodecRawResult:
        validate_model_name("opencode", self.model_name)
        if not self.api_key:
            self.stats.api_error += 1
            return CodecRawResult(ok=False, error_type="api_error", error_msg="Missing OPENCODE_API_KEY")

        body_dict = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        }
        payload = json.dumps(body_dict).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "x-opencode-session": str(uuid.uuid4()),
            "User-Agent": "opencode-cli/1.0",
        }

        t0 = time.perf_counter()
        last_err = ""
        backoffs = (8.0, 16.0, 28.0, 45.0, 65.0)
        for attempt in range(6):
            _pace_opencode()
            req = urllib.request.Request(OPENCODE_ENDPOINT, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                wall = time.perf_counter() - t0
                choice = body["choices"][0]
                msg = choice["message"]
                content = msg.get("content") or ""
                fin = choice.get("finish_reason")
                usage = body.get("usage", {})
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                rt = int(usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0))
                cost = float(usage.get("opencode", {}).get("list_cost", 0.0))

                self.stats.calls += 1
                self.stats.prompt_tokens += pt
                self.stats.completion_tokens += ct
                self.stats.reasoning_tokens += rt
                self.stats.wall_sec += wall
                self.stats.list_cost += cost

                if fin == "length":
                    self.stats.length_truncation += 1
                    return CodecRawResult(
                        ok=False,
                        text=content,
                        error_type="length_truncation",
                        error_msg="finish_reason=length",
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        wall_sec=wall,
                        list_cost=cost,
                    )
                parsed = extract_json_dict(content)
                if parsed is None:
                    self.stats.parse_error += 1
                    return CodecRawResult(
                        ok=False,
                        text=content,
                        error_type="parse_error",
                        error_msg="Failed to parse JSON object",
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        reasoning_tokens=rt,
                        wall_sec=wall,
                        list_cost=cost,
                    )
                return CodecRawResult(
                    ok=True,
                    data=parsed,
                    text=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    wall_sec=wall,
                    list_cost=cost,
                )
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")[:240]
                last_err = f"HTTP {exc.code}: {err_txt}"
                if exc.code == 429 and attempt < 5:
                    wait_s = backoffs[attempt]
                    _on_opencode_429(wait_s)
                    time.sleep(wait_s)
                    continue
                if exc.code in (500, 502, 503, 504) and attempt < 5:
                    time.sleep(backoffs[attempt])
                    continue
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < 5:
                    time.sleep(backoffs[attempt])
                    continue
                break

        wall = time.perf_counter() - t0
        self.stats.calls += 1
        self.stats.api_error += 1
        self.stats.wall_sec += wall
        return CodecRawResult(ok=False, error_type="api_error", error_msg=last_err, wall_sec=wall)

    def parse_ear(self, text: str, known_surfaces: set[str] | None = None) -> tuple[ExtractedUtterance, CodecRawResult]:
        prompt = f"発話:\n{text}\n\nJSONのみ出力してください。"
        raw = self.call_json(EAR_SYSTEM_PROMPT, prompt, max_tokens=512)
        if not raw.ok or raw.data is None:
            return ExtractedUtterance(intent="CONCEPT_PROPERTY", mentions=[], observed_features={}), raw
        return _coerce_extracted(raw.data), raw

    def render_mouth(self, decision: CognitiveDecision, user_text: str, repair_hint: str | None = None) -> tuple[str, CodecRawResult]:
        if not self.use_llm_mouth:
            out = deterministic_mouth_render(decision, user_text)
            return out, CodecRawResult(ok=True, text=out)

        sys_p = (
            "あなたは非言語概念システムの結果を自然な日本語に言語化する Language Mouth です。\n"
            "必ずJSON {\"reply\": \"...\"} のみを返してください。\n"
            "認知判定 status に厳密に従うこと:\n"
            "- AMBIGUOUS / CLARIFY_EIG / TENTATIVE_DOUBT: 断定せず確認・質問文にする。\n"
            "- CONTRADICTORY: 先行発言との矛盾を明確に指摘する。\n"
            "- CONFIRMED_ALIAS / NOVEL_CONCEPT: 別名統合または新規概念登録の結論を述べる。"
        )
        summary = {
            "status": decision.status,
            "target_concepts": decision.target_concepts,
            "selected_surfaces": decision.selected_surfaces,
            "eig_axis": decision.eig_axis,
            "conflicts": [f"{c.kind}({c.reasons})" for c in decision.conflicts],
            "shared_pos": list(decision.shared_schema.shared_pos[:5]) if decision.shared_schema else [],
            "repair_hint": repair_hint,
        }
        raw = self.call_json(sys_p, f"認知判定:\n{json.dumps(summary, ensure_ascii=False)}\n発話: {user_text}", max_tokens=300)
        if raw.ok and raw.data and isinstance(raw.data.get("reply"), str):
            return raw.data["reply"].strip(), raw
        return deterministic_mouth_render(decision, user_text), raw


class OllamaQwenCodec:
    """Local Ollama codec strictly pinned to `qwen3.5:4b` (GPU GTX 1660 SUPER <= 4.5GB)."""

    def __init__(self, model: str = "qwen3.5:4b", timeout_sec: int = 90) -> None:
        self.backend_name = "ollama"
        self.model_name = validate_model_name("ollama", model)
        self.timeout_sec = timeout_sec
        self.stats = LLMCallStats()

    def call_json(self, system_prompt: str, user_prompt: str, *, num_predict: int = 512) -> CodecRawResult:
        validate_model_name("ollama", self.model_name)
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": num_predict},
        }
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(OLLAMA_CHAT_ENDPOINT, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            wall = time.perf_counter() - t0
            txt = (out.get("message") or {}).get("content") or ""
            pt = int(out.get("prompt_eval_count", 0))
            ct = int(out.get("eval_count", 0))
            done_reason = out.get("done_reason", "stop")

            self.stats.calls += 1
            self.stats.prompt_tokens += pt
            self.stats.completion_tokens += ct
            self.stats.wall_sec += wall

            if done_reason == "length":
                self.stats.length_truncation += 1
                return CodecRawResult(ok=False, text=txt, error_type="length_truncation", error_msg="done_reason=length", prompt_tokens=pt, completion_tokens=ct, wall_sec=wall)
            parsed = extract_json_dict(txt)
            if parsed is None:
                self.stats.parse_error += 1
                return CodecRawResult(ok=False, text=txt, error_type="parse_error", error_msg="Failed to parse Ollama JSON", prompt_tokens=pt, completion_tokens=ct, wall_sec=wall)
            return CodecRawResult(ok=True, data=parsed, text=txt, prompt_tokens=pt, completion_tokens=ct, wall_sec=wall)
        except Exception as exc:
            wall = time.perf_counter() - t0
            self.stats.calls += 1
            self.stats.api_error += 1
            self.stats.wall_sec += wall
            return CodecRawResult(ok=False, error_type="api_error", error_msg=f"{type(exc).__name__}: {exc}", wall_sec=wall)

    def parse_ear(self, text: str, known_surfaces: set[str] | None = None) -> tuple[ExtractedUtterance, CodecRawResult]:
        raw = self.call_json(EAR_SYSTEM_PROMPT, f"発話:\n{text}\n\nJSONのみ出力してください。", num_predict=400)
        if not raw.ok or raw.data is None:
            return ExtractedUtterance(intent="CONCEPT_PROPERTY", mentions=[], observed_features={}), raw
        return _coerce_extracted(raw.data), raw

    def render_mouth(self, decision: CognitiveDecision, user_text: str, repair_hint: str | None = None) -> tuple[str, CodecRawResult]:
        out = deterministic_mouth_render(decision, user_text)
        return out, CodecRawResult(ok=True, text=out)


class InhibitoryVerifier:
    """Inhibits overconfident / contradictory Mouth hallucinations against CognitiveDecision."""

    _OVERCONF_MARKERS = ("間違いありません", "確実です", "断定できます", "確定しました", "絶対に")
    _QUESTION_MARKERS = ("？", "?", "どちら", "ですか", "でしょうか", "ますか", "確認", "お待ち")
    _CONTRA_MARKERS = ("矛盾", "食い違", "一致しません", "反対", "異なり", "先ほど", "以前")

    def check(self, decision: CognitiveDecision, reply_text: str) -> tuple[bool, str | None]:
        txt = reply_text.strip()
        if not txt:
            return False, "empty_reply"

        st = decision.status
        if st in ("AMBIGUOUS", "CLARIFY_EIG", "TENTATIVE_DOUBT"):
            if any(m in txt for m in self._OVERCONF_MARKERS):
                return False, f"overconfident_phrase_under_{st}"
            if not any(m in txt for m in self._QUESTION_MARKERS):
                return False, f"missing_question_or_uncertainty_under_{st}"

        if st == "CONTRADICTORY":
            if not any(m in txt for m in self._CONTRA_MARKERS):
                return False, "missing_contradiction_flag"

        if st == "NOVEL_CONCEPT":
            if not any(k in txt for k in ("新しい", "新", "未知", "別", "独立", "異なり")):
                return False, "missing_novel_concept_signal"

        return True, None

    def verify_or_repair(
        self,
        codec: LanguageCodec,
        decision: CognitiveDecision,
        user_text: str,
        initial_reply: str,
    ) -> tuple[str, bool]:
        """Verify reply; if rejected, allow 1 repair attempt, else fall back to verified deterministic render."""
        ok, reason = self.check(decision, initial_reply)
        if ok:
            return initial_reply, True

        repaired, _ = codec.render_mouth(decision, user_text, repair_hint=reason)
        ok2, _ = self.check(decision, repaired)
        if ok2:
            return repaired, False
        return deterministic_mouth_render(decision, user_text), False
