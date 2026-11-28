"""Frozen deterministic parser/renderer specification (`mock_parser_spec.py`) for unit-testing
`ConceptMindWorkspace` BEFORE core implementation (Task 11-1 benchmark-first guarantee).

IMPORTANT SCOPE BOUNDARY (Audit Recommendation #3):
- This deterministic parser reads ONLY explicit tagged/structured utterances or unit-test
  patterns frozen here prior to core development.
- It is NEVER used for 11A-11C pure-core grading (which pass structured feature/claim dicts
  directly) and NEVER used for 11D natural-language LLM comparisons (which use real LLM Ear/Mouth).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass
class ExtractedUtterance:
    """Structured output contract of the Language Ear (`language_codec.py`)."""

    intent: str  # "FAST_CHAT" | "CONCEPT_PROPERTY" | "EPISODIC_CLAIM" | "QUERY_AMBIG" | "ANALOGY" | "REPLY_ANSWER"
    mentions: list[str] = field(default_factory=list)
    subject_actor: str = "ユーザー"
    predicate: str = "state"
    polarity: int = 0  # +1, -1, 0
    time_scope: str = "TIMELESS"  # PAST | PRESENT | FUTURE | HABITUAL | TIMELESS
    certainty: float = 1.0
    observed_features: dict[str, float] = field(default_factory=dict)  # feat_name -> signed weight (+1/-1)
    context_register: str = "ja_casual"
    goal_requires_disambig: bool = True
    reply_value: str | None = None  # "YES" | "NO" | "PARTIAL" | "UNKNOWN"
    reply_axis: str | None = None


_FEATURE_KEYWORDS: dict[str, tuple[str, float]] = {
    "丸い": ("round_shape", 1.0),
    "果物": ("plant_origin", 1.0),
    "果実": ("plant_origin", 1.0),
    "木になる": ("grows_on_tree", 1.0),
    "甘い": ("sweet_taste", 1.0),
    "甘くない": ("sweet_taste", -1.0),
    "酸っぱい": ("sour_bitter_savory", 1.0),
    "シャキシャキ": ("crisp_juicy", 1.0),
    "ジューシー": ("crisp_juicy", 1.0),
    "皮をむく": ("peel_before_eat", 1.0),
    "食べられる": ("edible", 1.0),
    "食べられない": ("edible", -1.0),
    "赤い": ("color_red", 1.0),
    "青色": ("color_blue_white", 1.0),
    "緑": ("color_green", 1.0),
    "黄色": ("color_yellow_warm", 1.0),
    "金属製": ("metallic", 1.0),
    "電子": ("electronic_digital", 1.0),
    "企業": ("commercial_entity", 1.0),
    "空を飛ぶ": ("in_air", 1.0),
    "空から降る": ("falls_from_sky", 1.0),
    "水辺": ("aquatic", 1.0),
    "車輪": ("has_wheels", 1.0),
    "線路": ("on_rails", 1.0),
    "走る": ("moves_people", 1.0),
    "柔らかい": ("soft_flexible", 1.0),
    "硬い": ("hard_rigid", 1.0),
    "温かい": ("warm_hot", 1.0),
    "冷たい": ("cold_cool", 1.0),
}

_CHAT_MARKERS = ("こんにちは", "元気", "ありがとう", "おやすみ", "おはよう", "天気ですね")


def frozen_mock_parse(text: str, known_surfaces: set[str] | None = None) -> ExtractedUtterance:
    """Frozen deterministic Ear parser for offline unit tests and mock workspace wiring."""
    t = text.strip()
    reg = "en_std" if re.search(r"[a-zA-Z]{2,}", t) and not re.search(r"[ぁ-んァ-ン一-龥]", t) else "ja_casual"
    if re.search(r"[ァ-ヴー]{3,}", t) and "です" in t:
        reg = "ja_catalog"

    # Quick structured JSON passthrough for explicit mock test inputs
    if t.startswith("{") and t.endswith("}"):
        import json

        obj = json.loads(t)
        return ExtractedUtterance(
            intent=obj.get("intent", "CONCEPT_PROPERTY"),
            mentions=list(obj.get("mentions", [])),
            subject_actor=obj.get("subject_actor", "ユーザー"),
            predicate=obj.get("predicate", "state"),
            polarity=int(obj.get("polarity", 0)),
            time_scope=obj.get("time_scope", "TIMELESS"),
            certainty=float(obj.get("certainty", 1.0)),
            observed_features={k: float(v) for k, v in obj.get("observed_features", {}).items()},
            context_register=obj.get("context_register", reg),
            goal_requires_disambig=bool(obj.get("goal_requires_disambig", True)),
            reply_value=obj.get("reply_value"),
            reply_axis=obj.get("reply_axis"),
        )

    if any(m in t for m in _CHAT_MARKERS) and len(t) < 28:
        return ExtractedUtterance(intent="FAST_CHAT", context_register=reg)

    mentions: list[str] = []
    if "[???]" in t:
        mentions.append("[???]")
    if known_surfaces:
        for s in sorted(known_surfaces, key=len, reverse=True):
            if s and s in t and s not in mentions:
                mentions.append(s)

    # Extract quoted unknown terms 「...」 or "..."
    for qm in re.findall(r"[「\"]([ぁ-んァ-ン一-龥a-zA-Z0-9_]+)[」\"]", t):
        if qm not in mentions:
            mentions.append(qm)

    obs: dict[str, float] = {}
    for kw, (feat, val) in _FEATURE_KEYWORDS.items():
        if kw in t:
            obs[feat] = val

    # Detect subject actor
    actor = "ユーザー"
    m_actor = re.match(r"([A-Za-zぁ-んァ-ン一-龥]+(?:さん|君))は", t)
    if m_actor:
        actor = m_actor.group(1)

    # Detect episodic action claim vs concept property
    if "食べない" in t or "嫌い" in t or "使わない" in t:
        pol = -1
        pred = "like" if "嫌い" in t else "eat"
        ts = "PAST" if ("昔" in t or "さっき" in t or "昨日" in t) else ("PRESENT" if "今は" in t else "HABITUAL")
        return ExtractedUtterance(
            intent="EPISODIC_CLAIM",
            mentions=mentions,
            subject_actor=actor,
            predicate=pred,
            polarity=pol,
            time_scope=ts,
            observed_features=obs,
            context_register=reg,
        )
    if "食べた" in t or "食べる" in t or "好き" in t:
        pol = 1
        pred = "like" if "好き" in t else "eat"
        ts = "PAST" if ("昔" in t or "さっき" in t or "昨日" in t) else ("PRESENT" if "今は" in t else "HABITUAL")
        return ExtractedUtterance(
            intent="EPISODIC_CLAIM",
            mentions=mentions,
            subject_actor=actor,
            predicate=pred,
            polarity=pol,
            time_scope=ts,
            observed_features=obs,
            context_register=reg,
        )

    intent = "QUERY_AMBIG" if ("似ている" in t or "どちら" in t or "どれ" in t) else "CONCEPT_PROPERTY"
    if "似ている" in t:
        intent = "ANALOGY"
    return ExtractedUtterance(
        intent=intent,
        mentions=mentions,
        subject_actor=actor,
        predicate="property",
        polarity=1 if obs else 0,
        time_scope="TIMELESS",
        observed_features=obs,
        context_register=reg,
        goal_requires_disambig=("買" in t or "選" in t or "どれ" in t),
    )
