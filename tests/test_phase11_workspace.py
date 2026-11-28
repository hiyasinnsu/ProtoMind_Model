"""Offline unit tests for LanguageCodec allowlist governance, InhibitoryVerifier, and ConceptMindWorkspace."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concept_mind.claim_store import ClaimConflict
from concept_mind.language_codec import (
    ALLOWED_OLLAMA_MODELS,
    ALLOWED_OPENCODE_MODELS,
    InhibitoryVerifier,
    MockLanguageCodec,
    OllamaQwenCodec,
    OpenCodeDeepSeekCodec,
    validate_model_name,
)
from concept_mind.metacog_engine import CognitiveDecision
from concept_mind.workspace import ConceptMindWorkspace


def test_model_allowlist_blocks_pro_and_unapproved() -> None:
    assert ALLOWED_OPENCODE_MODELS == frozenset({"deepseek-v4.1-flash"})
    assert ALLOWED_OLLAMA_MODELS == frozenset({"qwen3.5:4b"})

    assert validate_model_name("opencode", "deepseek-v4.1-flash") == "deepseek-v4.1-flash"
    assert validate_model_name("ollama", "qwen3.5:4b") == "qwen3.5:4b"

    with pytest.raises(ValueError):
        OpenCodeDeepSeekCodec(model="deepseek-v4-pro")
    with pytest.raises(ValueError):
        OllamaQwenCodec(model="qwen3:4b")


def test_inhibitory_verifier_blocks_overconfidence_and_missing_contra() -> None:
    v = InhibitoryVerifier()
    codec = MockLanguageCodec()

    dec_ambig = CognitiveDecision(status="AMBIGUOUS", selected_surfaces=["りんご", "Apple社"])
    bad_ambig = "これは間違いありません。確定しました。"
    ok, reason = v.check(dec_ambig, bad_ambig)
    assert not ok and reason is not None
    repaired, first_ok = v.verify_or_repair(codec, dec_ambig, "アップル", bad_ambig)
    assert not first_ok
    assert "どちら" in repaired or "確認" in repaired

    dec_contra = CognitiveDecision(
        status="CONTRADICTORY",
        selected_surfaces=["りんご"],
        conflicts=[
            ClaimConflict(
                kind="EPISODIC_CONTRADICTION",
                turn_a=1,
                turn_b=2,
                concept_id="c_apple_fruit",
                surface_a="りんご",
                surface_b="apple",
                subject_actor="ユーザー",
                predicate="eat",
                reasons=[("polarity_flip", 2.0)],
                conflict_score=2.0,
            )
        ],
    )
    ok_c, _ = v.check(dec_contra, "問題ありません、了解しました。")
    assert not ok_c
    repaired_c, _ = v.verify_or_repair(codec, dec_contra, "りんごを食べた", "了解しました。")
    assert "矛盾" in repaired_c


def test_workspace_fast_chat_contradiction_polysemy_and_novelty() -> None:
    ws = ConceptMindWorkspace(codec=MockLanguageCodec())

    # 1. FAST_CHAT bypasses heavy inference cleanly
    r_chat, d_chat = ws.step("こんにちは、今日はいい天気ですね。")
    assert d_chat.status == "FAST_CHAT"
    assert len(r_chat) > 0

    # 2. Cross-script contradiction (りんご vs apple for same actor ユーザー)
    _, d1 = ws.step("私はりんごを食べない。")
    assert d1.status == "CERTAIN"
    r2, d2 = ws.step("さっきappleを食べた。")
    assert d2.status == "CONTRADICTORY"
    assert "矛盾" in r2

    # 3. Different actor must NOT contradict
    ws.reset_episode()
    _, a1 = ws.step("佐藤さんはりんごを食べない。")
    assert a1.status == "CERTAIN"
    _, a2 = ws.step("鈴木さんはさっきappleを食べた。")
    assert a2.status == "CERTAIN"

    # 4. Polysemy AMBIGUOUS vs RESOLVED
    _, p1 = ws.step("例のアップルについて教えて。")
    assert p1.status == "AMBIGUOUS"
    _, p2 = ws.step("赤い甘いアップルは食べられる果物です。")
    assert p2.status == "CERTAIN"
    assert p2.target_concepts == ["c_apple_fruit"]

    # 5. Multi-turn unknown word ("コルネ") -> TENTATIVE_DOUBT -> CONFIRMED_ALIAS
    ws.reset_episode()
    _, u1 = ws.step("木になる丸い食べられる果物の「コルネ」を観察した。")
    assert u1.status == "TENTATIVE_DOUBT"
    _, u2 = ws.step('{"intent":"CONCEPT_PROPERTY","mentions":["コルネ"],"predicate":"eat","observed_features":{"sweet_taste":1,"peel_before_eat":1,"color_red":1,"crisp_juicy":1,"grows_on_tree":1}}')
    assert u2.status == "TENTATIVE_DOUBT"
    _, u3 = ws.step('{"intent":"CONCEPT_PROPERTY","mentions":["コルネ"],"predicate":"cook","observed_features":{"has_seeds_core":1,"aromatic_fragrant":1,"small_handheld":1,"sour_bitter_savory":1,"soft_flexible":-1,"color_yellow_warm":-1}}')
    assert u3.status == "CONFIRMED_ALIAS"
    assert u3.target_concepts == ["c_apple_fruit"]
