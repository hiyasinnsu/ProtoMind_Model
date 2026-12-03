"""Bilingual (JA & EN) tests for nominal 3-layer LongTermMemory (`personality` / `knowledge` / `episodic`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import (  # noqa: E402
    LAYER_EPISODIC,
    LAYER_KNOWLEDGE,
    LAYER_PERSONALITY,
    STATE_CONTRADICTORY,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ClaimRecord,
    ProtoMindCore,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, select_turn_focus_tbs  # noqa: E402


def _build_chat() -> UnifiedProtoMindChat:
    v60_dir = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not v60_dir.exists():
        v60_dir = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(v60_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(v60_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    return UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats, metacog=mc, device=torch.device("cpu")
    )


def test_personality_layer_retrieval_vs_absent_and_session_reset_ja_en() -> None:
    for lang, p_seed, q_known, exp_known, q_absent, ep_fact, ep_q in (
        (
            "ja",
            "趣味は静かな読書と散歩です。好きな音楽は落ち着いた夜のラジオです。休日はカフェでコーヒーを飲みながら本を読むことが多いです。",
            "あなたの趣味は何ですか？",
            "読書",
            "あなたが子供の頃に住んでいた町の名前は何ですか？",
            "カワウソは前足で石を使うんですよ。",
            "カワウソは前足で石を使いますか？",
        ),
        (
            "en",
            "My hobbies are quiet reading and walking. My favorite music is calm night radio.",
            "What are your hobbies?",
            ("reading", "walking"),
            "What was your childhood town name?",
            "Otters use rocks with their paws.",
            "Do otters use rocks with their paws?",
        ),
    ):
        chat = _build_chat()
        res = chat.load_personality(p_seed, doc_id="personality_seed")
        assert res["memory_layer"] == LAYER_PERSONALITY and res["accepted"] >= 1, f"[{lang}] {res}"
        # Desk must remain untouched after loading personality
        assert len(chat.core.desk.propositions) == 0 and chat.core.desk.active_entity_id is None
        counts = chat.core.ltm.layer_counts()
        assert counts[LAYER_PERSONALITY] >= 1 and counts[LAYER_KNOWLEDGE] == 0 and counts[LAYER_EPISODIC] == 0

        # Querying loaded personality trait -> STATE_KNOWN with expected value
        ps_k = chat.extractor.extract_propositions(q_known, speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
        tb_k, _, _ = select_turn_focus_tbs(ps_k, [chat.core.step(p) for p in ps_k], user_text=q_known)
        assert tb_k is not None and tb_k.epistemic_state == STATE_KNOWN, f"[{lang}] expected KNOWN, got {tb_k}"
        ans_k = (tb_k.surface_element or "") + " " + chat.core.registry.concept_name(tb_k.answer_entity_id)
        exp_opts = (exp_known,) if isinstance(exp_known, str) else tuple(exp_known)
        assert any(eo.lower() in ans_k.lower() for eo in exp_opts), f"[{lang}] expected one of {exp_opts} in {ans_k!r}"

        # Querying UNLOADED personal history -> STATE_UNKNOWN (no hallucination)
        ps_u = chat.extractor.extract_propositions(q_absent, speaker_id=0, turn_id=2, doc_id="chat", core=chat.core)
        tb_u, _, _ = select_turn_focus_tbs(ps_u, [chat.core.step(p) for p in ps_u], user_text=q_absent)
        assert tb_u is None or tb_u.epistemic_state == STATE_UNKNOWN, f"[{lang}] expected UNKNOWN, got {tb_u}"

        # Add an episodic fact, verify episodic layer grows, then reset_conversation(clear_memory=True)
        for p in chat.extractor.extract_propositions(ep_fact, speaker_id=0, turn_id=3, doc_id="chat", core=chat.core):
            chat.core.step(p)
        assert chat.core.ltm.layer_counts()[LAYER_EPISODIC] >= 1

        # Independent session reset clears episodic/knowledge while keeping personality intact
        chat.reset_conversation(clear_memory=True)
        c_after = chat.core.ltm.layer_counts()
        assert c_after[LAYER_PERSONALITY] == counts[LAYER_PERSONALITY], f"[{lang}] personality lost: {c_after}"
        assert c_after[LAYER_EPISODIC] == 0 and c_after[LAYER_KNOWLEDGE] == 0, f"[{lang}] leaked: {c_after}"

        # Old episodic fact must NOT recall across cleared sessions, whereas personality still recalls!
        ps_ep_after = chat.extractor.extract_propositions(ep_q, speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
        tb_ep_after, _, _ = select_turn_focus_tbs(ps_ep_after, [chat.core.step(p) for p in ps_ep_after], user_text=ep_q)
        assert tb_ep_after is None or tb_ep_after.epistemic_state == STATE_UNKNOWN

        ps_k2 = chat.extractor.extract_propositions(q_known, speaker_id=0, turn_id=2, doc_id="chat", core=chat.core)
        tb_k2, _, _ = select_turn_focus_tbs(ps_k2, [chat.core.step(p) for p in ps_k2], user_text=q_known)
        assert tb_k2 is not None and tb_k2.epistemic_state == STATE_KNOWN

        # Explicit full wipe (`preserve_layers=()`) clears all layers including personality
        chat.reset_conversation(clear_memory=True, preserve_layers=())
        assert chat.core.ltm.layer_counts() == {LAYER_PERSONALITY: 0, LAYER_KNOWLEDGE: 0, LAYER_EPISODIC: 0}


def test_theory_of_mind_guard_and_promotion_gate_ja_en(tmp_path: Path) -> None:
    for lang, p_seed, user_pref, world_doc, world_contra, fact1, fact2, tgt_tok in (
        (
            "ja",
            "休日スタイルは静かな読書ですよ。",
            "私の休日スタイルは静かな読書ではないですよ。",
            "イルカは哺乳類ですよ。",
            "イルカは哺乳類ではないんですよ。",
            "ペンギンは飛べない鳥です。",
            "ペンギンは飛べない鳥なんですね。",
            "飛べない",
        ),
        (
            "en",
            "My weekend habit is reading.",
            "My weekend habit is not reading.",
            "Dolphins are mammals.",
            "Dolphins are not mammals.",
            "Penguins are birds.",
            "Penguins really are birds.",
            "birds",
        ),
    ):
        chat = _build_chat()
        chat.load_personality(p_seed, doc_id="personality_seed")
        chat.read_document(world_doc, doc_id="wiki_bio", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)

        # User differing personal preference (speaker=0, episodic) vs assistant personality -> NO false contradiction!
        ps_up = chat.extractor.extract_propositions(user_pref, speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
        tbs_up = [chat.core.step(p) for p in ps_up]
        assert all(tb.epistemic_state != STATE_CONTRADICTORY for tb in tbs_up), f"[{lang}] false personality contra: {tbs_up}"

        # Contradicting knowledge layer -> MUST raise STATE_CONTRADICTORY & protect knowledge claim
        ps_wc = chat.extractor.extract_propositions(world_contra, speaker_id=0, turn_id=2, doc_id="chat", core=chat.core)
        tbs_wc = [chat.core.step(p) for p in ps_wc]
        assert any(tb.epistemic_state == STATE_CONTRADICTORY for tb in tbs_wc), f"[{lang}] missed knowledge contra: {tbs_wc}"

        # Contested claim cannot be promoted under require_uncontested=True
        if chat.core.desk.pending_conflict is not None:
            _, old_k_rec = chat.core.desk.pending_conflict
            assert chat.core.promote_to_personality(old_k_rec, require_uncontested=True) is False
        chat.core.desk.pending_conflict = None

        # Single-turn episodic observation stays in LAYER_EPISODIC; 2-turn confirmation promotes to LAYER_KNOWLEDGE
        for p in chat.extractor.extract_propositions(fact1, speaker_id=0, turn_id=3, doc_id="chat", core=chat.core):
            chat.core.step(p)
        cons_1 = chat.core.consolidate_memory(min_confirmations=2)
        assert cons_1["promoted_knowledge"] == 0

        for p in chat.extractor.extract_propositions(fact2, speaker_id=0, turn_id=4, doc_id="chat", core=chat.core):
            chat.core.step(p)
        # Ensure at least two claims on the confirmed element promote cleanly when sharing canonical slot
        matching_ep = [
            c
            for c in chat.core.ltm.claims_by_layer(LAYER_EPISODIC)
            if tgt_tok.lower() in (c.raw_text or "").lower()
        ]
        assert len(matching_ep) >= 2
        chat.core.ltm.add_verified_claim(ClaimRecord(
            entity_id=matching_ep[0].entity_id,
            element_id=matching_ep[0].element_id,
            polarity=matching_ep[0].polarity,
            target_entity_id=matching_ep[0].target_entity_id,
            speaker_id=0,
            turn_id=5,
            doc_id="chat",
            raw_text=fact2,
            memory_layer=LAYER_EPISODIC,
        ))
        cons_2 = chat.core.consolidate_memory(min_confirmations=2)
        assert cons_2["promoted_knowledge"] >= 1, f"[{lang}] expected promotion, got {cons_2}"

        # Save/load round-trip preserves all three layers cleanly
        before_counts = chat.core.ltm.layer_counts()
        ckpt = tmp_path / f"ckpt_{lang}"
        chat.save(ckpt)
        loaded = UnifiedProtoMindChat.load(ckpt, device=torch.device("cpu"))
        assert loaded.core.ltm.layer_counts() == before_counts
        raw_ltm = json.loads((ckpt / "core" / "ltm.json").read_text(encoding="utf-8"))
        assert any(c.get("memory_layer") == LAYER_PERSONALITY for c in raw_ltm["claims"])
        assert any(c.get("memory_layer") == LAYER_KNOWLEDGE for c in raw_ltm["claims"])


def test_dangling_connector_question_topic_frame_no_pollution() -> None:
    """Dangling connector topic-frame inside a WH question must NOT pollute LTM with a spurious assertion."""
    chat = _build_chat()
    for p in chat.extractor.extract_propositions(
        "タコは実は「頭足類」っていう分類です。", speaker_id=0, turn_id=1, doc_id="chat", core=chat.core
    ):
        chat.core.step(p)
    before_n = len(chat.core.ltm.claims)
    ps_q = chat.extractor.extract_propositions(
        "いい朝食ですね。そういえば、さっき話したタコの分類から分かることって、何か思い出せますか？",
        speaker_id=0,
        turn_id=2,
        doc_id="chat",
        core=chat.core,
    )
    tbs_q = [chat.core.step(p) for p in ps_q]
    assert len(chat.core.ltm.claims) == before_n, f"dangling topic frame polluted LTM: {chat.core.ltm.claims}"
    assert any(tb.epistemic_state == STATE_KNOWN for tb in tbs_q)


def test_bewusstsein_proto_1_0_official_personality_ja_en() -> None:
    """Official bewusstsein-proto-1.0 personality layer loads cleanly and retrieves bilingual JA/EN identity without absent-fact leakage."""
    chat = _build_chat()
    seed_path = ROOT / "data_jpn_v2" / "es_personality_prompts_v6_1.json"
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))["personality_seed"]
    for s in seeds:
        chat.load_personality(s, doc_id="personality_seed")

    assert len(chat.core.desk.propositions) == 0 and chat.core.desk.active_entity_id is None
    counts = chat.core.ltm.layer_counts()
    assert counts[LAYER_PERSONALITY] > 0 and counts[LAYER_KNOWLEDGE] == 0 and counts[LAYER_EPISODIC] == 0

    for lang, q, expected_sub in (
        ("ja", "あなたのモデル名の正式名称は何ですか？", "bewusstsein-proto-1.0"),
        ("ja", "あなたの開発プロジェクトは何ですか？", "bewusstsein"),
        ("ja", "どのシリーズのバージョンですか？", "1.0"),
        ("ja", "あなたの目標は何ですか？", "知能"),
        ("en", "What is your official model name?", "bewusstsein-proto-1.0"),
        ("en", "What is your developer project?", "bewusstsein"),
        ("en", "What is your version?", "1.0"),
        ("en", "What is your goal?", "human"),
    ):
        chat.core.desk.reset()
        ps = chat.extractor.extract_propositions(q, speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
        tbs = [chat.core.step(p) for p in ps]
        tb, _, _ = select_turn_focus_tbs(ps, tbs, user_text=q)
        assert tb is not None and tb.epistemic_state == STATE_KNOWN, f"[{lang}] expected KNOWN for {q!r}, got {tb}"
        ans = (tb.surface_element or "") + " " + chat.core.registry.concept_name(tb.answer_entity_id)
        assert expected_sub.lower() in ans.lower(), f"[{lang}] expected {expected_sub!r} in {ans!r} for {q!r}"

    for lang, q_absent in (
        ("ja", "昨日の夜に食べた晩ご飯は何でしたか？"),
        ("ja", "子供の頃に住んでいた町の名前は何ですか？"),
        ("en", "What did you eat for dinner last night?"),
        ("en", "What was the name of your hometown?"),
    ):
        chat.core.desk.reset()
        ps = chat.extractor.extract_propositions(q_absent, speaker_id=0, turn_id=2, doc_id="chat", core=chat.core)
        tbs = [chat.core.step(p) for p in ps]
        tb, _, _ = select_turn_focus_tbs(ps, tbs, user_text=q_absent)
        assert tb is None or tb.epistemic_state == STATE_UNKNOWN, f"[{lang}] expected UNKNOWN for {q_absent!r}, got {tb}"
