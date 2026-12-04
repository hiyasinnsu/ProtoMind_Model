"""Stage 2C 一般化修正の回帰テスト（日英両方・仕組みの検証）。

対象（project.md §33.3-2 の 6 修正）:
1. `read_document(silent=True)` 中は継承信念との食い違いで下位種別の例外を拒否しない。
2. 非監視 `compute_bound_neg_units` が「付着して現れる否定単位」と「独立語の否定単位」を分ける。
3. `prune_spurious_wh_units` が「答えが はい/いいえ 型になる問いの先頭語」を疑問詞から外し、本物の疑問詞は残す。
4. `LongTermMemory.derive_inherited` が単位の切り方（サブワード分割）に依存せず、概念の表層で祖先に届く。
5. `hybrid` 併合で、統計側が「問いだけ」と判定した文にニューラル側の `ACT_ASSERT` を混ぜない。
6. `_split_sentences_keep_punct` が `?`/`？` などの文末記号を保持する（小数点では切らない）。

練習 4 領域・`diverse_prose_v71` 6 領域・取り置き領域の語と文型は使わない。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.concept_jepa import ConceptJEPA  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.neural_extractor import NeuralWorkspaceExtractor  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    ACT_ASSERT,
    REL_IS_A,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    ClaimRecord,
    Proposition,
    ProtoMindCore,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import (  # noqa: E402
    UnifiedProtoMindChat,
    UnsupervisedLanguageStats,
    WorkspaceExtractor,
    _split_sentences_keep_punct,
)


def _load_tok_and_stats() -> tuple[MinimalSubstitutionTokenizer, UnsupervisedLanguageStats]:
    d = ROOT / "runs" / "stage8_pm_v7_2_s2c"
    if not d.exists():
        d = ROOT / "runs" / "stage8_pm_v7_2_s2a"
    return (
        MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json"),
        UnsupervisedLanguageStats.load(d / "lang_stats.json"),
    )


def _tiny_chat(tok: MinimalSubstitutionTokenizer, stats: UnsupervisedLanguageStats) -> UnifiedProtoMindChat:
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    return UnifiedProtoMindChat(
        tok,
        lm,
        ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True),
        WorkspaceProjector(d_model=64),
        ProtoMindCore(init_transition=False),
        GrowingUnitTree(),
        stats,
        device=torch.device("cpu"),
        metacog=MetacognitiveController(d_model=64),
        neural_extractor=NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32, n_layers=2),
        concept_jepa=ConceptJEPA(d_model=64, d_jepa=32),
        extractor_mode="hybrid",
    )


# --- 6. 文末記号の保持 -------------------------------------------------------


def test_split_sentences_keep_punct_preserves_terminators_ja_en() -> None:
    assert _split_sentences_keep_punct("Do owls hunt at night? They do. It costs 3.5 coins!") == [
        "Do owls hunt at night?",
        "They do.",
        "It costs 3.5 coins!",
    ]
    assert _split_sentences_keep_punct("フクロウは夜に狩りをしますか？はい。そうです") == [
        "フクロウは夜に狩りをしますか？",
        "はい。",
        "そうです",
    ]
    # 記号だけの断片は文にしない
    assert _split_sentences_keep_punct("?? 。") == []


# --- 2. 付着否定と独立否定の非監視分離 -----------------------------------------


def test_compute_bound_neg_units_separates_attached_from_free_ja_en() -> None:
    tok, _ = _load_tok_and_stats()
    st = UnsupervisedLanguageStats(neg_units=["ません", "not", "ぬ"])
    lines = (
        ["この石は割れません。", "風車は回りません。", "その鍵は開きません。", "白い紙は燃えません。", "古い時計は止まりません。", "この橋は揺れません。"]
        + ["Glass is not soft.", "The gate is not open.", "This rope is not long.", "That lamp is not bright.", "The road is not wide.", "My cup is not full."]
    )
    bound = st.compute_bound_neg_units(lines, tokenizer=tok)
    assert "ません" in bound, bound  # 語幹に付着して現れる
    assert "not" not in bound, bound  # 独立語として現れる
    assert "ぬ" not in bound, bound  # 付着の出現が最小支持数に届かない
    assert st.bound_neg_units == bound

    st_empty = UnsupervisedLanguageStats(neg_units=[])
    assert st_empty.compute_bound_neg_units(lines, tokenizer=tok) == []


# --- 3. 疑問詞候補の統計的な刈り込み ---------------------------------------------


def test_prune_spurious_wh_units_drops_polar_openers_keeps_wh_ja_en() -> None:
    tok, _ = _load_tok_and_stats()
    st = UnsupervisedLanguageStats(
        wh_units=["where", "does", "どこ", "得意"],
        social_prototypes=["yes", "はい"],
    )
    dialogues: list[list[str]] = []
    for i in range(12):
        dialogues.append([f"Where is the old mill {i}?", "Near the river bend."])
        dialogues.append([f"Does the shop {i} open early?", "Yes, at six."])
        dialogues.append([f"古い水車{i}はどこにありますか？", "川の曲がり角の近くです。"])
        dialogues.append([f"料理{i}は得意ですか？", "はい、少しだけ。"])
    st.prune_spurious_wh_units(dialogues, tokenizer=tok)
    assert "where" in st.wh_units and "どこ" in st.wh_units, st.wh_units
    assert "does" not in st.wh_units and "得意" not in st.wh_units, st.wh_units


# --- 1. 黙読中の下位種別例外の保持 ---------------------------------------------


def _subtype_setup(parent: str, child: str, feat: str) -> tuple[ProtoMindCore, int, int, int]:
    _, stats = _load_tok_and_stats()
    core = ProtoMindCore(init_transition=False)
    ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
    c_par = core.registry.get_or_create_concept(parent)
    c_ch = core.registry.get_or_create_concept(child)
    core.ltm.add_verified_claim(ClaimRecord(entity_id=c_ch, element_id=REL_IS_A, polarity=1, target_entity_id=c_par, doc_id="d0"))
    el = ext._register_element_with_tokens(feat, feat, pol=1)
    core.ltm.add_verified_claim(ClaimRecord(entity_id=c_par, element_id=el, polarity=1, doc_id="d0"))
    return core, c_par, c_ch, el


def test_read_document_silent_keeps_subtype_exception_ja_en() -> None:
    for parent, child, feat in (
        ("ツチガエル", "イワツチガエル", "湿った土にもぐる"),
        ("Burrow frog", "Rock burrow frog", "digs into damp soil"),
    ):
        core, _c_par, c_ch, el = _subtype_setup(parent, child, feat)
        res = core.read_document([Proposition(ACT_ASSERT, entity_id=c_ch, element_id=el, polarity=-1)], doc_id="d1")
        assert res["contradictions_held"] == 0, res
        active = core.ltm.active_claims(c_ch, el)
        assert active and active[0].polarity == -1, active
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=c_ch, element_id=el, polarity=0))
        assert tb.epistemic_state == STATE_KNOWN and tb.polarity == -1, tb

        # 会話（黙読でない）での同じ主張は、継承した信念との食い違いとして保留される
        core_chat, _, c_ch2, el2 = _subtype_setup(parent, child, feat)
        tb_chat = core_chat.step(Proposition(ACT_ASSERT, entity_id=c_ch2, element_id=el2, polarity=-1, doc_id="chat"))
        assert tb_chat.epistemic_state == STATE_CONTRADICTORY, tb_chat


# --- 4. 単位の切り方に依存しない継承 ---------------------------------------------


def test_derive_inherited_independent_of_unit_segmentation_ja_en() -> None:
    _, stats = _load_tok_and_stats()
    for sub, mid, sup, bad_sup_toks, q_el, wrong_el in (
        ("ハシボソシギ", "シギ類", "大型水鳥", ["大型水", "鳥"], "水鳥", "森林鳥"),
        ("Slimbill", "Sandpiper", "large waterbird", ["larg", "ewat", "erbird"], "waterbird", "forestbird"),
    ):
        core = ProtoMindCore(init_transition=False)
        reg = core.registry
        ext = WorkspaceExtractor(stats, GrowingUnitTree(), reg)
        c_sub = reg.get_or_create_concept(sub)
        c_mid = reg.get_or_create_concept(mid)
        c_sup = reg.get_or_create_concept(sup)
        # 2 段の上位関係（直接の 1 段は「既知」になるので継承の検証にならない）
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_sub, element_id=REL_IS_A, polarity=1, target_entity_id=c_mid, doc_id="d"))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_mid, element_id=REL_IS_A, polarity=1, target_entity_id=c_sup, doc_id="d"))
        # 祖先概念の単位分割を、問いの要素と境界が揃わない切り方にする
        reg.concept_tokens[c_sup] = list(bad_sup_toks)

        el_q = ext._register_element_with_tokens(q_el, q_el, pol=1)
        reg.element_tokens[el_q] = [q_el]
        pol, chain = core.ltm.derive_inherited(c_sub, el_q, registry=reg)
        assert pol == 1, (sub, sup, pol, chain)
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=c_sub, element_id=el_q, polarity=0))
        assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1, tb

        # 表層が祖先に含まれない要素では継承しない
        el_w = ext._register_element_with_tokens(wrong_el, wrong_el, pol=1)
        pol_w, _ = core.ltm.derive_inherited(c_sub, el_w, registry=reg)
        assert pol_w == 0, (wrong_el, pol_w)


def test_derive_inherited_does_not_drop_short_specifier_units_ja_en() -> None:
    """問いの短い単位（1 文字の語幹・数字）を照合から捨てると、部分一致が継承の肯定に化ける（2026-12-04 後退の再発防止）。"""
    _, stats = _load_tok_and_stats()
    for sub, anc, anc_toks, q_el, q_toks in (
        ("ヒレナガ", "肺で呼吸し", ["肺", "呼吸"], "えらで呼吸する", ["え", "呼吸"]),
        ("Glowsquids", "cephalopods with 3 hearts", ["cephalopods", "with", "3", "hearts"], "2 hearts", ["2", "hearts"]),
    ):
        core = ProtoMindCore(init_transition=False)
        reg = core.registry
        ext = WorkspaceExtractor(stats, GrowingUnitTree(), reg)
        c_sub = reg.get_or_create_concept(sub)
        c_anc = reg.get_or_create_concept(anc)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_sub, element_id=REL_IS_A, polarity=1, target_entity_id=c_anc, doc_id="d"))
        reg.concept_tokens[c_anc] = list(anc_toks)
        el_q = ext._register_element_with_tokens(q_el, q_el, pol=1)
        reg.element_tokens[el_q] = list(q_toks)
        pol, chain = core.ltm.derive_inherited(c_sub, el_q, registry=reg)
        assert pol == 0, (sub, q_el, pol, chain)


# --- 5. hybrid 併合での疑問文の保護 ---------------------------------------------


def test_hybrid_merge_keeps_question_only_sentences_free_of_neural_asserts(monkeypatch: Any) -> None:
    tok, stats = _load_tok_and_stats()
    for text, ent_nm, el_q_s, el_n_s, ent2_nm, el2_s in (
        ("ツノトカゲは砂にもぐりますか？ヤマネは木の穴で眠る。", "ツノトカゲ", "砂にもぐる", "砂の色", "ヤマネ", "木の穴で眠る"),
        ("Do horned lizards burrow in sand? Dormice sleep in tree holes.", "horned lizards", "burrow in sand", "sand color", "dormice", "sleep in tree holes"),
    ):
        chat = _tiny_chat(tok, stats)
        reg = chat.core.registry
        e1 = chat.extractor._get_or_create_concept(ent_nm)
        e2 = chat.extractor._get_or_create_concept(ent2_nm)
        el_q = chat.extractor._register_element_with_tokens(el_q_s, el_q_s, pol=1)
        el_n = chat.extractor._register_element_with_tokens(el_n_s, el_n_s, pol=1)
        el_2 = chat.extractor._register_element_with_tokens(el2_s, el2_s, pol=1)
        assert reg.concept_name(e1) and reg.concept_name(e2)

        stat_props = [
            Proposition(ACT_ASK_YN, entity_id=e1, element_id=el_q, polarity=0, sent_idx=0),
            Proposition(ACT_ASSERT, entity_id=e2, element_id=el_2, polarity=1, sent_idx=1),
        ]
        neural_props = [
            # 問いだけの文（sent 0）に紛れ込んだ主張 → 併合しない
            Proposition(ACT_ASSERT, entity_id=e1, element_id=el_n, polarity=1, sent_idx=0),
            # 主張文（sent 1）での別対象の主張 → 併合する
            Proposition(ACT_ASSERT, entity_id=e1, element_id=el_n, polarity=1, sent_idx=1),
        ]
        monkeypatch.setattr(chat.extractor, "extract_propositions", lambda *_a, **_k: list(stat_props))
        monkeypatch.setattr(
            chat.neural_extractor, "extract_propositions_and_causal", lambda *_a, **_k: (list(neural_props), [], [])
        )
        merged = chat._extract_turn_props_with_mode(text, speaker_id=0, turn_id=1, doc_id="chat")
        sent0 = [p for p in merged if p.sent_idx == 0]
        assert sent0 and all(p.speech_act == ACT_ASK_YN for p in sent0), merged
        sent1_e1 = [p for p in merged if p.sent_idx == 1 and p.entity_id == e1 and p.speech_act == ACT_ASSERT]
        assert len(sent1_e1) == 1, merged
