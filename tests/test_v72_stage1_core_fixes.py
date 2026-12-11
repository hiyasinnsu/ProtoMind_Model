"""CPU unit tests for v7.2 Stage 1 general architecture & core fixes (JA & EN)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.concept_jepa import ConceptJEPA  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.neural_extractor import NeuralWorkspaceExtractor  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_REVISE,
    REL_IS_A,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    ClaimRecord,
    Proposition,
    ProtoMindCore,
    ThoughtBox,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, select_turn_focus_tbs  # noqa: E402


def _load_tok_and_stats() -> tuple[MinimalSubstitutionTokenizer, UnsupervisedLanguageStats]:
    d = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not d.exists():
        d = ROOT / "runs" / "stage4_pm_v5_6"
    return (
        MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json"),
        UnsupervisedLanguageStats.load(d / "lang_stats.json"),
    )


def _tiny_chat(*, with_neural: bool = True) -> UnifiedProtoMindChat:
    tok, stats = _load_tok_and_stats()
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32) if with_neural else None
    cj = ConceptJEPA(d_model=64, d_jepa=32) if with_neural else None
    return UnifiedProtoMindChat(
        tok,
        lm,
        emb,
        proj,
        ProtoMindCore(init_transition=False),
        GrowingUnitTree(),
        stats,
        device=torch.device("cpu"),
        metacog=mc,
        neural_extractor=ne,
        concept_jepa=cj,
        extractor_mode="auto",
    )


def test_select_turn_focus_tbs_preserves_contradiction_over_known_and_revise() -> None:
    p_con = Proposition(ACT_ASSERT, entity_id=1, element_id=10, polarity=-1, turn_id=1, doc_id="chat")
    p_rev = Proposition(ACT_REVISE, entity_id=1, element_id=10, polarity=1, turn_id=1, doc_id="chat")
    p_kno = Proposition(ACT_ASSERT, entity_id=1, element_id=11, polarity=1, turn_id=1, doc_id="chat")

    tb_con = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_CONTRADICTORY, meta_class=2,
        entity_id=1, element_id=10, polarity=1, evidence_docs=["doc"],
    )
    tb_rev = ThoughtBox(
        speech_act=ACT_REVISE, epistemic_state=STATE_KNOWN, meta_class=0,
        entity_id=1, element_id=10, polarity=1, evidence_docs=["doc"],
    )
    tb_kno = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0,
        entity_id=1, element_id=11, polarity=1, evidence_turns=[1], evidence_docs=["chat"],
    )
    primary, has_ent, active = select_turn_focus_tbs([p_con, p_rev, p_kno], [tb_con, tb_rev, tb_kno], user_text="X")
    assert primary is tb_con and has_ent is True
    assert tb_con in active


def test_select_turn_focus_tbs_same_fact_vs_distinct_fact_with_desk_evidence() -> None:
    # 1. Positive: contradicting claim + follow-up YN question resolving to SAME (entity_id, element_id)
    p_con = Proposition(ACT_ASSERT, entity_id=1, element_id=10, polarity=-1, turn_id=2, doc_id="chat", raw_text="A never glows.")
    p_q_same = Proposition(ACT_ASK_YN, entity_id=1, element_id=99, polarity=0, turn_id=2, doc_id="chat", raw_text="Is that right?")
    tb_con = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_CONTRADICTORY, meta_class=2,
        entity_id=1, element_id=10, polarity=1, evidence_docs=["doc"], evidence_text="A holds a glow when damp.",
    )
    tb_q_same = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0,
        entity_id=1, element_id=10, polarity=1, evidence_docs=["doc"], evidence_text="A holds a glow when damp.",
    )
    prim1, _, act1 = select_turn_focus_tbs([p_con, p_q_same], [tb_con, tb_q_same], user_text="A never glows. Is that right?")
    assert prim1 is tb_con and tb_con in act1

    # 2. Negative 1: same source sentence (`evidence_text` matches) but DISTINCT element_id -> keep STATE_KNOWN answer
    p_q_diff_el = Proposition(ACT_ASK_YN, entity_id=1, element_id=11, polarity=0, turn_id=2, doc_id="chat", raw_text="Does A fly?")
    tb_q_diff_el = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0,
        entity_id=1, element_id=11, polarity=1, evidence_docs=["doc"], evidence_text="A holds a glow when damp.",
    )
    prim2, _, act2 = select_turn_focus_tbs([p_con, p_q_diff_el], [tb_con, tb_q_diff_el], user_text="A never glows. Does A fly?")
    assert prim2 is tb_q_diff_el and tb_con not in act2

    # 3. Negative 2: unrelated contradiction on another entity in same turn -> keep STATE_KNOWN answer
    p_q_other = Proposition(ACT_ASK_YN, entity_id=2, element_id=10, polarity=0, turn_id=2, doc_id="chat", raw_text="Does B glow?")
    tb_q_other = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0,
        entity_id=2, element_id=10, polarity=1, evidence_docs=["doc"], evidence_text="B holds a glow.",
    )
    prim3, _, act3 = select_turn_focus_tbs([p_con, p_q_other], [tb_con, tb_q_other], user_text="A never glows. Does B glow?")
    assert prim3 is tb_q_other and tb_con not in act3


def test_extractor_mode_property_resolves_auto_assignment() -> None:
    chat_with_ne = _tiny_chat(with_neural=True)
    assert chat_with_ne.extractor_mode == "hybrid"
    chat_with_ne.extractor_mode = "statistical"
    assert chat_with_ne.extractor_mode == "statistical"
    chat_with_ne.extractor_mode = "auto"
    assert chat_with_ne.extractor_mode == "hybrid"

    chat_no_ne = _tiny_chat(with_neural=False)
    assert chat_no_ne.extractor_mode == "statistical"
    chat_no_ne.extractor_mode = "auto"
    assert chat_no_ne.extractor_mode == "statistical"


def test_jepa_alignment_skips_same_turn_negated_element() -> None:
    chat = _tiny_chat(with_neural=True)
    reg = chat.core.registry
    ext = chat.extractor
    ent = reg.get_or_create_concept("glimmercat")
    el_neg = ext._register_element_with_tokens("mammals", "mammals", pol=1)
    el_pos = ext._register_element_with_tokens("reptiles", "reptiles", pol=1)
    chat.core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=el_neg, polarity=1, doc_id="bio"))

    class _MockJepa:
        def cosine_similarity_texts(self, a: str, b: str, *_args) -> float:
            return 0.99  # Simulate false high similarity between disjoint categories

    chat.concept_jepa = _MockJepa()  # type: ignore[assignment]
    props = [
        Proposition(ACT_ASSERT, entity_id=ent, element_id=el_neg, polarity=-1, raw_text="not mammals", sent_idx=0),
        Proposition(ACT_ASSERT, entity_id=ent, element_id=el_pos, polarity=1, raw_text="reptiles", sent_idx=0),
    ]
    aligned = chat._align_props_with_jepa_ltm(props)
    assert aligned[0].element_id == el_neg and aligned[0].polarity == -1
    assert aligned[1].element_id == el_pos, "positive sibling claim must not snap onto same-turn negated element"


def test_derive_inherited_two_hop_taxonomy_and_content_polarity_ja_en() -> None:
    _, stats = _load_tok_and_stats()
    for _lang, sub, mid, sup, el_full, el_short in (
        ("ja", "シロバネツル", "ツル類", "湿地鳥", "暗い場所ではほとんど鳴か", "暗い場所で鳴き"),
        ("en", "Frostwing", "Crane", "Wetland bird", "survive in dry deserts easily", "survive in dry deserts"),
    ):
        core = ProtoMindCore(init_transition=False)
        from models.unified_agent import WorkspaceExtractor

        ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
        c_sub = core.registry.get_or_create_concept(sub)
        c_mid = core.registry.get_or_create_concept(mid)
        c_sup = core.registry.get_or_create_concept(sup)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_sub, element_id=REL_IS_A, polarity=1, target_entity_id=c_mid, doc_id="d"))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_mid, element_id=REL_IS_A, polarity=1, target_entity_id=c_sup, doc_id="d"))

        el_p_neg = ext._register_element_with_tokens(el_full, el_full, pol=1)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_mid, element_id=el_p_neg, polarity=-1, doc_id="d"))

        # 2-hop IS_A inheritance query via non-REL_IS_A element whose surface matches `sup`
        el_sup = ext._register_element_with_tokens(sup, sup, pol=1)
        tb_isa = core.step(Proposition(ACT_ASK_YN, entity_id=c_sub, element_id=el_sup, polarity=0))
        assert tb_isa.epistemic_state == STATE_DERIVED and tb_isa.polarity == 1

        # Inherited negative content-matched property query
        el_q = ext._register_element_with_tokens(el_short, el_short, pol=1)
        tb_neg = core.step(Proposition(ACT_ASK_YN, entity_id=c_sub, element_id=el_q, polarity=0))
        assert tb_neg.epistemic_state == STATE_DERIVED and tb_neg.polarity == -1


def test_elaborated_memory_vs_specifier_mismatch_ja_en() -> None:
    _, stats = _load_tok_and_stats()
    from models.unified_agent import WorkspaceExtractor

    for _lang, ent_nm, mem_s, q_match_s, q_num_s, mem_num_s in (
        ("ja", "ホタル石", "暗闇の中で淡い青色に優しく光る性質を持つ", "暗闇の中で光り", "針が5本あり", "針が3本あり"),
        ("en", "Moonstone", "glow softly with pale silver shimmer at midnight", "glow softly at midnight", "has 5 rings", "has 3 rings"),
    ):
        core = ProtoMindCore(init_transition=False)
        ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
        ent = core.registry.get_or_create_concept(ent_nm)
        el_mem = ext._register_element_with_tokens(mem_s, mem_s, pol=1)
        el_num = ext._register_element_with_tokens(mem_num_s, mem_num_s, pol=1)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=el_mem, polarity=1, doc_id="d"))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=el_num, polarity=1, doc_id="d"))

        el_qm = ext._register_element_with_tokens(q_match_s, q_match_s, pol=1)
        tb_m = core.step(Proposition(ACT_ASK_YN, entity_id=ent, element_id=el_qm, polarity=0))
        assert tb_m.epistemic_state == STATE_KNOWN and tb_m.polarity == 1, tb_m

        el_qn = ext._register_element_with_tokens(q_num_s, q_num_s, pol=1)
        tb_n = core.step(Proposition(ACT_ASK_YN, entity_id=ent, element_id=el_qn, polarity=0))
        assert tb_n.epistemic_state == STATE_KNOWN and tb_n.polarity == -1 and tb_n.rule_id == "content_specifier_mismatch", tb_n


def test_single_sentence_wh_why_triggers_causal_loop_ja_en() -> None:
    _, stats = _load_tok_and_stats()
    from models.unified_agent import WorkspaceExtractor

    for _lang, ent_nm, c_s, e_s, q_s in (
        ("ja", "ホタル石", "水分を多く含む", "強い衝撃でも割れにくい", "強い衝撃でも割れにくい理由 ですか"),
        ("en", "Moonstone", "dense crystal bonds", "resists sharp impact steadily", "resists sharp impact steadily why"),
    ):
        core = ProtoMindCore(init_transition=False)
        ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
        ent = core.registry.get_or_create_concept(ent_nm)
        el_c = ext._register_element_with_tokens(c_s, c_s, pol=1)
        el_e = ext._register_element_with_tokens(e_s, e_s, pol=1)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=el_c, polarity=1, doc_id="d"))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=el_e, polarity=1, doc_id="d"))
        core.add_causal_link(el_c, 1, el_e, 1)

        el_q = ext._register_element_with_tokens(q_s, q_s, pol=1)
        tb_w = core.step(Proposition(ACT_ASK_WH, entity_id=ent, element_id=el_q, polarity=0))
        assert tb_w.epistemic_state == STATE_DERIVED and tb_w.rule_id == "iterative_conceptual_loop", tb_w
