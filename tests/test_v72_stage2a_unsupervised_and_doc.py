"""CPU unit tests for v7.2 Stage 2A unsupervised language stats, non-ASCII generality,
full-document reading, and general core reasoning fixes (JA, EN & German/French).
"""

from __future__ import annotations

import json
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
    ACT_ASK_YN,
    ACT_ASSERT,
    REL_IS_A,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ClaimRecord,
    Proposition,
    ProtoMindCore,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, WorkspaceExtractor  # noqa: E402


def _load_v72_tok_and_stats() -> tuple[MinimalSubstitutionTokenizer, UnsupervisedLanguageStats]:
    tok_p = ROOT / "runs" / "stage8_pm_v7_2_s2a" / "dynamic_unit_tokenizer.json"
    st_p = ROOT / "data_jpn_v2" / "lang_stats_v7_2.json"
    if not tok_p.exists():
        tok_p = ROOT / "runs" / "stage6_pm_v7_0_final" / "dynamic_unit_tokenizer.json"
    if not st_p.exists():
        st_p = ROOT / "runs" / "stage6_pm_v7_0_final" / "lang_stats.json"
    return MinimalSubstitutionTokenizer.load(tok_p), UnsupervisedLanguageStats.load(st_p)


def _tiny_chat_v72() -> UnifiedProtoMindChat:
    tok, stats = _load_v72_tok_and_stats()
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32)
    cj = ConceptJEPA(d_model=64, d_jepa=32)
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
        extractor_mode="hybrid",
    )


def test_isascii_guardrail_non_regression() -> None:
    ua_txt = (ROOT / "models" / "unified_agent.py").read_text(encoding="utf-8")
    pm_txt = (ROOT / "models" / "protomind_core.py").read_text(encoding="utf-8")
    assert ua_txt.count("isascii()") <= 40, f"unified_agent.py isascii() exceeded baseline 40: {ua_txt.count('isascii()')}"
    assert pm_txt.count("isascii()") <= 5, f"protomind_core.py isascii() exceeded baseline 5: {pm_txt.count('isascii()')}"


def test_lang_stats_v72_and_audit_integrity() -> None:
    stats_p = ROOT / "data_jpn_v2" / "lang_stats_v7_2.json"
    audit_p = ROOT / "data_jpn_v2" / "lang_stats_v7_2_audit.json"
    assert stats_p.exists() and audit_p.exists()

    stats = UnsupervisedLanguageStats.load(stats_p)
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    assert audit["leak_hits"] == 0
    assert audit["unified_agent_isascii"] <= 40
    assert audit["protomind_core_isascii"] <= 5

    assert "は" in stats.topic_connectors
    assert "の" not in stats.topic_connectors and "には" not in stats.topic_connectors
    assert "です" in stats.copula_endings and "か" in stats.question_endings
    assert "ません" in stats.neg_units and "ない" in stats.neg_units
    assert "not" in stats.neg_units
    fused = [w for w in ("dont", "cant", "isnt", "didnt", "havent", "arent", "wouldnt") if w in stats.neg_units]
    assert len(fused) >= 5, fused
    for bad in ("ている", "てしま", "たの", "たら", "だ", "や", "yes", "been", "happy"):
        assert bad not in stats.neg_units
    assert any(w in stats.wh_units for w in ("何", "どこ", "いつ", "どう", "どれ"))
    assert "what" in stats.wh_units and "where" in stats.wh_units and "arent" not in stats.wh_units
    for bad_let in ("a", "d", "e", "l", "n", "o", "r", "s", "t", "w", "y"):
        assert bad_let not in stats.inflection_suffixes


def test_non_ascii_spaced_european_tokens_preserved() -> None:
    _, stats = _load_v72_tok_and_stats()
    core = ProtoMindCore(init_transition=False)
    ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)

    # Space-delimited German/French phrases must NOT trigger unspaced 1-char inflection peeling
    toks_de = ext._content_tokens_for_registry("über große brücke")
    toks_fr = ext._content_tokens_for_registry("élève calme parle")
    assert "über" in toks_de and "große" in toks_de and "brücke" in toks_de, toks_de
    assert "élève" in toks_fr and "calme" in toks_fr and "parle" in toks_fr, toks_fr


def test_read_document_full_doc_anaphora_ja_en() -> None:
    chat = _tiny_chat_v72()
    # Deterministic statistical path on _tiny_chat_v72 (untrained neural_extractor has random weights)
    chat.extractor_mode = "statistical"
    # JA full-document reading across sentences with topic carry-over
    chat.read_document("アオバハトは森の果実を食べます。しかもとても静かに移動します。", doc_id="doc_ja_bird")
    c_ja = chat.core.registry.surface_to_concept.get("アオバハト")
    assert c_ja is not None
    claims_ja = [c for (e, _), cs in chat.core.ltm.claims.items() if e == c_ja for c in cs if not c.superseded]
    assert len(claims_ja) >= 2, f"Expected >=2 claims carried for アオバハト across sentences, got {claims_ja}"

    chat.reset_conversation()
    # EN full-document reading carrying subject into second sentence anaphoric pronoun (`They`)
    chat.read_document("Silverbeaks are mountain birds. They can glide over cliffs.", doc_id="doc_en_bird")
    c_en = chat.core.registry.surface_to_concept.get("silverbeaks")
    assert c_en is not None
    claims_en = [c for (e, _), cs in chat.core.ltm.claims.items() if e == c_en for c in cs if not c.superseded]
    assert len(claims_en) >= 2, f"Expected >=2 claims carried for Silverbeaks across sentences, got {claims_en}"


def test_subtype_exception_priority_and_conflicting_subtypes_ja_en() -> None:
    _, stats = _load_v72_tok_and_stats()
    for _lang, parent, child_pos, child_neg, feat in (
        ("ja", "コケシドリ", "ヤマコケシドリ", "ウミコケシドリ", "長い尾を持つ"),
        ("en", "Crestbird", "Hill Crestbird", "Sea Crestbird", "builds mud nests"),
    ):
        core = ProtoMindCore(init_transition=False)
        ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
        c_par = core.registry.get_or_create_concept(parent)
        c_pos = core.registry.get_or_create_concept(child_pos)
        c_neg = core.registry.get_or_create_concept(child_neg)

        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_pos, element_id=REL_IS_A, polarity=1, target_entity_id=c_par, doc_id="bio"))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_neg, element_id=REL_IS_A, polarity=1, target_entity_id=c_par, doc_id="bio"))

        el_f = ext._register_element_with_tokens(feat, feat, pol=1)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_pos, element_id=el_f, polarity=1, doc_id="bio"))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_neg, element_id=el_f, polarity=-1, doc_id="bio"))

        # Without direct parent claim, conflicting child subtypes yield STATE_UNKNOWN(unresolved_difference)
        tb_unc = core.step(Proposition(ACT_ASK_YN, entity_id=c_par, element_id=el_f, polarity=0))
        assert tb_unc.epistemic_state == STATE_UNKNOWN and tb_unc.unknown_kind == "unresolved_difference", tb_unc

        # Child exception beats parent claim on direct content match
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c_par, element_id=el_f, polarity=1, doc_id="bio"))
        tb_exc = core.step(Proposition(ACT_ASK_YN, entity_id=c_neg, element_id=el_f, polarity=0))
        assert tb_exc.epistemic_state == STATE_KNOWN and tb_exc.polarity == -1, tb_exc


def test_symmetric_content_and_negated_isa_contradiction() -> None:
    _, stats = _load_v72_tok_and_stats()
    core = ProtoMindCore(init_transition=False)
    ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
    ent = core.registry.get_or_create_concept("glimmermoss")
    el_a = ext._register_element_with_tokens("glows gently at dusk", "glows gently at dusk", pol=1)
    core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=el_a, polarity=1, doc_id="doc_a"))

    # Contradictory claim with different doc_id triggers STATE_CONTRADICTORY symmetrically
    tb_c = core.step(Proposition(ACT_ASSERT, entity_id=ent, element_id=el_a, polarity=-1, doc_id="doc_b", raw_text="not glows gently at dusk"))
    assert tb_c.epistemic_state == STATE_CONTRADICTORY, tb_c
    assert core.ltm.active_claims(ent, el_a)[0].polarity == 1, "Contradiction must not silently overwrite original claim"

    # Positive IS_A in doc vs negated IS_A assertion -> STATE_CONTRADICTORY
    c_sup = core.registry.get_or_create_concept("fern")
    core.ltm.add_verified_claim(ClaimRecord(entity_id=ent, element_id=REL_IS_A, polarity=1, target_entity_id=c_sup, doc_id="doc_a"))
    tb_isa_c = core.step(Proposition(ACT_ASSERT, entity_id=ent, element_id=REL_IS_A, polarity=-1, target_entity_id=c_sup, doc_id="chat"))
    assert tb_isa_c.epistemic_state == STATE_CONTRADICTORY, tb_isa_c


def test_derived_inherited_from_parent() -> None:
    _, stats = _load_v72_tok_and_stats()
    core = ProtoMindCore(init_transition=False)
    ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)
    c_par = core.registry.get_or_create_concept("Stonefish")
    c_ch = core.registry.get_or_create_concept("Red Stonefish")
    core.ltm.add_verified_claim(ClaimRecord(entity_id=c_ch, element_id=REL_IS_A, polarity=1, target_entity_id=c_par, doc_id="d"))
    el = ext._register_element_with_tokens("lives in deep reefs", "lives in deep reefs", pol=1)
    core.ltm.add_verified_claim(ClaimRecord(entity_id=c_par, element_id=el, polarity=1, doc_id="d"))

    tb = core.step(Proposition(ACT_ASK_YN, entity_id=c_ch, element_id=el, polarity=0))
    assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1, tb
