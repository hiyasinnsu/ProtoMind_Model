"""Stage 2B tests: multi-subword EN negation, 2-layer Viterbi NeuralWorkspaceExtractor, JEPA HN/BFS, & guardrails."""

from __future__ import annotations

import json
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
from models.neural_extractor import (  # noqa: E402
    N_SPAN_TAGS,
    REL_TYPE_ATTR,
    REL_TYPE_IS_A,
    TAG_B_EL,
    TAG_B_ENT,
    TAG_B_TGT,
    TAG_I_EL,
    TAG_I_ENT,
    TAG_I_TGT,
    TAG_O,
    NeuralWorkspaceExtractor,
    viterbi_decode_bio,
)
from models.protomind_core import ACT_ASSERT, ConceptRegistry, LAYER_KNOWLEDGE, Proposition, ProtoMindCore, REL_IS_A  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, WorkspaceExtractor  # noqa: E402


def _load_v72_tok_and_stats() -> tuple[MinimalSubstitutionTokenizer, UnsupervisedLanguageStats]:
    d = ROOT / "runs" / "stage8_pm_v7_2_s2b"
    if not d.exists():
        d = ROOT / "runs" / "stage8_pm_v7_2_s2a"
    return (
        MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json"),
        UnsupervisedLanguageStats.load(d / "lang_stats.json"),
    )


def test_multi_subword_fused_en_negators() -> None:
    tok, stats = _load_v72_tok_and_stats()
    tree = GrowingUnitTree(stats, tok)
    reg = ConceptRegistry()
    ext = WorkspaceExtractor(stats, tree, reg, tokenizer=tok)

    samples = [
        "You don't need client licenses.",
        "It can't be transmitted.",
        "Frogs aren't mammals.",
        "Birds are not fish.",
    ]
    for s in samples:
        ps = ext.extract_propositions(s, speaker_id=0, turn_id=1, doc_id="s2b_neg")
        assert ps, f"Expected proposition for: {s}"
        assert any(int(p.polarity) == -1 for p in ps), f"Missing polarity=-1 for {s}: {ps}"
        assert not any(p.element_id == REL_IS_A and int(p.polarity) > 0 for p in ps), (
            f"Spurious +1 IS_A emitted for negated copula {s}: {ps}"
        )


def test_viterbi_decode_bio_blocks_illegal_transitions() -> None:
    logits = torch.full((6, N_SPAN_TAGS), -2.0, dtype=torch.float32)
    # Try to tempt illegal O -> I_ENT, B_ENT -> I_EL, and start-on-I_TGT
    logits[0, TAG_I_TGT] = 10.0
    logits[0, TAG_B_ENT] = 4.0
    logits[1, TAG_I_ENT] = 5.0
    logits[2, TAG_O] = 8.0
    logits[3, TAG_I_ENT] = 9.0  # Illegal O -> I_ENT
    logits[3, TAG_B_EL] = 4.0
    logits[4, TAG_I_TGT] = 9.0  # Illegal B_EL -> I_TGT
    logits[4, TAG_I_EL] = 4.0
    logits[5, TAG_O] = 5.0

    path = viterbi_decode_bio(logits)
    assert len(path) == 6
    assert path[0] not in (TAG_I_ENT, TAG_I_EL, TAG_I_TGT)
    for t in range(1, len(path)):
        cur, prev = path[t], path[t - 1]
        if cur == TAG_I_ENT:
            assert prev in (TAG_B_ENT, TAG_I_ENT)
        elif cur == TAG_I_EL:
            assert prev in (TAG_B_EL, TAG_I_EL)
        elif cur == TAG_I_TGT:
            assert prev in (TAG_B_TGT, TAG_I_TGT)
    assert path[3] == TAG_B_EL
    assert path[4] == TAG_I_EL


def test_neural_extractor_n_layers_2_and_compat() -> None:
    for n_layers in (1, 2):
        ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32, n_layers=n_layers)
        ne.eval()
        cfg = ne.config()
        assert cfg["n_layers"] == n_layers
        h = torch.randn(2, 8, 64)
        m = torch.ones(2, 8, dtype=torch.bool)
        out = ne(h, m)
        assert out["span_logits"].shape == (2, 8, N_SPAN_TAGS)

        ne_reloaded = NeuralWorkspaceExtractor(**cfg)
        ne_reloaded.load_state_dict(ne.state_dict())
        ne_reloaded.eval()
        out2 = ne_reloaded(h, m)
        assert torch.allclose(out["pol_logits"], out2["pol_logits"], atol=1e-5)


def test_extract_propositions_multi_clause_subject_carry_over_ja_en(monkeypatch: Any) -> None:
    tok, stats = _load_v72_tok_and_stats()
    tree = GrowingUnitTree(stats, tok)
    reg = ConceptRegistry()
    ext = WorkspaceExtractor(stats, tree, reg, tokenizer=tok)
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32, n_layers=2)

    clause_map = {
        "サメは魚類で": {"act": ACT_ASSERT, "polarity": 1, "rel_type": REL_TYPE_IS_A, "ent": "サメ", "el": "", "tgt": "魚類", "confidence": 0.95},
        "冷たい海で泳ぐ": {"act": ACT_ASSERT, "polarity": 1, "rel_type": REL_TYPE_ATTR, "ent": "", "el": "冷たい海で泳ぐ", "tgt": "", "confidence": 0.95},
        "Sharks are fish": {"act": ACT_ASSERT, "polarity": 1, "rel_type": REL_TYPE_IS_A, "ent": "Sharks", "el": "", "tgt": "fish", "confidence": 0.95},
        "swim quickly": {"act": ACT_ASSERT, "polarity": 1, "rel_type": REL_TYPE_ATTR, "ent": "", "el": "swim quickly", "tgt": "", "confidence": 0.95},
    }

    def _fake_decode(text: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        key = text.strip().rstrip("。.")
        for k, v in clause_map.items():
            if k.lower() == key.lower():
                return dict(v)
        return {"act": ACT_ASSERT, "polarity": 1, "rel_type": REL_TYPE_ATTR, "ent": "", "el": "", "tgt": "", "confidence": 0.5}

    monkeypatch.setattr(ne, "decode_clause", _fake_decode)

    # JA 2-clause sentence: second clause omits entity -> carries over "サメ"
    props_ja, _, _ = ne.extract_propositions_and_causal("サメは魚類で、冷たい海で泳ぐ。", ext, tok, lm, torch.device("cpu"))
    assert len(props_ja) == 2
    assert all(reg.concept_name(p.entity_id) == "サメ" for p in props_ja)
    assert props_ja[0].element_id == REL_IS_A and props_ja[1].element_id != REL_IS_A

    # EN 2-clause sentence: second clause omits entity -> carries over "sharks"
    props_en, _, _ = ne.extract_propositions_and_causal("Sharks are fish, swim quickly.", ext, tok, lm, torch.device("cpu"))
    assert len(props_en) == 2
    assert all(reg.concept_name(p.entity_id) == "sharks" for p in props_en)
    assert props_en[0].element_id == REL_IS_A and props_en[1].element_id != REL_IS_A


def test_concept_jepa_hn_and_symmetric_contrastive_losses() -> None:
    torch.manual_seed(7)
    jepa = ConceptJEPA(d_model=64, d_jepa=32)
    h_a = torch.randn(4, 8, 64)
    h_b = torch.randn(4, 8, 64)
    m = torch.ones(4, 8, dtype=torch.bool)

    l_hn, m_hn = jepa.hard_negative_margin_loss(h_a, m, h_b, m, margin=0.40)
    l_sym, m_sym = jepa.symmetric_contrastive_loss(h_a, m, h_b, m)
    assert torch.isfinite(l_hn) and torch.isfinite(l_sym)
    assert "hn_viol_rate" in m_hn and "sym_pos_cos" in m_sym and "sym_top1" in m_sym

    tot = l_hn + l_sym
    tot.backward()
    assert any(p.grad is not None for p in jepa.online_encoder.parameters())


def test_align_props_with_jepa_ltm_isa_bfs_and_skip_neg(monkeypatch: Any) -> None:
    tok, stats = _load_v72_tok_and_stats()
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32, n_layers=2)
    cj = ConceptJEPA(d_model=64, d_jepa=32)

    chat = UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(stats, tok), stats,
        device=torch.device("cpu"), metacog=mc, neural_extractor=ne, concept_jepa=cj, extractor_mode="statistical",
    )
    chat.read_document(
        "Vertebrates have spines. Mammals are vertebrates. Foxes are mammals.",
        doc_id="tax_bfs",
        memory_layer=LAYER_KNOWLEDGE,
    )
    reg = chat.core.registry
    fox_id = chat.extractor._get_or_create_concept("foxes")
    vert_id = chat.extractor._get_or_create_concept("vertebrates")

    # Find ancestor element registered under vertebrates ("have spines" / "spines")
    vert_els = [
        el_id for (cid, el_id), recs in chat.core.ltm.claims.items()
        if cid == vert_id and el_id != REL_IS_A and any(not r.superseded for r in recs)
    ]
    assert vert_els, "Expected ancestor claim on vertebrates"
    target_el_id = vert_els[0]
    target_surf = reg.element_surface(target_el_id) or reg.element_name(target_el_id)

    paraphrase_el_id = chat.extractor._register_element_with_tokens("possess backbone", "possess backbone", pol=1, raw_pred="possess backbone")
    assert paraphrase_el_id != target_el_id

    def _mock_cos(a: str, b: str, *_args: Any, **_kwargs: Any) -> float:
        if {a.strip().lower(), b.strip().lower()} == {"possess backbone", target_surf.strip().lower()}:
            return 0.92
        return 0.1

    monkeypatch.setattr(chat.concept_jepa, "cosine_similarity_texts", _mock_cos)

    # Depth-2 ancestor (`foxes -> mammals -> vertebrates`) snaps `possess backbone` -> `target_el_id`
    p_pos = Proposition(ACT_ASSERT, entity_id=fox_id, element_id=paraphrase_el_id, polarity=1)
    aligned = chat._align_props_with_jepa_ltm([p_pos])
    assert aligned[0].element_id == target_el_id

    # `skip_neg` guard: if `target_el_id` is negated on the same entity in this turn, positive `p_pos` must NOT snap to it
    p_neg_direct = Proposition(ACT_ASSERT, entity_id=fox_id, element_id=target_el_id, polarity=-1)
    aligned_guard = chat._align_props_with_jepa_ltm([p_neg_direct, p_pos])
    assert aligned_guard[1].element_id == paraphrase_el_id


def test_stage2b_metrics_audit_and_isascii_guardrails() -> None:
    metrics_path = ROOT / "runs" / "stage8_pm_v7_2_s2b" / "stage2b_train_metrics.json"
    assert metrics_path.exists(), f"Missing {metrics_path}"
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert m["leak_hits"] == 0
    assert m["train_counts"]["ja_neg"] >= 500
    assert m["train_counts"]["en_neg"] >= 500
    assert m["train_counts"]["jepa_hn_tax"] >= 300
    assert m["train_counts"]["jepa_sym_pos"] >= 600
    assert m["best_dev_metrics"]["exclusive_unseen_fpr_at_085"] <= 0.05
    assert m["best_dev_metrics"]["unseen_syn_cos"] > m["best_dev_metrics"]["unseen_excl_cos"]

    assert (ROOT / "models" / "unified_agent.py").read_text(encoding="utf-8").count("isascii()") == 40
    assert (ROOT / "models" / "protomind_core.py").read_text(encoding="utf-8").count("isascii()") == 5
