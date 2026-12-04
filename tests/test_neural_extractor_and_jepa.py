"""CPU-only unit tests for NeuralWorkspaceExtractor, ConceptJEPA, and UnifiedProtoMindChat integration."""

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
from models.neural_extractor import (  # noqa: E402
    N_REL_TYPES,
    N_SPAN_TAGS,
    TAG_B_EL,
    TAG_B_ENT,
    TAG_I_EL,
    TAG_I_ENT,
    NeuralWorkspaceExtractor,
    align_substrings_to_bio_tags,
    decode_bio_span_text,
)
from models.protomind_core import LAYER_KNOWLEDGE, N_ACTS, ProtoMindCore  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402


def _load_tok_and_stats() -> tuple[MinimalSubstitutionTokenizer, UnsupervisedLanguageStats]:
    d = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not d.exists():
        d = ROOT / "runs" / "stage4_pm_v5_6"
    return (
        MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json"),
        UnsupervisedLanguageStats.load(d / "lang_stats.json"),
    )


def test_concept_jepa_ema_and_loss_finite() -> None:
    torch.manual_seed(0)
    jepa = ConceptJEPA(d_model=64, d_jepa=32)
    h_ctx = torch.randn(4, 10, 64)
    m_ctx = torch.ones(4, 10, dtype=torch.bool)
    h_nxt = torch.randn(4, 10, 64)
    m_nxt = torch.ones(4, 10, dtype=torch.bool)

    before_tgt = [p.clone() for p in jepa.target_encoder.parameters()]
    loss, metrics = jepa.jepa_loss(h_ctx, m_ctx, h_nxt, m_nxt)
    assert torch.isfinite(loss)
    loss.backward()
    for p in jepa.online_encoder.parameters():
        if p.requires_grad:
            assert p.grad is not None
    with torch.no_grad():
        for p in jepa.online_encoder.parameters():
            p.add_(0.1)
    jepa.update_ema(0.9)
    assert any(not torch.equal(a, b) for a, b in zip(before_tgt, jepa.target_encoder.parameters()))
    assert 0.0 <= metrics["jepa_top1"] <= 1.0


def test_neural_extractor_shapes_bio_align_and_cf_loss() -> None:
    tok, _ = _load_tok_and_stats()
    for txt, ent, el in (
        ("クジラは哺乳類ではありません。", "クジラ", "哺乳類"),
        ("Whales do not have gills.", "Whales", "have gills"),
    ):
        ids = tok.encode(txt)
        tags = align_substrings_to_bio_tags(ids, tok, txt, ent_text=ent, el_text=el)
        assert TAG_B_ENT in tags and TAG_B_EL in tags
        ent_dec = decode_bio_span_text(ids, tags, tok, TAG_B_ENT, TAG_I_ENT)
        el_dec = decode_bio_span_text(ids, tags, tok, TAG_B_EL, TAG_I_EL)
        assert ent.lower() in ent_dec.lower(), (ent, ent_dec)
        assert el.lower() in el_dec.lower(), (el, el_dec)

    ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32)
    h = torch.randn(4, 12, 64)
    m = torch.ones(4, 12, dtype=torch.bool)
    out = ne(h, m)
    assert out["act_logits"].shape == (4, N_ACTS)
    assert out["pol_logits"].shape == (4, 3)
    assert out["rel_logits"].shape == (4, N_REL_TYPES)
    assert out["span_logits"].shape == (4, 12, N_SPAN_TAGS)
    cf_loss, cf_m = NeuralWorkspaceExtractor.counterfactual_flip_loss(out, torch.tensor([0, 2, 0, 2]))
    assert torch.isfinite(cf_loss)
    cf_loss.backward()


def test_unified_chat_save_load_and_mode_switch(tmp_path: Path) -> None:
    tok, stats = _load_tok_and_stats()
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    ne = NeuralWorkspaceExtractor(d_model=64, hidden_dim=48, slot_dim=32, d_jepa=32)
    cj = ConceptJEPA(d_model=64, d_jepa=32)

    chat = UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats,
        device=torch.device("cpu"), metacog=mc, neural_extractor=ne, concept_jepa=cj, extractor_mode="auto",
    )
    assert chat.extractor_mode == "hybrid"

    ckpt = tmp_path / "s1_dummy"
    chat.save(ckpt)
    loaded = UnifiedProtoMindChat.load(ckpt, device=torch.device("cpu"))
    assert loaded.neural_extractor is not None and loaded.concept_jepa is not None
    assert loaded.extractor_mode == "hybrid"

    loaded.extractor_mode = "statistical"
    rep = loaded.read_document("クジラは哺乳類です。", doc_id="bio", memory_layer=LAYER_KNOWLEDGE)
    assert rep["accepted"] >= 1 and rep.get("causal_edges_added", 0) == 0


def test_train_neural_extractor_principle7_no_manual_negation_labels() -> None:
    import ast
    import inspect
    from scripts import train_neural_extractor as tne

    src = inspect.getsource(tne._build_domain_examples)
    tree = ast.parse(src)
    # AST check: ZERO calls to `_add(..., -1, ...)` or `-1` polarity literals inside `_build_domain_examples`
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            if node.operand.value == 1:
                raise AssertionError("Principle 7 violation: negative literal `-1` found in _build_domain_examples")
        if isinstance(node, ast.Name) and node.id == "REL_TYPE_CAUSAL_NEG":
            raise AssertionError("Principle 7 violation: REL_TYPE_CAUSAL_NEG found in _build_domain_examples")

    ex_tr, _ = tne._build_domain_examples(tne.TRAIN_DOMAINS)
    assert all(int(e["pol"]) != -1 for e in ex_tr), "No manual -1 negation labels allowed"
    for fw in ("penguin", "seal", "platypus", "cactus", "ペンギン", "アザラシ", "カモノハシ", "サボテン"):
        assert fw in tne.HOLDOUT_FORBIDDEN
