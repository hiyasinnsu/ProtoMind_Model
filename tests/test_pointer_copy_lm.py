"""Unit tests for PointerCopyHead, ProtoMindLM pointer-copy integration, and multilingual workspace copy."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree
from models.char_lm import CharVocab, TURN_A, TURN_B
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer
from models.protomind_core import (
    ACT_ASSERT,
    DESK_ANSWER,
    DESK_EMPTY,
    REL_IS_A,
    STATE_KNOWN,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    ConceptRegistry,
    ProtoMindCore,
    ThoughtBox,
)
from models.thought_lm import PointerCopyHead, ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
from models.unified_agent import UnsupervisedLanguageStats, UnifiedProtoMindChat, build_workspace_copy_ids


def _make_toy_vocab(texts: list[str]) -> MinimalSubstitutionTokenizer:
    return MinimalSubstitutionTokenizer.fit(texts * 4, vocab_size=360, min_freq=1)


def test_pointer_copy_head_forward_empty_and_gradients() -> None:
    torch.manual_seed(7)
    head = PointerCopyHead(d_model=32, copy_dim=16)
    h = torch.randn(2, 5, 32, requires_grad=True)
    mem_emb = torch.randn(2, 4, 32, requires_grad=True)
    copy_mask = torch.tensor(
        [
            [True, True, False, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    h_aug, attn, p_gen, p_copy = head.compute_context(h, mem_emb, copy_mask)
    assert h_aug.shape == (2, 5, 32)
    assert attn.shape == (2, 5, 4)
    assert torch.allclose(p_copy[1], torch.zeros_like(p_copy[1]))
    assert torch.allclose(h_aug[1], h[1])
    assert torch.all(p_copy[0] > 0.0) and torch.all(p_copy[0] < 1.0)
    assert torch.allclose(p_gen + p_copy, torch.ones_like(p_gen))

    vocab_logits = torch.randn(2, 5, 64, requires_grad=True)
    copy_ids = torch.tensor([[10, 12, 0, 0], [0, 0, 0, 0]], dtype=torch.long)
    log_probs = head.mix_log_probs(vocab_logits, attn, p_gen, p_copy, copy_ids, copy_mask)
    assert torch.isfinite(log_probs).all()
    row_sums = log_probs.exp().sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)

    loss = -log_probs[0, :, 10].mean() - log_probs[1, :, 5].mean()
    loss.backward()
    for pname, param in head.named_parameters():
        assert param.grad is not None, f"Missing grad for {pname}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {pname}"
    assert head.q_proj.weight.grad.abs().sum() > 0
    assert head.ws_res_scale.grad.abs().sum() > 0


def test_pointer_copy_learns_ja_and_en_and_respects_empty_workspace() -> None:
    torch.manual_seed(11)
    texts = [
        f"{TURN_A}キツネは何が好き？{TURN_B}キツネはぶどうが好きです。\n",
        f"{TURN_A}What does a fox like?{TURN_B}A fox likes grapes.\n",
        f"{TURN_A}Unknown query?{TURN_B}I do not know.\n",
    ]
    vocab = _make_toy_vocab(texts)
    dev = torch.device("cpu")
    lm = ProtoMindLM(
        len(vocab),
        d_model=64,
        n_layers=2,
        n_heads=4,
        ctx=64,
        dropout=0.0,
        n_prefix=4,
        arch="modern",
        n_kv_heads=2,
        d_ff=128,
        use_pointer_copy=True,
        pointer_copy_dim=32,
    ).to(dev)
    assert lm.config().get("use_pointer_copy") is True

    # Build copy banks for JA ("ぶどう") and EN (" grapes") + empty workspace sample
    ja_copy = vocab.encode("ぶどう")
    en_copy = vocab.encode(" grapes")
    assert ja_copy and en_copy

    ja_seq = vocab.encode(texts[0])
    en_seq = vocab.encode(texts[1])
    unk_seq = vocab.encode(texts[2])
    max_t = max(len(ja_seq), len(en_seq), len(unk_seq))
    max_m = max(len(ja_copy), len(en_copy))

    x = torch.zeros((3, max_t), dtype=torch.long)
    mask = torch.zeros((3, max_t), dtype=torch.bool)
    copy_ids = torch.zeros((3, max_m), dtype=torch.long)
    copy_mask = torch.zeros((3, max_m), dtype=torch.bool)

    for b, (seq, cids) in enumerate([(ja_seq, ja_copy), (en_seq, en_copy), (unk_seq, [])]):
        x[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[b, :len(seq)] = True
        if cids:
            copy_ids[b, :len(cids)] = torch.tensor(cids, dtype=torch.long)
            copy_mask[b, :len(cids)] = True

    opt = torch.optim.AdamW(lm.parameters(), lr=2e-3)
    loss0, aux0 = lm.loss(
        x, loss_mask=mask, copy_ids=copy_ids, copy_mask=copy_mask, copy_supervision_weight=0.25, return_aux=True
    )
    assert aux0["copy_sup_loss"] is not None
    for _ in range(35):
        opt.zero_grad()
        l_step = lm.loss(
            x, loss_mask=mask, copy_ids=copy_ids, copy_mask=copy_mask, copy_supervision_weight=0.25
        )
        l_step.backward()
        opt.step()
    loss1, aux1 = lm.loss(x, loss_mask=mask, copy_ids=copy_ids, copy_mask=copy_mask, return_aux=True)

    assert float(loss1.item()) < float(loss0.item()) * 0.65
    assert aux1["copy_gate_on_copyable"] is not None
    assert aux1["copy_gate_on_noncopyable"] is not None
    assert aux1["copy_gate_on_copyable"] > 0.35
    assert aux1["copy_gate_on_noncopyable"] < 0.25
    assert aux1["copy_gate_on_copyable"] > aux1["copy_gate_on_noncopyable"]

    # Check empty workspace produces empty copy IDs & zero copy gate during generate
    reg = ConceptRegistry()
    eid = reg.get_or_create_concept("fox")
    el_id = reg.get_or_create_element("grapes")
    reg.register_element_surface(el_id, "grapes")
    known_tb = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_KNOWN, meta_class=0, entity_id=eid, element_id=el_id
    )
    unk_tb = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_UNKNOWN, meta_class=0, entity_id=eid, element_id=el_id
    )
    social_tb = ThoughtBox(speech_act=ACT_ASSERT, epistemic_state=STATE_SOCIAL, meta_class=0)

    built_en = build_workspace_copy_ids(known_tb, reg, vocab)
    assert len(built_en) >= 1 and set(en_copy).intersection(built_en)
    assert build_workspace_copy_ids(unk_tb, reg, vocab) == []
    assert build_workspace_copy_ids(social_tb, reg, vocab) == []

    # KV-cache parity check on generate(copy_ids=...)
    prompt_en = vocab.encode(f"{TURN_A}What does a fox like?{TURN_B}")
    lm._use_kv_cache = True
    out_kv = lm.generate(prompt_en, dev, max_new_tokens=12, temperature=0.0, repetition_penalty=1.0, copy_ids=en_copy)
    gate_kv = lm.last_copy_gate_mean
    lm._use_kv_cache = False
    out_nokv = lm.generate(prompt_en, dev, max_new_tokens=12, temperature=0.0, repetition_penalty=1.0, copy_ids=en_copy)
    assert out_kv == out_nokv
    assert gate_kv is not None and gate_kv > 0.0

    # Empty copy_ids gives last_copy_gate_mean == 0.0
    lm._use_kv_cache = True
    _ = lm.generate(prompt_en, dev, max_new_tokens=8, temperature=0.0, copy_ids=[])
    assert lm.last_copy_gate_mean == 0.0


def test_legacy_backward_compat_and_agent_save_load(tmp_path: Path) -> None:
    vocab = CharVocab(["<pad>", "<unk>", TURN_A, TURN_B, "\n", "a", "b", "c", " "])
    lm_leg = ProtoMindLM(
        len(vocab), d_model=32, n_layers=2, n_heads=4, ctx=32, n_prefix=4, arch="modern", n_kv_heads=2, d_ff=64
    )
    assert "use_pointer_copy" not in lm_leg.config()
    assert lm_leg.pointer_copy is None

    # Save/load round-trip with UnifiedProtoMindChat using pointer copy
    lm_ptr = ProtoMindLM(
        len(vocab),
        d_model=32,
        n_layers=2,
        n_heads=4,
        ctx=32,
        n_prefix=4,
        arch="modern",
        n_kv_heads=2,
        d_ff=64,
        use_pointer_copy=True,
        pointer_copy_dim=16,
    )
    core = ProtoMindCore()
    agent = UnifiedProtoMindChat(
        vocab,
        lm_ptr,
        ThoughtBoxEmbedder(d_model=32, n_prefix=4, slot_separated=True, desk_mode=True),
        WorkspaceProjector(d_model=32),
        core,
        GrowingUnitTree(),
        UnsupervisedLanguageStats(),
        device=torch.device("cpu"),
    )
    reply, _tb = agent.respond("a b c", n_candidates=1)
    assert isinstance(reply, str)
    assert agent.last_copy_gate_mean == 0.0

    save_dir = tmp_path / "ptr_ckpt"
    agent.save(save_dir)
    loaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert loaded.lm.use_pointer_copy is True
    assert loaded.lm.pointer_copy is not None
    assert loaded.lm.config().get("use_pointer_copy") is True
    assert torch.allclose(
        loaded.lm.pointer_copy.gate_proj.bias,
        agent.lm.pointer_copy.gate_proj.bias,
    )
