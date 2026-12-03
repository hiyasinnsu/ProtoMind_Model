"""Unit tests for ThoughtBox-conditioned ProtoMindLM, ThoughtBoxEmbedder, and WorkspaceProjector."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.char_lm import SPECIAL_TOKENS, CharVocab  # noqa: E402
from models.protomind_core import ACT_ASK_YN, STATE_KNOWN, STATE_UNKNOWN  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402


def test_thought_lm_forward_loss_and_straight_through_grad():
    torch.manual_seed(0)
    vocab = CharVocab(list("あいうえおりんごはあかい？うん。\n") + SPECIAL_TOKENS)
    lm = ProtoMindLM(len(vocab), d_model=32, n_layers=2, n_heads=2, ctx=32, dropout=0.0)
    proj = WorkspaceProjector(d_model=32)
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)

    inp = torch.tensor([vocab.encode("りんごはあかい？\n")], dtype=torch.long)
    rep = torch.tensor([vocab.encode("うん、あかいよ。\n")], dtype=torch.long)

    # Pure LM mode (thought_prefix=None)
    loss_plain = lm.loss(rep)
    assert torch.isfinite(loss_plain)

    # Integrated Stage 4 straight-through differentiable path
    h_in = lm.encode_hidden(inp)
    slots = proj.soft_thought_inputs(h_in, hard=True)
    mdl_reg = proj.mdl_sparsity_loss(slots["pol_probs"])
    state_oh = torch.zeros(1, 7)
    state_oh[0, STATE_KNOWN] = 1.0
    prefix = emb(state_oh, slots["act_probs"], slots["pol_probs"], slots["concept_vec"])

    loss_cond = lm.loss(rep, thought_prefix=prefix) + 0.01 * mdl_reg
    loss_cond.backward()

    assert proj.act_head[-1].weight.grad is not None and proj.act_head[-1].weight.grad.abs().sum() > 0
    assert proj.pol_head[-1].weight.grad is not None and proj.pol_head[-1].weight.grad.abs().sum() > 0
    assert emb.mlp[-1].weight.grad is not None and emb.mlp[-1].weight.grad.abs().sum() > 0
    assert lm.emb.weight.grad is not None and lm.emb.weight.grad.abs().sum() > 0


def test_thought_box_counterfactual_sensitivity_and_generate():
    torch.manual_seed(1)
    vocab = CharVocab(list("あいうえお\n") + SPECIAL_TOKENS)
    lm = ProtoMindLM(len(vocab), d_model=32, n_layers=1, n_heads=2, ctx=32, dropout=0.0).eval()
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4).eval()
    # Non-zero projection weights to verify prefix sensitivity
    with torch.no_grad():
        emb.mlp[-1].weight.normal_(std=0.2)
        emb.gate.fill_(1.0)

    x = torch.tensor([vocab.encode("あいう")], dtype=torch.long)
    p_known = emb(torch.tensor([STATE_KNOWN]), torch.tensor([ACT_ASK_YN]), torch.tensor([2]))
    p_unk = emb(torch.tensor([STATE_UNKNOWN]), torch.tensor([ACT_ASK_YN]), torch.tensor([1]))

    diff = (lm(x, thought_prefix=p_known) - lm(x, thought_prefix=p_unk)).abs().max().item()
    assert diff > 1e-3

    eos_id = vocab.stoi["\n"]
    out = lm.generate(vocab.encode("あい"), torch.device("cpu"), max_new_tokens=6,
                      thought_prefix=p_known, temperature=0.0, stop_ids={eos_id})
    assert len(out) <= 6


def test_encode_hidden_preserves_text_positions_and_ngram_loop_block():
    from models.char_lm import TURN_A, TURN_B
    from train_stage4_dialogue import _encode_turns_pair

    torch.manual_seed(2)
    vocab = CharVocab(list("abcdefgあいうえお\n") + SPECIAL_TOKENS)
    lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=16, dropout=0.0, n_prefix=4).eval()
    emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4).eval()
    with torch.no_grad():
        emb.gate.fill_(0.0)
    zero_pref = emb(torch.tensor([STATE_KNOWN]), torch.tensor([ACT_ASK_YN]), torch.tensor([2]))
    x = torch.tensor([vocab.encode("abc")], dtype=torch.long)
    h_plain = lm.encode_hidden(x, thought_prefix=None)
    assert h_plain.shape == (1, 3, 16)
    # Dedicated prefix positions keep text token positions aligned at [0..T-1]
    h_pref = lm.encode_hidden(x, thought_prefix=zero_pref)
    assert h_pref.shape == (1, 3, 16)

    # Language-independent no_repeat_ngram_size=3 blocks degenerate 3-gram cycles
    # Verify across a synthetic logits helper step via generate on a tiny LM
    out_gen = lm.generate(vocab.encode("ab"), torch.device("cpu"), max_new_tokens=20,
                          temperature=0.0, no_repeat_ngram_size=3, stop_ids=set())
    trigrams = [tuple(out_gen[i:i + 3]) for i in range(max(0, len(out_gen) - 2))]
    assert len(trigrams) == len(set(trigrams)), f"Repeated trigram found in {out_gen}"

    # Multilingual _encode_turns_pair: target reply always follows TURN_B (EN & JA)
    for turns in (
        [{"speaker": "0", "text": "Hello!"}, {"speaker": "1", "text": "Hi there!"}],
        [{"speaker": "0", "text": "おはよう"}, {"speaker": "1", "text": "こんにちは"}, {"speaker": "0", "text": "元気？"}, {"speaker": "1", "text": "元気だよ"}],
    ):
        for drop in (True, False):
            ids, msk = _encode_turns_pair(turns, len(turns) - 1, vocab, 64, drop_history=drop)
            first_tgt = msk.index(1)
            assert first_tgt >= 1 and ids[first_tgt - 1] == vocab.stoi[TURN_B]
            if not drop and first_tgt >= 2:
                assert vocab.stoi[TURN_A] in ids[:first_tgt - 1]


def test_score_continuation_matches_manual_ce_multilingual():
    import torch.nn.functional as F
    torch.manual_seed(7)
    vocab = CharVocab(list("abcdeあいうえお\n") + SPECIAL_TOKENS)
    lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=16, dropout=0.0, n_prefix=4).eval()
    for pr_txt, gen_txt in (("abc", "de\n"), ("あい", "うえお\n")):
        p_ids = vocab.encode(pr_txt)
        g_ids = vocab.encode(gen_txt)
        score = lm.score_continuation(p_ids, g_ids, torch.device("cpu"))
        seq = torch.tensor([p_ids + g_ids], dtype=torch.long)
        logits = lm.forward(seq[:, :-1])[0, -len(g_ids):].float()
        manual = -float(F.cross_entropy(logits, seq[0, -len(g_ids):]).item())
        assert score < 0.0 and abs(score - manual) < 1e-5
    assert lm.score_continuation(vocab.encode("abc"), [], torch.device("cpu")) == -1e9


def test_modern_kv_cache_matches_full_forward():
    torch.manual_seed(11)
    vocab = CharVocab(list("abcdefあいうえお\n") + SPECIAL_TOKENS)
    lm = ProtoMindLM(
        len(vocab), d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ctx=32, dropout=0.0, n_prefix=4, arch="modern"
    ).eval()
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4, desk_mode=True).eval()
    with torch.no_grad():
        emb.gate.fill_(1.0)
        emb.mlp[-1].weight.normal_(std=0.2)
    pref_known = emb(torch.tensor([1]), torch.tensor([ACT_ASK_YN]), torch.tensor([2]))
    prompt_ids = vocab.encode("abcあい")
    next_toks = vocab.encode("defうえ")

    for pref in (None, pref_known):
        seq = list(prompt_ids)
        logits_0, kvs, pos = lm.forward_with_cache(
            torch.tensor([seq], dtype=torch.long), thought_prefix=pref, past_kvs=None, pos_offset=0
        )
        full_0 = lm.forward(torch.tensor([seq], dtype=torch.long), thought_prefix=pref)[:, -1:, :]
        assert (logits_0 - full_0).abs().max().item() < 1e-4

        for t_id in next_toks:
            seq.append(t_id)
            logits_k, kvs, pos = lm.forward_with_cache(
                torch.tensor([[t_id]], dtype=torch.long), thought_prefix=None, past_kvs=kvs, pos_offset=pos
            )
            full_k = lm.forward(torch.tensor([seq], dtype=torch.long), thought_prefix=pref)[:, -1:, :]
            assert (logits_k - full_k).abs().max().item() < 1e-4

        lm._use_kv_cache = True
        gen_cached = lm.generate(
            prompt_ids, torch.device("cpu"), max_new_tokens=16, thought_prefix=pref, temperature=0.0, stop_ids=set()
        )
        lm._use_kv_cache = False
        try:
            gen_uncached = lm.generate(
                prompt_ids, torch.device("cpu"), max_new_tokens=16, thought_prefix=pref, temperature=0.0, stop_ids=set()
            )
        finally:
            lm._use_kv_cache = True
        assert gen_cached == gen_uncached, f"cached={gen_cached} vs uncached={gen_uncached}"
