"""Phase 3 準備: ルールの日本語文生成器の検査。"""
from env_graph.language import all_rule_sentences, build_char_vocab, encode, rule_sentences
from env_graph.rules import NUM_KNOWN_RULES


def test_every_rule_has_train_and_heldout_sentences():
    for r in range(NUM_KNOWN_RULES):
        assert len(rule_sentences(r, "train")) >= 4
        assert len(rule_sentences(r, "heldout")) >= 4


def test_sentences_identify_the_rule_uniquely():
    owner = {}
    for r, ss in all_rule_sentences("all").items():
        for s in ss:
            assert owner.setdefault(s, r) == r


def test_train_and_heldout_phrasings_are_disjoint():
    for r in range(NUM_KNOWN_RULES):
        assert not set(rule_sentences(r, "train")) & set(rule_sentences(r, "heldout"))


def test_char_encoding_roundtrip():
    vocab = build_char_vocab()
    s = rule_sentences(57, "train")[0]
    ids = encode(s, vocab)
    assert ids[0] == 2 and 3 in ids
    end = ids.index(3)
    assert "".join(vocab[i] for i in ids[1:end]) == s
    assert all(i != 1 for i in ids)  # no unknown characters


def test_pair_split_reuses_every_phrase_but_not_pairs():
    for r in (0, 57, 211, 279):
        tr, he = set(rule_sentences(r, "pair_train")), set(rule_sentences(r, "pair_heldout"))
        assert tr and he and not tr & he
        assert tr | he == set(rule_sentences(r, "all"))


def test_train_vocab_excludes_heldout_only_chars():
    from env_graph.rules import ID_RULE_IDS
    tr_chars = {ch for r in ID_RULE_IDS for s in rule_sentences(r, "train") for ch in s}
    ho_chars = {ch for r in range(NUM_KNOWN_RULES) for s in rule_sentences(r, "heldout") for ch in s}
    heldout_only = ho_chars - tr_chars
    assert len(heldout_only) >= 10
    v_tr = set(build_char_vocab(split="train"))
    assert not (v_tr & heldout_only)
    assert "書" not in v_tr and "換" not in v_tr and "送" not in v_tr


def test_encode_with_codes_distinguishes_oov_and_truncation():
    from env_graph.language import encode_with_codes
    vocab = build_char_vocab(split="train")
    i1, c1, t1 = encode_with_codes("\ue001\ue002", vocab, max_len=16, pad_to=8)
    i2, c2, t2 = encode_with_codes("\ue003\ue004", vocab, max_len=16, pad_to=8)
    assert not t1 and not t2
    assert i1 == i2 == [2, 1, 1, 3, 0, 0, 0, 0]
    assert c1[:4] == [0, 0xE001, 0xE002, 0]
    assert c2[:4] == [0, 0xE003, 0xE004, 0]
    assert c1 != c2
    _, _, t3 = encode_with_codes("あ" * 15, vocab, max_len=16)
    assert t3


def test_char_eq_encoder_unknown_relabeling_invariance():
    import torch
    from env_graph.language import encode_context_and_body, encode_with_codes
    from models.language_encoder import SentenceToHypothesis

    torch.manual_seed(0)
    vocab = build_char_vocab(split="train")
    enc = SentenceToHypothesis(len(vocab), d_model=64, d_text=64, n_layers=2, n_heads=4, max_len=128, use_char_eq=True)
    enc.eval()

    pairs = [
        ("『\ue001\ue002』は『種類が1の物体は』と同じ意味です。", "\ue001\ue002、状態が2になる。"),
        ("『書換』は『種類が1の物体は』と同じ意味です。", "書換、状態が2になる。"),
        ("『αβ』は『種類が1の物体は』と同じ意味です。", "αβ、状態が2になる。"),
        ("『書換』は『種類が1の物体は』と同じ意味です。", "送割、状態が2になる。"),
    ]

    outs = []
    for ctx, body in pairs:
        ids, cds, seg, tr = encode_context_and_body(ctx, body, vocab, max_len=128, pad_to=64)
        assert not tr
        outs.append(enc(torch.tensor([ids]), torch.tensor([cds]), torch.tensor([seg])))

    assert torch.allclose(outs[0], outs[1], atol=1e-6)
    assert torch.allclose(outs[0], outs[2], atol=1e-6)
    assert not torch.allclose(outs[1], outs[3], atol=1e-4)


def test_char_eq_shift_invariance_and_no_pos_embedding():
    import torch
    from env_graph.language import encode_context_and_body, encode_with_codes
    from models.language_encoder import SentenceToHypothesis

    torch.manual_seed(1)
    vocab = build_char_vocab(split="train")
    enc = SentenceToHypothesis(len(vocab), d_model=64, d_text=64, n_layers=2, n_heads=4, max_len=256, use_char_eq=True)
    enc.eval()
    assert not hasattr(enc, "pos") and hasattr(enc, "seg_emb")

    body = "種類が1の物体は状態が2になる。"
    i1, c1, s1, _ = encode_context_and_body("", body, vocab, max_len=256)
    i2, c2, s2, _ = encode_context_and_body("『\ue001\ue002』は『タグが0の物体は』と同じ意味です。", body, vocab, max_len=256)
    h1 = enc(torch.tensor([i1]), torch.tensor([c1]), torch.tensor([s1]))
    h2 = enc(torch.tensor([i2]), torch.tensor([c2]), torch.tensor([s2]))
    assert torch.isfinite(h1).all() and torch.isfinite(h2).all()

    # Empty-body edge case (only BOS/EOS have seg=1): must remain finite without NaN
    i3, c3, s3, _ = encode_context_and_body("『\ue001\ue002』は『種類が1の物体は』と同じ意味です。", "", vocab, max_len=256)
    h3 = enc(torch.tensor([i3]), torch.tensor([c3]), torch.tensor([s3]))
    assert torch.isfinite(h3).all()

    # Legacy raw_codes-only call (seg_ids=None) remains supported
    ids, cds, _ = encode_with_codes(body, vocab, max_len=64, pad_to=32)
    h4 = enc(torch.tensor([ids]), torch.tensor([cds]))
    assert torch.isfinite(h4).all()


def test_char_eq_dynamic_pad_grad_and_unfactorized():
    import pytest
    import torch
    from models.language_encoder import SentenceToHypothesis

    enc = SentenceToHypothesis(64, d_model=32, d_text=32, n_layers=2, n_heads=4, max_len=64, use_char_eq=True)
    ids = torch.tensor([[2, 5, 6, 3, 0, 0], [2, 7, 8, 9, 10, 3]])
    codes = torch.tensor([[0, 100, 101, 0, 0, 0], [0, 100, 101, 100, 102, 0]])
    segs = torch.tensor([[0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 1, 1]])
    # Sample 1 has seg=0 tokens (pos 1,2: codes 100,101) matching seg=1 wait -> align codes so 100,101 repeat across seg
    codes = torch.tensor([[0, 100, 101, 0, 0, 0], [0, 100, 101, 100, 101, 0]])
    out = enc(ids, codes, segs)
    assert out.shape == (2, 32)
    out.pow(2).sum().backward()
    assert enc.enc[0].char_bias.weight.grad is not None
    assert enc.enc[0].replace_gate.weight.grad is not None

    with pytest.raises(ValueError):
        enc(torch.ones((1, 65), dtype=torch.long))

    enc_f = SentenceToHypothesis(64, d_model=32, d_text=32, n_layers=2, n_heads=4, max_len=64, factorized=True)
    enc_u = SentenceToHypothesis(64, d_model=32, d_text=32, n_layers=2, n_heads=4, max_len=64, factorized=False)
    assert not hasattr(enc_u, "cond_out") and not hasattr(enc_u, "act_out")
    assert enc_u.pool_q.shape[0] == 1 and enc_f.pool_q.shape[0] == 2


def test_char_match_ignores_disjoint_distractor_strictly():
    import torch
    from env_graph.language import encode_context_and_body
    from models.language_encoder import SentenceToHypothesis

    torch.manual_seed(2)
    vocab = build_char_vocab(split="train")
    enc = SentenceToHypothesis(len(vocab), d_model=64, d_text=64, n_layers=2, n_heads=4, max_len=256, use_char_eq=True)
    enc.eval()

    body = "種類が1の物体は状態が2になる。"
    i1, c1, s1, _ = encode_context_and_body("", body, vocab, max_len=256)
    i2, c2, s2, _ = encode_context_and_body("αβγδεζηθ", body, vocab, max_len=256)
    h1 = enc(torch.tensor([i1]), torch.tensor([c1]), torch.tensor([s1]))
    h2 = enc(torch.tensor([i2]), torch.tensor([c2]), torch.tensor([s2]))
    assert torch.allclose(h1, h2, atol=1e-6)


def test_compute_char_run_lengths_exact():
    import torch
    from models.language_encoder import compute_char_run_lengths

    # codes: [0, 10, 11, 12, 13, 14, 99, 10, 11, 12, 13, 14, 55, 10, 11]
    codes = torch.tensor([[0, 10, 11, 12, 13, 14, 99, 10, 11, 12, 13, 14, 55, 10, 11]])
    rl, interior = compute_char_run_lengths(codes)
    # pos 1..5 matches pos 7..11 with run_len == 5; pos 3 <-> 9 is interior
    for k in range(5):
        assert int(rl[0, 1 + k, 7 + k]) == 5
    assert bool(interior[0, 3, 9]) and not bool(interior[0, 1, 7]) and not bool(interior[0, 5, 11])
    # pos 1..2 matches pos 13..14 with run_len == 2 (not interior)
    assert int(rl[0, 1, 13]) == 2 and int(rl[0, 2, 14]) == 2
    assert not bool(interior[0, 1, 13])
    # diagonal self-match is excluded
    assert int(rl[0, 1, 1]) == 0


def test_build_char_match_features_maximal_run_suppresses_submatches():
    import torch
    from env_graph.language import encode_context_and_body
    from models.language_encoder import build_char_match_features

    vocab = build_char_vocab(split="train")
    ctx = "『状態の値が0に書き換わる』は『状態が0になる』と同じ意味です。『タグの値が0に書き換わる』は『タグが0になる』と同じ意味です。"
    body = "タグの値が0に書き換わる。"
    ids, cds, sgs, tr = encode_context_and_body(ctx, body, vocab, max_len=256, pad_to=None)
    assert not tr
    pad = torch.tensor([ids]) == 0
    match_mask, _ = build_char_match_features(torch.tensor([cds]), torch.tensor([sgs]), pad)

    phrase = "タグの値が0に書き換わる"
    full_str = "<" + ctx + body
    # 1-based offset for BOS (<始> is ids[0])
    ctx_bad_start = 1 + ctx.index("状態の値が0に書き換わる")
    ctx_good_start = 1 + ctx.index(phrase)
    body_start = 1 + len(ctx) + body.index(phrase)
    for k in range(len(phrase)):
        q_pos = body_start + k
        good_k_pos = ctx_good_start + k
        assert bool(match_mask[0, q_pos, good_k_pos])
        # Strictly zero matches allowed to the competing shorter run_len=9 distractor span
        assert not bool(match_mask[0, q_pos, ctx_bad_start : ctx_bad_start + len("状態の値が0に書き換わる")].any())
        assert int(match_mask[0, q_pos].sum()) == 1
