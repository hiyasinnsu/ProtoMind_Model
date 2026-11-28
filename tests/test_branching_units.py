"""Tests for batched CharLM methods (models/char_lm.py), GrowingUnitTree (models/branching_units.py),
and expanded evaluation invariants (analysis/first_step_segmentation.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.first_step_segmentation import UNSEEN_STEMS, lemma_forms  # noqa: E402
from models.branching_units import GrowingUnitTree, two_way_batch_entropies  # noqa: E402
from models.char_lm import CharLM, CharVocab  # noqa: E402


def test_batch_entropies_matches_single_sequence():
    torch.manual_seed(0)
    v = CharVocab(list("あいうえおかきくけこ\n"))
    m = CharLM(len(v), d_model=32, n_layers=1, n_heads=2, ctx=16, dropout=0.0).eval()
    dev = torch.device("cpu")
    seqs = [
        v.encode("\nあいう"),
        v.encode("\nあいうえおかきくけこあいうえお"),     # exact ctx=16
        v.encode("\n" + "あいうえおかきくけこ" * 4),      # multi-window (> ctx)
    ]
    batched = m.batch_entropies(seqs, dev, batch_size=2)
    for ids, b_h in zip(seqs, batched):
        s_h = m.entropies(ids, dev)
        assert len(b_h) == len(s_h)
        assert math.isnan(b_h[0]) and math.isnan(s_h[0])
        diffs = [abs(a - b) for a, b in zip(b_h[1:], s_h[1:])]
        assert max(diffs) < 1e-4


def test_batch_span_logprobs_matches_manual():
    torch.manual_seed(1)
    v = CharVocab(list("abcdefg\n"))
    m = CharLM(len(v), d_model=32, n_layers=1, n_heads=2, ctx=12, dropout=0.0).eval()
    dev = torch.device("cpu")
    items = [
        (v.encode("\nabcdefg"), 4, 7),
        (v.encode("\n" + "abcdefg" * 3), 15, 20),  # longer than ctx=12
    ]
    got = m.batch_span_logprobs(items, dev, batch_size=2)
    for (ids, s0, s1), val in zip(items, got):
        off = max(0, s1 - m.ctx)
        seg = ids[off:s1]
        a, b = max(1, s0 - off), s1 - off
        x = torch.tensor(seg[:-1], dtype=torch.long).unsqueeze(0)
        lp = F.log_softmax(m(x)[0].float(), -1)
        expected = sum(float(lp[k - 1, seg[k]]) for k in range(a, b)) / (b - a)
        assert abs(val - expected) < 1e-4


def test_tree_immutable_ids_and_top_k_candidates():
    tree = GrowingUnitTree()
    id_a, new_a = tree.sprout("ない")
    id_b, new_b = tree.sprout("あか")
    id_a2, new_a2 = tree.sprout("ない")
    assert (id_a, new_a) == (0, True)
    assert (id_b, new_b) == (1, True)
    assert (id_a2, new_a2) == (0, False)
    assert tree.id_to_unit == ["ない", "あか"]

    t = "あかくない"
    hf = [2.0, 0.4, 2.5, 2.2, 0.3]
    hb = [0.4, 2.4, 2.2, 2.6, 0.3]
    cands = tree.segment_candidates(t, hf, hb, top_k=3)
    assert len(cands) == 3
    assert cands[0][0] >= cands[1][0] >= cands[2][0]
    assert cands[0][2] == tree.cuts(t, hf, hb)
    assert len({tuple(sorted(c[2])) for c in cands}) == 3


def test_language_agnostic_paradigm_and_unseen_sprouting():
    torch.manual_seed(42)
    stems = ["walk", "jump", "play", "look", "talk", "work"]
    ends = ["ed", "ing", "s"]
    lines = [f"they {s}{e}." for s in stems for e in ends] * 4
    chars = sorted(set("".join(lines) + "\nzq"))
    vf = CharVocab(chars + ["\n"])
    vb = CharVocab(chars + ["\n"])
    dev = torch.device("cpu")

    def fit(rev: bool, vocab: CharVocab) -> CharLM:
        m = CharLM(len(vocab), d_model=32, n_layers=1, n_heads=2, ctx=24, dropout=0.0)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        seq_lines = [l[::-1] if rev else l for l in lines]
        raw = "\n".join(seq_lines) + "\n"
        ids = torch.tensor(vocab.encode(raw), dtype=torch.long)
        m.train()
        for i in range(40):
            starts = torch.arange(0, len(ids) - 25, 11)
            batch = torch.stack([ids[s:s + 25] for s in starts[:16]])
            loss = m.loss(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return m.eval()

    mf = fit(False, vf)
    mb = fit(True, vb)
    tree = GrowingUnitTree(max_l=6, max_r=4)
    n_obs = tree.observe_stream(lines, mf, vf, mb, vb, dev, chunk_size=64, batch_size=16)
    assert n_obs == len(lines)
    stats = tree.verify_paradigms(mf, vf, mb, vb, dev, min_stems=3, min_shared_stems=2, min_sub_gain=-0.5)
    assert stats["candidates"] > 0

    # Verify unseen ASCII stem sprouting whenever the right branch is productive
    tree.phi_right["ing."] = 1.5
    unseen_ascii = "they blorping."   # cuts at 5 ("blorp") and 10 ("ing.")
    ahf = [0.5] * len(unseen_ascii)
    ahb = [0.5] * len(unseen_ascii)
    ahf[5], ahf[10] = 2.0, 2.0
    ahb[4], ahb[9] = 2.0, 2.0
    _, _, ascii_sprouted = tree.observe_unseen_and_segment(unseen_ascii, ahf, ahb)
    assert any(u == "blorp" for u, _ in ascii_sprouted)

    # Verify unseen Japanese stem sprouting whenever the right branch is productive
    tree.phi_right["くない"] = 1.5
    tree.phi_right["ない"] = 1.5
    unseen_line = "きょうはぴりんくないよ。"
    # Boundary rises at は|ぴ (4), ぴりん|くない (7), くない|よ (10); flat inside ぴりん
    hf = [0.5] * len(unseen_line)
    hb = [0.5] * len(unseen_line)
    hf[4], hf[7], hf[10] = 2.0, 2.0, 2.0
    hb[3], hb[6], hb[9] = 2.0, 2.0, 2.0
    before = dict(tree.unit_to_id)
    _, _, sprouted = tree.observe_unseen_and_segment(unseen_line, hf, hb)
    assert all(tree.unit_to_id[k] == v for k, v in before.items())
    assert any(u == "ぴりん" for u, _ in sprouted)


def test_extended_lemma_forms_integrity():
    v1 = lemma_forms(extended=False)
    v2 = lemma_forms(extended=True)
    assert len(v1) == 355
    assert "tier" not in v1[0]
    ext_only = [f for f in v2 if f.get("tier") == "ext"]
    assert len({f["lemma"] for f in ext_only if f["kind"] == "ひらがな"}) >= 100
    keys = [(f["lemma"], f["kind"], f["form"]) for f in ext_only]
    assert len(keys) == len(set(keys))
    assert len(UNSEEN_STEMS) == 20 and len(set(UNSEEN_STEMS)) == 20
