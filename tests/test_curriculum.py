"""Tests for cleaned corpus prep (prepare_jpn_llm_corpus.py), CharLM masked loss (models/char_lm.py),
and 6-stage curriculum weighted sampling (train_char_lm.py)."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.char_lm import DOC_SEP, SPECIAL_TOKENS, TURN_A, TURN_B, CharLM, CharVocab  # noqa: E402
from prepare_jpn_llm_corpus import clean_aozora_text, clean_childes_text, clean_nucc_text  # noqa: E402
from train_char_lm import allocate_stage_steps, sample_weighted_batch  # noqa: E402


def test_cleaners_strip_markup_and_preserve_natural_japanese():
    assert clean_childes_text("baa[%1].") == ""
    assert clean_childes_text("Sumiharechan‡baa[%2].") == ""
    assert clean_childes_text("aai@u[:hai][%2].") == ""
    assert clean_childes_text("はい, うまんま [%1].") == "はい, うまんま."
    # Preserves word spaces for text_transcribed, katakana, and natural speech
    assert clean_childes_text("リンゴ は あかい よ@o.") == "リンゴ は あかい よ."

    assert clean_nucc_text("＜笑い＞") == ""
    assert clean_nucc_text("＊＊＊。") == ""
    assert clean_nucc_text("（ふーん）散歩をしてるワンちゃんに会ったんだ。") == "散歩をしてるワンちゃんに会ったんだ。"

    assert clean_aozora_text("＊") == ""
    assert clean_aozora_text("×　　　×") == ""
    assert clean_aozora_text("きょうは よい てんき です。") == "きょうは よい てんき です。"


def test_char_lm_loss_mask_blocks_childes_child_gradients():
    torch.manual_seed(0)
    v = CharVocab(list("あいうえおかきく\n") + SPECIAL_TOKENS)
    m = CharLM(len(v), d_model=16, n_layers=1, n_heads=2, ctx=16, dropout=0.0)
    ids = torch.tensor([v.encode(TURN_A + "あいう\n" + TURN_B + "かきく\n" + DOC_SEP)], dtype=torch.long)
    # Mask out the first turn completely (all target tokens in that span have mask 0)
    mask_zero = torch.zeros_like(ids, dtype=torch.bool)
    loss_z = m.loss(ids, mask_zero)
    loss_z.backward()
    assert m.emb.weight.grad is None or float(m.emb.weight.grad.abs().max()) == 0.0

    m.zero_grad()
    mask_partial = torch.tensor([[True] * 5 + [False] * 5 + [False]], dtype=torch.bool)
    loss_p = m.loss(ids, mask_partial)
    loss_p.backward()
    grad_a = m.emb.weight.grad.clone()

    # Mutating masked tail ("かきく" -> "ええお") must leave loss & ALL gradients identical
    ids_mut = torch.tensor([v.encode(TURN_A + "あいう\n" + TURN_B + "ええお\n" + DOC_SEP)], dtype=torch.long)
    m.zero_grad()
    loss_m = m.loss(ids_mut, mask_partial)
    loss_m.backward()
    assert abs(float(loss_p) - float(loss_m)) < 1e-6
    assert float((m.emb.weight.grad - grad_a).abs().max()) < 1e-6


def test_curriculum_weights_ignore_raw_file_length():
    # Bucket A is 100x larger than Bucket B, yet explicit weights (0.2 vs 0.8) govern sampling
    buckets = {
        "big": (torch.arange(1, 20001) % 5 + 1, torch.ones(20000, dtype=torch.bool)),
        "small": (torch.arange(1, 201) % 5 + 1, torch.ones(200, dtype=torch.bool)),
    }
    rng = random.Random(123)
    gen = torch.Generator().manual_seed(123)
    dev = torch.device("cpu")
    tot: Counter = Counter()
    for _ in range(40):
        _, _, c = sample_weighted_batch(buckets, {"big": 0.2, "small": 0.8}, 64, 16, rng, gen, dev)
        tot.update(c)
    small_share = tot["small"] / sum(tot.values())
    assert 0.75 <= small_share <= 0.85

    plan = json.loads((ROOT / "docs" / "curriculum_g3.json").read_text(encoding="utf-8"))
    alloc = allocate_stage_steps(plan["stages"], 120)
    assert len(alloc) == 6 and sum(alloc) == 120 and all(n >= 1 for n in alloc)
