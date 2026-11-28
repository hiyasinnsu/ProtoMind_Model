"""Tests for the character LM (models/char_lm.py) and the cut rules of the first step (analysis/first_step_segmentation.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.first_step_segmentation import countable, cuts_from_two, lemma_forms  # noqa: E402
from models.char_lm import CharLM, CharVocab  # noqa: E402


def test_vocab_unknown_character_maps_to_zero():
    v = CharVocab(list("あいう"))
    assert v.encode("あえ") == [v.stoi["あ"], 0]


def test_entropies_cover_every_position_of_long_text():
    torch.manual_seed(0)
    v = CharVocab(list("あいうえお\n"))
    m = CharLM(len(v), d_model=32, n_layers=1, n_heads=2, ctx=16).eval()
    ids = v.encode("あいうえお" * 10)
    h = m.entropies(ids, torch.device("cpu"))
    assert len(h) == len(ids) and math.isnan(h[0])
    assert all(not math.isnan(x) and x >= 0 for x in h[1:])
    assert all(x <= math.log(len(v)) + 1e-4 for x in h[1:])


def test_cut_rules_on_a_made_up_uncertainty_profile():
    # forward rises before 2 only, backward rises before 3 only
    hf = [1.0, 0.5, 2.0, 1.0, 0.5]
    hb = [0.5, 0.5, 2.0, 0.2, 0.1]
    assert cuts_from_two(hf, hb, "fwd") == {2}
    assert cuts_from_two(hf, hb, "bwd") == {3, 4}
    assert cuts_from_two(hf, hb, "or") == {2, 3, 4}
    assert cuts_from_two(hf, hb, "and") == set()
    # sum before 3: (1.0 - 2.0) + (2.0 - 0.2) = 0.8 > 0
    assert 3 in cuts_from_two(hf, hb, "sum")


def test_countable_skips_punctuation_and_ends():
    t = "あか、いね"
    assert not countable(t, 0) and not countable(t, len(t))
    assert not countable(t, 2) and not countable(t, 3)   # touching "、"
    assert countable(t, 1)


def test_conjugation_gold_cuts():
    forms = {f["form"]: f["cuts"] for f in lemma_forms()}
    assert forms["あかくない"] == [2, 3]
    assert forms["飛ばない"] == [1, 2]
    assert "とばない" not in forms        # one-kana stems are not counted
