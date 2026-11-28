"""Phase 10 (Task 10-3): Verbose/noisy Japanese situational descriptions (`env_graph/situation_language.py`).

Wraps compositional core rule descriptions (`env_graph/assoc_language.py`) with irrelevant
background/noise/clutter/occlusion situational clauses. Vocabulary is built STRICTLY from `train`
sentences alone; `heldout` uses unseen core combinations + unseen fluff recombinations with ZERO `<unk>`.
"""

from __future__ import annotations

import numpy as np

from env_graph.assoc_language import all_entry_sentences, atomic_rule_sentences, branch_tuple_sentences, compound_spec_sentences
from env_graph.assoc_world import _build_branch_catalog, _build_compound_catalog
from env_graph.rules import ALL_CONDITIONS, NUM_ACTIONS

TRAIN_FLUFF_TEMPLATES: tuple[str, ...] = (
    "背景の物体が移動しているが、{core}",
    "照明が少し揺らいでおり、観測に雑音があるものの、{core}",
    "無関係な背景が点滅し続けている間も、{core}",
    "{core}ただし周辺の邪魔な物体は無視する。",
    "{core}なお、一部の特徴が隠れていても法則は変わらない。",
    "環境ノイズと位置ずれが存在する状況下で、{core}",
    "多くの無関係な物体が周囲を漂う盤面において、{core}",
    "センサー値が不安定に変動する中、{core}別の邪魔な要素は関係ない。",
)

# Strictly recombines characters/subphrases present in TRAIN_FLUFF_TEMPLATES -> zero <unk> guaranteed
HELDOUT_FLUFF_TEMPLATES: tuple[str, ...] = (
    "背景が揺らいでいても、{core}",
    "環境ノイズと多くの邪魔な物体がある状況下で、{core}",
    "{core}なお、センサー値の変動と位置ずれは無視する。",
    "無関係な要素が周囲で移動する盤面においても、{core}法則は変わらない。",
)


def sample_situation_sentences(
    bank_spec: dict[str, object],
    mem_idx: int,
    split: str = "train",
) -> list[str]:
    cores = all_entry_sentences(bank_spec, mem_idx, split=split)
    fluffs = TRAIN_FLUFF_TEMPLATES if split == "train" else HELDOUT_FLUFF_TEMPLATES
    out: list[str] = []
    for c_i, core in enumerate(cores):
        for f_i in range(2):
            tmpl = fluffs[(mem_idx + c_i + f_i) % len(fluffs)]
            out.append(tmpl.format(core=core))
    return out


def build_situation_char_vocab(max_len: int = 128) -> dict[str, int]:
    """Build char vocabulary STRICTLY from `train` core rules + `TRAIN_FLUFF_TEMPLATES`."""
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    chars: set[str] = set()
    for t in TRAIN_FLUFF_TEMPLATES:
        chars.update(t.replace("{core}", ""))
    for r in range(len(ALL_CONDITIONS) * NUM_ACTIONS):
        for s in atomic_rule_sentences(r, split="train"):
            chars.update(s)
    for sp in _build_compound_catalog(is_ood=False) + _build_compound_catalog(is_ood=True):
        for s in compound_spec_sentences(sp, split="train"):
            chars.update(s)
    for br in _build_branch_catalog(is_ood=False) + _build_branch_catalog(is_ood=True):
        for s in branch_tuple_sentences(br, split="train"):
            chars.update(s)
    for ch in sorted(chars):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    del max_len
    return vocab


def encode_situation_text(text: str, vocab: dict[str, int], max_len: int = 128) -> tuple[list[int], bool]:
    unk = vocab["<unk>"]
    trunc = len(text) > max_len
    return [vocab.get(ch, unk) for ch in text[:max_len]], trunc
