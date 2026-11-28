"""Phase 7 (Task 7-4): Pure-Japanese control-flow language generator (`If/Else`, `While`, `Chunk`).

Strictly isolates:
- `split="train"`: ONLY template indices `0, 1`, `ID_RULE_IDS`, `ID_GUARD_CINDS` (for guards;
  direct rule clauses use all `ID_RULE_IDS` covering conditions `0..19` for zero-shot
  transfer into `OOD_GUARD_CINDS`), and `TRAIN_CHUNK_NAMES` (ZERO Greek `α-ω`, ZERO index-2
  outer frames).
- `split="heldout"`: unseen index-2 compositional control-flow frames built from known
  train-vocab morphemes + unseen `OOD_GUARD_CINDS` / `COMP_OOD_RULE_IDS`; `ctrl_greek_alias`
  uses unseen `HELDOUT_GREEK_NAMES` (`α-ω`).
- Also computes exact ground-truth clause boundary indices for training `bound_head` ONLY
  (never passed to model at inference). `max_len=512` (`truncation_count == 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env_graph.algo_world import (
    ALL_BRANCH_QUANTS,
    GUARD_COUNT_GE2,
    GUARD_EXISTS,
    GUARD_FORALL,
    GUARD_NOT_EXISTS,
    GUARD_NOT_FIXED_POINT,
    ID_GUARD_CINDS,
    OOD_GUARD_CINDS,
)
from env_graph.compound_language import (
    HELDOUT_GREEK_NAMES,
    PHASE5_EXTRA_CHARS,
    REDEF_NO_BODY_PREFIXES,
    TRAIN_CHUNK_NAMES,
    render_atomic_noun,
    render_compound_clause,
)
from env_graph.compound_logic import AtomLit, CompoundRuleSpec, REL_SELF
from env_graph.language import build_char_vocab, encode_with_codes, rule_sentences
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, NUM_ACTIONS

CTRL_NO_BODY = 0
CTRL_SEQ = 1
CTRL_IF_ELSE = 2
CTRL_WHILE = 3
NUM_CTRL_TYPES = 4

ALGO_EXTRA_CHARS: tuple[str, ...] = (
    "もし、。ならそうでなければ場合そうでないときはの",
    "あいだ次処理（）「」をくり返すかぎり何度も実行する続け",
    "変化がなくなるまで盤面動か",
    "1つでもあれば少なくとも個ある見つかるとき",
    "どれもすべてみな要素である全体ばかり",
    "2以上存在する複数0どこにない",
    "説明だけでしない記録のみ行いまだ適用手順メモ保ったまま待機",
)

GUARD_PHRASES: dict[int, list[str]] = {
    GUARD_EXISTS: [
        "{p}が1つ以上ある",
        "{p}が1個以上存在する",
        "{p}が1つ以上存在する",
    ],
    GUARD_FORALL: [
        "すべての物体が{p}である",
        "どの要素もみな{p}である",
        "どの物体もすべて{p}である",
    ],
    GUARD_COUNT_GE2: [
        "{p}が2つ以上ある",
        "{p}が2個以上存在する",
        "{p}が2つ以上存在する",
    ],
    GUARD_NOT_EXISTS: [
        "{p}が1つもない",
        "{p}が0個である",
        "{p}が1個もない",
    ],
}

# Outer syntax templates: indices 0, 1 for train; index 2 strictly held out (compositional OOD over train morphemes)
IF_PREFIX_TMPLS: list[str] = [
    "もし{guard}なら、",
    "{guard}場合は、",
    "もし{guard}場合は、",
]
IF_ELSE_JOIN_TMPLS: list[str] = [
    "。そうでなければ、",
    "。そうでないときは、",
    "。そうでないなら、",
]

WHILE_GUARD_PREFIX_TMPLS: list[str] = [
    "{guard}あいだ、次の処理（",
    "{guard}かぎり、繰り返して「",
    "{guard}あいだ、繰り返して（",
]
WHILE_FP_PREFIX_TMPLS: list[str] = [
    "変化がなくなるまで、次の処理（",
    "盤面が動かなくなるまで、繰り返して「",
    "変化がなくなるまで、繰り返して（",
]
WHILE_SUFFIX_TMPLS: list[str] = [
    "）をくり返す。",
    "」を実行する。",
    "）を実行する。",
]

ALGO_CHUNK_BODY_FRAMES: list[str] = [
    "『{name}』を実行する",
    "手順『{name}』を行う",
    "手順『{name}』を実行する",
]

NO_BODY_SUFFIXES: list[str] = [
    "説明だけで実行はしない。",
    "記録のみを行い、まだ適用しない。",
    "記録のみで実行はしない。",
]


@dataclass
class BranchTarget:
    """Ground-truth action target for a single AST slot (`then`, `else`, `body`, `seq`)."""

    is_chunk: bool
    chunk_name: str = ""
    c_idx: int = 0
    a_idx: int = 0
    rule_id: int = 0


@dataclass
class AlgoLangExample:
    """Single generated algorithmic control-flow language sample + optional train-only boundary indices."""

    text: str
    ctrl_type: int
    guard_quant: int
    guard_c_idx: int
    b1: BranchTarget
    b2: BranchTarget | None = None
    redef_prefix: str = ""
    boundary_char_indices: tuple[int, ...] = ()


def _pick_outer_idx(split: str, rng: np.random.Generator | None) -> int:
    if split == "heldout":
        return 2
    if rng is None:
        return 0
    return int(rng.integers(0, 2))


def _pick_inner_idx(split: str, rng: np.random.Generator | None) -> int:
    # Inner clauses always use train-vocab atomic morphemes (0 or 1); heldout generalizes unseen combinations!
    if rng is None:
        return 0
    return int(rng.integers(0, 2))


def _render_branch_target(
    tgt: BranchTarget,
    split: str,
    rng: np.random.Generator,
) -> str:
    if tgt.is_chunk:
        idx = _pick_outer_idx(split, rng)
        return ALGO_CHUNK_BODY_FRAMES[idx].format(name=tgt.chunk_name)
    spec = CompoundRuleSpec((AtomLit(tgt.c_idx, 0, REL_SELF),), (), tgt.a_idx)
    return render_compound_clause(spec, split="train", rng=rng, with_period=False)


def render_guard_phrase(c_idx: int, quant: int, split: str, rng: np.random.Generator) -> str:
    if quant == GUARD_NOT_FIXED_POINT:
        return "変化があるあいだ"
    i_n = _pick_inner_idx(split, rng)
    i_g = _pick_outer_idx(split, rng)
    p = render_atomic_noun(c_idx, i_n)
    return GUARD_PHRASES[int(quant)][i_g].format(p=p)


def render_algo_example_with_bounds(
    ex: AlgoLangExample,
    split: str,
    rng: np.random.Generator,
) -> tuple[str, tuple[int, ...]]:
    idx = _pick_outer_idx(split, rng)
    if ex.ctrl_type == CTRL_NO_BODY:
        pref = ex.redef_prefix or REDEF_NO_BODY_PREFIXES[_pick_inner_idx(split, rng)].format(name=ex.b1.chunk_name)
        return pref + NO_BODY_SUFFIXES[idx], ()

    s1 = _render_branch_target(ex.b1, split, rng)
    if ex.ctrl_type == CTRL_SEQ:
        txt = s1 if s1.endswith("。") else (s1 + "。")
        return txt, ()

    if ex.ctrl_type == CTRL_IF_ELSE:
        assert ex.b2 is not None
        g_txt = render_guard_phrase(ex.guard_c_idx, ex.guard_quant, split, rng)
        s2 = _render_branch_target(ex.b2, split, rng)
        pref = IF_PREFIX_TMPLS[idx].format(guard=g_txt)
        join = IF_ELSE_JOIN_TMPLS[idx]
        # Boundary 0: the '、' ending IF_PREFIX (separates Clause 0 guard from Clause 1 then_s)
        # Boundary 1: the '。' starting IF_ELSE_JOIN (separates Clause 1 then_s from Clause 2 else_s)
        b0 = len(pref) - 1
        b1 = len(pref) + len(s1)
        txt = pref + s1 + join + s2 + "。"
        return txt, (b0, b1)

    if ex.ctrl_type == CTRL_WHILE:
        if ex.guard_quant == GUARD_NOT_FIXED_POINT:
            pref = WHILE_FP_PREFIX_TMPLS[idx]
            suf = WHILE_SUFFIX_TMPLS[idx]
        else:
            g_txt = render_guard_phrase(ex.guard_c_idx, ex.guard_quant, split, rng)
            pref = WHILE_GUARD_PREFIX_TMPLS[idx].format(guard=g_txt)
            suf = WHILE_SUFFIX_TMPLS[idx]
        # Boundary 0: last delimiter char of pref ('（' or '「') separating Clause 0 guard from Clause 1 body
        b0 = len(pref) - 1
        txt = pref + s1 + suf
        return txt, (b0,)

    raise ValueError(f"Unknown ctrl_type={ex.ctrl_type}")


def render_algo_example(
    ex: AlgoLangExample,
    split: str,
    rng: np.random.Generator,
) -> str:
    txt, _ = render_algo_example_with_bounds(ex, split, rng)
    return txt


def sample_algo_lang_example(
    rng: np.random.Generator,
    ctrl_type: int,
    split: str = "train",
    chunk_names_pool: tuple[str, ...] = TRAIN_CHUNK_NAMES,
    chunk_prob: float = 0.45,
    guard_c_pool: tuple[int, ...] = ID_GUARD_CINDS,
    rule_pool: tuple[int, ...] = ID_RULE_IDS,
    force_guard_quant: int | None = None,
    force_b1_chunk: bool | None = None,
    force_b2_chunk: bool | None = None,
) -> AlgoLangExample:
    """Sample one balanced algorithmic Japanese example + ground-truth AST targets & train-only bounds."""

    def _mk_branch(is_chk: bool, forbid_name: str = "", forbid_rule: int = -1) -> BranchTarget:
        if is_chk:
            cands = [n for n in chunk_names_pool if n != forbid_name]
            name = cands[int(rng.integers(0, len(cands)))]
            return BranchTarget(is_chunk=True, chunk_name=name)
        while True:
            r = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
            if r != forbid_rule:
                return BranchTarget(is_chunk=False, c_idx=r // NUM_ACTIONS, a_idx=r % NUM_ACTIONS, rule_id=r)

    if ctrl_type == CTRL_NO_BODY:
        b1 = _mk_branch(True)
        ex = AlgoLangExample(
            text="",
            ctrl_type=CTRL_NO_BODY,
            guard_quant=GUARD_NOT_FIXED_POINT,
            guard_c_idx=0,
            b1=b1,
        )
        ex.text, ex.boundary_char_indices = render_algo_example_with_bounds(ex, split=split, rng=rng)
        return ex

    b1_chk = (rng.random() < chunk_prob) if force_b1_chunk is None else bool(force_b1_chunk)
    b1 = _mk_branch(b1_chk)

    if ctrl_type == CTRL_SEQ:
        ex = AlgoLangExample(text="", ctrl_type=CTRL_SEQ, guard_quant=GUARD_NOT_FIXED_POINT, guard_c_idx=0, b1=b1)
        ex.text, ex.boundary_char_indices = render_algo_example_with_bounds(ex, split=split, rng=rng)
        return ex

    gc = int(guard_c_pool[int(rng.integers(0, len(guard_c_pool)))])
    if ctrl_type == CTRL_IF_ELSE:
        gq = int(ALL_BRANCH_QUANTS[int(rng.integers(0, len(ALL_BRANCH_QUANTS)))]) if force_guard_quant is None else int(force_guard_quant)
        b2_chk = (rng.random() < chunk_prob) if force_b2_chunk is None else bool(force_b2_chunk)
        b2 = _mk_branch(b2_chk, forbid_name=b1.chunk_name, forbid_rule=-1 if b1.is_chunk else b1.rule_id)
        ex = AlgoLangExample(text="", ctrl_type=CTRL_IF_ELSE, guard_quant=gq, guard_c_idx=gc, b1=b1, b2=b2)
        ex.text, ex.boundary_char_indices = render_algo_example_with_bounds(ex, split=split, rng=rng)
        return ex

    if ctrl_type == CTRL_WHILE:
        if force_guard_quant is not None:
            gq = int(force_guard_quant)
        elif rng.random() < 0.45:
            gq = GUARD_NOT_FIXED_POINT
        else:
            gq = int(ALL_BRANCH_QUANTS[int(rng.integers(0, len(ALL_BRANCH_QUANTS)))])
        ex = AlgoLangExample(
            text="",
            ctrl_type=CTRL_WHILE,
            guard_quant=gq,
            guard_c_idx=0 if gq == GUARD_NOT_FIXED_POINT else gc,
            b1=b1,
        )
        ex.text, ex.boundary_char_indices = render_algo_example_with_bounds(ex, split=split, rng=rng)
        return ex

    raise ValueError(f"Unknown ctrl_type={ctrl_type}")


def build_algo_char_vocab(split: str = "train") -> list[str]:
    """Build deterministic char vocab (`split="train"` excludes Greek α-ω & heldout template-2)."""
    base = list(build_char_vocab(split="train" if split == "train" else "all"))
    chars: set[str] = set(base)
    for extra in PHASE5_EXTRA_CHARS + ALGO_EXTRA_CHARS:
        chars.update(extra)

    max_tmpl = 2 if split == "train" else 3
    for q in ALL_BRANCH_QUANTS:
        for t in GUARD_PHRASES[q][:max_tmpl]:
            chars.update(t.replace("{p}", ""))
    for lst in (
        IF_PREFIX_TMPLS,
        IF_ELSE_JOIN_TMPLS,
        WHILE_GUARD_PREFIX_TMPLS,
        WHILE_FP_PREFIX_TMPLS,
        ALGO_CHUNK_BODY_FRAMES,
        NO_BODY_SUFFIXES,
        REDEF_NO_BODY_PREFIXES,
    ):
        for t in lst[:max_tmpl]:
            chars.update(t.replace("{guard}", "").replace("{name}", ""))
    for t in WHILE_SUFFIX_TMPLS[:max_tmpl]:
        chars.update(t)
    for n in TRAIN_CHUNK_NAMES:
        chars.update(n)
    for r in ID_RULE_IDS:
        for s in rule_sentences(r, split="train"):
            chars.update(s)

    if split == "train":
        for gc in HELDOUT_GREEK_NAMES:
            chars.discard(gc)
    else:
        for gc in HELDOUT_GREEK_NAMES:
            chars.add(gc)

    vocab = list(base)
    base_set = set(vocab)
    for ch in sorted(chars):
        if ch not in base_set:
            vocab.append(ch)
            base_set.add(ch)
    return vocab


def algo_vocab_dict(split: str = "train") -> dict[str, int]:
    return {ch: i for i, ch in enumerate(build_algo_char_vocab(split=split))}


def encode_algo_text(text: str, vocab: dict[str, int], max_len: int = 512) -> tuple[list[int], int]:
    """Encode text via `env_graph.language.encode_with_codes` (`<unk>` for unseen Greek/PUA, zero truncations)."""
    ids, _codes, truncated = encode_with_codes(text, vocab, max_len=max_len)
    return ids, int(truncated)
