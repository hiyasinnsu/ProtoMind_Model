"""Phase 9 (Task 9-3): Compositional Japanese descriptions & fuzzy cues for `AssociativeMemorySpace`.

Design (zero exact memory slot names, zero `<unk>`, zero train/heldout exact overlap):
- Uses compositional `pair_train` (`(cv + av) % 3 != 2`) vs `pair_heldout` (`(cv + av) % 3 == 2`)
  across `cv, av in {0, 1, 2}` so every word/phrase/char is learned in `train`, while `heldout`
  tests unseen compositional recombinations and reversed action-first clauses.
- `build_assoc_char_vocab()` derives its character set strictly from `train` sentences alone.
"""

from __future__ import annotations

import numpy as np

from env_graph.algo_world import GUARD_COUNT_GE2, GUARD_EXISTS, GUARD_FORALL, GUARD_NOT_EXISTS
from env_graph.assoc_world import _build_branch_catalog, _build_compound_catalog
from env_graph.compound_logic import OP_AND, OP_OR, OP_XOR
from env_graph.language import EDGE_WORD
from env_graph.rules import ALL_ACTIONS, ALL_CONDITIONS, NUM_ACTIONS

COND_PHRASES: dict[str, tuple[str, str, str]] = {
    "all": ("すべての物体は", "どの物体も", "対象の全物体について"),
    "kind": ("種類が{}の物体は", "種類{}の物体なら", "種類値が{}であるものだけ"),
    "state": ("状態が{}の物体は", "状態{}の物体なら", "状態値が{}であるものだけ"),
    "in_edge": ("{}の辺を受ける物体は", "{}が入ってくる物体なら", "他から{}の辺を受けるものだけ"),
    "out_edge": ("{}の辺を出す物体は", "{}を送り出す物体なら", "他へ{}の辺を向けるものだけ"),
    "struct:has_active_parent": (
        "状態1の物体から辺を受ける物体は",
        "状態1を親に持つ物体なら",
        "状態値が1である親から辺を受けるものだけ",
    ),
    "struct:high_degree": (
        "接続辺が合計3本以上の物体は",
        "辺が3本以上つながる物体なら",
        "合計3本以上の辺を持つものだけ",
    ),
    "struct:isolated": (
        "どの物体ともつながっていない物体は",
        "辺を1本も持たない孤立物体なら",
        "他と一切接続がないものだけ",
    ),
}

ACT_PHRASES: dict[str, tuple[str, str, str]] = {
    "set_state": ("状態が{}になる", "状態を{}へ書き換える", "状態値が{}に変化する"),
    "set_tag": ("タグが{}になる", "タグを{}へ書き換える", "タグ値が{}に変化する"),
    "inc_energy": ("エネルギーが{}増える", "エネルギーを{}だけ進める", "エネルギー値に{}を加える"),
    "shift_kind": ("種類が{}進む", "種類を{}だけずらす", "種類値に{}を足す"),
    "copy_in_tag": (
        "入る辺の最小タグを写す",
        "親の最小タグへ更新する",
        "入力元の最小タグ値に変わる",
    ),
    "copy_out_state": (
        "出る先の最大状態を写す",
        "子の最大状態へ更新する",
        "出力先の最大状態値に変わる",
    ),
}

_OP_WORDS = {
    OP_AND: ("かつ", "および", "と同時に"),
    OP_OR: ("または", "あるいは", "もしくは"),
    OP_XOR: ("どちらか一方のみ", "排他的に片方だけ", "一方だけが成立し"),
}

_QUANT_WORDS = {
    GUARD_EXISTS: ("1個以上存在すれば", "少なくとも1つあれば", "いずれかに該当すれば"),
    GUARD_FORALL: ("すべてが満たせば", "全物体が該当すれば", "例外なく全部が満たせば"),
    GUARD_COUNT_GE2: ("2個以上存在すれば", "複数個が該当すれば", "2つ以上当てはまれば"),
    GUARD_NOT_EXISTS: ("1個も存在しなければ", "該当がゼロなら", "全く存在しなければ"),
}


def _cond_text(c_idx: int, variant: int, neg: int = 0) -> str:
    fam, param = ALL_CONDITIONS[int(c_idx)]
    key = f"struct:{param}" if fam == "struct" else fam
    tmpl = COND_PHRASES[key][variant]
    if fam in ("in_edge", "out_edge"):
        p_w = EDGE_WORD[int(param)]
    elif param is None or fam == "struct":
        p_w = ""
    else:
        p_w = str(param)
    base = tmpl.format(p_w) if "{}" in tmpl else tmpl
    if neg:
        stem = base[:-2] if base.endswith(("なら", "だけ")) else (base[:-1] if base.endswith("は") else base)
        return f"{stem}でない"
    return base


def _act_text(a_idx: int, variant: int) -> str:
    fam, param = ALL_ACTIONS[int(a_idx)]
    tmpl = ACT_PHRASES[fam][variant]
    p_w = "" if param is None else str(param)
    return tmpl.format(p_w) if "{}" in tmpl else tmpl


def atomic_rule_sentences(rule_id: int, split: str = "train") -> list[str]:
    c_idx, a_idx = int(rule_id) // NUM_ACTIONS, int(rule_id) % NUM_ACTIONS
    out: list[str] = []
    for cv in (0, 1, 2):
        for av in (0, 1, 2):
            is_held = (cv + av) % 3 == 2
            if (split == "train" and is_held) or (split != "train" and not is_held):
                continue
            c_s = _cond_text(c_idx, cv)
            a_s = _act_text(a_idx, av)
            if split == "train":
                out.append(f"{c_s}{a_s}。")
                out.append(f"もし{c_s}、{a_s}。")
                if (cv + av) % 3 == 0:
                    out.append(f"{a_s}（条件：{c_s}）。")
            else:
                out.append(f"{c_s}、{a_s}。")
                out.append(f"{a_s}（条件：{c_s}）。")
    return out


def compound_spec_sentences(spec, split: str = "train") -> list[str]:
    l1, l2 = spec.lits[0], spec.lits[1]
    op = int(spec.ops[0])
    out: list[str] = []
    for cv in (0, 1, 2):
        for av in (0, 1, 2):
            is_held = (cv + av) % 3 == 2
            if (split == "train" and is_held) or (split != "train" and not is_held):
                continue
            c1 = _cond_text(l1.c_idx, cv, neg=l1.neg)
            c2 = _cond_text(l2.c_idx, cv, neg=l2.neg)
            ow = _OP_WORDS[op][cv]
            act = _act_text(spec.a_idx, av)
            if split == "train":
                out.append(f"{c1}、{ow}、{c2}について{act}。")
                out.append(f"もし（{c1} {ow} {c2}）なら{act}。")
                if (cv + av) % 3 == 0:
                    out.append(f"{act}（条件：{c1} {ow} {c2}）。")
            else:
                out.append(f"{c1}、{ow}、{c2}が成立すれば{act}。")
                out.append(f"{act}（条件：{c1} {ow} {c2}）。")
    return out


def branch_tuple_sentences(br: tuple[int, int, int, int], split: str = "train") -> list[str]:
    gc, gq, rt, re = br
    out: list[str] = []
    ct, at = rt // NUM_ACTIONS, rt % NUM_ACTIONS
    ce, ae = re // NUM_ACTIONS, re % NUM_ACTIONS
    for cv in (0, 1, 2):
        for av in (0, 1, 2):
            is_held = (cv + av) % 3 == 2
            if (split == "train" and is_held) or (split != "train" and not is_held):
                continue
            g_c = _cond_text(gc, cv)
            qw = _QUANT_WORDS[gq][cv]
            t_s = f"{_cond_text(ct, av)}{_act_text(at, av)}"
            e_s = f"{_cond_text(ce, av)}{_act_text(ae, av)}"
            if split == "train":
                out.append(f"{g_c}が{qw}{t_s}、そうでなければ{e_s}。")
                out.append(f"盤面に{g_c}が{qw}{t_s}。別の場合は{e_s}。")
            else:
                out.append(f"もし盤面の{g_c}が{qw}{t_s}。別の場合は{e_s}。")
    return out


def sample_fuzzy_cue(rng: np.random.Generator, cond_idx: int, act_idx: int, split: str = "heldout") -> tuple[str, str]:
    """Return `(fuzzy_text, cue_kind)` where `cue_kind` is `'cond'` or `'act'` (pure-neural, no regex!)."""
    if split == "train":
        cv = int(rng.integers(0, 2))
        av = int(rng.integers(0, 2))
        if rng.random() < 0.5:
            return f"条件「{_cond_text(cond_idx, cv)}」に該当する変化。", "cond"
        return f"作用「{_act_text(act_idx, av)}」になる記憶。", "act"
    if rng.random() < 0.5:
        return f"もし条件「{_cond_text(cond_idx, 2)}」の変化。", "cond"
    return f"もし作用「{_act_text(act_idx, 2)}」の記憶。", "act"


def all_entry_sentences(bank_spec: dict[str, object], mem_idx: int, split: str = "train") -> list[str]:
    kind = int(bank_spec["kind"][mem_idx].item())
    origin = int(bank_spec["origin"][mem_idx].item())
    uid = int(bank_spec["rule_uid"][mem_idx].item())
    if kind == 0:
        return atomic_rule_sentences(int(bank_spec["gt_atomic_rule"][mem_idx].item()), split=split)
    if kind == 1:
        cat = _build_compound_catalog(is_ood=(origin == 1))
        idx = uid - (4000 if origin == 1 else 1000)
        return compound_spec_sentences(cat[idx], split=split)
    cat_b = _build_branch_catalog(is_ood=(origin == 1))
    idx_b = uid - (5000 if origin == 1 else 2000)
    return branch_tuple_sentences(cat_b[idx_b], split=split)


def build_assoc_char_vocab() -> dict[str, int]:
    """Build character vocabulary STRICTLY from `train` sentences & train fuzzy templates."""
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    chars: set[str] = set()
    for r in range(len(ALL_CONDITIONS) * NUM_ACTIONS):
        for s in atomic_rule_sentences(r, split="train"):
            chars.update(s)
    for sp in _build_compound_catalog(is_ood=False) + _build_compound_catalog(is_ood=True):
        for s in compound_spec_sentences(sp, split="train"):
            chars.update(s)
    for br in _build_branch_catalog(is_ood=False) + _build_branch_catalog(is_ood=True):
        for s in branch_tuple_sentences(br, split="train"):
            chars.update(s)
    for c_i in range(len(ALL_CONDITIONS)):
        for cv in (0, 1, 2):
            chars.update(f"条件「{_cond_text(c_i, cv)}」に該当する変化。")
    for a_i in range(NUM_ACTIONS):
        for av in (0, 1, 2):
            chars.update(f"作用「{_act_text(a_i, av)}」になる記憶。")
    for ch in sorted(chars):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_assoc_text(text: str, vocab: dict[str, int], max_len: int = 128) -> tuple[list[int], bool]:
    unk = vocab["<unk>"]
    trunc = len(text) > max_len
    return [vocab.get(ch, unk) for ch in text[:max_len]], trunc
