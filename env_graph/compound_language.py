"""Phase 5 Milestone 5B (Task 5-4): Pure-Japanese compound logic sentence generator & tokenizer.

Supports compositional `SINGLE`, `NEG`, `REL` (`in_1..4, out_1..4, in_any, out_any`),
`AND`, `AND-NOT`, `NOR` (`AND(¬A, ¬B)`), `OR`, `NAND` (`OR(¬A, ¬B)`), `XOR`, and `REL_LOGIC`
rules, plus multi-step sequential composition and named chunk calls (`alpha..omega`, `swap_both`,
`redef_override`, `no_body`).

Strict OOD isolation:
- `split="train"` excludes ALL index-2 held-out atomic/relational/compound/action phrasings.
- `build_compound_char_vocab(split="train")` contains ZERO Greek `α–ω` and ZERO heldout-only characters.
"""

from __future__ import annotations

import numpy as np

from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_SINGLE,
    OP_XOR,
    REL_IN_ANY,
    REL_OUT_ANY,
    REL_SELF,
)
from env_graph.language import (
    ACT_TEMPLATES,
    COND_TEMPLATES,
    EDGE_WORD,
    HELDOUT_ACT_INDEX,
    HELDOUT_COND_INDEX,
    _cond_key,
    _param_word,
)
from env_graph.rules import ALL_ACTIONS, ALL_CONDITIONS

HELDOUT_TEMPLATE_INDEX = 2

PHASE5_EXTRA_CHARS: tuple[str, ...] = (
    "『』次にそれから実行する行うあとでをして、。()「」",
    "をたどってまず最初あと続いて再度変更上書き削除新しく",
)

# 1-hop relational wrappers indexed by rel_kind in {in_e, out_e, in_any, out_any}
REL_WRAPPERS: dict[str, list[str]] = {
    "in_e": [
        "{u}から{e}のつながりを受けている物体",
        "{u}から{e}のつながりが入ってくる物体",
        "ほかの{u}により{e}のつながりを向けられている物体",
    ],
    "out_e": [
        "{u}へ{e}のつながりを出している物体",
        "{u}に向けて{e}のつながりを送る物体",
        "{u}に対して{e}のつながりを差し出している物体",
    ],
    "in_any": [
        "{u}から何らかのつながりを受けている物体",
        "{u}からどれかのつながりが入ってくる物体",
        "{u}によりいずれかのつながりを向けられている物体",
    ],
    "out_any": [
        "{u}へ何らかのつながりを出している物体",
        "{u}に向けてどれかのつながりを送る物体",
        "{u}に対しいずれかのつながりを差し出している物体",
    ],
}

LIT_NEG_WRAPPERS: list[str] = [
    "{p}ではないもの",
    "{p}でない物体",
    "{p}に当てはまらないもの",
]

CLAUSE_FRAMES: dict[str, list[str]] = {
    "pos": [
        "{s1}は、{act}",
        "{s1}ならば、{act}",
        "{s1}である場合、{act}",
    ],
    "neg": [
        "{p1}ではない物体は、{act}",
        "{p1}でないなら、{act}",
        "{p1}に当てはまらない物体は、{act}",
    ],
    "and": [
        "{s1}であり、かつ{s2}でもある物体は、{act}",
        "{s1}であって{s2}であるなら、{act}",
        "{s1}かつ{s2}の両方に当てはまる物体は、{act}",
    ],
    "and_not": [
        "{p1}だが{p2}ではない物体は、{act}",
        "{p1}であって{p2}でないなら、{act}",
        "{p1}のうち{p2}に当てはまらない物体は、{act}",
    ],
    "nor": [
        "{p1}でも{p2}でもない物体は、{act}",
        "{p1}と{p2}のどちらでもないなら、{act}",
        "{p1}にも{p2}にも当てはまらない物体は、{act}",
    ],
    "or": [
        "{s1}か、または{s2}である物体は、{act}",
        "{s1}あるいは{s2}のどちらか以上なら、{act}",
        "{s1}または{s2}のいずれかに当てはまる物体は、{act}",
    ],
    "nand": [
        "{p1}と{p2}の両方を満たすのでない物体は、{act}",
        "{p1}と{p2}の両方には当てはまらないなら、{act}",
        "{p1}と{p2}が同時には成り立たない場合、{act}",
    ],
    "xor": [
        "{s1}か{s2}のどちらか一方だけの物体は、{act}",
        "{s1}と{s2}の片方だけに当てはまるなら、{act}",
        "{s1}または{s2}の一方のみが成り立つ場合、{act}",
    ],
}

CHUNK_CALL_TEMPLATES: dict[str, list[str]] = {
    "single": [
        "『{name}』を実行する。",
        "『{name}』を行う。",
        "手順『{name}』を適用する。",
    ],
    "first": [
        "まず『{name}』をしてから、",
        "最初に『{name}』を行い、次に",
        "はじめに手順『{name}』を実行してから、",
    ],
    "second": [
        "次に『{name}』を実行する。",
        "あとで『{name}』を行う。",
        "続いて手順『{name}』を適用する。",
    ],
}

MULTISTEP_JOINERS: list[str] = [
    "{c1}。次に{c2}。",
    "{c1}。それから{c2}。",
    "{c1}。そのあと{c2}。",
]

REDEF_NO_BODY_PREFIXES: list[str] = [
    "『{name}』のルールを確認する。",
    "『{name}』を更新した。",
    "新しい『{name}』を覚えた。",
]

# Synthetic chunk names strictly disjoint from Greek α–ω (used for held-out zero-def eval)
TRAIN_CHUNK_NAMES: tuple[str, ...] = (
    "手順A", "手順B", "手順C", "技1", "技2", "技3", "作戦X", "作戦Y", "工程P", "工程Q",
    "まとめ", "切り替え", "反転", "連携", "変化1", "変化2", "移動A", "補助B", "条件X", "複合Y",
    "ルール1", "ルール2", "パターンA", "パターンB", "操作K", "操作M", "設定1", "設定2",
)

HELDOUT_GREEK_NAMES: tuple[str, ...] = tuple("αβγδεζηθικλμνξοπρστυφχψω")


def _strip_topic_particle(cond_phrase: str) -> str:
    if cond_phrase == "どの物体も":
        return "すべての物体"
    if cond_phrase.endswith("は") or cond_phrase.endswith("も"):
        return cond_phrase[:-1]
    return cond_phrase


def render_atomic_noun(c_idx: int, tmpl_idx: int) -> str:
    cf, cp = ALL_CONDITIONS[c_idx]
    ck, p = _cond_key({"cond_family": cf, "cond_param": cp})
    tmpl = COND_TEMPLATES[ck][tmpl_idx]
    cw = tmpl.format(_param_word(ck, p)) if "{}" in tmpl else tmpl
    return _strip_topic_particle(cw)


def render_literal_noun(lit: AtomLit, tmpl_idx: int, include_neg: bool = False) -> str:
    base_u = render_atomic_noun(lit.c_idx, tmpl_idx)
    if lit.rel_mode == REL_SELF:
        core = base_u
    elif 1 <= lit.rel_mode <= 4:
        core = REL_WRAPPERS["in_e"][tmpl_idx].format(u=base_u, e=EDGE_WORD[lit.rel_mode])
    elif 5 <= lit.rel_mode <= 8:
        core = REL_WRAPPERS["out_e"][tmpl_idx].format(u=base_u, e=EDGE_WORD[lit.rel_mode - 4])
    elif lit.rel_mode == REL_IN_ANY:
        core = REL_WRAPPERS["in_any"][tmpl_idx].format(u=base_u)
    elif lit.rel_mode == REL_OUT_ANY:
        core = REL_WRAPPERS["out_any"][tmpl_idx].format(u=base_u)
    else:
        raise ValueError(f"Unknown rel_mode={lit.rel_mode}")

    if include_neg and lit.neg:
        return LIT_NEG_WRAPPERS[tmpl_idx].format(p=core)
    return core


def render_action_clause(a_idx: int, tmpl_idx: int) -> str:
    af, ap = ALL_ACTIONS[a_idx]
    tmpl = ACT_TEMPLATES[af][tmpl_idx]
    return tmpl.format("" if ap is None else str(ap)) if "{}" in tmpl else tmpl


def _pick_idx(split: str, rng: np.random.Generator | None) -> int:
    if split == "train":
        if rng is None:
            return 0
        return int(rng.integers(0, HELDOUT_COND_INDEX))
    if split == "heldout":
        return HELDOUT_TEMPLATE_INDEX
    if split == "all":
        if rng is None:
            return 0
        return int(rng.integers(0, 3))
    raise ValueError(f"Unknown split={split}")


def render_compound_clause(
    spec: CompoundRuleSpec,
    split: str = "train",
    rng: np.random.Generator | None = None,
    with_period: bool = False,
) -> str:
    """Render a 1- or 2-literal `CompoundRuleSpec` into an unambiguous Japanese clause (no trailing period unless requested)."""
    c_i = _pick_idx(split, rng)
    r_i = _pick_idx(split, rng)
    f_i = _pick_idx(split, rng)
    a_i = HELDOUT_ACT_INDEX if split == "heldout" else (_pick_idx(split, rng))

    act = render_action_clause(spec.a_idx, a_i)

    if len(spec.lits) == 1:
        l1 = spec.lits[0]
        p1 = render_literal_noun(l1, r_i, include_neg=False)
        if l1.neg:
            clause = CLAUSE_FRAMES["neg"][f_i].format(p1=p1, act=act)
        else:
            clause = CLAUSE_FRAMES["pos"][f_i].format(s1=p1, act=act)
        return clause + ("。" if with_period else "")

    if len(spec.lits) != 2 or len(spec.ops) != 1:
        raise ValueError(f"Expected 1 or 2 literals for language rendering, got {len(spec.lits)}")

    l1, l2 = spec.lits
    op = spec.ops[0]
    p1 = render_literal_noun(l1, c_i, include_neg=False)
    p2 = render_literal_noun(l2, r_i, include_neg=False)

    if op == OP_AND:
        if l1.neg == 0 and l2.neg == 0:
            clause = CLAUSE_FRAMES["and"][f_i].format(s1=p1, s2=p2, act=act)
        elif l1.neg == 1 and l2.neg == 1:
            clause = CLAUSE_FRAMES["nor"][f_i].format(p1=p1, p2=p2, act=act)
        elif l1.neg == 0 and l2.neg == 1:
            clause = CLAUSE_FRAMES["and_not"][f_i].format(p1=p1, p2=p2, act=act)
        else:
            clause = CLAUSE_FRAMES["and_not"][f_i].format(p1=p2, p2=p1, act=act)
    elif op == OP_OR:
        if l1.neg == 1 and l2.neg == 1:
            clause = CLAUSE_FRAMES["nand"][f_i].format(p1=p1, p2=p2, act=act)
        else:
            s1 = render_literal_noun(l1, c_i, include_neg=True)
            s2 = render_literal_noun(l2, r_i, include_neg=True)
            clause = CLAUSE_FRAMES["or"][f_i].format(s1=s1, s2=s2, act=act)
    elif op == OP_XOR:
        s1 = render_literal_noun(l1, c_i, include_neg=True)
        s2 = render_literal_noun(l2, r_i, include_neg=True)
        clause = CLAUSE_FRAMES["xor"][f_i].format(s1=s1, s2=s2, act=act)
    else:
        raise ValueError(f"Unsupported op={op}")

    return clause + ("。" if with_period else "")


def render_compound_sequence(
    specs: list[CompoundRuleSpec],
    split: str = "train",
    rng: np.random.Generator | None = None,
) -> str:
    """Render 1- or 2-step sequence of compound rule clauses."""
    clauses = [render_compound_clause(sp, split=split, rng=rng, with_period=False) for sp in specs]
    if len(clauses) == 1:
        return clauses[0] + "。"
    if len(clauses) == 2:
        j_i = _pick_idx(split, rng) if split != "heldout" else 2
        return MULTISTEP_JOINERS[j_i].format(c1=clauses[0], c2=clauses[1])
    return "。次に".join(clauses) + "。"


def render_chunk_call_single(name: str, split: str = "train", rng: np.random.Generator | None = None) -> str:
    idx = _pick_idx(split, rng)
    return CHUNK_CALL_TEMPLATES["single"][idx].format(name=name)


def render_chunk_plus_rule(
    name: str,
    spec: CompoundRuleSpec,
    chunk_first: bool = True,
    split: str = "train",
    rng: np.random.Generator | None = None,
) -> str:
    idx = _pick_idx(split, rng)
    clause = render_compound_clause(spec, split=split, rng=rng, with_period=False)
    if chunk_first:
        pref = CHUNK_CALL_TEMPLATES["first"][idx].format(name=name)
        return f"{pref}{clause}。"
    suf = CHUNK_CALL_TEMPLATES["second"][idx].format(name=name)
    return f"{clause}。{suf}"


def render_two_chunks(
    name1: str,
    name2: str,
    split: str = "train",
    rng: np.random.Generator | None = None,
) -> str:
    idx = _pick_idx(split, rng)
    pref = CHUNK_CALL_TEMPLATES["first"][idx].format(name=name1)
    suf = CHUNK_CALL_TEMPLATES["second"][idx].format(name=name2)
    return f"{pref}{suf}"


def build_compound_char_vocab(
    extra: tuple[str, ...] = PHASE5_EXTRA_CHARS,
    split: str = "train",
) -> list[str]:
    """Deterministic character vocabulary from `split` atomic/relational/compound templates (ZERO Greek α–ω)."""
    chars: set[str] = set()
    idxs = (0, 1) if split == "train" else (0, 1, 2)

    for tmpls in COND_TEMPLATES.values():
        for i in idxs:
            chars.update(tmpls[i].replace("{}", ""))
    for tmpls in ACT_TEMPLATES.values():
        for i in idxs:
            chars.update(tmpls[i].replace("{}", ""))
    for e in EDGE_WORD.values():
        chars.update(e)
    for d in range(4):
        chars.update(str(d))

    for tmpls in REL_WRAPPERS.values():
        for i in idxs:
            chars.update(tmpls[i].replace("{u}", "").replace("{e}", ""))
    for i in idxs:
        chars.update(LIT_NEG_WRAPPERS[i].replace("{p}", ""))
    for tmpls in CLAUSE_FRAMES.values():
        for i in idxs:
            chars.update(tmpls[i].replace("{s1}", "").replace("{s2}", "").replace("{p1}", "").replace("{p2}", "").replace("{act}", ""))
    for tmpls in CHUNK_CALL_TEMPLATES.values():
        for i in idxs:
            chars.update(tmpls[i].replace("{name}", ""))
    for i in idxs:
        chars.update(MULTISTEP_JOINERS[i].replace("{c1}", "").replace("{c2}", ""))
    for p in REDEF_NO_BODY_PREFIXES:
        chars.update(p.replace("{name}", ""))

    if split == "train":
        for nm in TRAIN_CHUNK_NAMES:
            chars.update(nm)
    else:
        for nm in TRAIN_CHUNK_NAMES + HELDOUT_GREEK_NAMES:
            chars.update(nm)

    for s in extra:
        chars.update(s)

    # Guarantee zero Greek lowercase/uppercase chars leak into train vocab
    if split == "train":
        chars = {c for c in chars if not (0x0370 <= ord(c) <= 0x03FF)}

    return ["<空>", "<未知>", "<始>", "<終>"] + sorted(chars)


def compound_vocab_dict(vocab: list[str]) -> dict[str, int]:
    return {ch: i for i, ch in enumerate(vocab)}
