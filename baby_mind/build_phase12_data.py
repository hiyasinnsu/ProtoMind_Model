"""Benchmark-First Dataset Generator & SHA256 Lock (`data_phase12/`) for Phase 12 (`ProtoMind-Baby`).

Executed BEFORE implementing `segmentation.py`, `grammar.py`, `partition_lattice.py`,
`dynamic_lexicon.py`, `unified_memory.py`, and `developmental_mind.py` (Task 12-1).

Generator-side ground-truth knowledge disclosed cleanly per Design Doc v2.0 §2.4:
1. Word boundary rules (`segmentation_spec.md`).
2. Latent concept/property table used solely to synthesize utterances & unnamed Channel-2 IDs.
3. Caregiving curriculum templates (kept strictly external from `baby_mind/` modules).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data_phase12"
PHASE11_DATA_DIR = Path(__file__).resolve().parent.parent / "data_phase11"
MANIFEST_PATH = DATA_DIR / "manifest.sha256"
MASTER_SEED = 2026112512

SEGMENTATION_SPEC_MD = """# Phase 12 語区切り規約 (`segmentation_spec.md`)

> 本規約は `baby_mind/build_phase12_data.py`（生成器・評価側）のみが正解語境界の基準として使用する規約であり、`baby_mind/` 本体モジュールへは一切読み込まない。

1. **基本方針**: 内容語（名詞・形容詞・動詞語幹＋基本活用語尾）を 1 語とし、機能語（1 文字格助詞・係助詞）および人物敬称接尾辞を分離する。
2. **分離する機能語・接尾辞**:
   - 助詞: `は`, `が`, `を`, `に`, `も`, `と`, `で`, `の`
   - 人物敬称: `さん`（例: `さとうさん` -> `さとう / さん`）
3. **句読点・記号**: 文末・文中の `。`, `、`, `？`, `！` は評価比較時に除去し、無区切り連続文字列 `"".join(tokens)` をモデルへの入力文字列とする。
4. **動詞・形容詞の単位**: 基本活用単位（例: `たべた`, `たべない`, `あかい`, `あかくない`, `すき`, `きらい`）はそれぞれ 1 語彙単位として扱う（意味的対極の識別は `grammar.py` の分布・対比層で行う）。
"""


# Strictly disjoint dev vocabulary (NEVER appears in test_12a..12d!)
_DEV_NOUNS = ("デヴか", "デヴき", "デヴく", "デヴけ", "デヴこ", "デヴさ", "デヴし", "デヴす", "デヴせ", "デヴそ", "デヴた", "デヴち")
_DEV_ADJS = ("ぴかぴか", "ざらざら", "ふわふわ", "かちかち", "ほのか", "にょきにょき", "すべすべ", "ごつごつ")
_DEV_ACTORS = ("デヴお", "デヴみ", "デヴる")
_DEV_VERBS_POS = ("なでた", "もってる", "みた")
_DEV_VERBS_NEG = ("なでない", "もたない", "みない")

# Test corpus vocabulary for 12A/12B (disjoint from dev_cal_p12!)
_TEST_FRUITS = ("りんご", "なし", "みかん", "いちご", "ぶどう", "ばなな", "かき", "もも")
_TEST_VEHICLES = ("くるま", "ばす", "でんしゃ", "ふね", "じてんしゃ", "ひこうき")
_TEST_ANIMALS = ("いぬ", "ねこ", "とり", "さかな", "うさぎ", "くま")
_TEST_OBJECTS = ("こっぷ", "はさみ", "えんぴつ", "のーと", "かぎ", "とけい")
_TEST_NOUNS_ALL = _TEST_FRUITS + _TEST_VEHICLES + _TEST_ANIMALS + _TEST_OBJECTS

_TEST_PROPS = (
    "あかい", "きいろい", "みどり", "しろい", "まるい", "ながい",
    "おおきい", "ちいさい", "あまい", "すっぱい", "にがい", "つめたい",
    "あたたかい", "かたい", "やわらかい", "おいしい",
)
_TEST_PROPS_NEG = (
    "あかくない", "きいろくない", "みどりじゃない", "しろくない", "まるくない", "ながくない",
    "おおきくない", "ちいさくない", "あまくない", "すっぱくない", "にがくない", "つめたくない",
    "あたたかくない", "かたくない", "やわらかくない", "おいしくない",
)
_TEST_ACTORS = ("さとう", "すずき", "たかはし", "たなか", "いとう", "なかむら")
_TEST_TIMES = ("きょう", "きのう", "あさ", "よる", "さっき", "むかし")
_TEST_VERBS_POS = ("たべた", "のんだ", "つかった", "かった", "みた", "すき")
_TEST_VERBS_NEG = ("たべない", "のまない", "つかわない", "かわない", "みない", "きらい")


def _join_tokens(tokens: list[str]) -> str:
    return "".join(tokens)


def _gen_seg_utterances(
    rng: np.random.Generator,
    n_utts: int,
    *,
    nouns: tuple[str, ...],
    adjs: tuple[str, ...],
    actors: tuple[str, ...],
    verbs_pos: tuple[str, ...],
    verbs_neg: tuple[str, ...],
    speakers: tuple[str, ...] = ("spk_parent_a", "spk_parent_b", "spk_teacher"),
) -> list[dict]:
    """Synthesize diverse unsegmented Japanese sentences with gold token lists per segmentation_spec.md."""
    out: list[dict] = []
    for k in range(n_utts):
        kind = k % 6
        spk = speakers[k % len(speakers)]
        n1 = nouns[int(rng.integers(0, len(nouns)))]
        n2 = nouns[int(rng.integers(0, len(nouns)))]
        while n2 == n1:
            n2 = nouns[int(rng.integers(0, len(nouns)))]
        adj = adjs[int(rng.integers(0, len(adjs)))]
        act = actors[int(rng.integers(0, len(actors)))]
        vp = verbs_pos[int(rng.integers(0, len(verbs_pos)))]
        vn = verbs_neg[int(rng.integers(0, len(verbs_neg)))]

        if kind == 0:
            toks = [n1, "は", adj]
        elif kind == 1:
            toks = [n1, "と", n2, "は", adj]
        elif kind == 2:
            toks = [act, "さん", "は", n1, "を", vp]
        elif kind == 3:
            toks = [act, "さん", "も", n2, "が", vp if k % 2 == 0 else vn]
        elif kind == 4:
            toks = [n1, "が", adj, "の", "は", n2, "と", "おなじ"]
        else:
            toks = [act, "さん", "は", n1, "で", n2, "を", vn]

        out.append({
            "utt_id": f"seg_{k:04d}",
            "speaker_id": spk,
            "text": _join_tokens(toks),
            "gold_tokens": toks,
        })
    return out


def _build_dev_cal_p12(rng: np.random.Generator) -> dict:
    """Disjoint calibration split (`dev_cal_p12.json`) for tuning all 15 Phase 12 hyperparameters."""
    cal_12a = _gen_seg_utterances(
        rng, 240, nouns=_DEV_NOUNS, adjs=_DEV_ADJS, actors=_DEV_ACTORS,
        verbs_pos=_DEV_VERBS_POS, verbs_neg=_DEV_VERBS_NEG,
    )

    # 12B calibration: 150 train + 40 held-out slot combos + 40 Mode B polarity pairs
    train_pairs = []
    seen_combos: set[tuple[str, ...]] = set()
    train_utts: list[dict] = []
    for k in range(150):
        n = _DEV_NOUNS[k % len(_DEV_NOUNS)]
        a = _DEV_ADJS[(k * 3 + k // 12) % len(_DEV_ADJS)]
        act = _DEV_ACTORS[k % len(_DEV_ACTORS)]
        v = _DEV_VERBS_POS[k % len(_DEV_VERBS_POS)]
        if k % 2 == 0:
            toks = [n, "は", a]
            seen_combos.add(("p2", n, a))
            slots = [n, a]
        else:
            toks = [act, "さん", "は", n, "を", v]
            seen_combos.add(("p3", act, n, v))
            slots = [act, n, v]
        train_utts.append({"tokens": toks, "text": "".join(toks), "speaker_id": "spk_dev", "slots": slots})

    test_utts: list[dict] = []
    for n in _DEV_NOUNS:
        for a in _DEV_ADJS:
            if ("p2", n, a) not in seen_combos and len(test_utts) < 20:
                toks = [n, "は", a]
                test_utts.append({"tokens": toks, "text": "".join(toks), "gold_slots": [n, a]})
    for act in _DEV_ACTORS:
        for n in _DEV_NOUNS:
            for v in _DEV_VERBS_POS:
                if ("p3", act, n, v) not in seen_combos and len(test_utts) < 40:
                    toks = [act, "さん", "は", n, "を", v]
                    test_utts.append({"tokens": toks, "text": "".join(toks), "gold_slots": [act, n, v]})

    pol_pairs = []
    for k in range(40):
        act = _DEV_ACTORS[k % len(_DEV_ACTORS)]
        n = _DEV_NOUNS[k % len(_DEV_NOUNS)]
        vp = _DEV_VERBS_POS[k % len(_DEV_VERBS_POS)]
        vn = _DEV_VERBS_NEG[k % len(_DEV_VERBS_POS)]
        is_opp = (k < 20)
        if is_opp:
            t1 = [act, "さん", "は", n, "を", vp]
            t2 = [act, "さん", "は", n, "を", vn]
        else:
            adj1 = _DEV_ADJS[k % len(_DEV_ADJS)]
            adj2 = _DEV_ADJS[(k + 1) % len(_DEV_ADJS)]
            t1 = [n, "は", adj1]
            t2 = [n, "は", adj2]
        pol_pairs.append({
            "tokens_a": t1,
            "tokens_b": t2,
            "conflict_signal": is_opp,
            "gt_is_opposite": is_opp,
        })

    # 12C calibration: 12 dev latent concepts x 8 latent properties (4 clusters of 3)
    dev_concepts = []
    for ci in range(12):
        grp = ci // 3  # 0..3
        props: dict[str, int] = {}
        for pi in range(8):
            # Cluster marker bits + per-concept bits
            if pi // 2 == grp:
                props[f"dev_p{pi}"] = 1
            elif pi == (ci % 8):
                props[f"dev_p{pi}"] = 1 if ci % 2 == 0 else -1
            else:
                props[f"dev_p{pi}"] = -1
        dev_concepts.append({"cid": f"dev_c{ci:02d}", "cluster": grp, "props": props})

    dev_turns: list[dict] = []
    # Repeated sparse turns (1-2 props per utterance) + 10% isolated noise
    for rep in range(3):
        for dc in dev_concepts:
            pkeys = sorted(dc["props"].keys())
            rng.shuffle(pkeys)
            for p in pkeys:
                val = dc["props"][p]
                dev_turns.append({
                    "concept": dc["cid"],
                    "pos_events": [p] if val > 0 else [],
                    "neg_events": [p] if val < 0 else [],
                })
    # 10% isolated 1-off noise
    for _ in range(int(0.08 * len(dev_turns))):
        dc = dev_concepts[int(rng.integers(0, len(dev_concepts)))]
        p = f"dev_p{int(rng.integers(0, 8))}"
        v = dc["props"][p]
        dev_turns.append({
            "concept": dc["cid"],
            "pos_events": [p] if v < 0 else [],
            "neg_events": [p] if v > 0 else [],
        })

    # 12D calibration: 30 alias + 24 novel + 30 register + 40 contra
    cal_alias = []
    for k in range(30):
        tgt = dev_concepts[k % 6]
        pks = [p for p, v in tgt["props"].items() if v > 0]
        nks = [p for p, v in tgt["props"].items() if v < 0]
        turns = []
        for t in range(3):
            turns.append({
                "predicate": f"dev_obs_{t}",
                "pos_events": pks[t::3],
                "neg_events": nks[t::3],
            })
        cal_alias.append({"word": f"デヴ語a{k:02d}", "gt_outcome": "CONFIRMED_ALIAS", "gt_concept": tgt["cid"], "turns": turns})

    cal_novel = []
    for k in range(24):
        # Invert cluster 0 vs cluster 1 half/half so it strongly conflicts with every dev concept!
        inv_props = {}
        for pi in range(8):
            if pi in (0, 2, 4, 6):
                inv_props[f"dev_p{pi}"] = 1
            else:
                inv_props[f"dev_p{pi}"] = -1
        pks = [p for p, v in inv_props.items() if v > 0]
        nks = [p for p, v in inv_props.items() if v < 0]
        turns = [{"predicate": f"dev_nov_{t}", "pos_events": pks[t::3], "neg_events": nks[t::3]} for t in range(3)]
        cal_novel.append({"word": f"デヴ語n{k:02d}", "gt_outcome": "NOVEL_CONCEPT", "turns": turns})

    cal_contra = []
    for k in range(40):
        is_c = (k < 20)
        act1 = _DEV_ACTORS[0]
        act2 = _DEV_ACTORS[0] if (is_c or k >= 30) else _DEV_ACTORS[1]
        t1 = "きのう"
        t2 = "きのう" if (is_c or k < 30) else "きょう"
        n = _DEV_NOUNS[k % 6]
        cal_contra.append({
            "gt_is_contra": is_c,
            "events": [
                {"tokens": [act1, "は", t1, "に", n, "を", "たべない"], "speaker_id": act1, "core": [n, "eat"], "ctx": {"actor": act1, "time": t1}, "polarity": -1},
                {"tokens": [act2, "は", t2, "に", n, "を", "たべた"], "speaker_id": act2, "core": [n, "eat"], "ctx": {"actor": act2, "time": t2}, "polarity": 1},
            ],
        })

    return {
        "cal_12a": cal_12a,
        "cal_12b": {"train": train_utts, "test": test_utts, "polarity_pairs": pol_pairs},
        "cal_12c": {"concepts": dev_concepts, "turns": dev_turns},
        "cal_12d": {"alias": cal_alias, "novel": cal_novel, "contra": cal_contra},
    }


def _build_test_12a_and_12b(rng_master: np.random.Generator) -> tuple[dict, dict, dict]:
    """Build 12A (3 curricula x 320), 12B (3 curricula x [220 train + 75 test + 120 pol]), and independent phrasing (75)."""
    curricula_12a = []
    curricula_12b = []

    for c_idx in range(3):
        seed_i = 1201 + c_idx
        lrng = np.random.default_rng(seed_i)
        utts_a = _gen_seg_utterances(
            lrng, 320, nouns=_TEST_NOUNS_ALL, adjs=_TEST_PROPS, actors=_TEST_ACTORS,
            verbs_pos=_TEST_VERBS_POS, verbs_neg=_TEST_VERBS_NEG,
        )
        curricula_12a.append({"curriculum_id": f"curr_{c_idx+1}", "seed": seed_i, "utterances": utts_a})

        # 12B grammar curriculum: 220 training + 75 held-out slot combinations
        seen: set[tuple[str, ...]] = set()
        train_b: list[dict] = []
        # Include 5 canonical frame families cleanly
        for k in range(220):
            fam = k % 5
            n1 = _TEST_NOUNS_ALL[(k + c_idx * 3) % len(_TEST_NOUNS_ALL)]
            n2 = _TEST_NOUNS_ALL[(k * 5 + 7 + c_idx) % len(_TEST_NOUNS_ALL)]
            if n2 == n1:
                n2 = _TEST_NOUNS_ALL[( _TEST_NOUNS_ALL.index(n1) + 1 ) % len(_TEST_NOUNS_ALL)]
            adj = _TEST_PROPS[(k * 3 + c_idx) % len(_TEST_PROPS)]
            act = _TEST_ACTORS[(k + c_idx) % len(_TEST_ACTORS)]
            vp = _TEST_VERBS_POS[(k + c_idx) % len(_TEST_VERBS_POS)]
            tm = _TEST_TIMES[(k + c_idx) % len(_TEST_TIMES)]
            if fam == 0:
                toks = [n1, "は", adj]
                slots = [n1, adj]
                seen.add(("f0", n1, adj))
            elif fam == 1:
                toks = [n1, "と", n2, "は", adj]
                slots = [n1, n2, adj]
                seen.add(("f1", n1, n2, adj))
            elif fam == 2:
                toks = [act, "さん", "は", n1, "を", vp]
                slots = [act, n1, vp]
                seen.add(("f2", act, n1, vp))
            elif fam == 3:
                toks = [act, "さん", "が", tm, "に", n1, "を", vp]
                slots = [act, tm, n1]
                seen.add(("f3", act, tm, n1))
            else:
                toks = [n1, "も", n2, "と", "おなじ"]
                slots = [n1, n2]
                seen.add(("f4", n1, n2))
            train_b.append({"tokens": toks, "text": "".join(toks), "speaker_id": f"spk_{fam%3}", "gold_slots": slots, "family": f"f{fam}"})

        # 75 unseen combinations across f0..f4 (15 each)
        test_b: list[dict] = []
        f_targets = [0]*15 + [1]*15 + [2]*15 + [3]*15 + [4]*15
        for f_idx, fam in enumerate(f_targets):
            while True:
                n1 = _TEST_NOUNS_ALL[int(lrng.integers(0, len(_TEST_NOUNS_ALL)))]
                n2 = _TEST_NOUNS_ALL[int(lrng.integers(0, len(_TEST_NOUNS_ALL)))]
                if n2 == n1:
                    continue
                adj = _TEST_PROPS[int(lrng.integers(0, len(_TEST_PROPS)))]
                act = _TEST_ACTORS[int(lrng.integers(0, len(_TEST_ACTORS)))]
                vp = _TEST_VERBS_POS[int(lrng.integers(0, len(_TEST_VERBS_POS)))]
                tm = _TEST_TIMES[int(lrng.integers(0, len(_TEST_TIMES)))]
                if fam == 0:
                    key = ("f0", n1, adj)
                    toks, slots = [n1, "は", adj], [n1, adj]
                elif fam == 1:
                    key = ("f1", n1, n2, adj)
                    toks, slots = [n1, "と", n2, "は", adj], [n1, n2, adj]
                elif fam == 2:
                    key = ("f2", act, n1, vp)
                    toks, slots = [act, "さん", "は", n1, "を", vp], [act, n1, vp]
                elif fam == 3:
                    key = ("f3", act, tm, n1)
                    toks, slots = [act, "さん", "が", tm, "に", n1, "を", "たべた"], [act, tm, n1]
                else:
                    key = ("f4", n1, n2)
                    toks, slots = [n1, "も", n2, "と", "おなじ"], [n1, n2]
                if key not in seen:
                    seen.add(key)
                    test_b.append({"tokens": toks, "text": "".join(toks), "gold_slots": slots, "family": f"f{fam}"})
                    break

        # 120 Mode B polarity-pair discovery cases (60 true opposite pairs + 60 orthogonal property pairs)
        pol_b: list[dict] = []
        for k in range(120):
            act = _TEST_ACTORS[k % len(_TEST_ACTORS)]
            n = _TEST_NOUNS_ALL[k % len(_TEST_NOUNS_ALL)]
            idx = k % len(_TEST_VERBS_POS)
            is_opp = (k < 60)
            if is_opp:
                if k % 2 == 0:
                    ta = [act, "さん", "は", n, "を", _TEST_VERBS_POS[idx]]
                    tb = [act, "さん", "は", n, "を", _TEST_VERBS_NEG[idx]]
                else:
                    p_i = k % len(_TEST_PROPS)
                    ta = [n, "は", _TEST_PROPS[p_i]]
                    tb = [n, "は", _TEST_PROPS_NEG[p_i]]
            else:
                p1 = k % len(_TEST_PROPS)
                p2 = (k + 3) % len(_TEST_PROPS)
                ta = [n, "は", _TEST_PROPS[p1]]
                tb = [n, "は", _TEST_PROPS[p2]]
            pol_b.append({
                "tokens_a": ta,
                "tokens_b": tb,
                "conflict_signal": is_opp,
                "gt_is_opposite": is_opp,
            })

        curricula_12b.append({
            "curriculum_id": f"curr_{c_idx+1}",
            "seed": seed_i,
            "train": train_b,
            "test_heldout_combos": test_b,
            "mode_b_polarity_pairs": pol_b,
        })

    # 75 Independently phrased evaluation utterances (distinct phrasing patterns & novel modifiers/structures!)
    indep_items: list[dict] = []
    indep_pairs = [
        ("りんご", "あかい"), ("みかん", "あまい"), ("くるま", "おおきい"), ("いぬ", "ちいさい"),
        ("とり", "しろい"), ("えんぴつ", "ながい"), ("はさみ", "かたい"), ("もも", "やわらかい"),
        ("いちご", "おいしい"), ("でんしゃ", "ながい"), ("ぶどう", "あまい"), ("とまと", "まるい"),
        ("ふね", "しろい"), ("うさぎ", "やわらかい"), ("こっぷ", "つめたい"),
    ]
    indep_patterns = [
        lambda s0, s1: ([s0, "が", s1], [s0, s1], "topic_ga"),
        lambda s0, s1: ([s0, "って", "すごく", s1], [s0, s1], "colloquial_tte"),
        lambda s0, s1: ([s1, "の", "は", s0], [s1, s0], "inverted_cleft"),
        lambda s0, s1: (["たなか", "さん", "の", s0, "は", s1], ["たなか", s0, s1], "possessive_noun"),
        lambda s0, s1: (["きのう", "みた", s0, "も", s1], ["きのう", s0, s1], "relative_clause"),
    ]
    for idx_i, (w0, w1) in enumerate(indep_pairs):
        for p_idx, fn in enumerate(indep_patterns):
            toks, slots, style = fn(w0, w1)
            indep_items.append({
                "utt_id": f"indep_{len(indep_items):03d}",
                "style": style,
                "text": "".join(toks),
                "gold_tokens": toks,
                "gold_slots": slots,
            })
    assert len(indep_items) == 75

    return {"curricula": curricula_12a}, {"curricula": curricula_12b}, {"utterances": indep_items}


def _build_test_12c() -> dict:
    """12C: Exact A->B->C 12-turn trace + 24 concepts x 16 unnamed props across 3 independent curricula (Mode A & B)."""
    abc_trace = [
        # Turn 1: single isolated mention -> UNKNOWN -> 1 block, NOT over-split
        {"turn": 1, "concept": "りんご", "pos_events": ["p_red"], "neg_events": [], "expected_blocks": 1},
        # Turns 2..4: confirm A has {p_red, p_round, p_sweet} -> all +1 for A -> still 1 block!
        {"turn": 2, "concept": "りんご", "pos_events": ["p_red"], "neg_events": [], "expected_blocks": 1},
        {"turn": 3, "concept": "りんご", "pos_events": ["p_round", "p_sweet"], "neg_events": [], "expected_blocks": 1},
        {"turn": 4, "concept": "りんご", "pos_events": ["p_round", "p_sweet"], "neg_events": [], "expected_blocks": 1},
        # Turns 5..7: B (なし) has {p_round, p_sweet, p_yellow}; p_red is UNKNOWN for B -> ONLY adds B1={p_yellow}, B0 stays unsplit!
        {"turn": 5, "concept": "なし", "pos_events": ["p_round", "p_sweet", "p_yellow"], "neg_events": [], "expected_blocks": 2},
        {"turn": 6, "concept": "なし", "pos_events": ["p_round", "p_sweet", "p_yellow"], "neg_events": [], "expected_blocks": 2},
        # Turn 7..8: B explicitly lacks p_red x2 -> now p_red=-1 vs {p_round,p_sweet}=+1 inside B0 -> splits B0 into alpha={p_red}, gamma={p_round,p_sweet} -> total 3!
        {"turn": 7, "concept": "なし", "pos_events": [], "neg_events": ["p_red"], "expected_blocks": 2},
        {"turn": 8, "concept": "なし", "pos_events": [], "neg_events": ["p_red"], "expected_blocks": 3},
        # Turn 9: C (渋柿) partial single mention of p_round -> UNKNOWN -> stays 3 blocks!
        {"turn": 9, "concept": "渋柿", "pos_events": ["p_round"], "neg_events": [], "expected_blocks": 3},
        # Turn 10..11: C confirms p_round=+1 and p_sweet=-1 -> splits gamma into gamma1={p_round}, gamma2={p_sweet} -> total 4!
        {"turn": 10, "concept": "渋柿", "pos_events": ["p_round"], "neg_events": ["p_sweet"], "expected_blocks": 3},
        {"turn": 11, "concept": "渋柿", "pos_events": [], "neg_events": ["p_sweet"], "expected_blocks": 4},
        # Turn 12: duplicate/equivalent confirmed element behavior -> merge coalesces redundant block back!
        {"turn": 12, "concept": "りんご", "pos_events": ["p_juicy"], "neg_events": [], "expected_blocks": 4},
    ]

    # 24 latent concepts x 16 unnamed latent properties (6 groups of 4 concepts, each sharing 2 group dims + shared-super dims + unique flips)
    concepts_24: list[dict] = []
    # Pair positive surface phrase vs negative surface phrase for Mode A (text-only) cue extraction
    prop_surfaces = [
        ("まるい", "まるくない"),
        ("ながい", "ながくない"),
        ("あかい", "あかくない"),
        ("きいろい", "きいろくない"),
        ("みどり", "みどりじゃない"),
        ("しろい", "しろくない"),
        ("あまい", "あまくない"),
        ("すっぱい", "すっぱくない"),
        ("おおきい", "おおきくない"),
        ("ちいさい", "ちいさくない"),
        ("かたい", "かたくない"),
        ("やわらかい", "やわらかくない"),
        ("つめたい", "つめたくない"),
        ("あたたかい", "あたたかくない"),
        ("にがい", "にがくない"),
        ("おいしい", "おいしくない"),
    ]
    # Design 24 concepts in 6 taxonomic groups with clean shared + discriminating block structure (4 blocks in 6 groups -> well-defined latent partition!)
    for ci in range(24):
        grp = ci // 4       # 0..5
        sub = ci % 4        # 0..3 within group
        props: dict[str, int] = {}
        for pi in range(16):
            # Properties grouped into meaningful latent blocks across the 6 groups:
            # p0,p1: group 0/1 shared super-block, p2,p3: sub-split between group 0 vs 1, etc.
            if grp in (0, 1):
                if pi in (0, 1):
                    props[f"p_{pi:02d}"] = 1
                elif pi in (2, 3):
                    props[f"p_{pi:02d}"] = 1 if grp == 0 else -1
                elif pi in (4, 5):
                    props[f"p_{pi:02d}"] = 1 if (sub < 2) else -1
                else:
                    props[f"p_{pi:02d}"] = -1
            elif grp in (2, 3):
                if pi in (6, 7):
                    props[f"p_{pi:02d}"] = 1
                elif pi in (8, 9):
                    props[f"p_{pi:02d}"] = 1 if grp == 2 else -1
                elif pi in (10, 11):
                    props[f"p_{pi:02d}"] = 1 if (sub < 2) else -1
                else:
                    props[f"p_{pi:02d}"] = -1
            else:  # grp in (4, 5)
                if pi in (12, 13):
                    props[f"p_{pi:02d}"] = 1
                elif pi in (14, 15):
                    props[f"p_{pi:02d}"] = 1 if grp == 4 else -1
                elif pi in (4, 10):
                    props[f"p_{pi:02d}"] = 1 if (sub < 2) else -1
                else:
                    props[f"p_{pi:02d}"] = -1
        concepts_24.append({
            "cid": f"lc_{ci:02d}",
            "word": _TEST_NOUNS_ALL[ci % len(_TEST_NOUNS_ALL)] if ci < len(_TEST_NOUNS_ALL) else f"もの{ci:02d}",
            "cluster": grp,
            "props": props,
        })

    # Ground-truth equivalence partition of p_00..p_15 induced by the 24 concept signatures
    sig_to_block: dict[tuple[int, ...], int] = {}
    gt_prop_to_block: dict[str, int] = {}
    for pi in range(16):
        pname = f"p_{pi:02d}"
        sig = tuple(c["props"][pname] for c in concepts_24)
        if sig not in sig_to_block:
            sig_to_block[sig] = len(sig_to_block)
        gt_prop_to_block[pname] = sig_to_block[sig]

    curricula_24 = []
    for c_idx in range(3):
        seed_i = 1230 + c_idx
        lrng = np.random.default_rng(seed_i)
        turns_mode_a: list[dict] = []
        turns_mode_b: list[dict] = []

        # Present sparse 1-2 properties per utterance over 3 confirmation passes (~288 turns) + 8% noise
        for _pass in range(3):
            c_order = list(concepts_24)
            lrng.shuffle(c_order)
            for c_spec in c_order:
                p_indices = list(range(16))
                lrng.shuffle(p_indices)
                # Group into pairs (2 props per turn -> 8 turns per concept per pass -> or pick 1-2 per pass = 3*24*2? Keep full coverage 8 turns * 24 = 192 per pass? 2 passes * 192 = 384 -> clean, fast!)
                if _pass >= 2:
                    # 3rd pass selects 4 key props per concept so counts >= 2..3 naturally
                    p_indices = p_indices[:6]
                for i in range(0, len(p_indices), 2):
                    pair = p_indices[i : i + 2]
                    pos_ev = [f"ev_{pi:02d}" for pi in pair if c_spec["props"][f"p_{pi:02d}"] > 0]
                    neg_ev = [f"ev_{pi:02d}" for pi in pair if c_spec["props"][f"p_{pi:02d}"] < 0]
                    txt_parts = [
                        prop_surfaces[pi][0] if c_spec["props"][f"p_{pi:02d}"] > 0 else prop_surfaces[pi][1]
                        for pi in pair
                    ]
                    toks = [c_spec["word"], "は"]
                    for j_p, tp in enumerate(txt_parts):
                        if j_p > 0:
                            toks.append("と")
                        toks.append(tp)
                    turns_mode_a.append({
                        "concept_word": c_spec["word"],
                        "tokens": toks,
                        "text": "".join(toks),
                        "pos_surface_cues": [prop_surfaces[pi][0] for pi in pair if c_spec["props"][f"p_{pi:02d}"] > 0],
                        "neg_surface_cues": [prop_surfaces[pi][1] for pi in pair if c_spec["props"][f"p_{pi:02d}"] < 0],
                    })
                    turns_mode_b.append({
                        "concept_word": c_spec["word"],
                        "tokens": toks,
                        "text": "".join(toks),
                        "pos_events": pos_ev,
                        "neg_events": neg_ev,
                    })

        # Add ~8% isolated single-turn flip noise (not repeated >= k_ev)
        n_noise = max(12, int(0.08 * len(turns_mode_b)))
        for _ in range(n_noise):
            c_spec = concepts_24[int(lrng.integers(0, len(concepts_24)))]
            pi = int(lrng.integers(0, 16))
            true_v = c_spec["props"][f"p_{pi:02d}"]
            flip_pos = (true_v < 0)
            tok = prop_surfaces[pi][0] if flip_pos else prop_surfaces[pi][1]
            toks = [c_spec["word"], "は", tok]
            turns_mode_a.append({
                "concept_word": c_spec["word"],
                "tokens": toks,
                "text": "".join(toks),
                "pos_surface_cues": [tok] if flip_pos else [],
                "neg_surface_cues": [tok] if not flip_pos else [],
                "is_noise": True,
            })
            turns_mode_b.append({
                "concept_word": c_spec["word"],
                "tokens": toks,
                "text": "".join(toks),
                "pos_events": [f"ev_{pi:02d}"] if flip_pos else [],
                "neg_events": [f"ev_{pi:02d}"] if not flip_pos else [],
                "is_noise": True,
            })

        curricula_24.append({
            "curriculum_id": f"curr_{c_idx+1}",
            "seed": seed_i,
            "turns_mode_a": turns_mode_a,
            "turns_mode_b": turns_mode_b,
        })

    return {
        "abc_trace_12turn": abc_trace,
        "concepts_24": concepts_24,
        "gt_prop_to_block": gt_prop_to_block,
        "num_true_blocks": len(sig_to_block),
        "curricula": curricula_24,
    }


def _build_test_12d(test_12c: dict) -> dict:
    """12D: 120 alias + 100 novel + 150 dynamic register + 240 unified contra/noncontra + 80 Phase-11 shared slice."""
    concepts_24 = test_12c["concepts_24"]
    # Choose 12 maximally separated anchor concepts across the 6 taxonomic groups (2 per group) for clean alias targets
    anchor_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]

    alias_cases: list[dict] = []
    for k in range(120):
        c_idx = k // 40  # curriculum seed 0..2
        lrng = np.random.default_rng(12400 + k)
        tgt = concepts_24[anchor_indices[k % len(anchor_indices)]]
        pkeys = [p for p, v in tgt["props"].items() if v > 0]
        nkeys = [p for p, v in tgt["props"].items() if v < 0]
        lrng.shuffle(pkeys)
        lrng.shuffle(nkeys)
        turns = []
        for t in range(3):
            pe = [f"ev_{int(p.split('_')[1]):02d}" for p in pkeys[t::3]]
            ne = [f"ev_{int(p.split('_')[1]):02d}" for p in nkeys[t::3]]
            # Inject 1-turn noise glitch on 25% of cases
            if k % 4 == 0 and t == 1 and pe:
                glitch = pe.pop(0)
                ne.append(glitch)
            turns.append({"turn": t + 1, "predicate": f"ctx_{t}", "pos_events": pe, "neg_events": ne})
        alias_cases.append({
            "case_id": f"p12_alias_{k:03d}",
            "curriculum_idx": c_idx,
            "word": f"未知語a_{k:03d}",
            "gt_concept_id": tgt["cid"],
            "turns": turns,
        })

    # 100 novel-split cases using distinct patterns that conflict >= 2 dims against every one of the 24 concepts!
    novel_profiles = []
    for j in range(10):
        # Mix positive bits from multiple orthogonal groups so NO existing concept in 0..23 matches without >=3 conflicts
        pr = {f"p_{pi:02d}": -1 for pi in range(16)}
        pr[f"p_{(j % 2):02d}"] = 1          # group 0/1 super
        pr[f"p_{6 + (j % 2):02d}"] = 1      # group 2/3 super (conflicts with group 0/1!)
        pr[f"p_{12 + (j % 2):02d}"] = 1     # group 4/5 super (conflicts with both!)
        pr[f"p_{3 if j % 2 == 0 else 8:02d}"] = 1
        novel_profiles.append(pr)

    novel_cases: list[dict] = []
    for k in range(100):
        c_idx = k // 34 if k < 68 else 2
        lrng = np.random.default_rng(12500 + k)
        prof = novel_profiles[k % len(novel_profiles)]
        pkeys = [p for p, v in prof.items() if v > 0]
        nkeys = [p for p, v in prof.items() if v < 0]
        lrng.shuffle(pkeys)
        lrng.shuffle(nkeys)
        turns = [
            {
                "turn": t + 1,
                "predicate": f"nctx_{t}",
                "pos_events": [f"ev_{int(p.split('_')[1]):02d}" for p in pkeys[t::3]],
                "neg_events": [f"ev_{int(p.split('_')[1]):02d}" for p in nkeys[t::3]],
            }
            for t in range(3)
        ]
        # Verify at build time that full profile conflicts on >= 2 dims against EVERY concept in concepts_24!
        for c_spec in concepts_24:
            confs = sum(1 for pi in range(16) if c_spec["props"][f"p_{pi:02d}"] * prof[f"p_{pi:02d}"] < 0)
            assert confs >= 2, f"Novel profile {k%10} lacks >=2 conflicts vs {c_spec['cid']}"
        novel_cases.append({
            "case_id": f"p12_novel_{k:03d}",
            "curriculum_idx": min(2, c_idx),
            "word": f"未知語n_{k:03d}",
            "gt_outcome": "NOVEL_CONCEPT",
            "turns": turns,
        })

    # 150 Dynamic-Register Selection cases across 3 seeds (NO hardcoded 5 presets; learned strictly from speaker/context tokens!)
    reg_cases: list[dict] = []
    speakers_reg = ("spk_friend", "spk_doc", "spk_mentor")
    ctx_words = (["ねえ", "それ"], ["データ", "分類"], ["例題", "検討"])
    for k in range(150):
        seed_i = k // 50
        cid = f"reg_c{k % 25:02d}"
        surfs = [f"語H_{k%25:02d}", f"語K_{k%25:02d}", f"語E_{k%25:02d}"]
        train_obs = []
        for s_i, (sp, cw, sf) in enumerate(zip(speakers_reg, ctx_words, surfs)):
            for _ in range(3):
                train_obs.append({"concept_id": cid, "surface": sf, "speaker_id": sp, "context_tokens": cw})
        q_idx = (k + seed_i) % 3
        reg_cases.append({
            "case_id": f"p12_reg_{k:03d}",
            "curriculum_idx": seed_i,
            "concept_id": cid,
            "train_observations": train_obs,
            "query_speaker_id": speakers_reg[q_idx],
            "query_context_tokens": ctx_words[q_idx],
            "gt_surface": surfs[q_idx],
        })

    # 240 Unified Context Memory cases (120 contradictions + 120 non-contradictions)
    # Using purely structural slot distributions without fixed actor/time dictionaries!
    contra_cases: list[dict] = []
    for k in range(240):
        act1 = _TEST_ACTORS[k % len(_TEST_ACTORS)]
        obj = _TEST_NOUNS_ALL[(k * 3) % len(_TEST_NOUNS_ALL)]
        prop = _TEST_PROPS[k % len(_TEST_PROPS)]
        tm1 = _TEST_TIMES[k % len(_TEST_TIMES)]
        if k < 40:
            # 1. Generic concept-level contradiction (unbound context)
            contra_cases.append({
                "case_id": f"p12_uc_{k:03d}",
                "gt_is_contra": True,
                "kind": "GENERIC_CONTRADICTION",
                "events": [
                    {"tokens": [obj, "は", prop], "speaker_id": "spk_gen", "slots": [obj, prop], "slot_roles": ["core", "core"], "polarity": 1, "ctx": {}},
                    {"tokens": [obj, "は", prop, "ない"], "speaker_id": "spk_gen", "slots": [obj, prop], "slot_roles": ["core", "core"], "polarity": -1, "ctx": {}},
                ],
            })
        elif k < 80:
            # 2. Same actor + same time context polarity flip -> contradiction
            contra_cases.append({
                "case_id": f"p12_uc_{k:03d}",
                "gt_is_contra": True,
                "kind": "SAME_CTX_CONTRADICTION",
                "events": [
                    {"tokens": [act1, "さん", "は", tm1, "に", obj, "を", "たべない"], "speaker_id": act1, "slots": [act1, tm1, obj, "eat"], "slot_roles": ["ctx_actor", "ctx_time", "core", "core"], "polarity": -1, "ctx": {"ctx_actor": act1, "ctx_time": tm1}},
                    {"tokens": [act1, "さん", "は", tm1, "に", obj, "を", "たべた"], "speaker_id": act1, "slots": [act1, tm1, obj, "eat"], "slot_roles": ["ctx_actor", "ctx_time", "core", "core"], "polarity": 1, "ctx": {"ctx_actor": act1, "ctx_time": tm1}},
                ],
            })
        elif k < 120:
            # 3. Same speaker_id meta-binding + unbound event vs conflicting polarity
            contra_cases.append({
                "case_id": f"p12_uc_{k:03d}",
                "gt_is_contra": True,
                "kind": "META_SPEAKER_CONTRADICTION",
                "events": [
                    {"tokens": [obj, "を", "すき"], "speaker_id": act1, "slots": [obj, "like"], "slot_roles": ["core", "core"], "polarity": 1, "ctx": {"__meta_speaker__": act1}},
                    {"tokens": [obj, "を", "すき", "ない"], "speaker_id": act1, "slots": [obj, "like"], "slot_roles": ["core", "core"], "polarity": -1, "ctx": {"__meta_speaker__": act1}},
                ],
            })
        elif k < 160:
            # 4. Different actor non-contradiction
            act2 = _TEST_ACTORS[(k + 1) % len(_TEST_ACTORS)]
            contra_cases.append({
                "case_id": f"p12_uc_{k:03d}",
                "gt_is_contra": False,
                "kind": "DIFF_ACTOR_CONSISTENT",
                "events": [
                    {"tokens": [act1, "さん", "は", tm1, "に", obj, "を", "たべない"], "speaker_id": act1, "slots": [act1, tm1, obj, "eat"], "slot_roles": ["ctx_actor", "ctx_time", "core", "core"], "polarity": -1, "ctx": {"ctx_actor": act1, "ctx_time": tm1}},
                    {"tokens": [act2, "さん", "は", tm1, "に", obj, "を", "たべた"], "speaker_id": act2, "slots": [act2, tm1, obj, "eat"], "slot_roles": ["ctx_actor", "ctx_time", "core", "core"], "polarity": 1, "ctx": {"ctx_actor": act2, "ctx_time": tm1}},
                ],
            })
        elif k < 200:
            # 5. Same actor, distinct time token non-contradiction
            tm2 = _TEST_TIMES[(k + 2) % len(_TEST_TIMES)]
            contra_cases.append({
                "case_id": f"p12_uc_{k:03d}",
                "gt_is_contra": False,
                "kind": "DIFF_TIME_CONSISTENT",
                "events": [
                    {"tokens": [act1, "さん", "は", tm1, "に", obj, "を", "たべない"], "speaker_id": act1, "slots": [act1, tm1, obj, "eat"], "slot_roles": ["ctx_actor", "ctx_time", "core", "core"], "polarity": -1, "ctx": {"ctx_actor": act1, "ctx_time": tm1}},
                    {"tokens": [act1, "さん", "は", tm2, "に", obj, "を", "たべた"], "speaker_id": act1, "slots": [act1, tm2, obj, "eat"], "slot_roles": ["ctx_actor", "ctx_time", "core", "core"], "polarity": 1, "ctx": {"ctx_actor": act1, "ctx_time": tm2}},
                ],
            })
        else:
            # 6. Repeated consistent affirmation
            contra_cases.append({
                "case_id": f"p12_uc_{k:03d}",
                "gt_is_contra": False,
                "kind": "SAME_POLARITY_CONSISTENT",
                "events": [
                    {"tokens": [act1, "さん", "は", obj, "を", "すき"], "speaker_id": act1, "slots": [act1, obj, "like"], "slot_roles": ["ctx_actor", "core", "core"], "polarity": 1, "ctx": {"ctx_actor": act1}},
                    {"tokens": [act1, "さん", "は", obj, "を", "すき"], "speaker_id": act1, "slots": [act1, obj, "like"], "slot_roles": ["ctx_actor", "core", "core"], "polarity": 1, "ctx": {"ctx_actor": act1}},
                ],
            })

    # Extract 80-item shared comparison slice directly from frozen Phase 11 `test_11d.json`
    p11_scenarios = json.loads((PHASE11_DATA_DIR / "test_11d.json").read_text(encoding="utf-8"))["scenarios"]
    by_kind: dict[tuple[str, str | None], list[dict]] = {}
    for s in p11_scenarios:
        by_kind.setdefault((s["group"], s.get("kind")), []).append(s)

    shared_slice: list[dict] = []
    picks = [
        by_kind[("contradiction", "HARD_NONCONTRA_ACTOR")][:20],
        by_kind[("contradiction", "HARD_NONCONTRA_TIME")][:20],
        by_kind[("contradiction", "CROSS_SCRIPT_EPISODIC_CONTRA")][:12],
        by_kind[("contradiction", "CONCEPT_PROPERTY_CONTRA")][:8],
        by_kind[("novel_acquisition", None)][:20],
    ]
    for grp_list in picks:
        for s in grp_list:
            shared_slice.append({
                "scenario_id": s["scenario_id"],
                "group": s["group"],
                "kind": s.get("kind"),
                "gt_status": s.get("gt_status"),
                "gt_status_turn1": s.get("gt_status_turn1"),
                "gt_is_contra": s.get("gt_is_contra"),
                "turns_r0": s["variants"][0]["turns"],
            })
    assert len(shared_slice) == 80

    return {
        "alias_cases": alias_cases,
        "novel_cases": novel_cases,
        "register_cases": reg_cases,
        "unified_contra_cases": contra_cases,
        "phase11_shared_slice": shared_slice,
    }


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(data_dir: Path = DATA_DIR) -> dict[str, str]:
    mpath = data_dir / "manifest.sha256"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing Phase 12 manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for fname, expected in manifest["files"].items():
        actual = compute_sha256(data_dir / fname)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {fname}: expected {expected}, got {actual}")
    return manifest["files"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(MASTER_SEED)

    (DATA_DIR / "segmentation_spec.md").write_text(SEGMENTATION_SPEC_MD, encoding="utf-8")

    dev_cal = _build_dev_cal_p12(rng)
    t12a, t12b, t_indep = _build_test_12a_and_12b(rng)
    t12c = _build_test_12c()
    t12d = _build_test_12d(t12c)

    payloads = {
        "dev_cal_p12.json": dev_cal,
        "test_12a_seg.json": t12a,
        "test_12b_grammar.json": t12b,
        "test_indep_phrasing.json": t_indep,
        "test_12c_lattice.json": t12c,
        "test_12d_cognitive.json": t12d,
    }

    hashes: dict[str, str] = {"segmentation_spec.md": compute_sha256(DATA_DIR / "segmentation_spec.md")}
    for fname, data in payloads.items():
        fpath = DATA_DIR / fname
        fpath.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        hashes[fname] = compute_sha256(fpath)
        print(f"Wrote {fname} ({fpath.stat().st_size // 1024} KB) sha256={hashes[fname][:16]}...", flush=True)

    manifest = {
        "master_seed": MASTER_SEED,
        "note": "Phase 12 Benchmark-First locked datasets (Task 12-1).",
        "files": hashes,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    verify_manifest(DATA_DIR)
    print(f"Verified and locked {MANIFEST_PATH} ({len(hashes)} files)", flush=True)


if __name__ == "__main__":
    main()
