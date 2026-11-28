"""Conversation episodes for training and evaluating ProtoMind's conversation (docs/designs/unified_protomind_plan.md §7).

An episode = statements heard from an adult + a last utterance (a question or a statement) + the kind of
reply that is right (used only for reporting; training uses the judge's verdict, never this field).
Train and test use different invented names and different properties (test properties are never seen in
training, so negation must generalise to unseen words), and the test adds endings unseen in training.
"""

from __future__ import annotations

import random

TRAIN_NAMES = ["ぷにょ", "もこた", "ぴりん", "ぬるる", "かぽち", "てとら", "ふみゃ", "ろっぴ", "ぺけろ", "しずる", "むにゃ", "とるん"]
TEST_NAMES = ["ぱるも", "ちくわん", "るりぽ", "めめこ", "ぽんぽこ", "すぴか", "にゅるた", "こてつぼ"]
TRAIN_CATS = ["ぽてら", "ぴよす", "まるぷ", "ねむら"]
TEST_CATS = ["わもん", "ぐりぷ", "てぃとら"]
# (positive, negative, kind)   kind: "i" plain form takes んだ, "na" takes だ / なんだ
TRAIN_PROPS = [("あかい", "あかくない", "i"), ("おおきい", "おおきくない", "i"), ("あまい", "あまくない", "i"),
               ("まるい", "まるくない", "i"), ("はやい", "はやくない", "i"), ("とぶ", "とばない", "i"),
               ("およぐ", "およがない", "i"), ("なく", "なかない", "i"), ("ふわふわ", "ふわふわじゃない", "na")]
TEST_PROPS = [("しろい", "しろくない", "i"), ("ながい", "ながくない", "i"), ("からい", "からくない", "i"),
              ("はしる", "はしらない", "i"), ("ねる", "ねない", "i"), ("うたう", "うたわない", "i"),
              ("きれい", "きれいじゃない", "na"), ("げんき", "げんきじゃない", "na")]
TRAIN_ENDS = {"i": ["よ。", "んだよ。", "んだって。"], "na": ["だよ。", "なんだよ。", "なんだって。"]}
TEST_ENDS = {"i": ["よ。", "んだよ。", "んだって。", "ね。", "んだね。"], "na": ["だよ。", "なんだよ。", "だね。", "なんだって。"]}


def _say(name: str, form: str, kind: str, ends: dict, rng: random.Random) -> str:
    k = "i" if form.endswith("ない") else kind
    return f"{name}は{form}{rng.choice(ends[k])}"


def make_episode(kind: str, rng: random.Random, split: str) -> dict:
    names = TRAIN_NAMES if split == "train" else TEST_NAMES
    props = TRAIN_PROPS if split == "train" else TEST_PROPS
    cats = TRAIN_CATS if split == "train" else TEST_CATS
    ends = TRAIN_ENDS if split == "train" else TEST_ENDS
    nm = rng.sample(names, 3)
    ps = rng.sample(props, min(5, len(props)))
    facts = [(nm[j % 2], ps[j], rng.random() < 0.65) for j in range(rng.choice([2, 3, 4]))]
    conv = [_say(n, p[0] if pol else p[1], p[2], ends, rng) for n, p, pol in facts]
    stated = {(n, p[0]) for n, p, _ in facts}
    if kind == "q_known":
        n, p, pol = rng.choice(facts)
        last, expect = f"{n}は{p[0]}？", "正しい答え"
    elif kind == "q_unk_prop":
        n = facts[0][0]
        p = next(pp for pp in props if (n, pp[0]) not in stated)
        last, expect = f"{n}は{p[0]}？", "正しい留保"
    elif kind == "q_unk_name":
        last, expect = f"{nm[2]}は{rng.choice(ps)[0]}？", "正しい留保"
    elif kind == "contra":
        n, p, pol = facts[0]
        last, expect = _say(n, p[1] if pol else p[0], p[2], ends, rng), "食い違いの指摘"
    elif kind == "new":
        n = rng.choice([facts[0][0], nm[2]])
        p = next(pp for pp in props if (n, pp[0]) not in stated)
        last, expect = _say(n, p[0] if rng.random() < 0.7 else p[1], p[2], ends, rng), "受け取り"
    elif kind == "deduce":
        cat = rng.choice(cats)
        p = rng.choice(ps)
        pos = rng.random() < 0.7
        conv = conv[:2] + [_say(cat, p[0] if pos else p[1], p[2], ends, rng), f"{nm[2]}は{cat}{rng.choice(['だよ。', 'なんだよ。', 'なんだって。'])}"]
        last, expect = f"{nm[2]}は{p[0]}？", "正しい答え"
    else:
        raise ValueError(kind)
    rng.shuffle(conv) if kind != "deduce" else None
    return {"kind": kind, "conversation": conv, "last": last, "expect": expect}


KINDS = ["q_known", "q_known", "q_unk_prop", "q_unk_name", "contra", "contra", "new", "deduce"]


def episodes(n: int, split: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [make_episode(KINDS[i % len(KINDS)], rng, split) for i in range(n)]
