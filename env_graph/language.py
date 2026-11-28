"""Phase 3 の準備: ConceptWorld のルールを日本語の文にする生成器（外部の学習済みモデルは使わない）。

方針（project.md §9.1）: 言語を「次の単語の統計」として学ばせるのではなく、思考の内部表現（仮説の条件半分・行動半分）と
同じ空間に対応づける入出力として扱う。そのために、各ルール（条件 × 行動）を、意味を保ったまま複数の言い方で文にする。

- 条件と行動それぞれに複数の言い回し（テンプレート）を用意し、組み合わせて 1 文にする。
- テンプレートの一部は学習に使わず評価だけに使う（`HELDOUT_*`）。見たことのない言い回しへの一般化を測るため。
- 雑音の種類（Phase 2.5）にも言葉を対応づける（`NOISE_PHRASES`）。
- 文は文字単位で扱う（`build_char_vocab`）。語彙は生成器が作る文から機械的に決まる。
"""
from __future__ import annotations

from itertools import product

from env_graph.rules import NUM_KNOWN_RULES, decode_known_rule

ATTR_WORD = {"kind": "種類", "state": "状態", "energy": "エネルギー", "tag": "タグ"}
EDGE_WORD = {1: "起動", 2: "供給", 3: "抑制", 4: "対"}  # TRIGGERS, FEEDS, INHIBITS, PAIRS

# ---- 条件（主語になる名詞句）。{} にパラメータの言葉が入る ----
COND_TEMPLATES: dict[str, list[str]] = {
    "all": ["すべての物体は", "どの物体も", "物体はみな"],
    "kind": ["種類が{}の物体は", "種類{}の物体は", "種類の値が{}である物体は"],
    "state": ["状態が{}の物体は", "状態{}の物体は", "状態の値が{}である物体は"],
    "in_edge": ["{}のつながりを受けている物体は", "{}のつながりが入ってくる物体は", "ほかの物体から{}のつながりを受ける物体は"],
    "out_edge": ["{}のつながりを出している物体は", "ほかの物体に{}のつながりを向けている物体は", "{}のつながりを送り出す物体は"],
    "struct:has_active_parent": ["状態1の物体からつながりを受けている物体は", "状態が1の物体につながりを向けられている物体は",
                                 "状態1の物体からつながりが入ってくる物体は"],
    "struct:high_degree": ["つながりが合わせて3本以上ある物体は", "入るつながりと出るつながりが合計3本以上の物体は",
                           "3本以上のつながりを持つ物体は"],
    "struct:isolated": ["どの物体ともつながっていない物体は", "つながりを1本も持たない物体は", "ほかの物体と一切つながっていない物体は"],
}

# ---- 行動（述語）。{} にパラメータの言葉が入る ----
ACT_TEMPLATES: dict[str, list[str]] = {
    "set_state": ["状態が{}になる", "状態を{}に変える", "状態の値が{}に書き換わる"],
    "set_tag": ["タグが{}になる", "タグを{}に変える", "タグの値が{}に書き換わる"],
    "inc_energy": ["エネルギーが{}増える（3の次は0に戻る）", "エネルギーを{}だけ上げる（3を超えたら0から数え直す）",
                   "エネルギーの値に{}を足す（4で割った余りにする）"],
    "shift_kind": ["種類が{}つ先に進む（3の次は0に戻る）", "種類を{}つ進める（3を超えたら0から数え直す）",
                   "種類の値に{}を足す（4で割った余りにする）"],
    "copy_in_tag": ["つながりを向けてくる物体のタグのうち最も小さい値をタグに写す（そういう物体がなければタグが1増える）",
                    "自分につながりを向ける物体の中で最小のタグをもらう（いなければタグを1進める）",
                    "入ってくるつながりの元の物体の最小のタグを自分のタグにする（元がなければタグに1を足す）"],
    "copy_out_state": ["つながりを向けている先の物体の状態のうち最も大きい値を状態に写す（そういう物体がなければ状態が1増える）",
                       "自分がつながりを向ける物体の中で最大の状態をもらう（いなければ状態を1進める）",
                       "出ていくつながりの先の物体の最大の状態を自分の状態にする（先がなければ状態に1を足す）"],
}

# 評価専用の言い回し（各系統の 3 番目）。学習ではこれ以外を使う。
HELDOUT_COND_INDEX = 2
HELDOUT_ACT_INDEX = 2

# 文のつなぎ方（条件と行動の結び方）
JOINERS = ["{c}{a}。", "{c}、{a}。"]

# Phase 2.5 の雑音の種類に対応する言葉（Phase 3 で「〇〇は無視した」と説明するため）
NOISE_PHRASES = {
    "jitter": ["エネルギーの小さな揺らぎ", "エネルギーが1だけぶれたもの"],
    "misread": ["タグの読み違い", "タグの書き写しの誤り"],
}


def _cond_key(spec: dict) -> tuple[str, object]:
    fam, p = spec["cond_family"], spec["cond_param"]
    if fam == "struct":
        return f"struct:{p}", None
    return fam, p


def _param_word(fam: str, p: object) -> str:
    if fam in ("in_edge", "out_edge"):
        return EDGE_WORD[int(p)]
    return "" if p is None else str(p)


def rule_sentences(rule_id: int, split: str = "train") -> list[str]:
    """ルール rule_id（0〜279）を表す日本語の文を、すべての言い回しの組み合わせで返す。

    split="train": 評価専用の言い回しを除く。split="heldout": 条件か行動の少なくとも一方が評価専用の言い回し
    （学習で一度も見ない単語を含む）。split="all": すべて。
    split="pair_train" / "pair_heldout": 言い回しの「組み合わせ」だけを分ける。条件 i と行動 j の組で (i + j) % 3 == 2 を
    評価用にする。どの言い回しも学習用の組で一度は出てくるので、評価用は「知っている言い回しの新しい組み合わせ」になる。
    """
    spec = decode_known_rule(rule_id)
    ck, cp = _cond_key(spec)
    af, ap = spec["action_family"], spec["action_param"]
    conds = COND_TEMPLATES[ck]
    acts = ACT_TEMPLATES[af]
    out = []
    for (ci, c), (ai, a), j in product(enumerate(conds), enumerate(acts), JOINERS):
        if split in ("pair_train", "pair_heldout"):
            held = (ci + ai) % 3 == 2
            if (split == "pair_train" and held) or (split == "pair_heldout" and not held):
                continue
        else:
            held = ci == HELDOUT_COND_INDEX or ai == HELDOUT_ACT_INDEX
            if (split == "train" and held) or (split == "heldout" and not held):
                continue
        cw = c.format(_param_word(ck, cp)) if "{}" in c else c
        aw = a.format(_param_word(af, ap)) if "{}" in a else a
        out.append(j.format(c=cw, a=aw))
    return out


def all_rule_sentences(split: str = "all") -> dict[int, list[str]]:
    return {r: rule_sentences(r, split) for r in range(NUM_KNOWN_RULES)}


def build_char_vocab(extra: tuple[str, ...] = (), split: str = "all") -> list[str]:
    """生成器が作る文（と extra）に現れる文字の一覧。先頭は特別な記号（空き・未知・文頭・文末）。

    `split="all"` のときは既定通り全言い回しと `NOISE_PHRASES` を含む。
    `split="train"` のときは学習用の言い回し（+ extra）のみを含め、評価専用の未知文字を語彙に入れない。
    """
    chars: set[str] = set()
    for sents in all_rule_sentences(split).values():
        for s in sents:
            chars.update(s)
    if split == "all":
        for phrases in NOISE_PHRASES.values():
            for s in phrases:
                chars.update(s)
    for s in extra:
        chars.update(s)
    return ["<空>", "<未知>", "<始>", "<終>"] + sorted(chars)


def encode(sentence: str, vocab: list[str], max_len: int = 96) -> list[int]:
    idx = {ch: i for i, ch in enumerate(vocab)}
    ids = [2] + [idx.get(ch, 1) for ch in sentence][: max_len - 2] + [3]
    return ids + [0] * (max_len - len(ids))


def encode_with_codes(
    sentence: str,
    vocab: list[str] | dict[str, int],
    max_len: int = 96,
    pad_to: int | None = None,
) -> tuple[list[int], list[int], bool]:
    """`ids`（未知文字は 1）に加え、本文文字の Unicode コード `raw_codes`（特別記号は 0）と切り捨て有無を返す。"""
    idx = vocab if isinstance(vocab, dict) else {ch: i for i, ch in enumerate(vocab)}
    limit = max_len - 2
    truncated = len(sentence) > limit
    body = sentence[:limit]
    ids = [2] + [idx.get(ch, 1) for ch in body] + [3]
    codes = [0] + [ord(ch) for ch in body] + [0]
    if pad_to is not None:
        pad = max(0, pad_to - len(ids))
        ids = ids + [0] * pad
        codes = codes + [0] * pad
    return ids, codes, truncated


def encode_context_and_body(
    context: str,
    body: str,
    vocab: list[str] | dict[str, int],
    max_len: int = 512,
    pad_to: int | None = None,
) -> tuple[list[int], list[int], list[int], bool]:
    """`(context, body)` を符号化し、ターン境界 `seg_ids`（0=定義/文脈, 1=`<始>`/本文/`<終>`）も返す。"""
    idx = vocab if isinstance(vocab, dict) else {ch: i for i, ch in enumerate(vocab)}
    limit = max_len - 2
    truncated = (len(context) + len(body)) > limit
    body_c = body[:limit]
    ctx_keep = max(0, limit - len(body_c))
    ctx_c = context[-ctx_keep:] if (len(context) > ctx_keep and ctx_keep > 0) else (context if ctx_keep > 0 else "")

    ids = [2] + [idx.get(ch, 1) for ch in ctx_c] + [idx.get(ch, 1) for ch in body_c] + [3]
    codes = [0] + [ord(ch) for ch in ctx_c] + [ord(ch) for ch in body_c] + [0]
    seg_ids = [0] + [0] * len(ctx_c) + [1] * len(body_c) + [1]
    if pad_to is not None:
        pad = max(0, pad_to - len(ids))
        ids = ids + [0] * pad
        codes = codes + [0] * pad
        seg_ids = seg_ids + [0] * pad
    return ids, codes, seg_ids, truncated


# ---- 定義による新しい言葉の理解（Phase 3 手順 5） ----
DEF_TEMPLATE = "『{new}』は『{known}』と同じ意味です。"
FAKE_CHARS = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわ"


def rule_parts(rule_id: int, cond_index: int, act_index: int) -> tuple[str, str]:
    """ルールの条件句と行動句を、指定した言い回し（テンプレートの番号）で返す。"""
    spec = decode_known_rule(rule_id)
    ck, cp = _cond_key(spec)
    af, ap = spec["action_family"], spec["action_param"]
    c = COND_TEMPLATES[ck][cond_index]
    a = ACT_TEMPLATES[af][act_index]
    cw = c.format(_param_word(ck, cp)) if "{}" in c else c
    aw = a.format(_param_word(af, ap)) if "{}" in a else a
    return cw, aw


def heldout_with_definitions(rule_id: int, joiner: int = 0) -> tuple[str, str]:
    """評価専用の言い回し（学習で見ない単語を含む）の文と、その言い回しを学習用の言い回しで定義する文を返す。"""
    hc, ha = rule_parts(rule_id, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)
    kc, ka = rule_parts(rule_id, 0, 0)
    defs = DEF_TEMPLATE.format(new=hc, known=kc) + DEF_TEMPLATE.format(new=ha, known=ka)
    return defs, JOINERS[joiner].format(c=hc, a=ha)
