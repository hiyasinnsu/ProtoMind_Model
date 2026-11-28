"""Phase 8 (Task 8-4): Targeted Japanese Q&A dataset & question renderer (`env_graph/inquiry_language.py`).

Zero `rule_id`/`ep_meta` leakage:
- `render_clarifying_question` describes ONLY the synthesized probe board's observable features.
- `sample_qa_answer` produces compositional Japanese user answers for `AFFIRM`, `DENY`, and `UNCERTAIN`
  across disjoint `train` and `heldout` (OOD phrasing) splits whose character vocabulary is 100% covered
  by `build_qa_char_vocab()`.
"""

from __future__ import annotations

import numpy as np

from env_graph.concept_world import ATTR_CARD

ANS_AFFIRM = 0
ANS_DENY = 1
ANS_UNCERTAIN = 2
ANS_NAMES = ("AFFIRM", "DENY", "UNCERTAIN")

_AFFIRM_PRE = ("はい、", "ええ、", "その通りで、", "間違いなく", "確かに、", "")
_AFFIRM_CORE = (
    "この予測結果になります",
    "その変化が起きます",
    "提示された結果で正しいです",
    "一致します",
    "合っています",
    "その通りの盤面になります",
    "予測どおりに変化します",
    "その出力で合致しています",
)
_AFFIRM_SUF = ("。", "よ。", "ね。")
_AFFIRM_EXTRA = (
    "問題なく一致しています。",
    "想定通りの結果です。",
    "正確に合致しています。",
    "はい、正しい予測です。",
    "完全にその通りです。",
    "これで間違いありません。",
    "この予測で間違いありません。",
    "はい、それで間違いありません。",
    "提示の盤面が正解です。",
    "はい、それで合っています。",
)
_AFFIRM_HELDOUT = (
    "はい、提示された盤面の通りになります。",
    "ええ、正確にこの出力と一致しています。",
    "確かに、想定通りの変化結果になりますね。",
    "間違いなく提示の予測結果が正解です。",
    "問題なくその通りに合致していますよ。",
    "その変化で完全に正しいです。",
    "はい、この結果で間違いありません。",
    "ええ、その通りの出力で合っています。",
    "提示された変化結果と一致しますよ。",
    "確かにその盤面になりますね。",
)

_DENY_PRE = ("いいえ、", "いや、", "そうではなく、", "違います、", "誤りで、", "")
_DENY_CORE = (
    "この結果にはなりません",
    "予測と一致しません",
    "別の変化になります",
    "それは誤った予測です",
    "提示の盤面には変化しません",
    "合致しません",
    "正しくありません",
    "想定とは異なる出力です",
)
_DENY_SUF = ("。", "よ。", "ね。")
_DENY_EXTRA = (
    "いいえ、違います。",
    "その予測は外れています。",
    "全然合致していません。",
    "まったく違います。",
    "逆の規則で異なる結果です。",
    "偽の予測なので却下してください。",
    "いや、誤っています。",
    "その出力は正しくないですね。",
)
_DENY_HELDOUT = (
    "いいえ、提示された盤面には変化しません。",
    "いや、その予測とは異なる結果になります。",
    "そうではなく、別の出力に変化しますよ。",
    "違います、その変化は誤りです。",
    "提示の結果では正しくありませんね。",
    "まったく予測と一致していません。",
    "その規則だと合致しませんよ。",
    "いいえ、想定と外れています。",
    "誤った変化結果なので却下です。",
    "その出力は逆で誤っています。",
)

_UNC_PRE = ("すみません、", "うーん、", "正直なところ", "申し訳ないですが", "今のところ", "")
_UNC_CORE = (
    "分かりません",
    "判断できません",
    "どちらとも言えません",
    "不明です",
    "情報不足で確定できません",
    "見分けがつきません",
    "確信が持てません",
    "保留させてください",
)
_UNC_SUF = ("。", "ね。", "よ。")
_UNC_EXTRA = (
    "この盤面だけでは決められません。",
    "まだ曖昧で分かりません。",
    "判定不能なケースです。",
    "観測が足りず不確かです。",
    "情報不足のため確認できません。",
    "まだ見分けられないので保留です。",
)
_UNC_HELDOUT = (
    "すみません、これだけでは判断できません。",
    "うーん、まだ不確かで分かりませんね。",
    "情報不足のため確定できませんよ。",
    "正直なところこの盤面では保留ですね。",
    "観測が足りずどちらとも言えません。",
    "申し訳ないですがまだ決められませんね。",
    "今のところ判定不能で不明です。",
    "このケースは曖昧で決められません。",
    "まだ確信が持てませんね。",
    "観測不足なので分かりません。",
)


def _train_pool(label: int) -> list[str]:
    if label == ANS_AFFIRM:
        out = [f"{p}{c}{s}" for p in _AFFIRM_PRE for c in _AFFIRM_CORE for s in _AFFIRM_SUF]
        out.extend(_AFFIRM_EXTRA)
        return out
    if label == ANS_DENY:
        out = [f"{p}{c}{s}" for p in _DENY_PRE for c in _DENY_CORE for s in _DENY_SUF]
        out.extend(_DENY_EXTRA)
        return out
    if label == ANS_UNCERTAIN:
        out = [f"{p}{c}{s}" for p in _UNC_PRE for c in _UNC_CORE for s in _UNC_SUF]
        out.extend(_UNC_EXTRA)
        return out
    raise ValueError(f"Unknown label={label}")


def _heldout_pool(label: int) -> tuple[str, ...]:
    if label == ANS_AFFIRM:
        return _AFFIRM_HELDOUT
    if label == ANS_DENY:
        return _DENY_HELDOUT
    if label == ANS_UNCERTAIN:
        return _UNC_HELDOUT
    raise ValueError(f"Unknown label={label}")


def render_clarifying_question(nodes: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> str:
    """Render natural Japanese clarifying question strictly from observable probe board features."""
    m = np.asarray(mask, dtype=bool)
    n_act = int(m.sum())
    k_cnt = [int(((nodes[:, 0] == k) & m).sum()) for k in range(ATTR_CARD)]
    s_cnt = [int(((nodes[:, 1] == s) & m).sum()) for s in range(ATTR_CARD)]
    e_sub = edges[np.ix_(m, m)] if n_act > 0 else np.zeros((0, 0), dtype=np.int64)
    e_cnt = int((e_sub > 0).sum())
    return (
        f"確認質問：ノード数{n_act}、種類分布({k_cnt[0]},{k_cnt[1]},{k_cnt[2]},{k_cnt[3]})、"
        f"状態分布({s_cnt[0]},{s_cnt[1]},{s_cnt[2]},{s_cnt[3]})、辺数{e_cnt}の盤面は提示した予測結果になりますか？"
    )


def sample_qa_answer(rng: np.random.Generator, label: int, split: str = "train") -> str:
    """Sample a Japanese answer for `label` from disjoint `train` or `heldout` pools."""
    pool = _train_pool(label) if split == "train" else _heldout_pool(label)
    return str(pool[int(rng.integers(0, len(pool)))])


def all_qa_texts(split: str = "train") -> list[tuple[str, int]]:
    """Return all `(text, label)` pairs for inspection or OOD evaluation."""
    items: list[tuple[str, int]] = []
    for lbl in (ANS_AFFIRM, ANS_DENY, ANS_UNCERTAIN):
        pool = _train_pool(lbl) if split == "train" else _heldout_pool(lbl)
        for t in pool:
            items.append((t, lbl))
    return items


def build_qa_char_vocab() -> dict[str, int]:
    """Build character vocabulary strictly from `train` sentences + question template characters."""
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    chars: set[str] = set("確認質問：ノード数、種類分布(0123456789,)状態辺の盤面は提示した予測結果になりますか？")
    for lbl in (ANS_AFFIRM, ANS_DENY, ANS_UNCERTAIN):
        for s in _train_pool(lbl):
            chars.update(s)
    for ch in sorted(chars):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_qa_text(text: str, vocab: dict[str, int], max_len: int = 128) -> tuple[list[int], bool]:
    """Encode Japanese text into char IDs up to `max_len`, returning `(ids, truncated)`."""
    unk = vocab["<unk>"]
    truncated = len(text) > max_len
    ids = [vocab.get(ch, unk) for ch in text[:max_len]]
    return ids, truncated
