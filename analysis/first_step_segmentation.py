"""Measure segmentation and alternation for the first step (docs/evaluations/first_step_segmentation.md, fixed 2026-11-26;
expanded v2 conjugation list & dynamic branching metrics added 2026-11-27 before execution).

Boundaries are taken the same way for every baseline version: a boundary is placed before character i when the
uncertainty of predicting character i is higher than that of character i-1 (H(i) > H(i-1)); no threshold. Positions
touching punctuation / symbols are not counted on either side.

Run:  python analysis/first_step_segmentation.py --model runs/first_step/c0.3M
      python analysis/first_step_segmentation.py --baselines --chars 300000
      python analysis/first_step_segmentation.py --model runs/first_step/f24_dev_all --bwd runs/first_step/b24_dev_all --v2
      python analysis/first_step_segmentation.py --model runs/first_step/f24_dev_all --bwd runs/first_step/b24_dev_all --branching
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data_jpn_llm_g3"
OUTDIR = ROOT / "runs" / "first_step"
PUNCT = set("。、．，！？!?.,「」『』（）()…ー〜～・：:；;\"'“”‘’〈〉《》【】[]{}<>＜＞-─―　 \n")
SPACES = re.compile("[ 　]+")
NOSPACE_SOURCES = {"childes", "tinystories", "aozora_g1", "aozora_g2", "aozora_g3", "nucc"}
DS_SOURCES = {"synth_dialogue", "school_g1", "school_g2", "school_g3"}

# ---- the evaluation-only list of conjugations (§5.3). Never used for learning. ----
ADJ = [("あか", "赤"), ("あお", "青"), ("しろ", "白"), ("くろ", "黒"), ("おおき", "大き"), ("ちいさ", "小さ"), ("なが", "長"),
       ("みじか", "短"), ("はや", "早"), ("はや", "速"), ("おそ", "遅"), ("たか", "高"), ("ひく", "低"), ("あま", "甘"), ("から", "辛"),
       ("つよ", "強"), ("よわ", "弱"), ("ふる", "古"), ("ひろ", "広"), ("おも", "重"), ("かる", "軽"), ("あつ", "暑"), ("あつ", "熱"),
       ("さむ", "寒"), ("つめた", "冷た"), ("たのし", "楽し"), ("かなし", "悲し"), ("うれし", None), ("やさし", "優し"), ("こわ", "怖"),
       ("あたらし", "新し"), ("おいし", None)]
ADJ_ENDS = [("い", [0]), ("く", [0]), ("くない", [0, 1]), ("かった", [0, 2]), ("くて", [0, 1])]   # cut offsets inside the ending
VERB = [("と", "飛", "ぶ", "ば", "ん", "だ"), ("およ", "泳", "ぐ", "が", "い", "だ"), ("はし", "走", "る", "ら", "っ", "た"),
        ("うご", "動", "く", "か", "い", "た"), ("あそ", "遊", "ぶ", "ば", "ん", "だ"), ("よ", "読", "む", "ま", "ん", "だ"),
        ("の", "飲", "む", "ま", "ん", "だ"), ("か", "書", "く", "か", "い", "た"), ("い", "行", "く", "か", "っ", "た"),
        ("ある", "歩", "く", "か", "い", "た")]

EXTRA_ADJ = [
    ("あかる", "明る"), ("くら", "暗"), ("あたたか", "暖か"), ("すずし", "涼し"), ("やわらか", "柔らか"), ("かた", "固"),
    ("あぶな", "危な"), ("きたな", "汚"), ("うるさ", "煩"), ("ねむ", "眠"), ("いた", "痛"), ("かゆ", "痒"), ("くさ", "臭"),
    ("すっぱ", "酸っぱ"), ("にが", "苦"), ("しょっぱ", None), ("うま", None), ("まず", None), ("すご", None), ("かわい", None),
    ("つら", None), ("さびし", "寂し"), ("はずかし", "恥ずかし"), ("めずらし", "珍し"), ("すばらし", "素晴らし"), ("うらやまし", None),
    ("おもしろ", "面白"), ("いそがし", "忙し"), ("むずかし", "難し"), ("きびし", "厳し"),
    ("ちか", "近"), ("とお", "遠"), ("ふか", "深"), ("まる", "丸"), ("せま", "狭"), ("おお", "多"), ("わる", "悪"), ("ただし", "正し"),
    ("まぶし", "眩し"), ("くやし", "悔し"), ("なつかし", "懐し"), ("おとなし", None), ("はげし", "激し"),
    ("するど", "鋭"), ("ゆる", "緩"), ("きつ", None), ("せつな", "切な"), ("ひど", None), ("えら", "偉"), ("ほし", "欲し"), ("きいろ", "黄色"),
]
EXTRA_GODAN = [
    ("うた", "歌", "う", "わ", "っ", "た"), ("あら", "洗", "う", "わ", "っ", "た"),
    ("つか", "使", "う", "わ", "っ", "た"), ("もら", "貰", "う", "わ", "っ", "た"), ("ちが", "違", "う", "わ", "っ", "た"),
    ("しま", "仕舞", "う", "わ", "っ", "た"), ("ひろ", "拾", "う", "わ", "っ", "た"), ("おも", "思", "う", "わ", "っ", "た"),
    ("さわ", "触", "る", "ら", "っ", "た"), ("かえ", "帰", "る", "ら", "っ", "た"),
    ("はい", "入", "る", "ら", "っ", "た"), ("わか", "分", "る", "ら", "っ", "た"), ("つく", "作", "る", "ら", "っ", "た"),
    ("のぼ", "登", "る", "ら", "っ", "た"), ("おわ", "終", "る", "ら", "っ", "た"),
    ("はじま", "始ま", "る", "ら", "っ", "た"), ("とま", "止ま", "る", "ら", "っ", "た"), ("まわ", "回", "る", "ら", "っ", "た"),
    ("のこ", "残", "る", "ら", "っ", "た"), ("もど", "戻", "る", "ら", "っ", "た"),
    ("わた", "渡", "る", "ら", "っ", "た"), ("おこ", "怒", "る", "ら", "っ", "た"),
    ("たた", "叩", "く", "か", "い", "た"), ("とど", "届", "く", "か", "い", "た"),
    ("おどろ", "驚", "く", "か", "い", "た"), ("みが", "磨", "く", "か", "い", "た"),
    ("はな", "話", "す", "さ", "し", "た"), ("さが", "探", "す", "さ", "し", "た"), ("なお", "直", "す", "さ", "し", "た"),
    ("おと", "落", "す", "さ", "し", "た"), ("こわ", "壊", "す", "さ", "し", "た"),
    ("かく", "隠", "す", "さ", "し", "た"), ("だま", "黙", "す", "さ", "し", "た"),
    ("たの", "頼", "む", "ま", "ん", "だ"), ("しず", "沈", "む", "ま", "ん", "だ"),
    ("ころ", "転", "ぶ", "ば", "ん", "だ"), ("さけ", "叫", "ぶ", "ば", "ん", "だ"),
]
ICHIDAN = [
    ("たべ", "食べ"), ("おぼえ", "覚え"), ("わすれ", "忘れ"), ("あげ", "上げ"), ("あけ", "開け"), ("しめ", "閉め"),
    ("みつけ", "見つけ"), ("つけ", "付け"), ("かけ", "掛け"), ("とめ", "止め"), ("はじめ", "始め"), ("つづけ", "続け"),
    ("おしえ", "教え"), ("こたえ", "答え"), ("かんがえ", "考え"), ("しらべ", "調べ"), ("ならべ", "並べ"),
    ("たすけ", "助け"), ("まぜ", "混ぜ"), ("すて", "捨て"), ("なげ", "投げ"), ("にげ", "逃げ"), ("おき", "起き"),
    ("おり", "降り"), ("かり", "借り"), ("とじ", "閉じ"),
    ("いれ", "入れ"), ("かぞえ", "数え"), ("きこえ", "聞こえ"), ("みえ", "見え"), ("うまれ", "生まれ"), ("たおれ", "倒れ"),
    ("こわれ", "壊れ"), ("ぬれ", "濡れ"), ("はれ", "晴れ"), ("つかれ", "疲れ"), ("わかれ", "別れ"), ("よごれ", "汚れ"),
]
ICH_ENDS = [("る", [0]), ("ない", [0]), ("た", [0]), ("て", [0])]

UNSEEN_STEMS = [
    "ぴりん", "ぬるる", "かぽち", "ふみゃ", "ぺけろ", "しずる", "ちくわん", "るりぽ", "めめこ", "にゅるた",
    "こてつぼ", "きらぴか", "もふもふ", "ぞぴょん", "むにょら", "けろぷ", "とるぽん", "ぬめろ", "びるぱ", "もきゅら",
]


def lemma_forms(extended: bool = False) -> list[dict]:
    """Each form: lemma key, spelling kind, stem, ending, gold cuts (offsets from the start of the form)."""
    out = []
    for kana, kanji in ADJ:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if not stem:
                continue
            for end, cuts in ADJ_ENDS:
                out.append({"lemma": stem, "kind": kind, "stem": stem, "form": stem + end,
                            "cuts": [len(stem) + c for c in cuts], "tier": "v1"})
    for kana, kanji, dict_end, neg, te1, te2 in VERB:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if kind == "ひらがな" and len(stem) == 1:
                continue   # one-kana stems hide inside other words; only the kanji stem is counted
            for end, cuts in ((dict_end, [0]), (neg + "ない", [0, 1]), (te1 + te2, [0, 1])):
                out.append({"lemma": stem, "kind": kind, "stem": stem, "form": stem + end,
                            "cuts": [len(stem) + c for c in cuts], "tier": "v1"})
    if not extended:
        for item in out:
            item.pop("tier", None)
        return out

    seen = {(x["lemma"], x["kind"], x["form"]) for x in out}

    def add(stem: str, kind: str, end: str, cuts: list[int]) -> None:
        form = stem + end
        key = (stem, kind, form)
        if key not in seen:
            seen.add(key)
            out.append({"lemma": stem, "kind": kind, "stem": stem, "form": form,
                        "cuts": [len(stem) + c for c in cuts], "tier": "ext"})

    for kana, kanji in EXTRA_ADJ:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if stem:
                for end, cuts in ADJ_ENDS:
                    add(stem, kind, end, cuts)
    for kana, kanji, dict_end, neg, te1, te2 in EXTRA_GODAN:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if stem and not (kind == "ひらがな" and len(stem) == 1):
                for end, cuts in ((dict_end, [0]), (neg + "ない", [0, 1]), (te1 + te2, [0, 1])):
                    add(stem, kind, end, cuts)
    for kana, kanji in ICHIDAN:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if stem and not (kind == "ひらがな" and len(stem) == 1):
                for end, cuts in ICH_ENDS:
                    add(stem, kind, end, cuts)
    return out


def char_type(c: str) -> str:
    o = ord(c)
    if 0x3040 <= o <= 0x309F:
        return "h"
    if 0x30A0 <= o <= 0x30FF:
        return "k"
    if 0x4E00 <= o <= 0x9FFF or c in "々〆":
        return "c"
    return "o"


def countable(text: str, i: int) -> bool:
    """Is the position before character i counted? Not at the ends, not touching punctuation / symbols."""
    return 0 < i < len(text) and text[i - 1] not in PUNCT and text[i] not in PUNCT


def boundaries_from_entropy(H: list[float]) -> set[int]:
    return {i for i in range(2, len(H)) if not math.isnan(H[i]) and not math.isnan(H[i - 1]) and H[i] > H[i - 1]}


# ---- evaluation sets (built once, fixed) ----
def build_sets(extended: bool = False) -> dict:
    path = OUTDIR / ("eval_sets_v2.json" if extended else "eval_sets.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in open(DATA / "heldout.jsonl", encoding="utf-8")]
    bad = re.compile(r"\[|\]|&|\+|@|www|xxx|yyy")
    cand = [r for r in rows if r["source"] == "childes" and r["role"] == "大人" and r["text_transcribed"].count(" ") >= 2
            and re.search(r"[ぁ-んァ-ヶ一-龯]", r["text"]) and not bad.search(r["text_transcribed"])]
    random.Random(0).shuffle(cand)

    def with_gold(spaced: str) -> dict:
        text, gold = "", []
        for piece in SPACES.split(spaced.strip()):
            if text:
                gold.append(len(text))
            text += piece
        return {"text": text, "gold": [g for g in gold if countable(text, g)]}

    set_a = [with_gold(r["text_transcribed"]) for r in cand[:3000]]
    set_b = [with_gold(r["text"]) for r in rows if r["source"] in DS_SOURCES and SPACES.search(r["text"])]
    forms = lemma_forms(extended=extended)
    pool = [r["text"] for r in rows if r["source"] in NOSPACE_SOURCES and r["role"] in ("大人", "本文")]
    occ = []
    for li, t in enumerate(pool):
        for fi, f in enumerate(forms):
            start = t.find(f["form"])
            while start != -1:
                occ.append({"line": li, "form": fi, "at": start})
                start = t.find(f["form"], start + 1)
    # a shorter form inside a longer one at the same place (あかく inside あかくない) is counted once, as the longer form
    best = {}
    for o in occ:
        k = (o["line"], o["at"], forms[o["form"]]["lemma"])
        if k not in best or len(forms[o["form"]]["form"]) > len(forms[best[k]["form"]]["form"]):
            best[k] = o
    occ = sorted(best.values(), key=lambda o: (o["line"], o["at"]))
    lines_used = sorted({o["line"] for o in occ})
    remap = {li: j for j, li in enumerate(lines_used)}
    sets = {"A": set_a, "B": set_b, "forms": forms, "conj_lines": [pool[li] for li in lines_used],
            "conj_occ": [{**o, "line": remap[o["line"]]} for o in occ]}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sets, ensure_ascii=False), encoding="utf-8")
    return sets


# ---- scoring ----
def prf(items: list[dict], cut_fn) -> dict:
    tp = fp = fn = 0
    for it in items:
        pred = {i for i in cut_fn(it["text"]) if countable(it["text"], i)}
        gold = set(it["gold"])
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(1e-9, p + r), 4)}


def _agg_conj(occ_list: list[dict], forms: list[dict], lines: list[str], cuts_of_line: dict[int, set[int]],
              cut_fn, *, track_endings: bool = True) -> tuple[dict, dict]:
    stats = defaultdict(lambda: [0, 0, 0, 0])          # kind -> gold hit, gold total, stem-inside cut, stem-inside total
    ending_hit = defaultdict(lambda: [0, 0])          # "く|ない" style junction -> hit, total
    per = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))   # lemma(kind) -> form -> [n, stem cut, inside cut]
    for o in occ_list:
        f, t = forms[o["form"]], lines[o["line"]]
        if o["line"] not in cuts_of_line:
            cuts_of_line[o["line"]] = cut_fn(t)
        cuts = cuts_of_line[o["line"]]
        at, stem = o["at"], f["stem"]
        s = stats[f["kind"]]
        for c in f["cuts"]:
            p = at + c
            s[1] += 1
            s[0] += p in cuts
            if track_endings and c > len(stem):
                j = f["form"][c - 1] + "|" + f["form"][c:c + 2]
                ending_hit[j][0] += p in cuts
                ending_hit[j][1] += 1
        inside = [at + k for k in range(1, len(stem))]
        s[3] += len(inside)
        s[2] += sum(p in cuts for p in inside)
        e = per[(f["lemma"], f["kind"])][f["form"]]
        e[0] += 1
        e[1] += (at + len(stem)) in cuts
        e[2] += any(p in cuts for p in inside)
    out = {}
    for kind in ("ひらがな", "漢字"):
        s = stats[kind]
        lem = [(k, fs) for k, fs in per.items() if k[1] == kind and len(fs) >= 2]
        shared = 0
        for _, fs in lem:
            good = [f for f, (n, sc, ic) in fs.items() if sc * 2 > n and ic * 2 <= n]
            shared += len(good) >= 2
        out[kind] = {"M1": round(s[0] / max(1, s[1]), 4), "M1x": round(s[2] / max(1, s[3]), 4), "gold": s[1],
                     "M2": round(shared / max(1, len(lem)), 4), "lemmas_2forms": len(lem)}
    return out, ending_hit


def conj_scores(sets: dict, cut_fn) -> dict:
    forms, lines = sets["forms"], sets["conj_lines"]
    cuts_of_line: dict[int, set[int]] = {}
    out, ending_hit = _agg_conj(sets["conj_occ"], forms, lines, cuts_of_line, cut_fn, track_endings=True)
    if any(f.get("tier") == "ext" for f in forms):
        v1_occ = [o for o in sets["conj_occ"] if forms[o["form"]].get("tier") == "v1"]
        v1_res, _ = _agg_conj(v1_occ, forms, lines, cuts_of_line, cut_fn, track_endings=False)
        out["ひらがな_v1"] = v1_res["ひらがな"]
        out["漢字_v1"] = v1_res["漢字"]
    out["endings"] = {j: round(h / n, 3) for j, (h, n) in sorted(ending_hit.items(), key=lambda t: -t[1][1]) if n >= 20}
    return out


def eval_unseen_branching(tree, ent_fn, baseline_cut_fn=None) -> dict:
    """Measure cuts and dynamic immutable-ID sprouting on 20 evaluation-only coined stems (§5.4)."""
    samples = []
    for idx, stem in enumerate(UNSEEN_STEMS):
        if idx % 3 == 0:
            end_spec = [("い", [0]), ("くない", [0, 1]), ("かった", [0, 2])]
        elif idx % 3 == 1:
            end_spec = [("ぶ", [0]), ("ばない", [0, 1]), ("んだ", [0, 1])]
        else:
            end_spec = [("る", [0]), ("ない", [0]), ("た", [0])]
        for end, rel_cuts in end_spec:
            prefix = "きょうは"
            text = prefix + stem + end + "よ。"
            at = len(prefix)
            gold = {at + len(stem) + c for c in rel_cuts}
            inside = [at + k for k in range(1, len(stem))]
            samples.append((stem, text, gold, inside))

    def measure(cut_getter) -> dict:
        g_hit = g_tot = in_hit = in_tot = 0
        for _, text, gold, inside in samples:
            c = cut_getter(text)
            g_hit += sum(p in c for p in gold)
            g_tot += len(gold)
            in_hit += sum(p in c for p in inside)
            in_tot += len(inside)
        return {"recall": round(g_hit / max(1, g_tot), 4), "stem_inside": round(in_hit / max(1, in_tot), 4), "gold": g_tot}

    res: dict = {}
    if baseline_cut_fn is not None:
        res["sum_baseline"] = measure(baseline_cut_fn)

    if tree is not None:
        before_ids = dict(tree.unit_to_id)
        sprouted_stems: set[str] = set()
        g_hit = g_tot = in_hit = in_tot = 0
        for stem, text, gold, inside in samples:
            hf, hb = ent_fn(text)
            _, cuts, sp = tree.observe_unseen_and_segment(text, hf, hb)
            for u, _ in sp:
                if u == stem:
                    sprouted_stems.add(stem)
            g_hit += sum(p in cuts for p in gold)
            g_tot += len(gold)
            in_hit += sum(p in cuts for p in inside)
            in_tot += len(inside)
        immutable_ok = all(tree.unit_to_id[u] == uid for u, uid in before_ids.items())
        res["branching"] = {
            "recall": round(g_hit / max(1, g_tot), 4),
            "stem_inside": round(in_hit / max(1, in_tot), 4),
            "gold": g_tot,
            "sprout_rate": round(len(sprouted_stems) / len(UNSEEN_STEMS), 4),
            "sprouted_stems": len(sprouted_stems),
            "immutable_ids": immutable_ok,
        }
    return res


def evaluate(sets: dict, cut_fn) -> dict:
    return {"A": prf(sets["A"], cut_fn), "B": prf(sets["B"], cut_fn), "conj": conj_scores(sets, cut_fn)}


# ---- versions ----
def model_cut_fn(model_dir: Path):
    import torch
    from models.char_lm import CharLM, CharVocab
    itos = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab = CharVocab(itos)
    vocab.itos, vocab.stoi = itos, {c: i for i, c in enumerate(itos)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = CharLM(len(vocab)).to(dev)
    m.load_state_dict(torch.load(model_dir / "model.pt", map_location=dev))
    m.eval()
    rate = [0, 0]

    def cut(text: str) -> set[int]:
        b = boundaries_from_entropy(m.entropies(vocab.encode("\n" + text), dev))
        b = {i - 1 for i in b if i >= 2}          # shift back: index 0 of the fed sequence is the line separator
        rate[0] += len(b)
        rate[1] += max(1, len(text) - 1)
        return b
    return cut, rate


RULES = ("sum", "fwd", "bwd", "or", "and", "peak")   # "sum": main rule of §4.1; "peak": §4.4 (both fixed before their results)


def cuts_from_two(Hf: list[float], Hb: list[float], rule: str) -> set[int]:
    """Hf[k]: uncertainty of character k from the characters before it. Hb[k]: from the characters after it.
    Before i, the forward rise is Hf[i] - Hf[i-1] (a new piece begins: what comes is hard to guess), and the backward rise
    is Hb[i-1] - Hb[i] (seen from the right, what comes before i is hard to guess: the left piece ends here)."""
    out = set()
    if rule == "peak":
        n = len(Hf)
        g = [float("nan")] + [Hf[i] + Hb[i - 1] for i in range(1, n)]   # g[i]: uncertainty on both sides of the gap before i
        for i in range(1, n):
            left = g[i - 1] if i - 1 >= 1 else -math.inf
            right = g[i + 1] if i + 1 < n else -math.inf
            if not math.isnan(g[i]) and not (g[i] <= left) and not (g[i] < right):
                out.add(i)
        return out
    for i in range(1, len(Hf)):
        f, b = Hf[i] - Hf[i - 1], Hb[i - 1] - Hb[i]
        if math.isnan(f) or math.isnan(b):
            continue
        ok = {"sum": f + b > 0, "fwd": f > 0, "bwd": b > 0, "or": f > 0 or b > 0, "and": f > 0 and b > 0}[rule]
        if ok:
            out.add(i)
    return out


def two_way_cut_fns(fwd_dir: Path, bwd_dir: Path, *, cache_ent: bool = True) -> tuple[dict, dict]:
    import torch
    from models.char_lm import CharLM, CharVocab
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(d: Path):
        itos = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        v = CharVocab(itos)
        v.itos, v.stoi = itos, {c: i for i, c in enumerate(itos)}
        m = CharLM(len(v)).to(dev)
        m.load_state_dict(torch.load(d / "model.pt", map_location=dev))
        m.eval()
        return m, v
    mf, vf = load(fwd_dir)
    mb, vb = load(bwd_dir)
    cache: dict[str, tuple] = {}

    def ent(t: str) -> tuple:
        if t not in cache:
            n = len(t)
            hf = mf.entropies(vf.encode("\n" + t), dev)[1:]
            hbr = mb.entropies(vb.encode("\n" + t[::-1]), dev)[1:]
            val = (hf, [hbr[n - 1 - k] for k in range(n)])
            if cache_ent:
                cache[t] = val
            return val
        return cache[t]
    rates = {r: [0, 0] for r in RULES}

    def make(rule: str):
        def cut(t: str) -> set[int]:
            hf, hb = ent(t)
            c = cuts_from_two(hf, hb, rule)
            rates[rule][0] += len(c)
            rates[rule][1] += max(1, len(t) - 1)
            return c
        return cut
    fns = {r: make(r) for r in RULES}

    def score(t: str) -> list[float]:
        """s[i] = forward rise + backward rise before i (nats); 0 where undefined."""
        hf, hb = ent(t)
        out = [0.0] * len(t)
        for i in range(1, len(t)):
            v = (hf[i] - hf[i - 1]) + (hb[i - 1] - hb[i])
            out[i] = 0.0 if math.isnan(v) else v
        return out
    fns["score"] = score
    fns["ent"] = ent
    fns["_models"] = (mf, vf, mb, vb, dev, cache)
    return fns, rates


def count_entropies(chars: int):
    """Counting version in both directions: uncertainty of a character after the previous 2 characters, and before the
    next 2 characters, counted on the same learning text."""
    from train_char_lm import pool_lines, take
    text = "\n" + "\n".join(take(pool_lines(DATA / "corpus.jsonl", seed=20261126, sources="nospace"), chars)) + "\n"   # same text as the runs up to 2026-11-27

    def table(s: str) -> dict:
        c3 = Counter(s[i - 2:i + 1] for i in range(2, len(s)))
        n2, nl = Counter(), defaultdict(float)
        for k, n in c3.items():
            n2[k[:2]] += n
            nl[k[:2]] += n * math.log(n)
        return {k: math.log(n) - nl[k] / n for k, n in n2.items()}
    Tf, Tb = table(text), table(text[::-1])
    nan = float("nan")

    def ent(t: str) -> tuple:
        s, r = "\n" + t + "\n", ("\n" + t + "\n")[::-1]
        n = len(t)
        hf = [Tf.get(s[k - 1:k + 1], nan) if k >= 1 else nan for k in range(n)]          # context: 2 characters before t[k]
        hb = [Tb.get(r[n - k - 2:n - k], nan) if k <= n - 2 else nan for k in range(n)]   # 2 characters after t[k] (t[k] is r[n-k])
        return hf, hb
    return ent


def count_cut_fn(chars: int, rule: str = "fwd", ent=None):
    ent = ent or count_entropies(chars)

    def cut(t: str) -> set[int]:
        hf, hb = ent(t)
        if rule == "fwd":
            return {i for i in range(2, len(t)) if not math.isnan(hf[i]) and not math.isnan(hf[i - 1]) and hf[i] > hf[i - 1]}
        return cuts_from_two(hf, hb, rule)
    return cut


def type_cut(t: str) -> set[int]:
    return {i for i in range(1, len(t)) if char_type(t[i]) != char_type(t[i - 1])}


def random_cut_fn(rate: float):
    import zlib

    def cut(t: str) -> set[int]:
        rng = random.Random(zlib.crc32(t.encode("utf-8")))   # fixed per text (was hash(t), which changes per process)
        return {i for i in range(1, len(t)) if rng.random() < rate}
    return cut


def _balanced_clean_stream(total_chars: int, seed: int = 20261127) -> list[str]:
    """Sample lines evenly across all cleaned developmental stages from corpus.jsonl (roles 大人 / 本文)."""
    rng = random.Random(seed)
    by_stage: dict[str, list[str]] = defaultdict(list)
    with open(DATA / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["role"] in ("大人", "本文") and r["text"]:
                by_stage[r["stage"]].append(r["text"])
    stages = sorted(by_stage)
    per_stage = max(1, total_chars // max(1, len(stages)))
    out: list[str] = []
    for st in stages:
        lines = by_stage[st]
        rng.shuffle(lines)
        n = 0
        for t in lines:
            out.append(t)
            n += len(t) + 1
            if n >= per_stage:
                break
    return out


def _warm_cache_for_sets(sets: dict, mf, vf, mb, vb, dev, cache: dict) -> None:
    """Pre-fill entropy cache using fast batched GPU passes so full v2 evaluation runs in seconds."""
    from models.branching_units import two_way_batch_entropies
    texts = list({it["text"] for it in sets["A"]} | {it["text"] for it in sets["B"]} | set(sets["conj_lines"]))
    missing = [t for t in texts if t not in cache]
    for b0 in range(0, len(missing), 512):
        sub = missing[b0:b0 + 512]
        hf_l, hb_l = two_way_batch_entropies(sub, mf, vf, mb, vb, dev, batch_size=64)
        for t, hf, hb in zip(sub, hf_l, hb_l):
            cache[t] = (hf, hb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--chars", type=int, default=0, help="learning text for the counting version")
    ap.add_argument("--bwd", default="", help="with --model: the backward model; measures every rule of RULES")
    ap.add_argument("--out", default="", help="with --bwd: result file")
    ap.add_argument("--v2", action="store_true", help="use expanded eval_sets_v2.json (150+ lemmas + legacy v1)")
    ap.add_argument("--branching", action="store_true", help="induce & evaluate GrowingUnitTree on corpus stream")
    ap.add_argument("--stream-chars", type=int, default=500000, help="training stream characters for --branching")
    ap.add_argument("--units", type=int, default=0, help="legacy unit_lexicon benchmark")
    ap.add_argument("--with-scores", action="store_true")
    args = ap.parse_args()

    use_v2 = args.v2 or args.branching
    sets = build_sets(extended=use_v2)
    print("評価の数: A", len(sets["A"]), "B", len(sets["B"]), "活用の出現", len(sets["conj_occ"]), flush=True)

    if args.model and args.bwd and args.branching:
        from models.branching_units import GrowingUnitTree
        t0 = time.time()
        fns, _ = two_way_cut_fns(ROOT / args.model, ROOT / args.bwd)
        mf, vf, mb, vb, dev, cache = fns["_models"]
        stream = _balanced_clean_stream(args.stream_chars)
        tree = GrowingUnitTree()
        n_obs = tree.observe_stream(stream, mf, vf, mb, vb, dev, chunk_size=512, batch_size=64)
        p_stats = tree.verify_paradigms(mf, vf, mb, vb, dev, min_stems=5, min_shared_stems=3,
                                        min_jaccard=0.08, min_sub_gain=0.25, mutual_top_k=5)
        tree_path = OUTDIR / f"branching_tree_{Path(args.model).name}.json"
        tree.save(tree_path)

        _warm_cache_for_sets(sets, mf, vf, mb, vb, dev, cache)
        br_rate = [0, 0]

        def br_cut(t: str) -> set[int]:
            hf, hb = fns["ent"](t)
            c = tree.cuts(t, hf, hb)
            br_rate[0] += len(c)
            br_rate[1] += max(1, len(t) - 1)
            return c

        br_eval = evaluate(sets, br_cut)
        br_eval["cut_rate"] = round(br_rate[0] / max(1, br_rate[1]), 4)
        ambig_ex = "ここではきものをぬいでください"
        ahf, ahb = fns["ent"](ambig_ex)
        top3 = [{"score": sc, "pieces": ps, "cuts": sorted(cs)} for sc, ps, cs in tree.segment_candidates(ambig_ex, ahf, ahb, top_k=3)]
        unseen = eval_unseen_branching(tree, fns["ent"], baseline_cut_fn=fns["sum"])

        res = {
            "fwd_model": args.model,
            "bwd_model": args.bwd,
            "stream_chars": args.stream_chars,
            "stream_lines": n_obs,
            "sec": round(time.time() - t0, 1),
            "tree_stats": p_stats,
            "top_clusters": [c[:12] for c in tree.paradigm_clusters[:12]],
            "top_phi_right": sorted(((k, round(v, 3), len(tree.left_of[k])) for k, v in tree.phi_right.items()),
                                    key=lambda x: (-x[1], x[0]))[:30],
            "branching": br_eval,
            "unseen_branching": unseen,
            "ambiguous_top3_example": {"text": ambig_ex, "candidates": top3},
        }
        out = ROOT / (args.out or f"runs/first_step/branching_{Path(args.model).name}.json")
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k not in ("top_phi_right",)}, ensure_ascii=False, indent=1))
        return

    if args.model and args.bwd and args.units:
        from models.unit_lexicon import UnitLexicon
        from train_char_lm import CACHE, take
        fns, _ = two_way_cut_fns(ROOT / args.model, ROOT / args.bwd)
        lines = take((CACHE / "pool_lines.txt").read_text(encoding="utf-8").split("\n"), args.units)
        fine = [fns["or"](t) for t in lines]
        main_c = [fns["sum"](t) for t in lines]
        lex = UnitLexicon()
        sc = [fns["score"](t) for t in lines] if args.with_scores else None
        lex.induce(lines, fine, main_c, scores=sc)
        cut = (lambda t: lex.cuts(t, fns["score"](t))) if args.with_scores else lex.cuts
        res = {"fwd_model": args.model, "bwd_model": args.bwd, "learn_chars": args.units, "with_scores": args.with_scores,
               "history": lex.history, "units": evaluate(sets, cut)}
        top = sorted(lex.logp.items(), key=lambda t: -t[1])
        res["top_units"] = [u for u, _ in top[:300]]
        out = ROOT / (args.out or f"runs/first_step/units_{Path(args.model).name}.json")
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "top_units"}, ensure_ascii=False))
        return

    if args.model and args.bwd:
        fns, rates = two_way_cut_fns(ROOT / args.model, ROOT / args.bwd)
        mf, vf, mb, vb, dev, cache = fns["_models"]
        _warm_cache_for_sets(sets, mf, vf, mb, vb, dev, cache)
        res = {"fwd_model": args.model, "bwd_model": args.bwd}
        for r in RULES:
            res[r] = evaluate(sets, fns[r])
            res[r]["cut_rate"] = round(rates[r][0] / max(1, rates[r][1]), 4)
            print(r, json.dumps({k: res[r][k] for k in ("A", "B")}, ensure_ascii=False), flush=True)
        out = ROOT / (args.out or f"runs/first_step/two_{Path(args.model).name}_{Path(args.bwd).name}.json")
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return

    if args.model:
        d = ROOT / args.model
        cut, rate = model_cut_fn(d)
        res = evaluate(sets, cut)
        res["cut_rate"] = round(rate[0] / max(1, rate[1]), 4)
        (d / "eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False))

    if args.baselines:
        res = {"type_change": evaluate(sets, type_cut)}
        mrate = json.loads((OUTDIR / "c_all" / "eval.json").read_text(encoding="utf-8"))["cut_rate"] if (OUTDIR / "c_all" / "eval.json").exists() else 0.35
        res["random"] = {**evaluate(sets, random_cut_fn(mrate)), "rate": mrate}
        if args.chars:
            ent = count_entropies(args.chars)
            res[f"count_{args.chars}"] = evaluate(sets, count_cut_fn(args.chars, "fwd", ent))
            res[f"count2_sum_{args.chars}"] = evaluate(sets, count_cut_fn(args.chars, "sum", ent))
        p = OUTDIR / f"baselines{'_' + str(args.chars) if args.chars else ''}.json"
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
