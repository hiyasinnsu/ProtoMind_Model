"""Measure segmentation and alternation for the first step (docs/evaluations/first_step_segmentation.md, fixed 2026-11-26).

Boundaries are taken the same way for every version: a boundary is placed before character i when the uncertainty of
predicting character i is higher than that of character i-1 (H(i) > H(i-1)); no threshold. Positions touching
punctuation / symbols are not counted on either side.

Versions: a trained character LM (runs/first_step/<name>/), and the comparisons: character-type change, random at the
model's rate, and counting (entropy of the next character after the previous 2 characters, from the same learning text).

Run:  python analysis/first_step_segmentation.py --model runs/first_step/c0.3M
      python analysis/first_step_segmentation.py --baselines --chars 300000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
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


def lemma_forms() -> list[dict]:
    """Each form: lemma key, spelling kind, stem, ending, gold cuts (offsets from the start of the form)."""
    out = []
    for kana, kanji in ADJ:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if not stem:
                continue
            for end, cuts in ADJ_ENDS:
                out.append({"lemma": stem, "kind": kind, "stem": stem, "form": stem + end, "cuts": [len(stem) + c for c in cuts]})
    for kana, kanji, dict_end, neg, te1, te2 in VERB:
        for stem, kind in ((kana, "ひらがな"), (kanji, "漢字")):
            if kind == "ひらがな" and len(stem) == 1:
                continue   # one-kana stems hide inside other words; only the kanji stem is counted
            for end, cuts in ((dict_end, [0]), (neg + "ない", [0, 1]), (te1 + te2, [0, 1])):
                out.append({"lemma": stem, "kind": kind, "stem": stem, "form": stem + end, "cuts": [len(stem) + c for c in cuts]})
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
def build_sets() -> dict:
    path = OUTDIR / "eval_sets.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in open(DATA / "heldout.jsonl", encoding="utf-8")]
    bad = re.compile(r"\[|\]|&|\+|@|www|xxx|yyy")
    cand = [r for r in rows if r["source"] == "childes" and r["role"] == "大人" and r["text_transcribed"].count(" ") >= 2
            and re.search(r"[ぁ-んァ-ヶ一-龯]", r["text"]) and not bad.search(r["text_transcribed"])]
    random.Random(0).shuffle(cand)

    def with_gold(spaced: str) -> dict:
        text, gold, k = "", [], 0
        for piece in SPACES.split(spaced.strip()):
            if text:
                gold.append(len(text))
            text += piece
        return {"text": text, "gold": [g for g in gold if countable(text, g)]}

    set_a = [with_gold(r["text_transcribed"]) for r in cand[:3000]]
    set_b = [with_gold(r["text"]) for r in rows if r["source"] in DS_SOURCES and SPACES.search(r["text"])]
    forms = lemma_forms()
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


def conj_scores(sets: dict, cut_fn) -> dict:
    forms, lines = sets["forms"], sets["conj_lines"]
    cuts_of_line = {}
    stats = defaultdict(lambda: [0, 0, 0, 0])          # kind -> gold hit, gold total, stem-inside cut, stem-inside total
    ending_hit = defaultdict(lambda: [0, 0])          # "く|ない" style junction -> hit, total
    per = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))   # lemma(kind) -> form -> [n, stem cut, inside cut]
    for o in sets["conj_occ"]:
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
            if c > len(stem):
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
    out["endings"] = {j: round(h / n, 3) for j, (h, n) in sorted(ending_hit.items(), key=lambda t: -t[1][1]) if n >= 20}
    return out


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


def count_cut_fn(chars: int):
    from train_char_lm import pool_lines, take
    text = "\n" + "\n".join(take(pool_lines(DATA / "corpus.jsonl", seed=20261126), chars)) + "\n"
    c3, c2 = Counter(), Counter()
    for i in range(2, len(text)):
        c3[text[i - 2:i + 1]] += 1
    nlogn = defaultdict(float)
    for k, n in c3.items():
        c2[k[:2]] += n
        nlogn[k[:2]] += n * math.log(n)
    H2 = {k: math.log(n) - nlogn[k] / n for k, n in c2.items()}

    def cut(t: str) -> set[int]:
        s = "\n" + t
        H = [float("nan"), float("nan")] + [H2.get(s[i - 2:i], float("nan")) for i in range(2, len(s))]
        return {i - 1 for i in boundaries_from_entropy(H) if i >= 2}
    return cut


def type_cut(t: str) -> set[int]:
    return {i for i in range(1, len(t)) if char_type(t[i]) != char_type(t[i - 1])}


def random_cut_fn(rate: float):
    def cut(t: str) -> set[int]:
        rng = random.Random(hash(t) & 0xFFFFFFFF)
        return {i for i in range(1, len(t)) if rng.random() < rate}
    return cut


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--chars", type=int, default=0, help="learning text for the counting version")
    args = ap.parse_args()
    sets = build_sets()
    print("評価の数: A", len(sets["A"]), "B", len(sets["B"]), "活用の出現", len(sets["conj_occ"]), flush=True)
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
            res[f"count_{args.chars}"] = evaluate(sets, count_cut_fn(args.chars))
        p = OUTDIR / f"baselines{'_' + str(args.chars) if args.chars else ''}.json"
        p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
