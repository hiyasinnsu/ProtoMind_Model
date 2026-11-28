"""Text-only negation benchmark generator (`baby_mind/build_negation_data.py`).

Created 2026-11-26 BEFORE the text-only opposition learner was written (benchmark-first).
The baby core never reads this file; only the evaluation does.

Hidden world (generator-side knowledge, disclosed as "正解情報"):
- subjects x properties boolean truth table (random, seed fixed)
- adjective properties take endings {いよ, いね} / negative {くないよ, くないね}
- noun properties take endings {だよ, だね} / negative {じゃないよ, じゃないね}
- verb properties (test-only, unseen paradigm) take {よ} / negative {ないよ} with stem change

Splits (vocabulary-disjoint subjects):
- dev_train / dev_test : threshold tuning only
- train                : text-only teaching utterances (consistent with the hidden truth)
- test                 : contradiction / non-contradiction pairs on UNSEEN subjects
Output: data_phase12_negation/{dev,train_test}.json + manifest.sha256
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data_phase12_negation"

ADJ_TRAIN = ["あか", "あお", "しろ", "くろ", "あま", "すっぱ", "にが", "まる", "なが", "かた", "おも", "かる"]
ADJ_UNSEEN = ["つめた", "あつ", "やわらか", "ちいさ", "おおき", "から"]
NOUN_TRAIN = ["くだもの", "のりもの", "どうぶつ", "みどり", "きいろ"]
NOUN_UNSEEN = ["おもちゃ", "たべもの", "むらさき"]
# verb paradigm never appears in training (affirmative, negative)
VERB_UNSEEN = [("うごくよ", "うごかないよ"), ("とぶよ", "とばないよ"), ("およぐよ", "およがないよ"),
               ("はしるよ", "はしらないよ"), ("なくよ", "なかないよ")]

SUBJ_TRAIN = ["りんご", "ばなな", "いちご", "みかん", "ぶどう", "なし", "もも", "すいか", "くるま", "でんしゃ",
              "ばす", "いぬ", "ねこ", "さかな", "とり", "こっぷ", "はさみ", "ぼうし", "くつ", "いす"]
SUBJ_TEST = ["めろん", "れもん", "かき", "きうい", "とまと", "にんじん", "たまねぎ", "ひこうき", "ふね", "じてんしゃ",
             "うし", "うま", "ぶた", "かえる", "くま", "さら", "なべ", "ほん", "つくえ", "かさ"]
SUBJ_DEV = ["ぱん", "けーき", "あめ", "ぷりん", "とけい", "かばん", "まど", "どあ", "ぞう", "きりん", "さる", "はち"]
SUBJ_DEV_TEST = ["くっきー", "せんべい", "らっぱ", "たいこ", "ぺんぎん", "らいおん", "ろけっと", "よっと"]

ENDINGS = {
    "adj": ({"pos": ["いよ", "いね"], "neg": ["くないよ", "くないね"]}),
    "noun": ({"pos": ["だよ", "だね"], "neg": ["じゃないよ", "じゃないね"]}),
}


def _utt(subj: str, prop: str, kind: str, pol: int, rng: random.Random, ending: str | None = None) -> dict:
    end = ending or rng.choice(ENDINGS[kind]["pos" if pol > 0 else "neg"])
    return {
        "text": f"{subj}は{prop}{end}",
        "tokens": [subj, "は", prop, end],
        "subject": subj, "prop": prop, "kind": kind, "polarity": pol, "ending": end,
    }


def _truth(subjects: list[str], props: list[tuple[str, str]], rng: random.Random) -> dict:
    return {s: {p: rng.random() < 0.4 for p, _ in props} for s in subjects}


def _teaching(subjects: list[str], props: list[tuple[str, str]], truth: dict, n: int, rng: random.Random) -> list[dict]:
    out = []
    for _ in range(n):
        s = rng.choice(subjects)
        p, k = rng.choice(props)
        out.append(_utt(s, p, k, 1 if truth[s][p] else -1, rng))
    return out


def _pairs(subjects: list[str], props_seen: list[tuple[str, str]], props_unseen: list[tuple[str, str]],
           n_per: int, rng: random.Random, with_verbs: bool) -> list[dict]:
    cases = []

    def add(kind_name: str, a: dict, b: dict, gt: bool) -> None:
        cases.append({"case_id": f"neg_{len(cases):04d}", "kind": kind_name, "gt_is_contra": gt, "events": [a, b]})

    for _ in range(n_per):  # same subject & property, opposite polarity
        s = rng.choice(subjects); p, k = rng.choice(props_seen); first = rng.choice([1, -1])
        add("CONTRA_SEEN_PROP", _utt(s, p, k, first, rng), _utt(s, p, k, -first, rng), True)
    for _ in range(n_per):
        s = rng.choice(subjects); p, k = rng.choice(props_unseen); first = rng.choice([1, -1])
        add("CONTRA_UNSEEN_PROP", _utt(s, p, k, first, rng), _utt(s, p, k, -first, rng), True)
    for _ in range(n_per):  # different subject, same property, opposite polarity
        s1, s2 = rng.sample(subjects, 2); p, k = rng.choice(props_seen + props_unseen); first = rng.choice([1, -1])
        add("CTRL_DIFF_SUBJ", _utt(s1, p, k, first, rng), _utt(s2, p, k, -first, rng), False)
    for _ in range(n_per):  # same subject, different property, opposite polarity
        s = rng.choice(subjects); (p1, k1), (p2, k2) = rng.sample(props_seen + props_unseen, 2); first = rng.choice([1, -1])
        add("CTRL_DIFF_PROP", _utt(s, p1, k1, first, rng), _utt(s, p2, k2, -first, rng), False)
    for _ in range(n_per):  # different subject, same property, SAME polarity (one-span difference)
        s1, s2 = rng.sample(subjects, 2); p, k = rng.choice(props_seen + props_unseen); pol = rng.choice([1, -1])
        add("CTRL_DIFF_SUBJ_SAME_POL", _utt(s1, p, k, pol, rng), _utt(s2, p, k, pol, rng), False)
    for _ in range(n_per):  # same subject, different property of the same kind, SAME polarity & ending
        s = rng.choice(subjects); pol = rng.choice([1, -1])
        pool = props_seen + props_unseen
        k = rng.choice(["adj", "noun"])
        (p1, _), (p2, _) = rng.sample([x for x in pool if x[1] == k], 2)
        end = rng.choice(ENDINGS[k]["pos" if pol > 0 else "neg"])
        add("CTRL_DIFF_PROP_SAME_POL", _utt(s, p1, k, pol, rng, end), _utt(s, p2, k, pol, rng, end), False)
    for _ in range(n_per):  # same subject & property & polarity, different ending variant
        s = rng.choice(subjects); p, k = rng.choice(props_seen + props_unseen); pol = rng.choice([1, -1])
        e1, e2 = ENDINGS[k]["pos" if pol > 0 else "neg"]
        if rng.random() < 0.5:
            e1, e2 = e2, e1
        add("CTRL_SAME_POL_VARIANT", _utt(s, p, k, pol, rng, e1), _utt(s, p, k, pol, rng, e2), False)
    if with_verbs:
        for _ in range(max(1, (2 * n_per) // 3)):  # unseen negative paradigm (reported separately)
            s = rng.choice(subjects); aff, neg = rng.choice(VERB_UNSEEN)
            stem_a, stem_n = aff[:-1], neg[:-1]
            ea = {"text": f"{s}は{aff}", "tokens": [s, "は", stem_a, "よ"], "subject": s, "prop": aff, "kind": "verb", "polarity": 1, "ending": "よ"}
            en = {"text": f"{s}は{neg}", "tokens": [s, "は", stem_n, "よ"], "subject": s, "prop": aff, "kind": "verb", "polarity": -1, "ending": "よ"}
            first = [ea, en] if rng.random() < 0.5 else [en, ea]
            add("UNSEEN_NEG_FORM_VERB", first[0], first[1], True)
    return cases


def build() -> dict[str, str]:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261126)
    props_tr = [(p, "adj") for p in ADJ_TRAIN] + [(p, "noun") for p in NOUN_TRAIN]
    props_un = [(p, "adj") for p in ADJ_UNSEEN] + [(p, "noun") for p in NOUN_UNSEEN]

    # dev (threshold tuning only): own subjects, train-morphology properties
    dev_truth = _truth(SUBJ_DEV, props_tr, rng)
    dev = {
        "train": _teaching(SUBJ_DEV, props_tr, dev_truth, 300, rng),
        "test": _pairs(SUBJ_DEV_TEST, props_tr[:10], props_tr[10:], 20, rng, with_verbs=False),
    }
    # main
    truth = _truth(SUBJ_TRAIN, props_tr, rng)
    main = {
        "hidden_truth_train": truth,
        "train": _teaching(SUBJ_TRAIN, props_tr, truth, 600, rng),
        "test": _pairs(SUBJ_TEST, props_tr, props_un, 60, rng, with_verbs=True),
    }
    files = {"dev_negation.json": dev, "test_negation.json": main}
    files["gates_negation.json"] = {
        "declared": "2026-11-26, before the learner code existed",
        "main_condition": "tokens given (gold segmentation), learner trained on test_negation.json train only",
        "contra_kinds": ["CONTRA_SEEN_PROP", "CONTRA_UNSEEN_PROP"],
        "control_kinds": ["CTRL_DIFF_SUBJ", "CTRL_DIFF_PROP", "CTRL_DIFF_SUBJ_SAME_POL", "CTRL_DIFF_PROP_SAME_POL", "CTRL_SAME_POL_VARIANT"],
        "gate_contra_recall_min": 0.85,
        "gate_control_fpr_max": 0.05,
        "report_only": ["raw-text condition (segmenter in the loop)", "UNSEEN_NEG_FORM_VERB recall", "user 4-sentence demo"],
        "baselines": ["ONE_SPAN_DIFF: any one-span difference is a contradiction", "EXACT: never (no polarity knowledge)"],
    }
    digests = {}
    for name, obj in files.items():
        txt = json.dumps(obj, ensure_ascii=False, indent=1)
        (OUT / name).write_bytes(txt.encode("utf-8"))  # no newline translation, so the hash matches the file
        digests[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    (OUT / "manifest.sha256").write_text("".join(f"{h}  {n}\n" for n, h in digests.items()), encoding="utf-8")
    return digests


if __name__ == "__main__":
    for n, h in build().items():
        print(n, h)
