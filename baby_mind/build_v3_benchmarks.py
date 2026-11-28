"""Phase 12 v3 benchmarks (stage 0, 2026-11-26). Built and hashed BEFORE stages 1-5 are implemented.

The baby core never reads this file. Everything here is evaluation-side / data-side knowledge and is
disclosed as "正解情報" in project.md.

Outputs (data_phase12_v3/):
  seg_dev.json          stage 1: JPN_LLM pilot_v1 ADULT turns (train split = dev text, val split = stability probes)
  morph.json            stage 2: hand-written meaningful world with adjective / noun / verb paradigms,
                        present and past, unseen verbs, controls with seen AND unseen subjects
  concept_spec.json     stage 3/4: structured facts (anchors, invented words, aliases, nested) = gold
  concept_text.json     stage 3/4: natural sentences written by opencode-go deepseek-v4.1-flash from the spec
  concept_probes.json   stage 3/4: probe statements with expected judgement
  gates_v3.json         thresholds + baselines + protocols, declared before any implementation
  deepseek_usage.json   calls / tokens / list_cost
  manifest.sha256
Run:  python baby_mind/build_v3_benchmarks.py            (uses cached DeepSeek outputs if present)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402

OUT = ROOT / "data_phase12_v3"
CACHE = OUT / "_deepseek_cache.json"
JPN = Path(r"F:\GLM_PROJECT\JPN_LLM")
MODEL = "deepseek-v4.1-flash"
COST_CAP_USD = 1.00
SEED = 20261126

# ---------------------------------------------------------------------------------------------
# A. segmentation dev text (stage 1)
# ---------------------------------------------------------------------------------------------

def build_seg() -> dict:
    split_of: dict[str, str] = {}
    for sp, fn in (("train", "synth_dialogue_train.jsonl"), ("val", "synth_dialogue_val.jsonl")):
        for line in open(JPN / "data/processed/synth_dialogue_pilot_v1" / fn, encoding="utf-8"):
            split_of[json.loads(line)["id"]] = sp
    train, val = [], []
    for line in open(JPN / "学習データ/synth_dialogue_deepseek/pilot_v1.jsonl", encoding="utf-8"):
        r = json.loads(line)
        for di, d in enumerate(r["dialogues"]):
            sp = split_of.get(f"synth:{r['request_id']}:{di}")
            if sp is None:
                continue  # held-out overlap / dropped by JPN_LLM: used by neither side
            for t in d["turns"]:
                if t["speaker"] != "adult":
                    continue  # parents' speech only (user instruction)
                txt = re.sub(r"\s+", "", t["text"])  # the corpus writes children's-book spaces; removed (raw text)
                if txt:
                    (train if sp == "train" else val).append(txt)
    return {"source": "JPN_LLM pilot_v1 adult turns, split = JPN_LLM synth_dialogue_pilot_v1 train/val",
            "note": "spaces between bunsetsu removed; child turns excluded",
            "train": train, "val": val}


# ---------------------------------------------------------------------------------------------
# B. morphology / exclusivity world (stage 2)
# ---------------------------------------------------------------------------------------------
ADJ = ["あか", "きいろ", "しろ", "くろ", "おおき", "ちいさ", "まる", "なが", "あま", "すっぱ", "かた", "やわらか", "おも", "かる"]
ADJ_UNSEEN = ["つめた", "あたたか", "ふと", "ほそ"]
NOUN = ["くだもの", "どうぶつ", "のりもの", "どうぐ", "やさい"]
NOUN_UNSEEN = ["おもちゃ", "たべもの"]
VERB = {  # dict, neg, past, neg-past
    "うごく": ("うごかない", "うごいた", "うごかなかった"), "とぶ": ("とばない", "とんだ", "とばなかった"),
    "およぐ": ("およがない", "およいだ", "およがなかった"), "はしる": ("はしらない", "はしった", "はしらなかった"),
    "なく": ("なかない", "ないた", "なかなかった"), "たべる": ("たべない", "たべた", "たべなかった"),
    "ねる": ("ねない", "ねた", "ねなかった"), "のむ": ("のまない", "のんだ", "のまなかった"),
}
VERB_UNSEEN = {
    "ころがる": ("ころがらない", "ころがった", "ころがらなかった"), "うたう": ("うたわない", "うたった", "うたわなかった"),
    "まつ": ("またない", "まった", "またなかった"), "みる": ("みない", "みた", "みなかった"),
    "くる": ("こない", "きた", "こなかった"), "あそぶ": ("あそばない", "あそんだ", "あそばなかった"),
}
# hand-written world: subject -> predicates that are TRUE (everything else listed in POOL is false)
WORLD = {
    "りんご": "あか まる あま かた くだもの", "ばなな": "きいろ なが あま やわらか くだもの",
    "いちご": "あか ちいさ あま やわらか くだもの", "みかん": "まる あま すっぱ ちいさ くだもの",
    "すいか": "まる おおき おも あま くだもの", "れもん": "きいろ すっぱ かた くだもの",
    "だいこん": "しろ なが おも かた やさい", "とまと": "あか まる やわらか やさい",
    "いぬ": "どうぶつ うごく はしる なく たべる ねる のむ やわらか", "ねこ": "どうぶつ うごく はしる なく たべる ねる のむ ちいさ",
    "とり": "どうぶつ うごく とぶ なく たべる ねる ちいさ かる", "さかな": "どうぶつ うごく およぐ たべる",
    "うし": "どうぶつ うごく なく たべる ねる のむ おおき おも", "くま": "どうぶつ うごく はしる およぐ たべる ねる おおき くろ",
    "かえる": "どうぶつ うごく およぐ なく たべる ちいさ", "ぞう": "どうぶつ うごく なく たべる のむ おおき おも なが",
    "くるま": "のりもの うごく はしる おおき おも かた", "でんしゃ": "のりもの うごく はしる なが おおき おも",
    "ひこうき": "のりもの うごく とぶ おおき おも しろ", "ふね": "のりもの うごく おおき おも",
    "はさみ": "どうぐ かた ちいさ", "こっぷ": "どうぐ まる かた", "ぼうし": "やわらか かる", "いす": "どうぐ かた",
}
WORLD_TEST = {  # unseen subjects
    "なし": "まる あま かた くだもの", "もも": "まる あま やわらか くだもの", "にんじん": "なが かた やさい",
    "ひよこ": "どうぶつ うごく なく たべる ちいさ きいろ", "うま": "どうぶつ うごく はしる なく たべる のむ おおき",
    "ばす": "のりもの うごく はしる おおき なが おも", "とらっく": "のりもの うごく はしる おおき おも かた",
    "なべ": "どうぐ かた くろ", "かさ": "どうぐ なが かる", "ぱんだ": "どうぶつ うごく たべる ねる おおき しろ くろ",
}
# extra truths only used for unseen predicates
UNSEEN_TRUE = {"こおり": "つめた かた しろ", "すーぷ": "あたたか たべもの", "ぼーる": "まる ころがる おもちゃ かる",
               "とけい": "まる かた", "ねこ": "ころがる あそぶ みる まつ", "いぬ": "あそぶ みる まつ はしる",
               "とり": "うたう みる", "こども": "うたう あそぶ みる くる まつ", "ひも": "ほそ なが かる", "き": "ふと なが おおき"}
POOL = ADJ + NOUN + list(VERB)


def _kind(p: str) -> str:
    if p in ADJ or p in ADJ_UNSEEN:
        return "adj"
    if p in NOUN or p in NOUN_UNSEEN:
        return "noun"
    return "verb"


def _form(p: str, pol: int, past: bool, rng: random.Random, variant: str | None = None) -> str:
    k = _kind(p)
    tail = variant if variant is not None else rng.choice(["よ", "ね"])
    if k == "adj":
        base = (p + ("かった" if past else "い")) if pol > 0 else (p + ("くなかった" if past else "くない"))
    elif k == "noun":
        base = (p + ("だった" if past else "だ")) if pol > 0 else (p + ("じゃなかった" if past else "じゃない"))
    else:
        table = {**VERB, **VERB_UNSEEN}[p]
        base = (table[1] if past else p) if pol > 0 else (table[2] if past else table[0])
    return base + tail


def _utt(s: str, p: str, pol: int, rng: random.Random, past: bool = False, variant: str | None = None, topic: str | None = None) -> dict:
    t = topic or ("は" if rng.random() < 0.85 else "って")
    return {"text": f"{s}{t}{_form(p, pol, past, rng, variant)}", "subject": s, "pred": p, "polarity": pol, "past": past}


def build_morph() -> dict:
    rng = random.Random(SEED + 1)
    world = {k: set(v.split()) for k, v in WORLD.items()}
    test_world = {k: set(v.split()) for k, v in WORLD_TEST.items()}
    unseen = {k: set(v.split()) for k, v in UNSEEN_TRUE.items()}
    train = []
    subs = sorted(world)
    while len(train) < 1600:
        s = rng.choice(subs)
        p = rng.choice(POOL)
        pol = 1 if p in world[s] else -1
        if pol < 0 and rng.random() < 0.35:
            continue  # affirmatives are more frequent than denials in real speech
        train.append(_utt(s, p, pol, rng, past=rng.random() < 0.2))
    test = []

    def add(kind: str, a: dict, b: dict, gt: bool) -> None:
        test.append({"case_id": f"m_{len(test):04d}", "kind": kind, "gt_is_contra": gt, "events": [a, b]})

    allw = {**world, **test_world}
    tsubs = sorted(test_world)
    for kind, preds in (("CONTRA_ADJ", ADJ), ("CONTRA_NOUN", NOUN), ("CONTRA_VERB", list(VERB))):
        for _ in range(60):
            s = rng.choice(tsubs + subs); p = rng.choice(preds); f = rng.choice([1, -1])
            add(kind, _utt(s, p, f, rng), _utt(s, p, -f, rng), True)
    for _ in range(60):
        s = rng.choice(tsubs + subs); p = rng.choice(ADJ + NOUN + list(VERB)); f = rng.choice([1, -1])
        add("CONTRA_PAST", _utt(s, p, f, rng, past=True), _utt(s, p, -f, rng, past=True), True)
    for _ in range(60):
        s = rng.choice(sorted(unseen)); p = rng.choice(sorted(VERB_UNSEEN)); f = rng.choice([1, -1])
        add("CONTRA_UNSEEN_VERB", _utt(s, p, f, rng), _utt(s, p, -f, rng), True)
    for _ in range(40):
        s = rng.choice(sorted(unseen)); p = rng.choice(ADJ_UNSEEN + NOUN_UNSEEN); f = rng.choice([1, -1])
        add("CONTRA_UNSEEN_ADJ_NOUN", _utt(s, p, f, rng), _utt(s, p, -f, rng), True)
    for _ in range(60):  # contradiction + a different ending variant at the same time
        s = rng.choice(tsubs + subs); p = rng.choice(POOL); f = rng.choice([1, -1])
        add("CONTRA_WITH_VARIANT", _utt(s, p, f, rng, variant="よ"), _utt(s, p, -f, rng, variant="ね"), True)
    # controls (seen AND unseen subjects so that they can fail)
    for _ in range(60):
        s1, s2 = rng.sample(tsubs + subs, 2); p = rng.choice(POOL); pol = rng.choice([1, -1])
        add("CTRL_DIFF_SUBJ_SAME_POL", _utt(s1, p, pol, rng), _utt(s2, p, pol, rng), False)
    for _ in range(60):
        s = rng.choice(tsubs + subs); k = rng.choice(["adj", "noun", "verb"])
        cand = [p for p in POOL if _kind(p) == k]
        p1, p2 = rng.sample(cand, 2); pol = rng.choice([1, -1]); v = rng.choice(["よ", "ね"])
        add("CTRL_DIFF_PRED_SAME_POL", _utt(s, p1, pol, rng, variant=v), _utt(s, p2, pol, rng, variant=v), False)
    for _ in range(60):
        s1, s2 = rng.sample(tsubs + subs, 2); p = rng.choice(POOL); f = rng.choice([1, -1])
        add("CTRL_DIFF_SUBJ_OPP_POL", _utt(s1, p, f, rng), _utt(s2, p, -f, rng), False)
    for _ in range(60):
        s = rng.choice(tsubs + subs); p = rng.choice(POOL); pol = rng.choice([1, -1])
        add("CTRL_VARIANT", _utt(s, p, pol, rng, variant="よ"), _utt(s, p, pol, rng, variant="ね"), False)
    for _ in range(60):  # tense differs, polarity same: not a contradiction
        s = rng.choice(tsubs + subs); p = rng.choice(POOL); pol = rng.choice([1, -1])
        add("CTRL_TENSE", _utt(s, p, pol, rng, past=False), _utt(s, p, pol, rng, past=True), False)
    return {"world_train_subjects": {k: sorted(v) for k, v in world.items()},
            "world_test_subjects": {k: sorted(v) for k, v in test_world.items()},
            "unseen_predicate_truths": {k: sorted(v) for k, v in unseen.items()},
            "train": train, "test": test,
            "note": "unseen-verb / unseen-adjective subjects (こおり, ぼーる, ...) appear in train only for seen predicates if listed in WORLD; unseen predicates never appear in train"}


# ---------------------------------------------------------------------------------------------
# C. concepts from text (stage 3) and nested sentences (stage 4)
# ---------------------------------------------------------------------------------------------
PROP = {  # canonical surface for spec + stem that must appear in a generated sentence
    "あかい": "あか", "きいろい": "きいろ", "しろい": "しろ", "くろい": "くろ", "みどりいろ": "みどり", "むらさきいろ": "むらさき",
    "おおきい": "おおき", "ちいさい": "ちいさ", "まるい": "まる", "ながい": "なが", "あまい": "あま", "すっぱい": "すっぱ",
    "かたい": "かた", "やわらかい": "やわらか", "おもい": "おも", "かるい": "かる", "ふわふわ": "ふわふわ", "つるつる": "つるつる",
    "うごく": "うご", "とぶ": "と", "およぐ": "およ", "はしる": "はし", "なく": "な", "たべられる": "たべられ",
    "くだもの": "くだもの", "どうぶつ": "どうぶつ", "のりもの": "のりもの", "どうぐ": "どうぐ",
}
CATEGORY_DEFAULTS = {
    "くだもの": {"たべられる": 1, "あまい": 1, "うごく": -1},
    "どうぶつ": {"うごく": 1, "なく": 1, "たべられる": -1},
    "のりもの": {"うごく": 1, "はしる": 1, "おおきい": 1, "たべられる": -1},
    "どうぐ": {"うごく": -1, "たべられる": -1, "かたい": 1},
}
ANCHORS = {
    "くだもの": {"りんご": ["あかい", "まるい"], "ばなな": ["きいろい", "ながい"], "いちご": ["あかい", "ちいさい"],
              "みかん": ["まるい", "すっぱい"], "ぶどう": ["むらさきいろ", "ちいさい"], "すいか": ["おおきい", "おもい"]},
    "どうぶつ": {"いぬ": ["はしる", "やわらかい"], "ねこ": ["ちいさい", "やわらかい"], "とり": ["とぶ", "かるい"],
              "さかな": ["およぐ", "つるつる"], "うし": ["おおきい", "おもい"], "うさぎ": ["しろい", "ふわふわ"]},
    "のりもの": {"くるま": ["かたい", "おもい"], "でんしゃ": ["ながい", "おもい"], "ひこうき": ["とぶ", "しろい"],
              "じてんしゃ": ["ちいさい", "かるい"], "ばす": ["ながい", "おもい"], "ふね": ["およぐ", "おもい"]},
    "どうぐ": {"はさみ": ["ちいさい", "かるい"], "こっぷ": ["まるい", "ちいさい"], "かなづち": ["おもい", "くろい"],
            "えんぴつ": ["ながい", "かるい"], "なべ": ["くろい", "おもい"], "ほうき": ["ながい", "かるい"]},
}
SPECIFIC_POOL = {
    "くだもの": ["あかい", "きいろい", "みどりいろ", "むらさきいろ", "おおきい", "ちいさい", "まるい", "ながい", "かたい", "やわらかい", "すっぱい"],
    "どうぶつ": ["しろい", "くろい", "きいろい", "おおきい", "ちいさい", "ふわふわ", "つるつる", "とぶ", "およぐ", "はしる", "ながい"],
    "のりもの": ["あかい", "しろい", "きいろい", "ながい", "とぶ", "およぐ", "かるい", "ちいさい"],
    "どうぐ": ["あかい", "くろい", "しろい", "ながい", "まるい", "ちいさい", "おもい", "かるい", "つるつる"],
}
SYLL = "かきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわぱぴぷぺぽ"


def _invent(rng: random.Random, used: set[str], n: int) -> list[str]:
    out = []
    while len(out) < n:
        w = "".join(rng.choice(SYLL) for _ in range(rng.choice([2, 3, 3])))
        if w in used or any(w in a or a in w for a in used):
            continue
        used.add(w)
        out.append(w)
    return out


GROUPS = [{"あかい", "きいろい", "しろい", "くろい", "みどりいろ", "むらさきいろ"}, {"おおきい", "ちいさい"}, {"まるい", "ながい"},
          {"かたい", "やわらかい"}, {"おもい", "かるい"}, {"すっぱい"}, {"ふわふわ", "つるつる"}, {"とぶ"}, {"およぐ"}, {"はしる"}]


def _group(p: str) -> int:
    return next(i for i, g in enumerate(GROUPS) if p in g)


def _pick_positive(rng: random.Random, cat: str, k: int) -> list[str]:
    """k specific properties from DIFFERENT groups (an object has one colour, one size, ...)."""
    pool = [p for p in SPECIFIC_POOL[cat] if p not in CATEGORY_DEFAULTS[cat]]
    rng.shuffle(pool)
    out, used = [], set()
    for p in pool:
        if _group(p) not in used:
            out.append(p); used.add(_group(p))
        if len(out) == k:
            break
    return out


def build_concept_spec() -> dict:
    rng = random.Random(SEED + 2)
    used = {w for cat in ANCHORS.values() for w in cat} | set(ANCHORS) | set(PROP)
    invented, aliases, nested = {}, [], {}
    for cat in ANCHORS:
        for w in _invent(rng, used, 10):
            props = _pick_positive(rng, cat, 3)
            stated = {p: 1 for p in props}
            neg = rng.choice([p for p in SPECIFIC_POOL[cat] if p not in props and p not in CATEGORY_DEFAULTS[cat]])
            stated[neg] = -1
            invented[w] = {"category": cat, "stated": stated}
        for _ in range(3):  # alias pairs: same facts, described separately
            a, b = _invent(rng, used, 2)
            aliases.append({"category": cat, "words": [a, b], "stated": {p: 1 for p in _pick_positive(rng, cat, 3)}})
        for w in _invent(rng, used, 5):  # nested-only words
            nested[w] = {"category": cat, "stated": {p: 1 for p in _pick_positive(rng, cat, 2)}}
    anchors = {w: {"category": cat, "stated": {**{p: 1 for p in ps}, **CATEGORY_DEFAULTS[cat]}}
               for cat, ws in ANCHORS.items() for w, ps in ws.items()}
    return {"category_defaults": CATEGORY_DEFAULTS, "anchors": anchors, "invented": invented,
            "aliases": aliases, "nested": nested, "prop_stems": PROP, "exclusive_groups": [sorted(g) for g in GROUPS]}


# ---------------------------------------------------------------------------------------------
# DeepSeek (opencode-go, deepseek-v4.1-flash only) with cache and cost cap
# ---------------------------------------------------------------------------------------------
class DS:
    def __init__(self) -> None:
        validate_caregiver_model(MODEL)
        self.key = os.environ.get("OPENCODE_API_KEY", "")
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "list_cost_usd": 0.0,
                      "api_error": 0, "parse_error": 0, "length_truncation": 0}

    def ask(self, system: str, user: str) -> dict | None:
        k = hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()
        if k in self.cache:
            self.usage["cached"] += 1
            return self.cache[k]
        if self.usage["list_cost_usd"] >= COST_CAP_USD:
            raise RuntimeError("cost cap reached")
        payload = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                              "max_tokens": 1500, "temperature": 0.8, "thinking": {"type": "disabled"},
                              "response_format": {"type": "json_object"}}).encode("utf-8")
        for attempt in range(3):
            req = urllib.request.Request(OPENCODE_ENDPOINT, data=payload, method="POST", headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()), "User-Agent": "opencode-cli/1.0"})
            try:
                self.usage["calls"] += 1
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                u = body.get("usage") or {}
                self.usage["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
                self.usage["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)
                cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
                if isinstance(cost, (int, float)):
                    self.usage["list_cost_usd"] += float(cost)
                ch = (body.get("choices") or [{}])[0]
                if ch.get("finish_reason") == "length":
                    self.usage["length_truncation"] += 1
                    return None
                try:
                    out = json.loads((ch.get("message") or {}).get("content", ""))
                except json.JSONDecodeError:
                    self.usage["parse_error"] += 1
                    return None
                self.cache[k] = out
                CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
                return out
            except urllib.error.HTTPError as exc:
                self.usage["api_error"] += 1
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(3 * (attempt + 1))
                    continue
                return None
            except Exception:  # network
                self.usage["api_error"] += 1
                time.sleep(3)
        return None


SYS = ("あなたは幼児に話しかける日本語の保育者です。指定された事実だけを、ひらがなだけ（漢字・カタカナ・空白なし）の"
       "短く自然な話しかけの文で書いてください。指定にない性質を足さないこと。"
       "語尾や言い回しは毎回変えてください（〜だよ、〜なんだよ、〜でしょ、〜ね、〜よ、〜なの など）。")


def _facts_line(w: str, cat: str | None, stated: dict) -> str:
    parts = [f"{w}は{cat}である"] if cat else []
    for p, pol in stated.items():
        parts.append(f"{w}は{p}" if pol > 0 else f"{w}は{p}ではない（否定の言い方で）")
    return " / ".join(parts)


def _ok(sent: str, w: str, p: str) -> bool:
    return w in sent and PROP[p] in sent and not re.search(r"[\u4e00-\u9fff\u30a0-\u30ff\s]", sent)


def build_concept_text(spec: dict, ds: DS) -> tuple[list[dict], list[dict]]:
    """Each fact -> 2 different sentences (training text). Returns (sentences, dropped)."""
    sents, dropped = [], []

    def gen(w: str, cat: str | None, stated: dict, role: str, n_var: int = 2) -> None:
        facts = ([("__cat__", cat, 1)] if cat else []) + [(p, None, pol) for p, pol in stated.items()]

        def line(i: int) -> str:
            p, c, pol = facts[i]
            body = f"{w}は{c}だ" if p == "__cat__" else _probe(w, p, pol, random.Random(0)).removesuffix("よ")
            return f"{i}: {body}"

        def ask(ids: list[int]) -> dict[int, list[str]]:
            user = (f"次の{len(ids)}個の事実すべてについて、別々の言い回しの文を{n_var}つずつ、合計{len(ids) * n_var}文作ってください。"
                    "1文に1つの事実だけ。どの番号も省略しないこと。"
                    "出力はJSONで {\"items\":[{\"fact\":事実の番号,\"text\":\"文\"}]}。\n" + "\n".join(line(i) for i in ids))
            out = ds.ask(SYS, user) or {}
            got: dict[int, list[str]] = {}
            for it in out.get("items", []):
                try:
                    got.setdefault(int(it["fact"]), []).append(str(it["text"]).strip())
                except (KeyError, ValueError, TypeError):
                    continue
            return got

        def good_of(i: int, cands: list[str]) -> list[str]:
            p, c, _ = facts[i]
            key = c if p == "__cat__" else p
            return [t for t in dict.fromkeys(cands) if _ok(t, w, key)]

        got = ask(list(range(len(facts))))
        missing = [i for i in range(len(facts)) if len(good_of(i, got.get(i, []))) < n_var]
        if missing:  # one retry for the facts that came back short or malformed
            again = ask(missing)
            for i in missing:
                got[i] = got.get(i, []) + again.get(i, [])
        for i, (p, c, pol) in enumerate(facts):
            key = c if p == "__cat__" else p
            good = good_of(i, got.get(i, []))[:n_var]
            if not good:
                dropped.append({"word": w, "fact": key, "polarity": pol, "role": role, "candidates": got.get(i, [])})
            for t in good:
                sents.append({"text": t, "word": w, "fact": key, "polarity": pol, "role": role})

    for w, d in spec["anchors"].items():
        gen(w, d["category"], d["stated"], "anchor", 3)
    for w, d in spec["invented"].items():
        gen(w, d["category"], d["stated"], "invented", 2)
    for al in spec["aliases"]:
        for w in al["words"]:
            gen(w, al["category"], al["stated"], "alias", 2)
    # nested: ONE sentence per word that carries category + both properties ("〜という〜で〜な〜")
    for w, d in spec["nested"].items():
        p1, p2 = list(d["stated"])
        user = (f"「{w}」という新しいもののことを、1つの文だけで紹介してください。その文には次の3つをすべて入れ、"
                f"「{w}という」という言い方を使い、{d['category']}を説明する長い1文にすること: {d['category']}である / {p1} / {p2}。"
                "出力はJSONで {\"text\":\"文\"}。")
        out = ds.ask(SYS, user) or {}
        t = str(out.get("text", "")).strip()
        if w in t and f"{w}という" in t and PROP[p1] in t and PROP[p2] in t and d["category"] in t and not re.search(r"[\u4e00-\u9fff\u30a0-\u30ff\s]", t):
            sents.append({"text": t, "word": w, "fact": "__nested__", "polarity": 1, "role": "nested"})
        else:
            dropped.append({"word": w, "fact": "__nested__", "role": "nested", "candidates": [t]})
    return sents, dropped


def _probe(w: str, p: str, pol: int, rng: random.Random) -> str:
    if p in ("くだもの", "どうぶつ", "のりもの", "どうぐ"):
        return f"{w}は{p}{'だよ' if pol > 0 else 'じゃないよ'}"
    if p in ("みどりいろ", "むらさきいろ", "ふわふわ", "つるつる"):
        return f"{w}は{p}{'だよ' if pol > 0 else 'じゃないよ'}"
    if p.endswith("い") and p not in ("たべられる",):
        return f"{w}は{p if pol > 0 else p[:-1] + 'くない'}よ"
    neg = {"うごく": "うごかない", "とぶ": "とばない", "およぐ": "およがない", "はしる": "はしらない", "なく": "なかない", "たべられる": "たべられない"}
    return f"{w}は{p if pol > 0 else neg[p]}よ"


def build_probes(spec: dict, kept: list[dict]) -> list[dict]:
    rng = random.Random(SEED + 3)
    have = {(s["word"], s["fact"]) for s in kept}
    probes = []
    described = {s["word"] for s in kept}
    for w, d in spec["invented"].items():
        if w not in described:
            continue  # no surviving description (e.g. the generator wrote a real word instead): no probes
        cat = d["category"]
        for p, pol in d["stated"].items():
            if (w, p) not in have:
                continue
            probes.append({"kind": "KNOWN_SAME", "word": w, "text": _probe(w, p, pol, rng), "expect": "consistent"})
            probes.append({"kind": "KNOWN_OPPOSITE", "word": w, "text": _probe(w, p, -pol, rng), "expect": "contradiction"})
        for p, pol in CATEGORY_DEFAULTS[cat].items():
            probes.append({"kind": "INFER_SAME", "word": w, "text": _probe(w, p, pol, rng), "expect": "consistent"})
            probes.append({"kind": "INFER_OPPOSITE", "word": w, "text": _probe(w, p, -pol, rng), "expect": "contradiction"})
        pos_groups = {_group(q) for q, v in d["stated"].items() if v > 0}
        free = [p for p in SPECIFIC_POOL[cat] if p not in d["stated"] and p not in CATEGORY_DEFAULTS[cat] and _group(p) not in pos_groups]
        for p in rng.sample(free, min(2, len(free))):
            probes.append({"kind": "UNKNOWN", "word": w, "text": _probe(w, p, rng.choice([1, -1]), rng), "expect": "unknown"})
    for w, d in spec["nested"].items():
        if (w, "__nested__") not in have:
            continue
        for p, pol in d["stated"].items():
            probes.append({"kind": "NESTED_SAME", "word": w, "text": _probe(w, p, pol, rng), "expect": "consistent"})
            probes.append({"kind": "NESTED_OPPOSITE", "word": w, "text": _probe(w, p, -pol, rng), "expect": "contradiction"})
        probes.append({"kind": "NESTED_CATEGORY", "word": w, "text": _probe(w, d["category"], 1, rng), "expect": "consistent"})
    return probes


GATES = {
    "declared": "2026-11-26 stage 0, before stages 1-5 are implemented",
    "common": {"seeds": "PYTHONHASHSEED fixed; results must be identical across seeds (stage -1)",
               "reporting": "before/after values, ground truth used for training vs inference, unverified scope"},
    "stage1_segmentation": {
        "dev_text": "seg_dev.json train, in order (parents' speech only)",
        "checkpoints": [500, 1000, 2000, 4000, "all"],
        "stability_gate": "share of seg_dev val utterances segmented identically at consecutive checkpoints from 1000 on, mean >= 0.90",
        "accuracy_gate": "data_phase12/test_12a_seg.json protocol (3 curricula, mean): F1 >= 0.822 (fixed current value 0.832 minus 0.01)",
        "baselines": ["current windowed segmenter (v2.1 + determinism fix)", "NaiveNgramSegmenter", "RawBranchingEntropySegmenter"]},
    "stage2_morphology": {
        "train": "morph.json train as raw text; tokens are never given; segmenter in the loop",
        "contra_recall_gate": {"kinds": ["CONTRA_ADJ", "CONTRA_NOUN", "CONTRA_VERB", "CONTRA_PAST", "CONTRA_WITH_VARIANT"], "min": 0.85},
        "control_fpr_gate": {"kinds": ["CTRL_DIFF_SUBJ_SAME_POL", "CTRL_DIFF_PRED_SAME_POL", "CTRL_DIFF_SUBJ_OPP_POL", "CTRL_VARIANT", "CTRL_TENSE"], "max": 0.05},
        "unseen_gate": {"CONTRA_UNSEEN_VERB": 0.70, "CONTRA_UNSEEN_ADJ_NOUN": 0.70},
        "stability_gate": "contra recall at 400 / 800 / 1200 / 1600 training sentences varies by <= 0.05 after first reaching 0.85",
        "natural_false_alarm_gate": "after seg_dev train + morph train, share of seg_dev val utterances flagged as contradicting memory <= 0.02",
        "report_only": ["user 4 / 8 sentence demo"],
        "baselines": ["ONE_REGION_DIFF: any single differing character region = contradiction", "opposition_learner ratio version (2026-11-26) on the same segmentation"]},
    "stage3_concepts": {
        "train": "seg_dev train, then concept_text.json train, as raw text",
        "interface": "judge(statement) -> consistent / contradiction / unknown (+confidence); the probe is NOT stored",
        "gates": {"KNOWN_SAME_consistent": 0.80, "KNOWN_OPPOSITE_contradiction": 0.80, "UNKNOWN_unknown": 0.70,
                  "false_contradiction_on_KNOWN_SAME_INFER_SAME_UNKNOWN_max": 0.05,
                  "INFER_accuracy_over_majority_baseline_min_margin": 0.20,
                  "ALIAS_partner_is_nearest_invented_word": 0.75,
                  "speed": "per-utterance processing time at 16000 heard utterances <= 2x the time at 1000"},
        "baselines": ["MAJORITY: always 'consistent'", "LEXICAL: contradiction only if a stored sentence differs from the probe in one region by a learned opposite pair; otherwise unknown"]},
    "stage4_nested": {"probes": ["NESTED_SAME", "NESTED_OPPOSITE", "NESTED_CATEGORY"], "report_only": True, "target_accuracy": 0.60},
    "stage5_infant": {
        "order": "seg_dev train (pilot_v1 parents' speech) first, then raw CHILDES caregiver lines (katakana, NOT converted), JPN_LLM train conversations only, youngest child age first",
        "held_out": "seg_dev val + CHILDES conversations that JPN_LLM assigned to validation/test",
        "gates": {"natural_false_alarm_max": 0.02, "negative_marker_contains": "ない", "concepts_from_text": "at least 20 concepts with >= 3 elements",
                  "katakana_alias": "report only: share of katakana/hiragana pairs (e.g. リンゴ/りんご) that are each other's nearest neighbour"}},
    "stage6_7": "benchmarks are created at the start of those stages, before implementation (approved deviation from plan v3.1)",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seg = build_seg()
    morph = build_morph()
    spec = build_concept_spec()
    ds = DS()
    sents, dropped = build_concept_text(spec, ds)
    rng = random.Random(SEED + 4)
    order = list(range(len(sents)))
    rng.shuffle(order)
    concept_text = {"model": MODEL, "train": [sents[i] for i in order], "dropped": dropped}
    probes = build_probes(spec, sents)
    gates = GATES
    files = {"seg_dev.json": seg, "morph.json": morph, "concept_spec.json": spec,
             "concept_text.json": concept_text, "concept_probes.json": {"probes": probes}, "gates_v3.json": gates,
             "deepseek_usage.json": ds.usage}
    digests = {}
    for name, obj in files.items():
        txt = json.dumps(obj, ensure_ascii=False, indent=1)
        (OUT / name).write_bytes(txt.encode("utf-8"))
        digests[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    (OUT / "manifest.sha256").write_bytes("".join(f"{h}  {n}\n" for n, h in digests.items()).encode("utf-8"))
    print(json.dumps({"seg_train": len(seg["train"]), "seg_val": len(seg["val"]), "morph_train": len(morph["train"]),
                      "morph_test": len(morph["test"]), "concept_sentences": len(sents), "dropped": len(dropped),
                      "probes": len(probes), "usage": ds.usage}, ensure_ascii=False))


if __name__ == "__main__":
    main()
