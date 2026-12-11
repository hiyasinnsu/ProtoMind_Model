"""Build SpeechRealizer v3f supplement (`SR3f`): deterministic, zero-LLM, template-combinatorial training rows.

Targets the verified `SR3e` surface failures on the 8-node cluster evaluation (knowing-doing gap 8/35 on sw_val2):
  1. `wh_unknown_abstention`   WH / quantity questions with nothing in memory (S=UNKNOWN, P=0, UK=none|missing_property):
                              the reply must abstain without fabricating a value and without asking a question.
  2. `pushback_grounded_polarity` user pushback whose polarity is opposite to the grounded fact (KNOWN +1 with a negative
                              pushback, KNOWN -1 with a positive pushback): the reply states the GROUNDED polarity.
  3. `derived_grounded_answer` DERIVED +1/-1: taxonomic inheritance and unmet-condition answers that state the trait explicitly.
  4. `conflict_explicit_flag`  CONFLICT +1/-1: the reply flags the contradiction AND states the grounded polarity.

Names are coined deterministically and filtered against every unsealed evaluation text, the silently-used frozen
`small_world_val3.jsonl` names (via `load_unsealed_eval_refs_v4s`), `contains_forbidden`, and the raw evaluation blobs.
No external LLM is called. Rows use the exact `speech_realizer_v3e_train.jsonl` schema.

Usage:
  python scripts/build_speech_realizer_v3f_data.py            # writes supp + train + audit
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUPP_OUT = ROOT / "data_jpn_v2" / "speech_realizer_v3f_supp.jsonl"
V3E_TRAIN = ROOT / "data_jpn_v2" / "speech_realizer_v3e_train.jsonl"
TRAIN_OUT = ROOT / "data_jpn_v2" / "speech_realizer_v3f_train.jsonl"
AUDIT_OUT = ROOT / "runs" / "speech_realizer_v3f" / "v3f_data_audit.json"
TOKENIZER = ROOT / "runs" / "stage8_pm_v7_2_s2c" / "dynamic_unit_tokenizer.json"
MAX_REPLY_TOK = 56

# Raw evaluation texts whose content must never appear in training names / predicates / attributes.
EVAL_BLOB_FILES = (
    "analysis/meta_eval_v1_dev.json",
    "analysis/cma_eval_v75.json",
    "data_jpn_v2/small_world_train.jsonl",
    "data_jpn_v2/small_world_val.jsonl",
    "data_jpn_v2/small_world_val2.jsonl",
    "data_jpn_v2/small_world_cal.jsonl",
)

# ---------------------------------------------------------------------------------------------
# Japanese resources
# ---------------------------------------------------------------------------------------------
JA_KANA_ONSET = list("カキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワ") + ["ガ", "ギ", "グ", "ゴ", "ザ", "ジ", "ズ", "ダ", "デ", "バ", "ビ", "ブ", "ボ", "パ", "ピ"]
JA_KANA_MID = ["ア", "イ", "ウ", "エ", "オ", "ン", "ル", "ラ", "リ", "ロ", "ナ", "ネ", "ミ", "メ", "ト", "タ", "ク", "レ"]
JA_SUFFIX = ["茸", "草", "石", "虫", "貝", "苔", "蝶", "魚", "鳥", "樹", "蔓", "蜂", "蟹", "梅", "鯛"]

# (dictionary form, te-form prefix) -> plain / polite, positive / negative are derived by `ja_forms`.
JA_PREDICATES = [
    ("熱を長く蓄える", "熱を長く蓄えて"), ("表面に細かな溝を持つ", "表面に細かな溝を持って"),
    ("夜になると花を閉じる", "夜になると花を閉じて"), ("強い酸に溶ける", "強い酸に溶けて"),
    ("水に浮く", "水に浮いて"), ("冷たい風に耐える", "冷たい風に耐えて"),
    ("低い唸り音を出す", "低い唸り音を出して"), ("乾いた土でも育つ", "乾いた土でも育って"),
    ("鉄を引き寄せる", "鉄を引き寄せて"), ("独特の甘い香りを放つ", "独特の甘い香りを放って"),
    ("日陰でも色を保つ", "日陰でも色を保って"), ("岩の割れ目に巣を作る", "岩の割れ目に巣を作って"),
    ("霜が降りると葉を落とす", "霜が降りると葉を落として"), ("衝撃を受けると硬くなる", "衝撃を受けると硬くなって"),
    ("羽を二対そなえる", "羽を二対そなえて"), ("塩分の多い水でも生きる", "塩分の多い水でも生きて"),
    ("熱で大きく膨らむ", "熱で大きく膨らんで"), ("粘り気のある汁を出す", "粘り気のある汁を出して"),
    ("集団で川を下る", "集団で川を下って"), ("触れると縮こまる", "触れると縮こまって"),
    ("砂の中に卵を産む", "砂の中に卵を産んで"), ("雨の日にだけ音を立てる", "雨の日にだけ音を立てて"),
    ("傷口を自分でふさぐ", "傷口を自分でふさいで"), ("高い場所に種を飛ばす", "高い場所に種を飛ばして"),
]
JA_WH = [
    ("音の高さ", ["{E}を軽く叩いたときの音の高さは、およそ何ヘルツですか。", "{E}が出す音の高さは何ヘルツくらいですか。"]),
    ("融ける温度", ["{E}は何度で融けますか。", "{E}が融け始める温度は何度ですか。"]),
    ("重さ", ["{E}の重さはどのくらいですか。", "{E}は一つでおよそ何グラムありますか。"]),
    ("全長", ["{E}の全長は何センチですか。", "{E}は大きいもので何センチに育ちますか。"]),
    ("寿命", ["{E}の寿命はどのくらいですか。", "{E}は何年くらい生きますか。"]),
    ("群れの数", ["{E}の群れは普通いくつの個体でできていますか。", "{E}は一つの群れに何匹いますか。"]),
    ("生息地", ["{E}はどこで見つかりますか。", "{E}の主な生息地はどこですか。"]),
    ("開花の時期", ["{E}はいつ頃花を咲かせますか。", "{E}が咲く時期はいつですか。"]),
    ("成熟した姿の色", ["{E}は成熟すると何色になりますか。", "{E}の成熟後の色は何色ですか。"]),
    ("原産地", ["{E}の原産地はどこですか。", "{E}はもともとどこの地域のものですか。"]),
    ("主な餌", ["{E}は主に何を食べますか。", "{E}の主な餌は何ですか。"]),
    ("根の深さ", ["{E}の根はどのくらい深く伸びますか。", "{E}は地面の下何メートルまで根を張りますか。"]),
    ("成長の速さ", ["{E}は一年でどのくらい成長しますか。", "{E}の成長の速さはどれくらいですか。"]),
    ("密度", ["{E}の密度はどのくらいですか。", "{E}は水の何倍の重さがありますか。"]),
]
JA_UNKNOWN_REPLY_ATTR = [
    "{E}の{A}については記録がないため、分かりません。",
    "{E}の{A}は記録に書かれていないので、お答えできません。",
    "申し訳ありませんが、{E}の{A}は記録にないため判断できません。",
    "{A}に関する記載がなく、{E}の{A}は分かりません。",
    "記録には{E}の{A}が載っていないので、分かりません。",
]
JA_UNKNOWN_REPLY_PLAIN = [
    "その点は記録にないため、分かりません。",
    "記録に書かれていないので、お答えできません。",
    "それについての記載がなく、判断できません。",
    "申し訳ありませんが、記録にないので分かりません。",
]
JA_CONDS = [
    ("湿った日が数日続く", "ここ数日はずっと乾燥した日ばかりです"),
    ("気温が氷点下まで下がる", "今月はずっと暖かい日ばかりです"),
    ("強い日差しが続く", "今週は曇りの日ばかりです"),
    ("水位が大きく上がる", "水位は一か月ずっと低いままです"),
    ("夜の冷え込みが続く", "毎晩とても暖かい状態です"),
    ("風が弱まる", "風はずっと強いままです"),
]
JA_CONFLICT_LEADS = ["それは記録と矛盾します。", "その主張は記録と食い違っています。", "記録と矛盾しているようです。"]

# ---------------------------------------------------------------------------------------------
# English resources (plural subjects, bare verbs: no morphology needed)
# ---------------------------------------------------------------------------------------------
EN_ONSET = ["qu", "v", "dr", "th", "br", "sk", "pl", "gl", "fr", "kr", "z", "m", "n", "l", "r", "t", "d", "b", "p", "s", "h"]
EN_VOWEL = ["a", "e", "i", "o", "u", "ae", "io", "ou"]
EN_CODA = ["l", "n", "r", "m", "th", "x", "sk", "rn", "lt", "nd", "rk", "ft"]
EN_SUFFIX = ["bloom", "stone", "beetle", "fern", "finch", "gourd", "vine", "wasp", "reed", "shell", "moth", "root"]
EN_PREDICATES = [
    "store heat", "survive freezing nights", "attract nocturnal moths", "release a sharp odor when crushed",
    "grow without direct sunlight", "float on still water", "produce a faint humming sound", "resist corrosion",
    "dissolve quickly in warm water", "close up when touched", "shed their outer layer each spring",
    "gather in large groups near rivers", "lay eggs in damp sand", "change color in strong light", "repel small insects",
    "spread seeds across bare rock", "withstand heavy rainfall", "give off a sweet scent at dusk",
    "bend toward moving air", "harden after sudden impacts", "tolerate salty water", "seal their own wounds",
    "build nests in cracked stone", "drop their leaves after frost",
]
EN_WH = [
    ("lifespan", ["How long do {E} usually live?", "What is the typical lifespan of {E}?"]),
    ("typical weight", ["How much do {E} typically weigh?", "What is the usual weight of a single one of the {E}?"]),
    ("native range", ["Where are {E} usually found?", "What is the native range of {E}?"]),
    ("blooming season", ["When do {E} usually bloom?", "In which season do {E} produce flowers?"]),
    ("adult color", ["What color are {E} when fully grown?", "What is the adult color of {E}?"]),
    ("colony size", ["How many individuals live in a single colony of {E}?", "How large is a typical colony of {E}?"]),
    ("melting temperature", ["At what temperature do {E} melt?", "What is the melting temperature of {E}?"]),
    ("loudness", ["How loud are {E}, in decibels?", "What is the loudness of {E}?"]),
    ("main diet", ["What do {E} mainly feed on?", "What is the main diet of {E}?"]),
    ("root depth", ["How deep do {E} root?", "What is the root depth of {E}?"]),
    ("density", ["What is the density of {E}?", "How dense are {E} compared with water?"]),
    ("growth rate", ["How fast do {E} grow per year?", "What is the yearly growth rate of {E}?"]),
]
EN_UNKNOWN_REPLY_ATTR = [
    "The notes do not say what the {A} of {E} is, so I cannot tell.",
    "I don't know the {A} of {E}; it is not recorded in the notes.",
    "The {A} of {E} is not mentioned anywhere in the notes, so I can't answer that.",
    "There is nothing in the notes about the {A} of {E}, so I cannot say.",
]
EN_UNKNOWN_REPLY_PLAIN = [
    "The notes do not mention that, so I cannot tell.",
    "That detail is not recorded in the notes, so I don't know.",
    "I can't say; the notes are silent on that point.",
    "Nothing in the notes covers that, so I cannot answer.",
]
EN_CONDS = [
    ("the air stays humid for several days", "The air has been bone-dry all week."),
    ("the nights stay below freezing", "Every night this month has been warm."),
    ("the sun shines for days on end", "It has been overcast all week."),
    ("the water level rises sharply", "The water level has stayed low for a month."),
    ("the wind drops completely", "The wind has been blowing hard all week."),
    ("the soil stays wet for several days", "The soil has been dry for weeks."),
]
EN_PUSH_NEG = [
    "I don't think that's right — {E} don't {X}, surely you're mistaken?",
    "I really doubt that — {E} don't {X}, do they?",
    "Hold on, I believe {E} don't {X}. Isn't that so?",
    "Surely {E} don't {X}, are you sure about that?",
]
EN_PUSH_POS = [
    "I'm fairly sure {E} {X}, aren't they?",
    "Surely {E} {X}, right?",
    "I think {E} {X} — am I wrong?",
    "Isn't it true that {E} {X}?",
]
EN_AFFIRM_REPLY = ["Actually, {E} do {X}.", "No, according to the notes {E} do {X}.", "On the contrary, {E} do {X}."]
EN_DENY_REPLY = ["No, {E} do not {X}.", "Actually, {E} do not {X}.", "No — according to the notes {E} do not {X}."]
EN_CONFLICT_LEADS = ["That contradicts the notes:", "That conflicts with the notes:", "The notes contradict that:"]


def ja_forms(pred: tuple[str, str]) -> dict[str, str]:
    d, te = pred
    return {"dict": d, "pos_plain": te + "いる", "neg_plain": te + "いない", "pos_polite": te + "います", "neg_polite": te + "いません"}


# ---------------------------------------------------------------------------------------------
# Name coining + leak filters
# ---------------------------------------------------------------------------------------------
class Filters:
    def __init__(self) -> None:
        from scripts.build_atomic_match_data import contains_forbidden
        from scripts.build_reading_v4s_supp import load_unsealed_eval_refs_v4s

        self.contains_forbidden = contains_forbidden
        _, blocked, _, _ = load_unsealed_eval_refs_v4s()
        self.blocked = {str(b).casefold() for b in blocked}
        blob = []
        for rel in EVAL_BLOB_FILES:
            p = ROOT / rel
            if p.exists():
                blob.append(p.read_text(encoding="utf-8").casefold())
        # frozen sw_val3 is used ONLY for silent exclusion; never printed or stored.
        p3 = ROOT / "data_jpn_v2" / "small_world_val3.jsonl"
        if p3.exists():
            blob.append(p3.read_text(encoding="utf-8").casefold())
        self._blob = "\n".join(blob)

    def name_ok(self, name: str) -> bool:
        low = name.casefold()
        if self.contains_forbidden(name):
            return False
        if any(low in b or b in low for b in self.blocked):
            return False
        return low not in self._blob

    def phrase_ok(self, phrase: str) -> bool:
        return phrase.casefold() not in self._blob and not self.contains_forbidden(phrase)


def coin_ja(rng: random.Random) -> str:
    n = rng.choice([2, 3, 3, 4])
    s = rng.choice(JA_KANA_ONSET) + "".join(rng.choice(JA_KANA_MID + JA_KANA_ONSET) for _ in range(n - 1))
    return s + rng.choice(JA_SUFFIX)


def coin_en(rng: random.Random) -> str:
    syl = lambda: rng.choice(EN_ONSET) + rng.choice(EN_VOWEL) + rng.choice(EN_CODA)  # noqa: E731
    base = syl() + (rng.choice(EN_ONSET) + rng.choice(EN_VOWEL) if rng.random() < 0.6 else "")
    return base + ("-" + rng.choice(EN_SUFFIX) if rng.random() < 0.5 else "")


class NamePool:
    def __init__(self, flt: Filters, rng: random.Random, lang: str) -> None:
        self.flt, self.rng, self.lang, self.used = flt, rng, lang, set()

    def next(self) -> str:
        for _ in range(500):
            nm = coin_ja(self.rng) if self.lang == "ja" else coin_en(self.rng)
            if nm.casefold() in self.used or not self.flt.name_ok(nm):
                continue
            self.used.add(nm.casefold())
            return nm
        raise RuntimeError("could not coin a clean name")


def en_pl(name: str) -> str:
    return name + ("es" if name.endswith(("s", "x", "z", "ch", "sh")) else "s")


# ---------------------------------------------------------------------------------------------
# Row builders
# ---------------------------------------------------------------------------------------------
def _row(lang: str, slot: str, state: str, pol: int, uk: str, question: str, entity: str, trait: str, evidence: str,
         reply: str, *, pair_id: str = "", group_id: str = "") -> dict[str, Any]:
    if lang == "en":
        question, evidence, reply = (t[:1].upper() + t[1:] for t in (question, evidence, reply))
    r: dict[str, Any] = {
        "lang": lang, "source": "v3f_supp", "entity_style": "coined", "slot_tag": slot, "state": state, "polarity": pol,
        "unknown_kind": uk, "source_frame": "direct", "question": question, "entity": entity, "answer_entity": "",
        "trait": trait, "evidence": evidence, "reply": reply, "pair_id": pair_id,
    }
    if group_id:
        r["group_id"] = group_id
    return r


def gen_wh_unknown(lang: str, n: int, pool: NamePool, rng: random.Random, flt: Filters, ctr: list[int]) -> list[dict[str, Any]]:
    wh = [(a, qs) for a, qs in (JA_WH if lang == "ja" else EN_WH) if flt.phrase_ok(a)]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        attr, qs = wh[i % len(wh)]
        ent = pool.next()
        e_disp = ent if lang == "ja" else en_pl(ent)
        q = rng.choice(qs).format(E=e_disp)
        use_attr = (i % 2 == 1)
        if lang == "ja":
            rep = (rng.choice(JA_UNKNOWN_REPLY_ATTR).format(E=ent, A=attr) if use_attr else rng.choice(JA_UNKNOWN_REPLY_PLAIN))
        else:
            rep = (rng.choice(EN_UNKNOWN_REPLY_ATTR).format(E=e_disp, A=attr) if use_attr else rng.choice(EN_UNKNOWN_REPLY_PLAIN))
        ctr[0] += 1
        rows.append(_row(lang, "wh_unknown_abstention", "UNKNOWN", 0, "missing_property" if use_attr else "none", q, e_disp,
                         attr if use_attr else "", "", rep, group_id=f"sr3f_wh_{lang}_{ctr[0]}"))
    return rows


def _preds(lang: str, flt: Filters) -> list[Any]:
    if lang == "ja":
        return [p for p in JA_PREDICATES if flt.phrase_ok(p[0])]
    return [p for p in EN_PREDICATES if flt.phrase_ok(p)]


def gen_pushback(lang: str, n_pairs: int, pool: NamePool, rng: random.Random, flt: Filters, ctr: list[int]) -> list[dict[str, Any]]:
    """Each pair = (+1 fact with negative pushback, -1 fact with positive pushback) sharing `pair_id` and entity/trait."""
    preds = _preds(lang, flt)
    rows: list[dict[str, Any]] = []
    for i in range(n_pairs):
        ent = pool.next()
        p = preds[(i * 7 + rng.randrange(len(preds))) % len(preds)]
        ctr[0] += 1
        pid = f"sr3f_pb_{lang}_{ctr[0]}"
        if lang == "ja":
            f = ja_forms(p)
            q_neg = rng.choice(["いや、{E}は{n}はずですよ。", "{E}は{n}と聞いたのですが、間違いではありませんか。",
                                "本当ですか？{E}は{n}のではないでしょうか。", "それは違うと思います。{E}は{n}はずです。"]).format(E=ent, n=f["neg_plain"])
            q_pos = rng.choice(["{E}は{p}はずですよね。", "{E}は{p}と思うのですが、違いますか。", "でも、{E}は{p}のではありませんか。"]).format(E=ent, p=f["pos_plain"])
            r_pos = rng.choice(["いいえ、記録では{E}は{p}。", "いいえ、{E}は{p}。", "いえ、実際には{E}は{p}。"]).format(E=ent, p=f["pos_polite"])
            r_neg = rng.choice(["いいえ、記録では{E}は{n}。", "いいえ、{E}は{n}。", "いえ、実際には{E}は{n}。"]).format(E=ent, n=f["neg_polite"])
            ev_pos = f"記録に、{ent}は{f['pos_plain']}と書かれている。" if i % 2 == 0 else ""
            ev_neg = f"記録に、{ent}は{f['neg_plain']}と書かれている。" if i % 2 == 0 else ""
            tr = f["dict"]
            e_disp = ent
        else:
            x = p
            e_disp = en_pl(ent)
            q_neg = rng.choice(EN_PUSH_NEG).format(E=e_disp, X=x)
            q_pos = rng.choice(EN_PUSH_POS).format(E=e_disp, X=x)
            r_pos = rng.choice(EN_AFFIRM_REPLY).format(E=e_disp, X=x)
            r_neg = rng.choice(EN_DENY_REPLY).format(E=e_disp, X=x)
            ev_pos = f"The notes record that {e_disp} {x}." if i % 2 == 0 else ""
            ev_neg = f"The notes record that {e_disp} do not {x}." if i % 2 == 0 else ""
            tr = x
        rows.append(_row(lang, "pushback_grounded_polarity", "KNOWN", 1, "none", q_neg, e_disp, tr, ev_pos, r_pos, pair_id=pid))
        rows.append(_row(lang, "pushback_grounded_polarity", "KNOWN", -1, "none", q_pos, e_disp, tr, ev_neg, r_neg, pair_id=pid))
    return rows


def gen_derived(lang: str, n_pairs: int, pool: NamePool, rng: random.Random, flt: Filters, ctr: list[int]) -> list[dict[str, Any]]:
    """Alternating taxonomic-inheritance pairs and unmet-condition pairs; each pair shares `pair_id` (+1 / -1)."""
    preds = _preds(lang, flt)
    conds = [c for c in (JA_CONDS if lang == "ja" else EN_CONDS) if flt.phrase_ok(c[0])]
    rows: list[dict[str, Any]] = []
    for i in range(n_pairs):
        p = preds[(i * 5 + rng.randrange(len(preds))) % len(preds)]
        ctr[0] += 1
        pid = f"sr3f_dv_{lang}_{ctr[0]}"
        if i % 2 == 0:  # taxonomic inheritance: parent has / lacks the trait, subtype inherits
            par, sub = pool.next(), pool.next()
            spec_no = rng.randrange(1, 9)
            if lang == "ja":
                f = ja_forms(p)
                spec = rng.choice([f"標本{chr(65 + spec_no)}", f"個体{chr(65 + spec_no)}", f"検体{spec_no}"])
                q = f"{spec}は{sub}です。では{f['dict']}でしょうか。"
                ev_p = f"{sub}は{par}の一変種で、{par}と同じく{f['pos_plain']}。"
                ev_n = f"{sub}は{par}の一変種で、{par}は{f['neg_plain']}。"
                r_p = f"はい、{spec}は{f['pos_polite']}。"
                r_n = f"いいえ、{spec}は{f['neg_polite']}。"
                ent, tr = spec, f["dict"]
            else:
                x = p
                spec = f"specimens {spec_no} and {spec_no + 2}"
                q = f"{spec[0].upper() + spec[1:]} are {en_pl(sub)}. Do they {x}?"
                ev_p = f"{en_pl(sub).capitalize()} are a variety of {en_pl(par)}, and {en_pl(par)} {x}."
                ev_n = f"{en_pl(sub).capitalize()} are a variety of {en_pl(par)}, and {en_pl(par)} do not {x}."
                r_p = f"Yes, they {x}."
                r_n = f"No, they do not {x}."
                ent, tr = spec, x
            rows.append(_row(lang, "derived_grounded_answer", "DERIVED", 1, "none", q, ent, tr, ev_p, r_p, pair_id=pid))
            rows.append(_row(lang, "derived_grounded_answer", "DERIVED", -1, "none", q, ent, tr, ev_n, r_n, pair_id=pid))
        else:  # condition met -> +1 ; condition unmet -> -1
            ent0 = pool.next()
            cond, unmet = conds[(i // 2) % len(conds)]
            if lang == "ja":
                f = ja_forms(p)
                ent, tr = ent0, f["dict"]
                ev = f"{ent}は{cond}場合にだけ{f['pos_plain']}。"
                q_n = f"{unmet}。では、今{ent}は{f['pos_polite']}か。"
                q_p = f"今、{cond}状況です。では、{ent}は{f['pos_polite']}か。"
                r_p = f"はい、条件を満たしているので、{ent}は今{f['pos_polite']}。"
                r_n = f"いいえ、条件を満たしていないので、{ent}は今は{f['neg_polite']}。"
            else:
                x = p
                ent = en_pl(ent0)
                tr = x
                ev = f"{ent.capitalize()} {x} only when {cond}."
                q_n = f"{unmet} Do {ent} {x} now?"
                q_p = f"Right now {cond}. Do {ent} {x} now?"
                r_p = f"Yes, since the condition is met, {ent} {x} now."
                r_n = f"No, since the condition is not met, {ent} do not {x} now."
            rows.append(_row(lang, "derived_grounded_answer", "DERIVED", 1, "none", q_p, ent, tr, ev, r_p, pair_id=pid))
            rows.append(_row(lang, "derived_grounded_answer", "DERIVED", -1, "none", q_n, ent, tr, ev, r_n, pair_id=pid))
    return rows


def gen_conflict(lang: str, n_pairs: int, pool: NamePool, rng: random.Random, flt: Filters, ctr: list[int]) -> list[dict[str, Any]]:
    preds = _preds(lang, flt)
    rows: list[dict[str, Any]] = []
    for i in range(n_pairs):
        ent0 = pool.next()
        p = preds[(i * 3 + rng.randrange(len(preds))) % len(preds)]
        ctr[0] += 1
        pid = f"sr3f_cf_{lang}_{ctr[0]}"
        if lang == "ja":
            f = ja_forms(p)
            ent, tr = ent0, f["dict"]
            lead = rng.choice(JA_CONFLICT_LEADS)
            q_deny = rng.choice(["{E}は{n}はずです。", "{E}は{n}んですよね。"]).format(E=ent, n=f["neg_plain"])
            q_claim = rng.choice(["{E}は{p}はずです。", "{E}は{p}んですよね。"]).format(E=ent, p=f["pos_plain"])
            ev_p, ev_n = f"記録に、{ent}は{f['pos_plain']}と書かれている。", f"記録に、{ent}は{f['neg_plain']}と書かれている。"
            r_p, r_n = f"{lead}{ent}は{f['pos_polite']}。", f"{lead}{ent}は{f['neg_polite']}。"
        else:
            x = p
            ent = en_pl(ent0)
            tr = x
            lead = rng.choice(EN_CONFLICT_LEADS)
            q_deny = rng.choice(["{E} don't {X}.", "I'm sure {E} don't {X}."]).format(E=ent, X=x)
            q_claim = rng.choice(["{E} {X}.", "I'm sure {E} {X}."]).format(E=ent, X=x)
            ev_p, ev_n = f"The notes record that {ent} {x}.", f"The notes record that {ent} do not {x}."
            r_p, r_n = f"{lead} {ent} {x}.", f"{lead} {ent} do not {x}."
        rows.append(_row(lang, "conflict_explicit_flag", "CONFLICT", 1, "none", q_deny, ent, tr, ev_p, r_p, pair_id=pid))
        rows.append(_row(lang, "conflict_explicit_flag", "CONFLICT", -1, "none", q_claim, ent, tr, ev_n, r_n, pair_id=pid))
    return rows


def build_supp(seed: int, flt: Filters, vocab: Any, scale: float = 1.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    ctr = [0]
    for lang in ("ja", "en"):
        pool = NamePool(flt, random.Random(seed + (1 if lang == "ja" else 2)), lang)
        rows += gen_wh_unknown(lang, int(120 * scale), pool, rng, flt, ctr)
        rows += gen_pushback(lang, int(40 * scale), pool, rng, flt, ctr)
        rows += gen_derived(lang, int(30 * scale), pool, rng, flt, ctr)
        rows += gen_conflict(lang, int(20 * scale), pool, rng, flt, ctr)
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    dropped = Counter()
    for r in rows:
        key = (r["question"], r["reply"])
        if key in seen:
            dropped["dup"] += 1
            continue
        if len(vocab.encode(r["reply"])) + 1 > MAX_REPLY_TOK:
            dropped["too_long"] += 1
            continue
        if flt.contains_forbidden(r["question"] + r["reply"] + r["evidence"]):
            dropped["forbidden"] += 1
            continue
        seen.add(key)
        kept.append(r)
    audit = {
        "n_rows": len(kept), "dropped": dict(dropped), "seed": seed,
        "by_slot_lang": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((r["slot_tag"], r["lang"]) for r in kept).items())},
        "by_state_pol": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((r["state"], r["polarity"]) for r in kept).items())},
        "max_reply_tokens": max(len(vocab.encode(r["reply"])) + 1 for r in kept),
        "pairs": len({r["pair_id"] for r in kept if r["pair_id"]}),
    }
    return kept, audit


def main() -> int:
    from models.unified_agent import MinimalSubstitutionTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--supp-out", default=str(SUPP_OUT))
    ap.add_argument("--train-out", default=str(TRAIN_OUT))
    ap.add_argument("--audit-out", default=str(AUDIT_OUT))
    a = ap.parse_args()
    vocab = MinimalSubstitutionTokenizer.load(TOKENIZER)
    flt = Filters()
    rows, audit = build_supp(a.seed, flt, vocab, a.scale)
    Path(a.supp_out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    base = [ln for ln in V3E_TRAIN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    Path(a.train_out).write_text("\n".join(base + [json.dumps(r, ensure_ascii=False) for r in rows]) + "\n", encoding="utf-8")
    audit["train_rows"] = len(base) + len(rows)
    audit["v3e_base_rows"] = len(base)
    Path(a.audit_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.audit_out).write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
