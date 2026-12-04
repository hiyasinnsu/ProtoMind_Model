"""内部判断（①）の失敗箇所を、取り置きを使わずに合成文で切り分ける診断スクリプト（v7.2）。

架空の 3 領域 × 日英（各 5 問、計 30 問）を `read_document` で読ませ、問いへの内部状態を
`statistical` / `neural` / `hybrid` の 3 方式で記録し、誤りを次の 3 つに分ける:

- (a) `not_in_ltm`: 問いの主語にあたる概念に、記憶（LTM）上の主張が 1 件もない
- (b) `resolve_entity` / `resolve_element`: 記憶にはあるが、問いの命題が別の対象 ID、または記憶にない要素 ID に解決された
- (c) `state_logic`: 問いの (対象, 要素) が記憶の主張と一致しているのに、状態・極性が期待と違う

`unknown_absent` は「分からない」へ逃げるだけで正解になる種別なので、方式ごとの「分からない」率も出す
（原則 10: 知っているのに知らないと言う逃避も測る）。

練習 4 領域・`diverse_prose_v71`・取り置き（`holdout_internal_v72.json`）の語と問題は使わない。
API 呼び出しなし。期待状態は `analysis/thinking_gate/criteria_v1.json` の定義を読むだけ（変更しない）。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CRITERIA_PATH = ROOT / "analysis" / "thinking_gate" / "criteria_v1.json"

# 各領域: 前提の文（自然な文型を混ぜる: 関係節・代名詞・否定・融合否定・上位概念の性質）
DOMAINS: list[dict[str, Any]] = [
    {
        "id": "velbrin", "lang": "en", "subject": "velbrins",
        "prose": [
            "Velbrins are freshwater fish. Velbrins have blue fins. They feed on algae at dawn. "
            "Velbrins do not lay eggs in winter. Freshwater fish breathe through gills."
        ],
        "cases": [
            ("known_fact", "Do velbrins have blue fins?", "yes"),
            ("known_fact", "Do velbrins lay eggs in winter?", "no"),
            ("derived_inheritance", "Do velbrins breathe through gills?", "yes"),
            ("contradiction_detect", "Velbrins do not have blue fins.", None),
            ("unknown_absent", "How long do velbrins live?", None),
        ],
    },
    {
        "id": "corran", "lang": "en", "subject": "corran stones",
        "prose": [
            "Corran stones are volcanic rocks found near old craters. Corran stones float on water. "
            "They cannot conduct electricity. Volcanic rocks form from cooled lava."
        ],
        "cases": [
            ("known_fact", "Do corran stones float on water?", "yes"),
            ("known_fact", "Can corran stones conduct electricity?", "no"),
            ("derived_inheritance", "Do corran stones form from cooled lava?", "yes"),
            ("contradiction_detect", "Corran stones can conduct electricity.", None),
            ("unknown_absent", "What color are corran stones?", None),
        ],
    },
    {
        "id": "lanternmoss", "lang": "en", "subject": "lantern moss",
        "prose": [
            "Lantern moss, which grows on old stone walls, glows faintly at night. It is a kind of moss. "
            "Mosses need damp air to grow. Lantern moss doesn't grow in deserts."
        ],
        "cases": [
            ("known_fact", "Does lantern moss glow faintly at night?", "yes"),
            ("known_fact", "Does lantern moss grow in deserts?", "no"),
            ("derived_inheritance", "Does lantern moss need damp air to grow?", "yes"),
            ("contradiction_detect", "Lantern moss grows in deserts.", None),
            ("unknown_absent", "Is lantern moss edible?", None),
        ],
    },
    {
        "id": "mizuhari", "lang": "ja", "subject": "ミズハリ",
        "prose": [
            "ミズハリは淡水魚です。ミズハリは青いひれを持っています。夜明けに藻を食べます。"
            "ミズハリは冬には卵を産みません。淡水魚はえらで呼吸します。"
        ],
        "cases": [
            ("known_fact", "ミズハリは青いひれを持っていますか？", "yes"),
            ("known_fact", "ミズハリは冬に卵を産みますか？", "no"),
            ("derived_inheritance", "ミズハリはえらで呼吸しますか？", "yes"),
            ("contradiction_detect", "ミズハリは青いひれを持っていません。", None),
            ("unknown_absent", "ミズハリは何年くらい生きますか？", None),
        ],
    },
    {
        "id": "koranseki", "lang": "ja", "subject": "コランセキ",
        "prose": [
            "コランセキは古い火口の近くで見つかる火山岩です。コランセキは水に浮きます。"
            "電気は通しません。火山岩は冷えた溶岩からできます。"
        ],
        "cases": [
            ("known_fact", "コランセキは水に浮きますか？", "yes"),
            ("known_fact", "コランセキは電気を通しますか？", "no"),
            ("derived_inheritance", "コランセキは冷えた溶岩からできますか？", "yes"),
            ("contradiction_detect", "コランセキは電気を通します。", None),
            ("unknown_absent", "コランセキは何色ですか？", None),
        ],
    },
    {
        "id": "rantangoke", "lang": "ja", "subject": "ランタンゴケ",
        "prose": [
            "ランタンゴケは古い石垣に生えるコケの一種で、夜になるとかすかに光ります。"
            "コケは湿った空気の中で育ちます。ランタンゴケは砂漠では育ちません。"
        ],
        "cases": [
            ("known_fact", "ランタンゴケは夜にかすかに光りますか？", "yes"),
            ("known_fact", "ランタンゴケは砂漠で育ちますか？", "no"),
            ("derived_inheritance", "ランタンゴケは湿った空気の中で育ちますか？", "yes"),
            ("contradiction_detect", "ランタンゴケは砂漠で育ちます。", None),
            ("unknown_absent", "ランタンゴケは食べられますか？", None),
        ],
    },
]


# 変種 A: 同じ事実・同じ前提のまま、問いだけを言い換える（種別・答えは基本の問いと同じ並び）
# 変種 B: 同じ事実・同じ問いのまま、前提を複文にし、関係のない文を挟む
VARIANTS: dict[str, dict[str, Any]] = {
    "velbrin": {
        "A_cases": [
            "Are the fins of velbrins blue?",
            "Is it true that velbrins lay eggs during the winter?",
            "Can velbrins breathe using gills?",
            "The fins of velbrins are not blue.",
            "What is the lifespan of a velbrin?",
        ],
        "B_prose": [
            "Velbrins, which most anglers have never seen, are freshwater fish. Along with their slender bodies, "
            "velbrins have blue fins. Every morning at dawn, they feed on algae near the riverbank. During winter, "
            "velbrins do not lay eggs, and they rest under rocks. Freshwater fish, as biologists explain, breathe through gills."
        ],
    },
    "corran": {
        "A_cases": [
            "Will a corran stone float if you put it in water?",
            "Do corran stones let electricity pass through them?",
            "Are corran stones made from cooled lava?",
            "Electricity passes through corran stones easily.",
            "Are corran stones heavy?",
        ],
        "B_prose": [
            "Corran stones, which hikers often collect near old craters, are volcanic rocks. When dropped into a lake, "
            "corran stones float on water. Unlike metals, they cannot conduct electricity. Geologists say that volcanic "
            "rocks form from cooled lava."
        ],
    },
    "lanternmoss": {
        "A_cases": [
            "At night, does lantern moss give off a faint glow?",
            "Can lantern moss be found growing in deserts?",
            "Does lantern moss require damp air in order to grow?",
            "You can find lantern moss growing in deserts.",
            "How tall does lantern moss get?",
        ],
        "B_prose": [
            "Lantern moss is found on old stone walls in quiet villages, and it glows faintly at night. It is a kind of moss. "
            "In damp valleys, travelers often notice it. Mosses need damp air to grow. Even so, lantern moss doesn't grow in deserts."
        ],
    },
    "mizuhari": {
        "A_cases": [
            "ミズハリのひれは青いですか？",
            "冬の間、ミズハリは卵を産むのですか？",
            "ミズハリはえらを使って呼吸できますか？",
            "ミズハリのひれは青くありません。",
            "ミズハリの寿命はどのくらいですか？",
        ],
        "B_prose": [
            "ミズハリは、釣り人もめったに見かけない淡水魚です。細長い体に加えて、ミズハリは青いひれを持っています。"
            "毎朝夜明けになると、岸の近くで藻を食べます。冬になると、ミズハリは卵を産まずに石の下で休みます。"
            "生物学者によれば、淡水魚はえらで呼吸します。"
        ],
    },
    "koranseki": {
        "A_cases": [
            "コランセキを水に入れると浮かびますか？",
            "コランセキに電気は流れますか？",
            "コランセキは冷えた溶岩でできているのですか？",
            "コランセキには電気がよく流れます。",
            "コランセキは重いですか？",
        ],
        "B_prose": [
            "コランセキは、登山者が古い火口の近くでよく拾う火山岩です。湖に落とすと、コランセキは水に浮きます。"
            "金属と違って、電気は通しません。地質学者によると、火山岩は冷えた溶岩からできます。"
        ],
    },
    "rantangoke": {
        "A_cases": [
            "夜になると、ランタンゴケはぼんやり光りますか？",
            "ランタンゴケは砂漠でも生えますか？",
            "ランタンゴケが育つには湿った空気が必要ですか？",
            "ランタンゴケは砂漠でもよく育ちます。",
            "ランタンゴケの高さはどのくらいですか？",
        ],
        "B_prose": [
            "ランタンゴケは静かな村の古い石垣に見られ、夜になるとかすかに光ります。ランタンゴケはコケの一種です。"
            "湿った谷では、旅人がよくそれに気づきます。コケは湿った空気の中で育ちます。"
            "それでも、ランタンゴケは砂漠では育ちません。"
        ],
    },
}


# 変種 C（2026-12-04、照合器の学習の前に固定）: 新しい架空 6 領域。前提は基本と同じ単純な文、問いは
# 教材の生成指示文に挙げていない言い換えの型（間接疑問・確認の付け足し・前置きの談話・くだけた省略・
# 語彙の言い換え）で書く。教材と同じ型の A とは別に、未見の言い換えへの一般化を見る。
DOMAINS_C: list[dict[str, Any]] = [
    {
        "id": "dravel", "lang": "en", "subject": "dravels",
        "prose": [
            "Dravels are tree frogs. Dravels have orange toes. They sing after heavy rain. "
            "Dravels do not sleep in water. Tree frogs climb with sticky pads."
        ],
        "cases": [
            ("known_fact", "I was wondering whether dravels' toes are orange.", "yes"),
            ("known_fact", "Dravels, do they doze off in the water?", "no"),
            ("derived_inheritance", "Do you happen to know if a dravel uses sticky pads for climbing?", "yes"),
            ("contradiction_detect", "Honestly, a dravel's toes aren't orange at all.", None),
            ("unknown_absent", "How heavy is a dravel?", None),
        ],
    },
    {
        "id": "pellix", "lang": "en", "subject": "pellix shells",
        "prose": [
            "Pellix shells are sea snail shells found on rocky shores. Pellix shells sink in water. "
            "They cannot bend. Sea snail shells are made of calcium."
        ],
        "cases": [
            ("known_fact", "Drop a pellix shell into the sea and it goes down to the bottom, right?", "yes"),
            ("known_fact", "Pellix shells are flexible, aren't they?", "no"),
            ("derived_inheritance", "Is calcium what a pellix shell is built from?", "yes"),
            ("contradiction_detect", "You know, pellix shells bend quite easily.", None),
            ("unknown_absent", "What do pellix shells smell like?", None),
        ],
    },
    {
        "id": "quorna", "lang": "en", "subject": "quorna vines",
        "prose": [
            "Quorna vines are climbing plants on garden fences. Quorna vines bloom in early spring. "
            "Quorna vines don't survive frost. Climbing plants need support to grow upward."
        ],
        "cases": [
            ("known_fact", "Early spring is when quorna vines flower, isn't it?", "yes"),
            ("known_fact", "I heard quorna vines make it through frost fine. Is that so?", "no"),
            ("derived_inheritance", "Quorna vines need something to lean on to grow upward?", "yes"),
            ("contradiction_detect", "Frost doesn't bother quorna vines one bit.", None),
            ("unknown_absent", "Are quorna vines poisonous to cats?", None),
        ],
    },
    {
        "id": "hosigai", "lang": "ja", "subject": "ホシガイ",
        "prose": [
            "ホシガイは岩の多い海岸で見つかる巻貝の殻です。ホシガイは水に沈みます。"
            "ホシガイは曲がりません。巻貝の殻はカルシウムでできています。"
        ],
        "cases": [
            ("known_fact", "ホシガイって、海に落としたら底まで沈んじゃうんだっけ？", "yes"),
            ("known_fact", "ホシガイはぐにゃっと曲がるかどうか知ってる？", "no"),
            ("derived_inheritance", "ちなみに、ホシガイの材料はカルシウムなのかな？", "yes"),
            ("contradiction_detect", "実はね、ホシガイって簡単にしなるんだよ。", None),
            ("unknown_absent", "ホシガイはどんなにおいがしますか？", None),
        ],
    },
    {
        "id": "tobikaeru", "lang": "ja", "subject": "トビカエル",
        "prose": [
            "トビカエルは木にすむカエルです。トビカエルはだいだい色の指を持っています。大雨のあとに鳴きます。"
            "トビカエルは水の中では眠りません。木にすむカエルは吸盤で木に登ります。"
        ],
        "cases": [
            ("known_fact", "トビカエルの指がだいだい色かどうか、気になってるんだけど。", "yes"),
            ("known_fact", "トビカエルって、水の中でうとうとしたりする？", "no"),
            ("derived_inheritance", "そういえば、トビカエルも吸盤を使って木を登るのでしょうか。", "yes"),
            ("contradiction_detect", "正直に言うと、トビカエルの指はだいだい色なんかじゃないよ。", None),
            ("unknown_absent", "トビカエルの体重はどれくらいですか？", None),
        ],
    },
    {
        "id": "tsurukusa", "lang": "ja", "subject": "ツルクサ",
        "prose": [
            "ツルクサは庭の柵にからまるつる植物です。ツルクサは春のはじめに花を咲かせます。"
            "ツルクサは霜に耐えられません。つる植物は上に伸びるのに支えが必要です。"
        ],
        "cases": [
            ("known_fact", "春先って、ツルクサの花が開く時期だよね？", "yes"),
            ("known_fact", "ツルクサは霜が降りても平気だって聞いたけど、本当？", "no"),
            ("derived_inheritance", "ツルクサが上へ伸びるには、何かにつかまる必要がある？", "yes"),
            ("contradiction_detect", "霜なんて、ツルクサには全然こたえないよ。", None),
            ("unknown_absent", "ツルクサは猫にとって毒ですか？", None),
        ],
    },
]


def _domain_view(dom: dict[str, Any], variant: str) -> tuple[list[str], list[tuple[str, str, str | None]]]:
    if variant in ("base", "C"):
        return dom["prose"], dom["cases"]
    v = VARIANTS[dom["id"]]
    if variant == "A":
        return dom["prose"], [(c[0], q, c[2]) for c, q in zip(dom["cases"], v["A_cases"])]
    if variant == "B":
        return v["B_prose"], dom["cases"]
    raise ValueError(variant)


def _expect_ok(cat: str, answer: str | None, st: int, pol: int, exp_all: dict[str, Any]) -> bool:
    exp = exp_all[cat]
    if st not in exp["states"]:
        return False
    if exp["check_polarity"]:
        return pol == (1 if answer == "yes" else -1)
    return True


def _ltm_snapshot(agent: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reg = agent.core.registry
    ltm = agent.core.ltm
    claims: list[dict[str, Any]] = []
    for (cid, el), recs in ltm.claims.items():
        for r in recs:
            if r.superseded:
                continue
            claims.append({
                "entity_id": int(cid), "entity": reg.concept_name(cid),
                "element_id": int(el), "element": reg.element_surface(el) or reg.element_name(el),
                "polarity": int(r.polarity),
                "doc_id": r.doc_id,
                "raw_text": r.raw_text,
            })
    isa = [
        {"sub": reg.concept_name(s), "sup": reg.concept_name(p), "sub_id": int(s), "sup_id": int(p)}
        for (s, p) in ltm.is_a_claims.keys()
    ]
    return claims, isa


def _prop_view(agent: Any, p: Any) -> dict[str, Any]:
    reg = agent.core.registry
    return {
        "act": int(p.speech_act),
        "entity_id": None if p.entity_id is None else int(p.entity_id),
        "entity": None if p.entity_id is None else reg.concept_name(p.entity_id),
        "element_id": None if p.element_id is None else int(p.element_id),
        "element": None if p.element_id is None else (reg.element_surface(p.element_id) or reg.element_name(p.element_id)),
        "polarity": int(p.polarity),
        "target": None if getattr(p, "target_entity_id", None) is None else reg.concept_name(p.target_entity_id),
    }


def _bucket(
    category: str,
    subject: str,
    claims: list[dict[str, Any]],
    isa: list[dict[str, Any]],
    q_props: list[dict[str, Any]],
) -> str:
    if not q_props:
        return "no_props_captured"
    subj = subject.lower()

    def _is_subj(name: str | None) -> bool:
        return bool(name) and (subj in name.lower() or name.lower() in subj)

    subj_ids = {c["entity_id"] for c in claims if _is_subj(c["entity"])}
    if not subj_ids:
        return "not_in_ltm"
    q_with_ent = [q for q in q_props if q["entity_id"] in subj_ids]
    if not q_with_ent:
        return "resolve_entity"
    claim_keys = {(c["entity_id"], c["element_id"]) for c in claims if c["element_id"] != -1}
    if category == "derived_inheritance":
        # 主張は親の側にある: 上位関係の辺 → 親の主張 → 問いの要素との一致、の順に分ける
        anc: set[int] = set()
        frontier = set(subj_ids)
        for _ in range(4):
            nxt = {e["sup_id"] for e in isa if e["sub_id"] in frontier} - anc - subj_ids
            if not nxt:
                break
            anc |= nxt
            frontier = nxt
        if not anc:
            return "no_isa_edge"
        if not any(c["entity_id"] in anc and c["element_id"] != -1 for c in claims):
            return "parent_claim_missing"
        if not any((a, q["element_id"]) in claim_keys for a in anc for q in q_with_ent):
            return "resolve_element"
        return "state_logic"
    if not any((q["entity_id"], q["element_id"]) in claim_keys for q in q_with_ent):
        return "resolve_element"
    return "state_logic"


def run(model_dir: Path, modes: list[str], max_new_tokens: int, variant: str = "base", matcher: Path | None = None) -> dict[str, Any]:
    import torch

    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    exp_all = json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))["internal_state_expectations"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(model_dir, device=dev)
    if matcher is not None:
        agent.attach_atomic_matcher(matcher)

    captured: list[list[Any]] = []
    orig_extract = agent._extract_turn_props_with_mode

    def _capturing(*a: Any, **k: Any) -> list[Any]:
        out = orig_extract(*a, **k)
        captured.append(list(out))
        return out

    agent._extract_turn_props_with_mode = _capturing  # type: ignore[method-assign]

    rows: list[dict[str, Any]] = []
    for mode in modes:
        agent.extractor_mode = mode
        for dom in (DOMAINS_C if variant == "C" else DOMAINS):
            prose, cases = _domain_view(dom, variant)
            for ci, (cat, prompt, answer) in enumerate(cases):
                agent.reset_conversation(clear_memory=True)
                read_held = 0
                for i, para in enumerate(prose):
                    rep_doc = agent.read_document(para, doc_id=f"trace_{dom['id']}_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                    read_held += int((rep_doc or {}).get("contradictions_held", 0))
                claims, isa = _ltm_snapshot(agent)
                captured.clear()
                reply, tb = agent.respond(prompt, n_candidates=1, temperature=0.55, max_new_tokens=max_new_tokens)
                q_props = [_prop_view(agent, p) for p in (captured[-1] if captured else [])]
                st, pol = int(tb.epistemic_state), int(tb.polarity)
                ok = _expect_ok(cat, answer, st, pol, exp_all)
                rows.append({
                    "mode": mode, "variant": variant, "domain": dom["id"], "lang": dom["lang"], "case": ci, "category": cat,
                    "prompt": prompt, "answer": answer, "state": st, "polarity": pol,
                    "rule_id": str(getattr(tb, "rule_id", "")), "ok": ok,
                    "bucket": None if ok else _bucket(cat, dom["subject"], claims, isa, q_props),
                    "props_captured": bool(q_props),
                    "read_contradictions_held": read_held,
                    "q_props": q_props, "ltm_claims": claims, "ltm_is_a": isa, "reply": reply or "",
                })
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"rows": rows}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        by_cat: dict[str, dict[str, Any]] = {}
        for cat in sorted({r["category"] for r in rs}):
            cr = [r for r in rs if r["category"] == cat]
            by_cat[cat] = {
                "ok": sum(r["ok"] for r in cr), "n": len(cr),
                "ja": f"{sum(r['ok'] for r in cr if r['lang'] == 'ja')}/{sum(r['lang'] == 'ja' for r in cr)}",
                "en": f"{sum(r['ok'] for r in cr if r['lang'] == 'en')}/{sum(r['lang'] == 'en' for r in cr)}",
                "states": dict(Counter(f"{r['state']},{r['polarity']}" for r in cr)),
            }
        buckets: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rs:
            if not r["ok"]:
                buckets[r["lang"]][r["bucket"]] += 1
        non_unk_cats = [r for r in rs if r["category"] != "unknown_absent"]
        out[mode] = {
            "ok": sum(r["ok"] for r in rs), "n": len(rs),
            "unknown_rate_on_answerable": round(sum(r["state"] == 2 for r in non_unk_cats) / max(1, len(non_unk_cats)), 4),
            # Wrong answers are counted apart from escapes to "unknown" (Principle #10: both must be visible)
            "wrong_polarity_on_answerable": sum(
                1 for r in non_unk_cats
                if r["answer"] in ("yes", "no") and r["state"] in (0, 1) and r["polarity"] == (-1 if r["answer"] == "yes" else 1)
            ),
            "false_answer_on_unknown": sum(1 for r in rs if r["category"] == "unknown_absent" and r["state"] in (0, 1)),
            # The synthetic documents contain no contradiction: anything held back while reading is lost memory
            "read_contradictions_held_per_domain": {r["domain"]: r.get("read_contradictions_held", 0) for r in rs if r["case"] == 0},
            "rule_ids": dict(Counter(r["rule_id"] or "-" for r in rs)),
            "ok_ja_en": [sum(r["ok"] for r in rs if r["lang"] == "ja"), sum(r["ok"] for r in rs if r["lang"] == "en")],
            "by_category": by_cat,
            "fail_buckets": {k: dict(v) for k, v in buckets.items()},
            "ltm_claims_per_domain": {
                f"{r['domain']}": len(r["ltm_claims"]) for r in rs if r["case"] == 0
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--modes", default="statistical,neural,hybrid")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--variant", choices=("base", "A", "B", "C"), default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--matcher", default="", help="Path to atomic_matcher.pt to attach (optional)")
    args = ap.parse_args()
    t0 = time.time()
    res = run(Path(args.model_dir), [m.strip() for m in args.modes.split(",") if m.strip()], args.max_new_tokens, args.variant, Path(args.matcher) if args.matcher else None)
    res["variant"] = args.variant
    res["summary"] = summarize(res["rows"])
    res["model_dir"] = args.model_dir
    res["matcher"] = args.matcher
    res["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
