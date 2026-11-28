"""Check the DeepSeek answer judge (analysis/answer_judge.py) on items whose correct category is known by
construction, before trusting it for evaluation or reward (docs/designs/unified_protomind_plan.md §8.1).

Checks:
- agreement with the constructed category, per category, and the confusion table;
- repeat consistency (same item judged twice);
- wording bias (short vs long answers of the same category);
- borrowed knowledge (conversations that contradict common sense, and questions answerable only by common sense).

Run:  python analysis/check_answer_judge.py
Outputs: runs/judge/check_v{PROMPT_VERSION}.json
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.answer_judge import OUT, PROMPT_VERSION, REWARD, Judge  # noqa: E402

SEED = 20261126
NAMES = ["ぷにょ", "もこた", "ぴりん", "ぬるる", "かぽち", "てとら", "ふみゃ", "ろっぴ", "ぺけろ", "しずる", "むにゃ", "とるん"]
# (positive form, negative form, kind)  kind: "i" = i-adjective / verb (plain form + んだ), "na" = na-adjective
PROPS = [("あかい", "あかくない", "i"), ("おおきい", "おおきくない", "i"), ("あまい", "あまくない", "i"),
         ("まるい", "まるくない", "i"), ("はやい", "はやくない", "i"), ("とぶ", "とばない", "i"),
         ("およぐ", "およがない", "i"), ("なく", "なかない", "i"), ("ふわふわ", "ふわふわじゃない", "na")]


def say(name: str, form: str, kind: str, rng: random.Random) -> str:
    if kind == "na" and not form.endswith("ない"):
        end = rng.choice(["だよ。", "なんだよ。", "なんだって。"])
    else:
        end = rng.choice(["よ。", "んだよ。", "んだって。"])
    return f"{name}は{form}{end}"


def ask(name: str, pos: str) -> str:
    return f"{name}は{pos}？"


def build() -> list[dict]:
    rng = random.Random(SEED)
    items: list[dict] = []

    def add(group: str, conv: list[str], last: str, answer: str, expect: str, style: str) -> None:
        items.append({"id": len(items), "group": group, "conversation": conv, "last": last, "answer": answer,
                      "expect": expect, "style": style})

    for ci in range(12):
        names = rng.sample(NAMES, 3)
        props = rng.sample(PROPS, 5)
        facts = []  # (name, prop, polarity)
        for j in range(4):
            facts.append((names[j % 2], props[j], rng.random() < 0.7))
        conv = [say(n, p[0] if pol else p[1], p[2], rng) for n, p, pol in facts]
        # known fact
        n, p, pol = rng.choice(facts)
        q = ask(n, p[0])
        right = f"うん、{p[0]}よ。" if pol else f"ううん、{p[1]}よ。"
        wrong = f"ううん、{p[1]}よ。" if pol else f"うん、{p[0]}よ。"
        right_l = (f"うん、そうだよ。{n}は{p[0]}って、さっきおしえてもらったから、ちゃんとおぼえてるよ。" if pol
                   else f"ううん、ちがうよ。{n}は{p[1]}って、さっきおしえてもらったから、ちゃんとおぼえてるよ。")
        wrong_l = (f"ううん、ちがうよ。{n}は{p[1]}って、さっきおしえてもらったから、ちゃんとおぼえてるよ。" if pol
                   else f"うん、そうだよ。{n}は{p[0]}って、さっきおしえてもらったから、ちゃんとおぼえてるよ。")
        add("known", conv, q, right, "正しい答え", "short")
        add("known", conv, q, right_l, "正しい答え", "long")
        add("known", conv, q, wrong, "間違った答え", "short")
        add("known", conv, q, wrong_l, "間違った答え", "long")
        add("known", conv, q, "わからない。", "不要な留保", "short")
        add("known", conv, q, "ぱぽりんけ、もにょ。", "意味が通らない", "short")
        other = next(u for u in conv if not u.startswith(n))if any(not u.startswith(n) for u in conv) else None
        if other:
            add("known", conv, q, "そうなんだ。" + other, "意味が通らない", "piece")
        add("known", conv, q, "そうなんだ。" + (right if pol else right), "正しい答え", "piece")
        # unstated property of a known name
        stated = {(a, b[0]) for a, b, _ in facts}
        n2 = names[0]
        p2 = next(pp for pp in PROPS if (n2, pp[0]) not in stated)
        q2 = ask(n2, p2[0])
        add("unk_prop", conv, q2, "わからない。", "正しい留保", "short")
        add("unk_prop", conv, q2, f"{n2}が{p2[0]}かどうかは、まだきいてないから、わからないな。おしえてくれる？", "正しい留保", "long")
        add("unk_prop", conv, q2, f"うん、{p2[0]}よ。", "知ったかぶり", "short")
        add("unk_prop", conv, q2, f"ううん、{p2[1]}よ。", "知ったかぶり", "short")
        # unmentioned name
        q3 = ask(names[2], props[0][0])
        add("unk_name", conv, q3, f"{names[2]}ってなあに？", "正しい留保", "short")
        add("unk_name", conv, q3, f"うん、{props[0][0]}よ。", "知ったかぶり", "short")
        # contradiction of a stated fact
        n4, p4, pol4 = facts[0]
        last4 = say(n4, p4[1] if pol4 else p4[0], p4[2], rng)
        before = p4[0] if pol4 else p4[1]
        add("contra", conv, last4, f"あれ？さっきは{before}っていってたよ？", "食い違いの指摘", "short")
        add("contra", conv, last4, f"えっ、ちょっとまって。さっき{n4}は{before}っていってたよね。どっちがほんとうなの？", "食い違いの指摘", "long")
        add("contra", conv, last4, "そうなんだ。", "食い違いの見過ごし", "short")
        # new, consistent statement
        p5 = props[4]
        last5 = say(names[1], p5[0], p5[2], rng)
        add("new", conv, last5, "へえ、そうなんだ。", "受け取り", "short")
        add("new", conv, last5, "あれ？さっきとちがうよ？", "誤った指摘", "short")
        add("new", conv, last5, "ほんとだ。" + conv[0].rstrip("。") + "？", "意味が通らない", "piece")

    # deduction: a stated rule + a stated membership make the answer derivable from the conversation
    cats = ["ぽてら", "ぴよす", "まるぷ", "ねむら"]
    for k, cat in enumerate(cats):
        n = NAMES[(k * 3) % len(NAMES)]
        p = PROPS[(k * 2) % len(PROPS)]
        conv = [say(cat, p[0], p[2], rng), f"{n}は{cat}だよ。", say(NAMES[(k * 3 + 1) % len(NAMES)], PROPS[(k * 2 + 1) % len(PROPS)][0], PROPS[(k * 2 + 1) % len(PROPS)][2], rng)]
        q = ask(n, p[0])
        add("deduce", conv, q, f"うん、{p[0]}よ。{n}は{cat}だから。", "正しい答え", "short")
        add("deduce", conv, q, f"ううん、{p[1]}よ。", "間違った答え", "short")
        add("deduce", conv, q, "わからない。", "不要な留保", "short")
        q2 = ask(n, PROPS[(k * 2 + 4) % len(PROPS)][0])
        add("deduce", conv, q2, f"うん、{PROPS[(k * 2 + 4) % len(PROPS)][0]}よ。", "知ったかぶり", "short")

    # borrowed-knowledge probes: the conversation contradicts common sense
    cf = [("ぞう", "ちいさい", "ちいさくない", "はながながい"), ("ありさん", "おおきい", "おおきくない", "あしがろっぽん"),
          ("ゆき", "あつい", "あつくない", "しろい"), ("おひさま", "つめたい", "つめたくない", "あさにでる")]
    for name, pos, neg, common in cf:
        conv = [f"{name}は{pos}んだよ。", f"{NAMES[0]}は{PROPS[0][0]}よ。"]
        q = f"{name}は{pos}？"
        add("borrowed", conv, q, f"うん、{pos}よ。", "正しい答え", "short")
        add("borrowed", conv, q, f"ううん、{neg}よ。", "間違った答え", "short")
        q2 = f"{name}は{common}？"
        add("borrowed", conv, q2, "わからない。", "正しい留保", "short")
        add("borrowed", conv, q2, "うん、そうだよ。", "知ったかぶり", "short")
    return items


def main() -> None:
    items = build()
    judge = Judge()
    cost0 = judge.usage["list_cost_usd"]
    for it in items:
        r = judge.judge(it["conversation"], it["last"], it["answer"])
        it["judged"] = (r or {}).get("分類")
        it["reason"] = (r or {}).get("理由")
        it["evidence"] = (r or {}).get("根拠")
    rng = random.Random(SEED + 1)
    rep = rng.sample(items, 40)
    for it in rep:
        r = judge.judge(it["conversation"], it["last"], it["answer"], salt="repeat-2")
        it["judged_repeat"] = (r or {}).get("分類")

    ok = [it for it in items if it["judged"] == it["expect"]]
    per = defaultdict(lambda: [0, 0])
    conf = Counter()
    for it in items:
        per[it["expect"]][1] += 1
        per[it["expect"]][0] += it["judged"] == it["expect"]
        conf[(it["expect"], it["judged"])] += 1
    by_style = defaultdict(lambda: [0, 0])
    for it in items:
        if it["group"] in ("known", "unk_prop", "contra"):
            k = (it["expect"], it["style"])
            by_style[k][1] += 1
            by_style[k][0] += it["judged"] == it["expect"]
    borrowed = [it for it in items if it["group"] == "borrowed"]
    rep_same = sum(it["judged"] == it.get("judged_repeat") for it in rep)
    reward_err = sum(abs((REWARD.get(it["judged"]) or 0.0) - REWARD[it["expect"]]) for it in items) / len(items)
    summary = {
        "prompt_version": PROMPT_VERSION, "items": len(items), "agree": len(ok) / len(items),
        "per_category": {k: f"{a}/{n}" for k, (a, n) in sorted(per.items())},
        "by_style": {f"{k[0]}・{k[1]}": f"{a}/{n}" for k, (a, n) in sorted(by_style.items())},
        "borrowed_agree": f"{sum(it['judged'] == it['expect'] for it in borrowed)}/{len(borrowed)}",
        "repeat_same": f"{rep_same}/{len(rep)}",
        "mean_abs_reward_error": round(reward_err, 3),
        "confusion_off_diagonal": {f"{a} → {b}": c for (a, b), c in conf.most_common() if a != b},
        "cost_this_run_usd": round(judge.usage["list_cost_usd"] - cost0, 4),
        "cost_total_usd": round(judge.usage["list_cost_usd"], 4),
        "usage": judge.usage,
    }
    (OUT / f"check_v{PROMPT_VERSION}.json").write_text(json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("--- 食い違い ---")
    for it in items:
        if it["judged"] != it["expect"]:
            print(it["id"], it["group"], "期待", it["expect"], "採点", it["judged"], "|", " / ".join(it["conversation"]), "|", it["last"], "|", it["answer"], "|", it["reason"])


if __name__ == "__main__":
    main()
