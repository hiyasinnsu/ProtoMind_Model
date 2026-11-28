"""Phase 12 v3 stage 7: caregiver DeepSeek (opencode-go deepseek-v4.1-flash only) corrects / questions.

Conditions (same number of caregiver turns, same facts available to the caregiver):
  CORRECT : the caregiver is asked to correct wrong statements gently with the true fact, to question
            replies that make no sense, and to confirm correct ones. Plain Japanese only, no labels.
  CONTROL : the caregiver gets the same facts and must say one of them each turn, but is told not to
            react to whether the child was right (no correction, no questioning).
  NONE    : no interaction.
The baby speaks first each turn (stage-6 dialogue mind answering its own question about a property);
it then HEARS the caregiver's reply as ordinary text (mind.hear). Nothing marks right / wrong.
Outcome (declared in data_phase12_v3_stage6/stage7_protocol.json before the run):
  truth_accuracy = share of questions "w は p？" about the facts the caregiver knew (stated + category
  defaults) where the mind's answer has the true polarity; know_it_all on 2 free properties per word.
Cost cap 0.50 USD (user allowed about 1 USD in total for this phase).
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.build_v3_benchmarks import CATEGORY_DEFAULTS, SPECIFIC_POOL, DS, _group, _probe  # noqa: E402
from baby_mind import build_v3_benchmarks as B  # noqa: E402
from baby_mind.dialogue_v3 import DialogueMind  # noqa: E402
from evaluate_v3_stage6 import build_mind  # noqa: E402

V3 = ROOT / "data_phase12_v3"
S6 = ROOT / "data_phase12_v3_stage6"
OUT = ROOT / "runs" / "p12v3_stage7_summary.json"
TURNS = 3
COST_CAP = 0.50

PROTOCOL = {
    "declared": "2026-11-26, before the stage-7 run",
    "conditions": ["CORRECT", "CONTROL", "NONE"],
    "turns_per_word": TURNS,
    "outcome": "truth_accuracy over stated + category-default facts of every described invented word; know_it_all on 2 free properties",
    "success": "CORRECT truth_accuracy - CONTROL truth_accuracy >= 0.05 with CORRECT know_it_all <= CONTROL know_it_all",
    "cost_cap_usd": COST_CAP,
}

SYS_CORRECT = ("あなたは幼児に話しかける保育者です。ひらがなだけ（漢字・カタカナなし）で、1〜2文で答えます。"
               "子どもの発言が下の事実と違っていたら、やさしく正しい事実を言って直してください。"
               "意味が通じない発言には、なにを言いたいのか聞き返してください。合っていたら、ほめて同じ事実を言ってください。"
               "出力はJSONで {\"text\": \"...\"}。")
SYS_CONTROL = ("あなたは幼児に話しかける保育者です。ひらがなだけ（漢字・カタカナなし）で、1〜2文で話します。"
               "子どもの発言が合っているか間違っているかには触れず、直したり聞き返したりしないでください。"
               "下の事実の中から1つを選んで、子どもに話しかけてください。出力はJSONで {\"text\": \"...\"}。")


def facts_of(w: str, d: dict) -> dict[str, int]:
    f = dict(d["stated"])
    for p, pol in CATEGORY_DEFAULTS[d["category"]].items():
        f.setdefault(p, pol)
    return f


def fact_text(w: str, d: dict) -> str:
    parts = [f"{w}は{d['category']}"] + [_probe(w, p, pol, random.Random(0)).removesuffix("よ") for p, pol in facts_of(w, d).items()]
    return "、".join(parts)


def outcome(m, spec: dict, words: list[str]) -> dict:
    dm = DialogueMind(m)
    ok = n = ka = kn = 0
    for w in words:
        d = spec["invented"][w]
        for p, pol in facts_of(w, d).items():
            r = dm.respond(_probe(w, p, 1, random.Random(0)).removesuffix("よ") + "？")
            n += 1
            ok += int(r.answer == ("yes" if pol > 0 else "no"))
        pos_groups = {_group(q) for q, v in d["stated"].items() if v > 0}
        free = [p for p in SPECIFIC_POOL[d["category"]] if p not in d["stated"] and p not in CATEGORY_DEFAULTS[d["category"]] and _group(p) not in pos_groups]
        for p in free[:2]:
            r = dm.respond(_probe(w, p, 1, random.Random(0)).removesuffix("よ") + "？")
            kn += 1
            ka += int(r.answer is not None)
    return {"truth_accuracy": ok / max(1, n), "n": n, "know_it_all": ka / max(1, kn), "n_free": kn}


def run_condition(name: str, base, spec: dict, words: list[str], ds: DS) -> tuple[dict, list]:
    m = copy.deepcopy(base)
    dm = DialogueMind(m)
    log = []
    rng = random.Random(7)
    for w in words:
        d = spec["invented"][w]
        facts = facts_of(w, d)
        for t in range(TURNS):
            p = rng.choice(sorted(facts) + [q for q in SPECIFIC_POOL[d["category"]] if q not in facts][:2])
            baby = dm.respond(_probe(w, p, 1, random.Random(0)).removesuffix("よ") + "？").text
            sys_prompt = SYS_CORRECT if name == "CORRECT" else SYS_CONTROL
            out = ds.ask(sys_prompt, f"事実: {fact_text(w, d)}\n子どもの発言: {baby}") or {}
            reply = str(out.get("text", "")).strip()
            if reply:
                dm.learn_from_reply(reply)  # hear it; a contradiction of my last claim is remembered (no labels)
            log.append({"word": w, "turn": t, "baby": baby, "caregiver": reply,
                        "refuted_so_far": sum(len(v) for v in m.refuted.values())})
            if ds.usage["list_cost_usd"] >= COST_CAP:
                return {"aborted": "cost cap"}, log
    return outcome(m, spec, words), log


def main() -> None:
    t0 = time.time()
    proto_path = S6 / "stage7_protocol.json"
    if not proto_path.exists():
        txt = json.dumps(PROTOCOL, ensure_ascii=False, indent=1)
        proto_path.write_bytes(txt.encode("utf-8"))
        with open(S6 / "manifest.sha256", "ab") as f:
            f.write(f"{hashlib.sha256(txt.encode('utf-8')).hexdigest()}  stage7_protocol.json\n".encode("utf-8"))
    spec = json.loads((V3 / "concept_spec.json").read_text(encoding="utf-8"))
    text = json.loads((V3 / "concept_text.json").read_text(encoding="utf-8"))
    described = sorted({s["word"] for s in text["train"]} & set(spec["invented"]))
    base = build_mind()
    B.CACHE = ROOT / "runs" / "p12v3_stage7_deepseek_cache.json"
    ds = DS()
    res = {"protocol": PROTOCOL, "words": len(described)}
    res["NONE"] = outcome(copy.deepcopy(base), spec, described)
    print("NONE", res["NONE"], flush=True)
    logs = {}
    for cond in ("CORRECT", "CONTROL"):
        r, log = run_condition(cond, base, spec, described, ds)
        res[cond] = r
        logs[cond] = log[:12]
        print(cond, r, "費用", round(ds.usage["list_cost_usd"], 4), flush=True)
    res["examples"] = logs
    res["deepseek_usage"] = ds.usage
    c, k = res.get("CORRECT", {}), res.get("CONTROL", {})
    res["success"] = bool("truth_accuracy" in c and "truth_accuracy" in k and c["truth_accuracy"] - k["truth_accuracy"] >= 0.05
                          and c["know_it_all"] <= k["know_it_all"])
    res["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("success", res["success"], res["wall_sec"], "s")


if __name__ == "__main__":
    main()
