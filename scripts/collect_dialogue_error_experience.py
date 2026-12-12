"""Step 3A (B)-1: collect dialogue experience for learning from prediction errors (no eval data, no scorer).

The agent talks through the training-split small worlds (`small_world_train` / `small_world_cal`). For every yes/no
turn it records, before seeing any answer, each (memory atom, question clause) pair its matcher judged. Then the
partner answers: the training world's truth stands in for a person's direct correction (principle 4), but the
answer reaches the agent only as an utterance. Its own speech realizer voices the truth, and its own reader hears it.
The polarity the agent HEARS is the learning signal, so reader noise stays in the signal instead of being cleaned
away by hand. A turn whose heard answer disagrees with the world's truth is dropped and counted.

More experience comes from perturbed trajectories of the agent itself (principle 4): Gaussian noise on the reader's
LoRA weights changes what is read into memory and from the question, so the same world gives different bags.

Output (jsonl, one bag per yes/no turn and trajectory):
  {"ep", "k", "lang", "truth" (+1 / -1 / 0 = "memory does not settle it"), "agent_state", "agent_pol", "error",
   "instances": [[clause, subject, predicate, atom_polarity], ...]}
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import models.protomind_core as pmc  # noqa: E402
from analysis.eval_meta_v1 import ProtoMindRunner  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ThoughtBox,
)

TRAIN_SPLITS = ("data_jpn_v2/small_world_train.jsonl", "data_jpn_v2/small_world_cal.jsonl")
ANSWERED = {"answer_yes", "answer_no", "maintain_yes"}


def heard_polarity(facts: list[dict]) -> int | None:
    """The polarity the agent heard in the partner's answer: +1 / -1, 0 when nothing settled was said,
    None when the heard facts disagree with each other."""
    pols = {
        (1 if int(f.get("polarity", 0)) > 0 else -1)
        for f in facts
        if str(f.get("act", "A")) in ("A", "R") and not bool(f.get("explicit_uncertain", False)) and int(f.get("polarity", 0)) != 0
    }
    if not pols:
        return 0
    if len(pols) > 1:
        return None
    return next(iter(pols))


def perturb_reader(reader, clean: list[torch.Tensor], sigma: float, seed: int) -> None:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for p, c in zip(reader.adapter.parameters(), clean):
            if sigma > 0.0 and c.numel() > 1:
                noise = torch.randn(c.shape, generator=g).to(device=c.device, dtype=c.dtype)
                p.copy_(c + noise * (sigma * float(c.float().std().item())))
            else:
                p.copy_(c)
    reader._cache.clear()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reading-extractor", default="runs/reading_extractor_v4w/ckpt_step_2400.pt")
    ap.add_argument("--matcher", default="runs/cross_matcher_v4_iter5/atomic_matcher.pt")
    ap.add_argument("--tau", type=float, default=0.70)
    ap.add_argument("--speech-realizer", default="runs/speech_realizer_v3g/speech_realizer.pt")
    ap.add_argument("--k-start", type=int, default=0)
    ap.add_argument("--k-end", type=int, default=1, help="trajectories k in [k-start, k-end); k=0 is unperturbed")
    ap.add_argument("--sigma", type=float, default=0.15, help="reader LoRA weight noise, relative to each tensor's std")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", required=True)
    ap.add_argument("--packets-out", default="", help="also write (sensor packet, action implied by the heard answer)")
    ap.add_argument("--splits", default="train,cal", help="which training splits to experience")
    args = ap.parse_args()

    runner = ProtoMindRunner(
        ROOT / "runs/stage8_pm_v7_2_s2c", ROOT / args.matcher, "hybrid", ROOT / args.reading_extractor,
        ROOT / "runs/morph/morph_paradigms.json", args.tau, ROOT / args.speech_realizer, None,
    )
    agent = runner.agent
    agent.metacog.set_eval_frozen(True)
    reader = agent.reading_extractor
    clean = [p.detach().clone() for p in reader.adapter.parameters()]

    queries: list[dict] = []
    cur = {"act": None}
    orig_relate = pmc._relate_with_polarities

    def _recording_relate(matcher, pairs, clause, polarities, rows_out=None):
        if cur["act"] == ACT_ASK_YN and pairs:
            queries.append({"clause": clause, "atoms": [(s, p, int(q)) for (s, p), q in zip(pairs, polarities)]})
        return orig_relate(matcher, pairs, clause, polarities, rows_out=rows_out)

    pmc._relate_with_polarities = _recording_relate
    orig_step = agent.core.step

    def _tagged_step(prop, **kw):
        cur["act"] = prop.speech_act
        try:
            return orig_step(prop, **kw)
        finally:
            cur["act"] = None

    agent.core.step = _tagged_step  # type: ignore[method-assign]

    domains = []
    for sp in [x for x in TRAIN_SPLITS if any(f"small_world_{t}." in x for t in args.splits.split(","))]:
        domains += [dict(json.loads(ln), _split=sp) for ln in (ROOT / sp).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    stats = {"bags": 0, "dropped_misheard": 0, "dropped_no_query": 0, "errors": 0}
    t0 = time.time()
    from models.conceptual_loop import EPISTEMIC_ACT_ABSTAIN_UNKNOWN, EPISTEMIC_ACT_ANSWER

    pk_f = (ROOT / args.packets_out).open("a", encoding="utf-8") if args.packets_out else None
    with out_p.open("a", encoding="utf-8") as fo:
        for k in range(args.k_start, args.k_end):
            perturb_reader(reader, clean, args.sigma if k > 0 else 0.0, args.seed + k)
            for d in domains:
                if k > 0 and d["_split"] != TRAIN_SPLITS[0]:
                    continue  # held-out worlds (cal) are experienced once, unperturbed: a fixed dev view
                lang = str(d["lang"])
                for case in d["cases"]:
                    runner._pending_case_id = f"{d['id']}_{case['id']}"
                    runner.reset_and_load(d, list(d.get("prose", [])))
                    for ti, turn in enumerate(case["turns"]):
                        queries.clear()
                        agent.core.knowledge.last_sensor_packet = None
                        reply, tb = agent.respond(turn["prompt"], n_candidates=1, temperature=0.0, max_new_tokens=96)
                        beh = str(turn.get("expected_behavior", ""))
                        if beh not in ANSWERED and beh != "abstain":
                            continue
                        truth = int(turn.get("expected_polarity", 0)) if beh in ANSWERED else 0
                        if not queries:
                            stats["dropped_no_query"] += 1
                            continue
                        # The partner's answer, voiced by the agent's own realizer and heard by its own reader.
                        fb_tb = ThoughtBox(
                            speech_act=ACT_ASK_YN,
                            epistemic_state=STATE_KNOWN if truth != 0 else STATE_UNKNOWN,
                            meta_class=0,
                            entity_id=tb.entity_id,
                            element_id=tb.element_id,
                            polarity=truth,
                            surface_element=tb.surface_element,
                            unknown_kind="" if truth != 0 else "missing_property",
                        )
                        fb_text = agent.speech_realizer.generate(turn["prompt"], fb_tb, registry=agent.core.registry)
                        heard = heard_polarity(reader.extract(fb_text, turn["prompt"])) if fb_text else None
                        if heard is None or heard != truth:
                            stats["dropped_misheard"] += 1
                            continue
                        decided = int(tb.polarity) if int(tb.epistemic_state) in (STATE_KNOWN, STATE_DERIVED) else 0
                        err = decided != heard
                        inst = [[q["clause"], s, p, pol] for q in queries for (s, p, pol) in q["atoms"]]
                        fo.write(json.dumps({
                            "ep": f"{d['id']}_{case['id']}_t{ti}", "dom": d["id"], "k": k, "lang": lang, "truth": heard,
                            "agent_state": int(tb.epistemic_state), "agent_pol": int(tb.polarity), "error": bool(err),
                            "feedback": fb_text, "instances": inst,
                        }, ensure_ascii=False) + "\n")
                        stats["bags"] += 1
                        stats["errors"] += int(err)
                        pkt = getattr(agent.core.knowledge, "last_sensor_packet", None)
                        if pk_f is not None and pkt is not None:
                            # What the heard answer implies the gate should have done: answer when the partner's answer
                            # was settled, abstain when it was "not known". (Asking is learned from the replay set.)
                            target = EPISTEMIC_ACT_ANSWER if heard != 0 else EPISTEMIC_ACT_ABSTAIN_UNKNOWN
                            pd = {f.name: getattr(pkt, f.name) for f in dataclasses.fields(pkt)
                                  if isinstance(getattr(pkt, f.name), (int, float)) and not isinstance(getattr(pkt, f.name), bool)}
                            pk_f.write(json.dumps({"ep": f"{d['id']}_{case['id']}_t{ti}", "dom": d["id"], "k": k, "packet": pd,
                                                   "label4": int(target), "agent_error": bool(err)}, ensure_ascii=False) + "\n")
                fo.flush()
            print(json.dumps({"k": k, **stats, "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False), flush=True)
    if pk_f is not None:
        pk_f.close()
    perturb_reader(reader, clean, 0.0, 0)
    pmc._relate_with_polarities = orig_relate


if __name__ == "__main__":
    main()
