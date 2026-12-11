"""Atom-level diagnosis of pcc_eval_v73 failures (development diagnosis only, no scoring change).

For every failed case of a given result file: re-read the premises with the same agent + matcher, list the
remembered property atoms (direct and inherited, as ProtoMind enumerates them) and the matcher's relation and
"settle" probability (1 - p(unrelated)) for the question clause. This separates
  - memory side: the fact never became an atom (extraction / is_a edge missing), from
  - matcher side: the atom exists but the matcher left the clause unsettled or settled it wrongly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    import torch
    import torch.nn.functional as F

    from models.atomic_matcher import MATCH_NAMES, build_memory_side, pad_states
    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    ap = argparse.ArgumentParser()
    ap.add_argument("--protomind-dir", required=True)
    ap.add_argument("--matcher", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="analysis/pcc_eval_v73.json", help="pcc_eval_v73.json or cer_eval_v74.json")
    ap.add_argument("--reading-extractor", default="")
    args = ap.parse_args()

    res = json.loads(Path(args.result).read_text(encoding="utf-8"))
    doc = json.loads((ROOT / args.dataset).read_text(encoding="utf-8"))
    dom = {(d["id"], d["lang"]): d for d in doc["domains"]}
    # failed answerable questions + unanswerable questions that were answered (state 0/1)
    fails = [r for r in res["rows"] if not r["internal_ok"]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(Path(args.protomind_dir), device=dev)
    agent.attach_atomic_matcher(args.matcher)
    if args.reading_extractor:
        agent.attach_reading_extractor(args.reading_extractor)
    agent.extractor_mode = res.get("mode", "hybrid")
    m = agent.core.knowledge.atomic_matcher
    out: list[dict[str, Any]] = []
    for r in fails:
        d = dom[(r["domain"], r["lang"])]
        agent.reset_conversation(clear_memory=True)
        for i, para in enumerate(d["prose"]):
            agent.read_document(para, doc_id=f"diag_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
        reg = agent.core.registry  # reset_conversation replaces the registry
        atoms = [a for a in agent.core.ltm.memory_atoms(include_inherited=True, registry=agent.core.registry) if a.claim.doc_id.startswith("diag_")]
        texts = [((reg.concept_name(a.subject_id) or "").strip(), agent.core.knowledge._atom_predicate_surface(a.claim, reg)) for a in atoms]
        rows_a = []
        if texts:
            with torch.no_grad():
                if hasattr(m, "adapter"):  # cross-encoder: one LM pass per (clause, atom), plain probabilities
                    from models.atomic_matcher import run_cross_encoder

                    seqs = [m.inp.atomic(r["prompt"], s_, p_) for s_, p_ in texts]
                    probs = torch.cat([F.softmax(run_cross_encoder(m.lm, m.adapter, m.heads, seqs[i:i + 48], dev)[0].float(), dim=-1)
                                       for i in range(0, len(seqs), 48)]).cpu()
                else:
                    cl = m.cache.states(r["prompt"])
                    subj = [m.cache.states(s) for s, _ in texts]
                    pred = [m.cache.states(p) for _, p in texts]
                    mem_h, mem_seg, mem_mask = build_memory_side(subj, pred, dev)
                    cl_h, cl_mask = pad_states([cl] * len(texts), dev)
                    probs = F.softmax(m.head(mem_h, mem_seg, mem_mask, cl_h, cl_mask), dim=-1).cpu()
            for a, (s, p), pr in zip(atoms, texts, probs):
                rows_a.append({
                    "subject": s, "predicate": p, "polarity": a.claim.polarity, "depth": a.depth,
                    "relation": MATCH_NAMES[int(pr.argmax())], "settle_p": round(1.0 - float(pr[3]), 3),
                    "probs": [round(float(x), 3) for x in pr],
                })
            rows_a.sort(key=lambda x: -x["settle_p"])
        floor = float(getattr(m, "min_confidence", 0.0))
        settled = [a_ for a_ in rows_a if a_["relation"] != "unrelated" and max(a_["probs"][:3]) >= floor]
        out.append({"winner_candidates": settled[:3],
            "id": r["id"], "form": r["form"], "category": r["category"], "lang": r["lang"], "prompt": r["prompt"],
            "answer": r["answer"], "rule_id": r.get("rule_id", ""), "state": r["epistemic_state"], "polarity": r["polarity"],
            "n_atoms": len(rows_a), "top_atoms": rows_a[:8],
        })
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"diagnosed {len(out)} failures -> {args.out}")


if __name__ == "__main__":
    main()
