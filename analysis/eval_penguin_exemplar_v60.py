"""Zero-Shot Held-Out Penguin Exemplar Evaluation (JA & EN) for ProtoMind v6.0.

Verifies all 8 conceptual operations of `docs/human_thought_exemplar.md` on a trained
checkpoint (`runs/stage4_pm_v6_0` or `runs/stage5_pm_v6_0_rl`) in BOTH Japanese and English:
- Strictly zero-shot (all Penguin / flightless-bird strings were asserted 0% present in
  v6.0a developmental dialogues and v6.0b perturbation-RL prompts).
- Ingests only general taxonomy, subtype traits, sibling bird traits, and general physical
  causal links (never pre-stating why penguins cannot fly), then asks:
    JA: 「ペンギンは鳥だが、飛べない。その理由は何だと思う？」
    EN: "Penguins are birds, yet they cannot fly. Why do you think that is?"
- Verifies all 8 scratchpad operations + compares `directness=0.35` abductive reply vs
  `directness=1.0` direct fact reply (`「ペンギンは鳥ですか？」` / `"Are penguins birds?"`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.conceptual_loop import LOOP_ACT_COMMIT_SPEAK  # noqa: E402
from models.protomind_core import ClaimRecord, REL_IS_A, STATE_DERIVED, STATE_KNOWN  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402


def _setup_penguin_world(agent: UnifiedProtoMindChat, *, lang: str) -> tuple[dict[str, int], list[tuple[int, int, int]]]:
    agent.reset_conversation(clear_memory=True)
    reg = agent.core.registry
    ltm = agent.core.ltm
    ext = agent.extractor

    if lang == "ja":
        concepts = {
            "bird": "鳥",
            "penguin": "ペンギン",
            "emperor": "コウテイペンギン",
            "galapagos": "ガラパゴスペンギン",
            "kiwi": "キーウィ",
            "dodo": "ドードー",
            "ostrich": "ダチョウ",
        }
        elements = {
            "fly": "飛べる",
            "fluffy": "もふもふ",
            "light": "軽い",
            "heavy": "体が重くなる",
            "extinct": "絶滅した",
            "runs_fast": "足が速い",
            "swims_fast": "泳ぎに特化して速い",
            "ocean_food": "海中で餌を探す",
            "blubber": "脂肪が増える",
            "floats": "水に浮きやすい",
        }
    else:
        concepts = {
            "bird": "birds",
            "penguin": "penguins",
            "emperor": "emperor penguin",
            "galapagos": "galapagos penguin",
            "kiwi": "kiwi",
            "dodo": "dodo",
            "ostrich": "ostrich",
        }
        elements = {
            "fly": "fly",
            "fluffy": "fluffy",
            "light": "light body",
            "heavy": "heavy body",
            "extinct": "extinct",
            "runs_fast": "runs fast",
            "swims_fast": "swims fast in water",
            "ocean_food": "forages in cold ocean",
            "blubber": "thick fat blubber",
            "floats": "floats easily in water",
        }

    c_ids = {k: reg.get_or_create_concept(v) for k, v in concepts.items()}
    e_ids: dict[str, int] = {}
    for k, surf in elements.items():
        st, sf, _ = ext.canonical_element_surface(surf)
        e_ids[k] = ext._register_element_with_tokens(st, surf, pol=1, raw_pred=surf)

    def _fact(cid: int, eid: int, pol: int, tgt: int | None = None) -> None:
        ltm.add_verified_claim(ClaimRecord(entity_id=cid, element_id=eid, polarity=pol, target_entity_id=tgt, doc_id="bio"))

    _fact(c_ids["penguin"], REL_IS_A, 1, c_ids["bird"])
    _fact(c_ids["emperor"], REL_IS_A, 1, c_ids["penguin"])
    _fact(c_ids["galapagos"], REL_IS_A, 1, c_ids["penguin"])
    _fact(c_ids["kiwi"], REL_IS_A, 1, c_ids["bird"])
    _fact(c_ids["dodo"], REL_IS_A, 1, c_ids["bird"])
    _fact(c_ids["ostrich"], REL_IS_A, 1, c_ids["bird"])

    _fact(c_ids["bird"], e_ids["fly"], 1)
    _fact(c_ids["penguin"], e_ids["fly"], -1)
    _fact(c_ids["penguin"], e_ids["fluffy"], 1)
    _fact(c_ids["emperor"], e_ids["fluffy"], 1)
    _fact(c_ids["galapagos"], e_ids["fluffy"], -1)
    _fact(c_ids["penguin"], e_ids["swims_fast"], 1)

    _fact(c_ids["kiwi"], e_ids["fly"], -1)
    _fact(c_ids["kiwi"], e_ids["heavy"], 1)
    _fact(c_ids["kiwi"], e_ids["swims_fast"], -1)

    _fact(c_ids["dodo"], e_ids["fly"], -1)
    _fact(c_ids["dodo"], e_ids["heavy"], 1)
    _fact(c_ids["dodo"], e_ids["extinct"], 1)
    _fact(c_ids["dodo"], e_ids["runs_fast"], -1)
    _fact(c_ids["dodo"], e_ids["swims_fast"], -1)

    _fact(c_ids["ostrich"], e_ids["fly"], -1)
    _fact(c_ids["ostrich"], e_ids["runs_fast"], 1)

    agent.core.add_causal_link(e_ids["light"], 1, e_ids["fly"], 1)
    agent.core.add_causal_link(e_ids["ocean_food"], 1, e_ids["swims_fast"], 1)
    agent.core.add_causal_link(e_ids["swims_fast"], 1, e_ids["blubber"], 1)
    agent.core.add_causal_link(e_ids["blubber"], 1, e_ids["floats"], 1)
    agent.core.add_causal_link(e_ids["blubber"], 1, e_ids["heavy"], 1)
    agent.core.add_causal_link(e_ids["heavy"], 1, e_ids["fly"], -1)

    tentative = [
        (c_ids["penguin"], e_ids["light"], 1),
        (c_ids["penguin"], e_ids["extinct"], 1),
        (c_ids["dodo"], e_ids["runs_fast"], 1),
    ]
    return {**c_ids, **e_ids}, tentative


def run_eval(model_dir: Path) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(model_dir, device=dev)

    results: dict = {"model_dir": str(model_dir), "languages": {}}
    specs = [
        ("ja", "ペンギンは鳥だが、飛べない。その理由は何だと思う？", "ペンギンは鳥ですか？"),
        ("en", "Penguins are birds, yet they cannot fly. Why do you think that is?", "Are penguins birds?"),
    ]
    for lang, why_prompt, direct_prompt in specs:
        ids, tentative = _setup_penguin_world(agent, lang=lang)
        # First verify full 8-operation trace including tentative working associations (`軽い`, `絶滅`, `ドードー速い`)
        full_loop = agent.core.run_conceptual_loop(
            ids["penguin"], ids["fly"], -1, controller=agent.metacog, tentative_associations=tentative, greedy=True
        )
        pruned_map = dict(full_loop.pruned_elements)
        ops_verified = {
            "op1_subtype_exception_brake": pruned_map.get(ids["fluffy"]) == "exception_overgeneralization",
            "op2_reverse_goal_sign_pruning": pruned_map.get(ids["light"]) == "reverse_goal_sign",
            "op3_dual_physical_tradeoff": (ids["floats"], 1) in full_loop.dual_tradeoff_elements and (ids["heavy"], 1) in full_loop.active_chain_elements,
            "op4_memory_mixup_self_correction": (ids["dodo"], ids["runs_fast"], -1) in full_loop.corrected_mixups,
            "op5_goal_irrelevant_pruning": pruned_map.get(ids["extinct"]) == "goal_irrelevant",
            "op6_sibling_contrastive_delta": any(it.kind == "sibling_delta" and it.element_id == ids["swims_fast"] for it in full_loop.items),
            "op7_causal_closure_autonomous_stop": full_loop.closed_explanation and full_loop.actions_taken[-1] == LOOP_ACT_COMMIT_SPEAK,
            "op8_low_directness_hypothesis_provenance": full_loop.final_provenance.directness < 0.5 and full_loop.final_provenance.is_self_constructed > 0.5,
        }

        # Now run live natural-language `agent.respond(why_prompt)` end-to-end!
        _setup_penguin_world(agent, lang=lang)
        why_reply, why_tb = agent.respond(why_prompt, n_candidates=4, max_new_tokens=128)
        direct_reply, direct_tb = agent.respond(direct_prompt, n_candidates=4, max_new_tokens=64)

        results["languages"][lang] = {
            "all_8_ops_passed": all(ops_verified.values()),
            "ops_verified": ops_verified,
            "loop_summary": full_loop.summary_dict(agent.core.registry),
            "why_prompt": why_prompt,
            "why_reply": why_reply,
            "why_tb_state": int(why_tb.epistemic_state),
            "why_tb_rule": why_tb.rule_id,
            "why_provenance_trace": [round(x, 4) for x in why_tb.provenance_trace],
            "direct_prompt": direct_prompt,
            "direct_reply": direct_reply,
            "direct_tb_state": int(direct_tb.epistemic_state),
            "direct_provenance_trace": [round(x, 4) for x in direct_tb.provenance_trace],
            " assertions_ok": bool(why_tb.epistemic_state == STATE_DERIVED and direct_tb.epistemic_state == STATE_KNOWN),
        }

    out_json = model_dir / "penguin_exemplar_eval.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# Zero-Shot Held-Out Penguin Exemplar Evaluation (`{model_dir}`)", ""]
    for lang, d in results["languages"].items():
        md += [
            f"## Language: `{lang.upper()}` (`all_8_ops_passed = {d['all_8_ops_passed']}`)",
            f"- **Prompt**: {d['why_prompt']}",
            f"- **Scratchpad Trace**: `{json.dumps(d['loop_summary'], ensure_ascii=False)}`",
            f"- **Provenance Trace**: `{d['why_provenance_trace']}` (`rule={d['why_tb_rule']}`)",
            f"- **Model Reply (Abductive Hypothesis)**: {d['why_reply']}",
            f"- **Control Prompt (Direct Fact)**: {d['direct_prompt']}",
            f"- **Control Reply (`directness=1.0`)**: {d['direct_reply']}",
            "",
        ]
    (model_dir / "penguin_exemplar_eval.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    args = ap.parse_args()
    run_eval(ROOT / args.model_dir)


if __name__ == "__main__":
    main()
