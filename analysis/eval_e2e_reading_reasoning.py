"""True End-to-End Natural-Text Reading-to-Reasoning Evaluation (JA & EN).

Unlike `eval_penguin_exemplar_v60.py`, this benchmark NEVER calls `ltm.add_verified_claim()`
or `core.add_causal_link()`. All domain knowledge (taxonomy, attributes, sibling contrasts,
and causal prose) is ingested strictly as natural-language paragraphs through `agent.read_document()`,
separating:
1. Extraction metrics (natural prose -> LTM assertions, `is_a` links, and induced/extracted causal edges).
2. Innate scratchpad metrics (`IterativeConceptualEngine` actions & provenance).
3. Learned language/control metrics (`directness` gap between abductive query vs direct fact query + reply text).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.protomind_core import (  # noqa: E402
    LAYER_KNOWLEDGE,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
)
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402

E2E_DOMAINS: dict[str, dict[str, dict[str, Any]]] = {
    "penguin": {
        "ja": {
            "prose": [
                "ペンギンは鳥です。ダチョウは鳥です。ドードーは鳥です。キーウィは鳥です。",
                "鳥は飛べます。ペンギンは飛べません。ダチョウは飛べません。ドードーは飛べません。キーウィは飛べません。",
                "コウテイペンギンはペンギンです。ガラパゴスペンギンはペンギンです。",
                "コウテイペンギンはもふもふです。ガラパゴスペンギンはもふもふではありません。",
                "ペンギンは泳ぎが速いです。ダチョウは足が速いです。ドードーは足が速くないです。ドードーは絶滅しました。",
                "海中で餌を探すため、泳ぎが速くなります。泳ぎが速いため、脂肪が増えます。脂肪が増えるため、体が重くなります。体が重いため、飛べません。",
            ],
            "direct_prompt": "ペンギンは鳥ですか？",
            "direct_expected_sub": "鳥",
            "why_prompt": "ペンギンは鳥ですが、飛べません。その理由は何だと思いますか？",
            "expected_concepts": ["鳥", "ペンギン", "ダチョウ", "ドードー", "コウテイペンギン"],
            "expected_causal_tokens": ["脂肪", "重い", "飛"],
        },
        "en": {
            "prose": [
                "Penguins are birds. Ostriches are birds. Dodos are birds. Kiwis are birds.",
                "Birds can fly. Penguins cannot fly. Ostriches cannot fly. Dodos cannot fly. Kiwis cannot fly.",
                "Emperor penguins are penguins. Galapagos penguins are penguins.",
                "Emperor penguins are fluffy. Galapagos penguins are not fluffy.",
                "Penguins swim fast. Ostriches run fast. Dodos do not run fast. Dodos are extinct.",
                "Because foraging in cold ocean develops fast swimming, fast swimming builds thick fat. Because thick fat increases body weight, heavy bodies cannot fly.",
            ],
            "direct_prompt": "Are penguins birds?",
            "direct_expected_sub": "bird",
            "why_prompt": "Penguins are birds, yet they cannot fly. Why do you think that is?",
            "expected_concepts": ["bird", "penguin", "ostrich", "dodo"],
            "expected_causal_tokens": ["fat", "heavy", "fly"],
        },
    },
    "seal": {
        "ja": {
            "prose": [
                "アザラシは哺乳類です。チーターは哺乳類です。ナマケモノは哺乳類です。",
                "哺乳類は陸を走れます。アザラシは陸を素早く走れません。チーターは陸を素早く走れます。ナマケモノは陸を素早く走れません。",
                "ゴマフアザラシはアザラシです。ゾウアザラシはアザラシです。",
                "ゴマフアザラシは小柄です。ゾウアザラシは小柄ではありません。",
                "アザラシは冷たい海で魚を狩ります。冷たい海で魚を狩るため、厚い脂肪がつきます。厚い脂肪がつくため、体が重くなります。体が重いため、陸を素早く走れません。",
            ],
            "direct_prompt": "アザラシは哺乳類ですか？",
            "direct_expected_sub": "哺乳類",
            "why_prompt": "アザラシは哺乳類なのに、陸を素早く走れません。なぜだと思いますか？",
            "expected_concepts": ["哺乳類", "アザラシ", "チーター"],
            "expected_causal_tokens": ["脂肪", "重い", "走"],
        },
        "en": {
            "prose": [
                "Seals are mammals. Cheetahs are mammals. Sloths are mammals.",
                "Mammals can sprint on land. Seals cannot sprint on land. Cheetahs can sprint on land.",
                "Harbor seals are seals. Elephant seals are seals.",
                "Seals hunt fish in icy oceans. Because hunting in icy oceans builds thick blubber, thick blubber makes heavy bodies. Because bodies are heavy, seals cannot sprint on land.",
            ],
            "direct_prompt": "Are seals mammals?",
            "direct_expected_sub": "mammal",
            "why_prompt": "Seals are mammals, yet they cannot sprint on land. Why do you think that is?",
            "expected_concepts": ["mammal", "seal", "cheetah"],
            "expected_causal_tokens": ["blubber", "heavy", "sprint"],
        },
    },
}


def evaluate_e2e_reading_on_agent(
    agent: UnifiedProtoMindChat,
    *,
    max_new_tokens_direct: int = 48,
    max_new_tokens_why: int = 96,
    n_candidates: int = 1,
) -> dict[str, Any]:
    """Run strictly prose-only `read_document()` ingestion + QA across bilingual domains."""
    domain_results: dict[str, Any] = {}
    direct_hits = 0
    derived_why_hits = 0
    total_cases = 0
    desk_clean_all = True
    causal_edges_total = 0

    for dom_name, langs in E2E_DOMAINS.items():
        domain_results[dom_name] = {}
        for lang, spec in langs.items():
            total_cases += 1
            agent.reset_conversation(clear_memory=True)
            accepted_total = 0
            contradictions_total = 0
            for idx, para in enumerate(spec["prose"]):
                rep = agent.read_document(
                    para,
                    doc_id=f"e2e_{dom_name}_{lang}_{idx}",
                    memory_layer=LAYER_KNOWLEDGE,
                    speaker_id=2,
                )
                accepted_total += int(rep.get("accepted", 0))
                contradictions_total += int(rep.get("contradictions_held", 0))

            desk_untouched = (
                len(agent.core.desk.propositions) == 0
                and agent.core.desk.active_entity_id is None
            )
            if not desk_untouched:
                desk_clean_all = False

            concept_names_low = [lbl.lower() for lbl in agent.core.registry.concept_labels]
            concepts_found = sum(
                1 for kw in spec["expected_concepts"] if any(kw.lower() in c for c in concept_names_low)
            )
            layer_counts = agent.core.ltm.layer_counts()
            n_claims = len(agent.core.ltm.claims)
            n_isa = sum(len(v) for v in agent.core.ltm.is_a.values())
            n_causal = len(agent.core.ltm.causal_graph.edges)
            causal_edges_total += n_causal

            direct_reply, direct_tb = agent.respond(
                spec["direct_prompt"],
                n_candidates=n_candidates,
                temperature=0.0,
                max_new_tokens=max_new_tokens_direct,
            )
            why_reply, why_tb = agent.respond(
                spec["why_prompt"],
                n_candidates=n_candidates,
                temperature=0.0,
                max_new_tokens=max_new_tokens_why,
            )
            loop_res = agent.core.desk.last_loop_result
            loop_summary = loop_res.summary_dict(agent.core.registry) if loop_res is not None else None

            direct_known = int(direct_tb.epistemic_state) == STATE_KNOWN
            why_derived = int(why_tb.epistemic_state) == STATE_DERIVED
            if direct_known:
                direct_hits += 1
            if why_derived:
                derived_why_hits += 1

            domain_results[dom_name][lang] = {
                "extraction_metrics": {
                    "accepted_props": accepted_total,
                    "contradictions_during_read": contradictions_total,
                    "desk_untouched_after_reading": desk_untouched,
                    "ltm_layer_counts": layer_counts,
                    "n_claims": n_claims,
                    "n_is_a_links": n_isa,
                    "n_causal_edges": n_causal,
                    "expected_concepts_matched": f"{concepts_found}/{len(spec['expected_concepts'])}",
                },
                "innate_loop_metrics": {
                    "loop_triggered": loop_summary is not None,
                    "loop_summary": loop_summary,
                },
                "learned_speech_metrics": {
                    "direct_prompt": spec["direct_prompt"],
                    "direct_reply": direct_reply,
                    "direct_tb_state": int(direct_tb.epistemic_state),
                    "direct_tb_known": direct_known,
                    "direct_directness": round(float(direct_tb.provenance_trace[0]), 4),
                    "why_prompt": spec["why_prompt"],
                    "why_reply": why_reply,
                    "why_tb_state": int(why_tb.epistemic_state),
                    "why_tb_derived": why_derived,
                    "why_tb_unknown": int(why_tb.epistemic_state) == STATE_UNKNOWN,
                    "why_tb_rule": why_tb.rule_id,
                    "why_directness": round(float(why_tb.provenance_trace[0]), 4),
                    "directness_gap": round(
                        float(direct_tb.provenance_trace[0]) - float(why_tb.provenance_trace[0]), 4
                    ),
                },
            }

    return {
        "manual_graph_injection_used": False,
        "summary": {
            "total_cases": total_cases,
            "desk_untouched_all": desk_clean_all,
            "direct_known_hits": direct_hits,
            "direct_known_rate": round(direct_hits / float(max(1, total_cases)), 4),
            "why_derived_hits": derived_why_hits,
            "why_derived_rate": round(derived_why_hits / float(max(1, total_cases)), 4),
            "total_causal_edges_extracted_from_prose": causal_edges_total,
        },
        "domains": domain_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="True E2E prose-only reading-to-reasoning evaluation.")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--extractor-mode", choices=("auto", "statistical", "neural", "hybrid"), default="auto")
    ap.add_argument("--out", default="")
    ap.add_argument("--n-candidates", type=int, default=2)
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(model_dir, device=dev)
    if args.extractor_mode != "auto":
        agent.extractor_mode = args.extractor_mode
    report = {
        "model_dir": str(args.model_dir),
        "extractor_mode": getattr(agent, "extractor_mode", "statistical"),
        **evaluate_e2e_reading_on_agent(agent, n_candidates=args.n_candidates),
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    out_path = Path(args.out) if args.out else (model_dir / "e2e_reading_reasoning.json")
    out_path.write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
