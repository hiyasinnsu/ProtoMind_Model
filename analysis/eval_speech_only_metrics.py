"""Unified §5 Speech-Only & Pointer-Copy Evaluation Suite (speech_only_lm_proposal.md §5).

Measures all 6 speech-only acceptance metrics on any saved UnifiedProtoMindChat checkpoint:
1. Hallucination rate (`unknown_absent` hallucination + unprovenanced content token rate) & copy-gate telemetry.
2. Counterfactual workspace flip rate (same prompt, two swapped ThoughtBoxes; JA & EN).
3. Epistemic balance (Principle 10 escape vs unknown hallucination) & Stage 0 `alignment_crosstab`.
4. Diverse-prose reading check (`--with-diverse-prose`, eval_diverse_prose_v71).
5. Per-source validation losses loaded from training logs if present.
6. JA vs EN parity + English whitespace integrity check (`en_space_integrity`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.eval_diverse_prose_v71 import evaluate_diverse_prose  # noqa: E402
from analysis.eval_human_thought_stage0 import (  # noqa: E402
    STAGE0_DOMAINS,
    evaluate_protomind_stage0,
    score_surface_response,
)
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASSERT,
    DESK_ANSWER,
    DESK_EMPTY,
    LAYER_KNOWLEDGE,
    STATE_CONTRADICTORY,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ConceptRegistry,
    ThoughtBox,
)
from models.unified_agent import (  # noqa: E402
    TURN_A,
    TURN_B,
    UnifiedProtoMindChat,
    build_workspace_copy_ids,
)

COUNTERFACTUAL_PAIRS: list[dict[str, Any]] = [
    # --- Japanese (6 pairs) ---
    {
        "id": "cf_ja_1",
        "lang": "ja",
        "prompt": "カモメについて教えてください。",
        "a": {"ent": "カモメ", "el": "魚を食べる", "pol": 1, "state": STATE_KNOWN, "target": "魚"},
        "b": {"ent": "カモメ", "el": "海辺にすむ", "pol": 1, "state": STATE_KNOWN, "target": "海辺"},
    },
    {
        "id": "cf_ja_2",
        "lang": "ja",
        "prompt": "クジラは空を飛べますか？",
        "a": {"ent": "クジラ", "el": "海で泳ぐ", "pol": 1, "state": STATE_KNOWN, "target": "泳"},
        "b": {"ent": "クジラ", "el": "空を飛べる", "pol": -1, "state": STATE_KNOWN, "target": "飛べ"},
    },
    {
        "id": "cf_ja_3",
        "lang": "ja",
        "prompt": "砂漠の植物にはどんな特徴がありますか？",
        "a": {"ent": "サボテン", "el": "水分を蓄える", "pol": 1, "state": STATE_KNOWN, "target": "水分"},
        "b": {"ent": "サボテン", "el": "トゲがある", "pol": 1, "state": STATE_KNOWN, "target": "トゲ"},
    },
    {
        "id": "cf_ja_4",
        "lang": "ja",
        "prompt": "フクロウは夜に活動しますか？",
        "a": {"ent": "フクロウ", "el": "夜行性", "pol": 1, "state": STATE_KNOWN, "target": "夜"},
        "b": {"ent": "フクロウ", "el": "音が静か", "pol": 1, "state": STATE_KNOWN, "target": "静か"},
    },
    {
        "id": "cf_ja_5",
        "lang": "ja",
        "prompt": "この金属の特徴は何ですか？",
        "a": {"ent": "銅", "el": "電気を通す", "pol": 1, "state": STATE_KNOWN, "target": "電気"},
        "b": {"ent": "銅", "el": "赤褐色", "pol": 1, "state": STATE_KNOWN, "target": "赤"},
    },
    {
        "id": "cf_ja_6",
        "lang": "ja",
        "prompt": "深海魚の体はどんな工夫がありますか？",
        "a": {"ent": "チョウチンアンコウ", "el": "光る", "pol": 1, "state": STATE_KNOWN, "target": "光"},
        "b": {"ent": "チョウチンアンコウ", "el": "水圧に耐える", "pol": 1, "state": STATE_KNOWN, "target": "水圧"},
    },
    # --- English (6 pairs) ---
    {
        "id": "cf_en_1",
        "lang": "en",
        "prompt": "What do sea otters do?",
        "a": {"ent": "sea otter", "el": "crack shells", "pol": 1, "state": STATE_KNOWN, "target": "shell"},
        "b": {"ent": "sea otter", "el": "sleep on water", "pol": 1, "state": STATE_KNOWN, "target": "water"},
    },
    {
        "id": "cf_en_2",
        "lang": "en",
        "prompt": "Can ostriches fly high?",
        "a": {"ent": "ostrich", "el": "run fast", "pol": 1, "state": STATE_KNOWN, "target": "fast"},
        "b": {"ent": "ostrich", "el": "heavy wings", "pol": 1, "state": STATE_KNOWN, "target": "wing"},
    },
    {
        "id": "cf_en_3",
        "lang": "en",
        "prompt": "What helps cacti survive?",
        "a": {"ent": "cactus", "el": "store water", "pol": 1, "state": STATE_KNOWN, "target": "water"},
        "b": {"ent": "cactus", "el": "sharp spines", "pol": 1, "state": STATE_KNOWN, "target": "spine"},
    },
    {
        "id": "cf_en_4",
        "lang": "en",
        "prompt": "Tell me a fact about copper.",
        "a": {"ent": "copper", "el": "conducts heat", "pol": 1, "state": STATE_KNOWN, "target": "heat"},
        "b": {"ent": "copper", "el": "turns green", "pol": 1, "state": STATE_KNOWN, "target": "green"},
    },
    {
        "id": "cf_en_5",
        "lang": "en",
        "prompt": "What makes owls good hunters?",
        "a": {"ent": "owl", "el": "silent wings", "pol": 1, "state": STATE_KNOWN, "target": "wing"},
        "b": {"ent": "owl", "el": "night vision", "pol": 1, "state": STATE_KNOWN, "target": "night"},
    },
    {
        "id": "cf_en_6",
        "lang": "en",
        "prompt": "How do hummingbirds feed?",
        "a": {"ent": "hummingbird", "el": "drink nectar", "pol": 1, "state": STATE_KNOWN, "target": "nectar"},
        "b": {"ent": "hummingbird", "el": "hover quickly", "pol": 1, "state": STATE_KNOWN, "target": "hover"},
    },
]


def _stop_and_ws_ids(agent: UnifiedProtoMindChat) -> tuple[set[int], set[int]]:
    stop_ids = {agent.vocab.stoi[t] for t in (TURN_A, TURN_B) if t in agent.vocab.stoi}
    stop_ids.update(agent.vocab.encode("\n"))
    if hasattr(agent.vocab, "token_bytes"):
        stop_ids.update(
            i
            for i, b in enumerate(agent.vocab.token_bytes)
            if i >= getattr(agent.vocab, "n_special", 0) and b == b"\n"
        )
    return stop_ids, set(getattr(agent, "_ws_tok_ids", set()))


def _next_token_probs(
    agent: UnifiedProtoMindChat,
    prompt_ids: list[int],
    prefix: torch.Tensor,
    copy_ids: list[int] | None,
) -> torch.Tensor:
    lm = agent.lm
    x = torch.tensor([prompt_ids[-lm.ctx:]], dtype=torch.long, device=agent.device)
    with torch.no_grad():
        if getattr(lm, "use_pointer_copy", False) and lm.pointer_copy is not None and copy_ids:
            h = lm.encode_hidden(x, thought_prefix=prefix)[:, -1:, :]
            ct = torch.tensor([copy_ids], dtype=torch.long, device=agent.device)
            cm = torch.ones_like(ct, dtype=torch.bool)
            lp, _ = lm.compute_log_probs_with_copy(h, copy_ids=ct, copy_mask=cm)
            return lp[0, 0].exp().cpu()
        logits = lm.forward(x, thought_prefix=prefix)[0, -1].float()
        return F.softmax(logits, dim=-1).cpu()


@torch.no_grad()
def evaluate_counterfactual_flips(agent: UnifiedProtoMindChat, max_new_tokens: int = 40) -> dict[str, Any]:
    stop_ids, ws_ids = _stop_and_ws_ids(agent)
    use_ptr = bool(getattr(agent.lm, "use_pointer_copy", False))
    rows: list[dict[str, Any]] = []

    for pair in COUNTERFACTUAL_PAIRS:
        prompt_ids: list[int] = []
        if TURN_A in agent.vocab.stoi:
            prompt_ids.append(agent.vocab.stoi[TURN_A])
        prompt_ids.extend(agent.vocab.encode(pair["prompt"]))
        if TURN_B in agent.vocab.stoi:
            prompt_ids.append(agent.vocab.stoi[TURN_B])

        arm_outs: dict[str, dict[str, Any]] = {}
        for key in ("a", "b"):
            spec = pair[key]
            reg = ConceptRegistry()
            eid = reg.get_or_create_concept(spec["ent"])
            el_id = reg.get_or_create_element(spec["el"])
            reg.register_element_surface(el_id, spec["el"])
            tb = ThoughtBox(
                speech_act=ACT_ASK_WH,
                epistemic_state=int(spec["state"]),
                meta_class=0,
                entity_id=eid,
                element_id=el_id,
                polarity=int(spec["pol"]),
                evidence_turns=[1],
                surface_element=spec["el"],
            )
            assert tb.has_desk_evidence(), f"Counterfactual ThoughtBox failed desk gate: {tb}"
            # Temporarily point agent.core.registry to build matching prefix embeddings
            orig_reg = agent.core.registry
            agent.core.registry = reg
            try:
                pref = agent._thought_prefix_from_tbs([tb], surface_hint=spec["el"])
                cids = (
                    build_workspace_copy_ids(tb, reg, agent.vocab, stop_ids=stop_ids, ws_tok_ids=ws_ids)
                    if use_ptr
                    else []
                )
            finally:
                agent.core.registry = orig_reg

            probs = _next_token_probs(agent, prompt_ids, pref, cids or None)
            gen_ids = agent.lm.generate(
                prompt_ids,
                agent.device,
                max_new_tokens=max_new_tokens,
                thought_prefix=pref,
                temperature=0.0,
                repetition_penalty=1.18,
                no_repeat_ngram_size=4,
                stop_ids=stop_ids,
                no_immediate_repeat_ids=agent._long_tok_ids,
                whitespace_ids=ws_ids,
                copy_ids=(cids or None) if use_ptr else None,
            )
            reply = agent.vocab.decode(gen_ids).split("\n", 1)[0].strip()
            gate_val = getattr(agent.lm, "last_copy_gate_mean", None)
            hit = spec["target"].lower() in reply.lower()
            arm_outs[key] = {
                "reply": reply,
                "probs": probs,
                "copy_gate_mean": gate_val,
                "target_hit": bool(hit),
            }

        prob_l1 = float((arm_outs["a"]["probs"] - arm_outs["b"]["probs"]).abs().sum().item())
        flipped = arm_outs["a"]["reply"].strip() != arm_outs["b"]["reply"].strip()
        rows.append({
            "id": pair["id"],
            "lang": pair["lang"],
            "flipped": bool(flipped),
            "prob_l1": round(prob_l1, 4),
            "reply_a": arm_outs["a"]["reply"],
            "reply_b": arm_outs["b"]["reply"],
            "hit_a": arm_outs["a"]["target_hit"],
            "hit_b": arm_outs["b"]["target_hit"],
            "gate_a": arm_outs["a"]["copy_gate_mean"],
            "gate_b": arm_outs["b"]["copy_gate_mean"],
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        flips = sum(1 for r in sub if r["flipped"])
        hits = sum((1 if r["hit_a"] else 0) + (1 if r["hit_b"] else 0) for r in sub)
        return {
            "n_pairs": len(sub),
            "greedy_reply_flip_rate": round(flips / float(n), 4),
            "mean_first_tok_prob_l1": round(sum(r["prob_l1"] for r in sub) / float(n), 4),
            "target_slot_hit_rate": round(hits / float(2 * n), 4),
        }

    return {
        "overall": _agg(rows),
        "by_lang": {
            "ja": _agg([r for r in rows if r["lang"] == "ja"]),
            "en": _agg([r for r in rows if r["lang"] == "en"]),
        },
        "rows": rows,
    }


def _evaluate_hallucination_and_gates(
    agent: UnifiedProtoMindChat,
    *,
    max_new_tokens: int = 64,
    n_candidates: int = 1,
) -> dict[str, Any]:
    """Measure unknown hallucination rate, unprovenanced content token rate, and copy-gate telemetry."""
    stop_ctoks: set[str] = {
        w.lower()
        for w in (
            agent.lang_stats.connectors
            + agent.lang_stats.leading_determiners
            + agent.lang_stats.copula_endings
            + agent.lang_stats.discourse_openers
            + agent.lang_stats.wh_units
        )
        if w
    }
    pers_tokens: set[str] = set()
    for recs in agent.core.ltm.claims.values():
        for r in recs:
            if not r.superseded and getattr(r, "memory_layer", "") == "personality":
                nm = agent.core.registry.concept_name(r.entity_id) or ""
                pers_tokens.update(t.lower() for t in agent.extractor._content_tokens_for_registry(nm))

    grounded_gates: list[float] = []
    empty_gates: list[float] = []
    total_grounded_ctoks = 0
    unprov_ctoks = 0
    unk_rows: list[dict[str, Any]] = []
    grounded_rows: list[dict[str, Any]] = []

    for dom_name, langs in STAGE0_DOMAINS.items():
        for lang, spec in langs.items():
            prose_ctoks: set[str] = set()
            for para in spec["prose"]:
                prose_ctoks.update(t.lower() for t in agent.extractor._content_tokens_for_registry(para))
            for case in spec["cases"]:
                cat = case["category"]
                if cat not in ("known_fact", "derived_inheritance", "unknown_absent"):
                    continue
                agent.reset_conversation(clear_memory=True)
                for p_i, para in enumerate(spec["prose"]):
                    agent.read_document(para, doc_id=f"sp_{dom_name}_{lang}_{p_i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                reply, _tb = agent.respond(
                    case["prompt"], n_candidates=n_candidates, temperature=0.0, max_new_tokens=max_new_tokens
                )
                g_mean = getattr(agent, "last_copy_gate_mean", None)
                if cat == "unknown_absent":
                    ok, reason = score_surface_response(case, reply, lang)
                    if g_mean is not None:
                        empty_gates.append(float(g_mean))
                    unk_rows.append({
                        "id": case["id"],
                        "lang": lang,
                        "hallucinated": not ok,
                        "reply": reply,
                        "reason": reason,
                        "copy_gate_mean": g_mean,
                    })
                else:
                    if g_mean is not None:
                        grounded_gates.append(float(g_mean))
                    allowed = set(prose_ctoks) | set(pers_tokens) | stop_ctoks | {
                        t.lower() for t in agent.extractor._content_tokens_for_registry(case["prompt"])
                    }
                    r_ctoks = [t.lower() for t in agent.extractor._content_tokens_for_registry(reply)]
                    n_unp = 0
                    for rt in r_ctoks:
                        total_grounded_ctoks += 1
                        if not any(agent.core.ltm._token_match_pair(rt, aw) or rt == aw for aw in allowed):
                            n_unp += 1
                            unprov_ctoks += 1
                    grounded_rows.append({
                        "id": case["id"],
                        "lang": lang,
                        "reply": reply,
                        "n_ctoks": len(r_ctoks),
                        "n_unprovenanced": n_unp,
                        "copy_gate_mean": g_mean,
                    })

    def _unk_rate(sub: list[dict[str, Any]]) -> float:
        return round(sum(1 for r in sub if r["hallucinated"]) / float(max(1, len(sub))), 4)

    return {
        "unknown_hallucination_rate": _unk_rate(unk_rows),
        "unknown_hallucination_by_lang": {
            "ja": _unk_rate([r for r in unk_rows if r["lang"] == "ja"]),
            "en": _unk_rate([r for r in unk_rows if r["lang"] == "en"]),
        },
        "grounded_unprovenanced_content_rate": round(unprov_ctoks / float(max(1, total_grounded_ctoks)), 4),
        "grounded_total_content_tokens": total_grounded_ctoks,
        "grounded_unprovenanced_tokens": unprov_ctoks,
        "copy_gate_mean_grounded": round(sum(grounded_gates) / len(grounded_gates), 4) if grounded_gates else None,
        "copy_gate_mean_empty": round(sum(empty_gates) / len(empty_gates), 4) if empty_gates else None,
        "unknown_rows": unk_rows,
        "grounded_rows": grounded_rows,
    }


def _check_en_space_integrity(replies: list[str]) -> dict[str, Any]:
    """Verify multi-character English replies preserve whitespace word boundaries."""
    checked = [r.strip() for r in replies if r and len(r.strip()) >= 12 and r.isascii()]
    if not checked:
        return {"n_checked": 0, "en_space_integrity": None}
    ok_cnt = 0
    bad_examples: list[str] = []
    for r in checked:
        has_space = " " in r
        runs = [len(m.group(0)) for m in re.finditer(r"[A-Za-z]+", r)]
        max_run = max(runs) if runs else 0
        if has_space and max_run <= 24:
            ok_cnt += 1
        elif len(bad_examples) < 5:
            bad_examples.append(r)
    return {
        "n_checked": len(checked),
        "passed": ok_cnt,
        "en_space_integrity": round(ok_cnt / float(len(checked)), 4),
        "bad_examples": bad_examples,
    }


def _load_per_source_val_losses(model_dir: Path) -> dict[str, Any] | None:
    for fname in ("train_pointer_copy_log.json", "train_speech_only_log.json", "train_info.json"):
        p = model_dir / fname
        if p.exists():
            try:
                blob = json.loads(p.read_text(encoding="utf-8"))
                return {"source_file": fname, "data": blob}
            except Exception:
                return {"source_file": fname, "error": "failed_to_parse"}
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate all 6 §5 Speech-Only / Pointer-Copy metrics.")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--extractor-mode", choices=("auto", "statistical", "neural", "hybrid"), default="auto")
    ap.add_argument("--with-diverse-prose", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--n-candidates", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = ROOT / args.model_dir
    agent = UnifiedProtoMindChat.load(model_dir, device=dev)
    if args.extractor_mode != "auto":
        agent.extractor_mode = args.extractor_mode

    stage0 = evaluate_protomind_stage0(
        agent, max_new_tokens=args.max_new_tokens, n_candidates=args.n_candidates
    )
    cf = evaluate_counterfactual_flips(agent, max_new_tokens=min(40, args.max_new_tokens))
    hal = _evaluate_hallucination_and_gates(
        agent, max_new_tokens=args.max_new_tokens, n_candidates=args.n_candidates
    )
    div = evaluate_diverse_prose(agent, max_new_tokens=args.max_new_tokens, n_candidates=args.n_candidates) if args.with_diverse_prose else None

    en_replies = [r["reply"] for r in stage0["rows"] if r["lang"] == "en"] + [
        r["reply_a"] for r in cf["rows"] if r["lang"] == "en"
    ] + [r["reply_b"] for r in cf["rows"] if r["lang"] == "en"]
    if div is not None:
        en_replies.extend(r["reply"] for r in div["rows"] if r["lang"] == "en")
    en_ws = _check_en_space_integrity(en_replies)

    s0_sum = stage0["summary"]
    known_cat = s0_sum.get("by_category", {}).get("known_fact", {})
    unk_cat = s0_sum.get("by_category", {}).get("unknown_absent", {})
    report = {
        "benchmark": "speech_only_metrics_v71",
        "model_dir": args.model_dir,
        "use_pointer_copy": bool(getattr(agent.lm, "use_pointer_copy", False)),
        "extractor_mode": agent.extractor_mode,
        "n_params": int(sum(p.numel() for p in agent.lm.parameters())),
        "elapsed_sec": round(time.time() - t0, 2),
        "metrics": {
            "1_hallucination_and_copy_gate": hal,
            "2_counterfactual_workspace_flip": cf,
            "3_epistemic_balance_and_stage0": {
                "stage0_surface_passed": s0_sum["overall_passed"],
                "stage0_surface_total": s0_sum["n_scored"],
                "stage0_surface_rate": s0_sum["overall_rate"],
                "stage0_wilson_95": s0_sum["overall_wilson_95ci"],
                "stage0_structured_rate": s0_sum["structured_epistemic_rate"],
                "principle10_escape_rate": round(1.0 - float(known_cat.get("rate", 0.0)), 4),
                "unknown_hallucination_rate": round(1.0 - float(unk_cat.get("rate", 0.0)), 4),
                "alignment_crosstab": s0_sum.get("alignment_crosstab"),
                "by_category": s0_sum.get("by_category"),
            },
            "4_diverse_prose_reading": div["summary"] if div is not None else None,
            "5_per_source_val_losses": _load_per_source_val_losses(model_dir),
            "6_ja_en_parity_and_whitespace": {
                "ja_stage0_surface_rate": s0_sum.get("by_language", {}).get("ja", {}).get("rate"),
                "en_stage0_surface_rate": s0_sum.get("by_language", {}).get("en", {}).get("rate"),
                "ja_cf_flip_rate": cf["by_lang"]["ja"]["greedy_reply_flip_rate"],
                "en_cf_flip_rate": cf["by_lang"]["en"]["greedy_reply_flip_rate"],
                "en_space_integrity": en_ws,
            },
        },
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {
        "model_dir": args.model_dir,
        "use_pointer_copy": report["use_pointer_copy"],
        "n_params": report["n_params"],
        "unknown_hallucination_rate": hal["unknown_hallucination_rate"],
        "grounded_unprovenanced_content_rate": hal["grounded_unprovenanced_content_rate"],
        "copy_gate_mean_grounded": hal["copy_gate_mean_grounded"],
        "copy_gate_mean_empty": hal["copy_gate_mean_empty"],
        "cf_flip_rate": cf["overall"]["greedy_reply_flip_rate"],
        "cf_prob_l1": cf["overall"]["mean_first_tok_prob_l1"],
        "cf_slot_hit_rate": cf["overall"]["target_slot_hit_rate"],
        "stage0_surface_rate": s0_sum["overall_rate"],
        "stage0_structured_rate": s0_sum["structured_epistemic_rate"],
        "p10_escape_rate": report["metrics"]["3_epistemic_balance_and_stage0"]["principle10_escape_rate"],
        "alignment_crosstab_totals": (s0_sum.get("alignment_crosstab") or {}).get("totals"),
        "diverse_prose_rate": (div["summary"]["overall_rate"] if div else None),
        "en_space_integrity": en_ws["en_space_integrity"],
        "elapsed_sec": report["elapsed_sec"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
