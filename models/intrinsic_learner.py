"""Stage 2 Intrinsic Self-Directed Thought Development (Strategy X v7.0).

Implements masked-reason self-checking rewards (zero external judges, zero raw self-confidence
rewards — preventing PRISM-style overconfidence collapse) and systematic step-count / innate-vs-learned
ablation across `max_steps in (1, 2, 4, 6)`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from models.conceptual_loop import (
    IterativeConceptualEngine,
    MetacognitiveController,
    ProvenanceTrace,
    TensionVector,
)
from models.protomind_core import LAYER_KNOWLEDGE, REL_IS_A, STATE_DERIVED, ThoughtBox
from models.unified_agent import DOC_SEP, TURN_A, TURN_B


@torch.no_grad()
def masked_reason_likelihood_reward(
    agent: Any,
    premise_text: str,
    why_prompt: str,
    masked_reason_text: str,
    tb: ThoughtBox,
    *,
    surface_hint: str = "",
) -> dict[str, float]:
    """Measure how much the calibrated ThoughtBox helps our own LM predict `masked_reason_text`.

    Combines:
    1. Conditional NLL gain on `masked_reason_text`: `nll(zero_cal_prefix) - nll(cal_prefix)`
    2. Self-supervised `ConceptJEPA` alignment between active conceptual loop chain and `masked_reason_text`
    3. Innate `TensionVector` reduction from initial to final scratchpad state.
    Never uses raw self-confidence as a positive reward signal.
    """
    tok = agent.vocab
    dev = agent.device
    turns_enc = []
    if TURN_A in tok.stoi:
        turns_enc.append(tok.stoi[TURN_A])
    turns_enc.extend(tok.encode(why_prompt.strip() + "\n"))
    if TURN_B in tok.stoi:
        turns_enc.append(tok.stoi[TURN_B])
    r_ids = tok.encode(masked_reason_text.strip() + "\n")
    if not r_ids:
        return {"nll_gain": 0.0, "jepa_sim": 0.0, "tension_drop": 0.0, "total_reward": 0.0}

    ctx_lim = int(agent.lm.ctx)
    prompt_keep = max(8, ctx_lim - len(r_ids) - 16)
    prompt_ids = turns_enc[-prompt_keep:]
    full_ids = (prompt_ids + r_ids)[:ctx_lim]
    p_len = len(prompt_ids)
    r_len = len(full_ids) - p_len
    if r_len <= 1:
        return {"nll_gain": 0.0, "jepa_sim": 0.0, "tension_drop": 0.0, "total_reward": 0.0}

    x = torch.tensor(full_ids, dtype=torch.long, device=dev).unsqueeze(0)
    mask = torch.zeros_like(x, dtype=torch.float32)
    mask[:, p_len:] = 1.0

    # Zero-calibration prefix vs current calibrated prefix
    hint = surface_hint or f"{why_prompt} {premise_text[:80]}".strip()
    saved_scale = float(agent.metacog.calibration_scale.item())
    agent.metacog.calibration_scale.data.zero_()
    pref_base = agent._thought_prefix_from_tbs([tb] if tb.has_desk_evidence() else [], surface_hint=hint)
    loss_base = float(agent.lm.loss(x, mask, thought_prefix=pref_base).item())

    agent.metacog.calibration_scale.data.fill_(saved_scale)
    pref_cal = agent._thought_prefix_from_tbs([tb] if tb.has_desk_evidence() else [], surface_hint=hint)
    loss_cal = float(agent.lm.loss(x, mask, thought_prefix=pref_cal).item())

    nll_gain = max(-1.5, min(1.5, loss_base - loss_cal))

    # ConceptJEPA alignment between active loop elements and masked ground-truth explanation
    jepa_sim = 0.0
    if getattr(agent, "concept_jepa", None) is not None and tb.loop_chain_elements:
        el_txts = [
            agent.core.registry.element_surface(eid) or agent.core.registry.element_name(eid)
            for eid, _ in tb.loop_chain_elements
            if eid is not None and eid >= 0
        ]
        chain_str = " ".join(s for s in el_txts if s and s != "?")
        if chain_str:
            jepa_sim = float(
                agent.concept_jepa.cosine_similarity_texts(chain_str, masked_reason_text, tok, agent.lm, dev)
            )

    tension_mag = sum(tb.tension_trace)
    tension_drop = max(0.0, 1.0 - tension_mag)
    total = 0.45 * nll_gain + 0.35 * max(0.0, jepa_sim) + 0.20 * tension_drop
    return {
        "loss_base": round(loss_base, 4),
        "loss_cal": round(loss_cal, 4),
        "nll_gain": round(nll_gain, 4),
        "jepa_sim": round(jepa_sim, 4),
        "tension_drop": round(tension_drop, 4),
        "total_reward": round(total, 4),
    }


@torch.no_grad()
def run_step_and_innate_ablation(
    agent: Any,
    scenarios: list[dict[str, Any]],
    *,
    step_counts: tuple[int, ...] = (1, 2, 4, 6),
) -> dict[str, Any]:
    """Compare innate 5-op schema (`policy_ready=False`) vs learned policy (`policy_ready=True`) across step counts K."""
    prev_ready = bool(agent.metacog.policy_ready.item())
    prev_mode = getattr(agent, "extractor_mode", "statistical")
    if getattr(agent, "neural_extractor", None) is not None:
        agent.extractor_mode = "hybrid"

    results: dict[str, dict[str, Any]] = {"innate_only": {}, "learned_policy": {}}
    try:
        for mode_lbl, p_ready in (("innate_only", False), ("learned_policy", True)):
            agent.metacog.policy_ready.fill_(p_ready)
            for k in step_counts:
                closed_cnt = 0
                tot_tension = 0.0
                tot_ops = 0
                tot_dir = 0.0
                n_ev = 0
                for sc in scenarios:
                    agent.reset_conversation(clear_memory=True)
                    for idx_p, para in enumerate(sc["premises"]):
                        agent.read_document(para, doc_id=f"abl_{idx_p}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                    reg = agent.core.registry
                    ent_id = reg.surface_to_concept.get(sc["goal_entity"].lower())
                    if ent_id is None:
                        for surf, cid in reg.surface_to_concept.items():
                            if sc["goal_entity"].lower() in surf:
                                ent_id = cid
                                break
                    el_id = agent._resolve_causal_element_id(sc["goal_element"]) if ent_id is not None else None
                    if ent_id is None or el_id is None:
                        n_ev += 1
                        tot_tension += 1.0
                        continue
                    engine = IterativeConceptualEngine(agent.core.ltm.causal_graph, max_steps=int(k))
                    loop_res = engine.run(
                        agent.core.ltm,
                        ent_id,
                        el_id,
                        int(sc["goal_pol"]),
                        controller=agent.metacog,
                        greedy=True,
                    )
                    n_ev += 1
                    if loop_res.closed_explanation:
                        closed_cnt += 1
                    tot_tension += sum(loop_res.final_tension.to_list())
                    tot_ops += len(loop_res.actions_taken)
                    tot_dir += float(loop_res.final_provenance.directness)
                denom = float(max(1, n_ev))
                results[mode_lbl][f"K={k}"] = {
                    "n_scenarios": n_ev,
                    "closure_rate": round(closed_cnt / denom, 4),
                    "mean_final_tension": round(tot_tension / denom, 4),
                    "mean_ops_used": round(tot_ops / denom, 4),
                    "mean_directness": round(tot_dir / denom, 4),
                }
    finally:
        agent.metacog.policy_ready.fill_(prev_ready)
        agent.extractor_mode = prev_mode
    return results
