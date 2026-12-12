"""Iterative Conceptual Scratchpad Loop & Developmental Metacognitive Controller (v6.0).

Implements the minimal-innate-substrate conceptual reasoning loop (`docs/human_thought_exemplar.md`
and `docs/designs/iterative_conceptual_loop_v6_plan.md`):
- Zero hardcoded words, scripts, character lengths, or language-specific rules (Supreme Principle 1 & 2).
- Replaces static inspector checklists with three minimal innate primitives:
  1. `ProvenanceTrace`: continuous hand-feel (`directness`, `exception_ratio`, `is_self_constructed`, `hop_count`)
     distinguishing direct memory from multi-hop deduction and self-constructed abductive hypotheses.
  2. `TensionVector`: continuous conflict/gap signals (`conflict_energy`, `gap_energy`,
     `sign_mismatch_energy`, `irrelevance_energy`).
  3. `ConceptualScratchpad` + 5 primitive operations (`ACT_EXPAND`, `ACT_PRUNE`, `ACT_CONTRAST_SIBLINGS`,
     `ACT_CHAIN_ABDUCTION`, `ACT_COMMIT_SPEAK`) driven by a trainable `MetacognitiveController` (`nn.Module`)
     that learns metacognitive braking & calibration from dialogue feedback and parameter-perturbation RL.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LOOP_ACT_EXPAND = 0
LOOP_ACT_PRUNE = 1
LOOP_ACT_CONTRAST_SIBLINGS = 2
LOOP_ACT_CHAIN_ABDUCTION = 3
LOOP_ACT_COMMIT_SPEAK = 4
N_LOOP_ACTS = 5

LOOP_ACT_NAMES = {
    LOOP_ACT_EXPAND: "expand_entity",
    LOOP_ACT_PRUNE: "prune_branch",
    LOOP_ACT_CONTRAST_SIBLINGS: "contrast_siblings",
    LOOP_ACT_CHAIN_ABDUCTION: "chain_abduction",
    LOOP_ACT_COMMIT_SPEAK: "commit_speak",
}

# Epistemic gate action space (Step 3A self-developmental replacement for fixed AQ/condition branching)
# Polarity (+1/-1) is innate (matcher verdict x claim polarity); the gate only chooses the epistemic stance.
EPISTEMIC_ACT_ANSWER = 0
EPISTEMIC_ACT_ABSTAIN_UNKNOWN = 1
EPISTEMIC_ACT_ASK_SUBTYPE = 2
EPISTEMIC_ACT_ASK_CONDITION = 3
N_EPISTEMIC_GATE_ACTS = 4

EPISTEMIC_ACT_NAMES = {
    EPISTEMIC_ACT_ANSWER: "answer",
    EPISTEMIC_ACT_ABSTAIN_UNKNOWN: "abstain_unknown",
    EPISTEMIC_ACT_ASK_SUBTYPE: "ask_subtype",
    EPISTEMIC_ACT_ASK_CONDITION: "ask_condition",
}


@dataclass
class EpistemicSensorPacket:
    """Language-independent continuous + graph-structural sensor vector for ACT_ASK_YN gating.

    Invariant (P1-3): Every element in `to_feature_vector()` is a continuous probability or graph/structural
    indicator. Zero hardcoded probability cutoffs or max/min selectors across heterogeneous paths.
    """

    BASE_FEAT_DIM = 42
    RAW_TEXT_FEAT_DIM = 5
    TOTAL_FEAT_DIM = 47

    # Primary claim features (16 dims: signed structured matcher channels + provenance/graph)
    pos_same: float = 0.0
    pos_ent: float = 0.0
    pos_neg_rel: float = 0.0
    pos_exc_rel: float = 0.0
    neg_same: float = 0.0
    neg_ent: float = 0.0
    neg_neg_rel: float = 0.0
    neg_exc_rel: float = 0.0
    p_unr: float = 1.0
    depth_norm: float = 0.0
    is_direct_hit: float = 0.0
    is_hearsay: float = 0.0
    is_episodic_entity: float = 0.0
    has_same_utt_episodic_entity: float = 0.0
    has_direct_isa: float = 0.0
    has_winning_claim: float = 0.0

    # Separate raw_text matcher path (5 dims; zeroed when use_raw_text=False for P1-1 ablation)
    raw_p_same: float = 0.0
    raw_p_ent: float = 0.0
    raw_p_neg: float = 0.0
    raw_p_exc: float = 0.0
    raw_p_unr: float = 1.0

    # Subtype-conflict tension (11 dims; exclusion strictly via concept ID + TENTATIVE_MORPH)
    sub_same: float = 0.0
    sub_ent: float = 0.0
    sub_neg: float = 0.0
    sub_exc: float = 0.0
    sub_unr: float = 1.0
    sub_opposes_parent: float = 0.0
    sub_via_direct_isa: float = 0.0
    sub_via_same_utt_episodic: float = 0.0
    sub_via_trait_only: float = 0.0
    has_exact_excluded_subtype: float = 0.0
    has_any_chat_neg_isa: float = 0.0

    # Conditional-rule tension (14 dims; Path C2 enforces P0-1 structural isolation)
    has_condition_rule: float = 0.0
    condition_exclusive: float = 0.0
    c_eff_same: float = 0.0
    c_eff_ent: float = 0.0
    c_eff_neg: float = 0.0
    c_eff_exc: float = 0.0
    c_unr: float = 1.0
    c_subj_compat: float = 0.0
    a_eff_same: float = 0.0
    a_eff_ent: float = 0.0
    a_eff_neg: float = 0.0
    a_eff_exc: float = 0.0
    a_unr: float = 1.0
    a_subj_compat: float = 0.0

    # Identity channel (1 dim, Step 3A (A)-2): the settling atom belongs to another concept than the one asked
    # (situation-level match across entities). How far such a match is trusted is left to the learned gate,
    # together with the matcher's own continuous relation probabilities above.
    cross_entity_hit: float = 0.0

    # Non-feature slot pointers for downstream ThoughtBox / SpeechRealizer wiring
    top_subtype_id: int | None = None
    top_subtype_name: str = ""
    top_subtype_evidence_text: str = ""
    top_subtype_evidence_pol: int = 0
    top_subtype_evidence_sf: str = ""
    top_subtype_raw_conf: float = 0.0
    top_subtype_parent_id: int | None = None
    top_subtype_parent_claim_pol: int = 0
    top_subtype_parent_evidence_text: str = ""
    top_subtype_target_entity_id: int | None = None
    top_subtype_match_rel: int = -1
    condition_inquiry_text: str = ""
    condition_evidence_text: str = ""
    condition_obs_turns: list[int] = field(default_factory=list)
    p0_1_filtered_candidates: int = 0

    def to_feature_vector(self, *, use_raw_text: bool = False) -> list[float]:
        raw_slice = (
            [self.raw_p_same, self.raw_p_ent, self.raw_p_neg, self.raw_p_exc, self.raw_p_unr]
            if use_raw_text
            else [0.0, 0.0, 0.0, 0.0, 0.0]
        )
        return [
            float(self.pos_same),
            float(self.pos_ent),
            float(self.pos_neg_rel),
            float(self.pos_exc_rel),
            float(self.neg_same),
            float(self.neg_ent),
            float(self.neg_neg_rel),
            float(self.neg_exc_rel),
            float(self.p_unr),
            float(self.depth_norm),
            float(self.is_direct_hit),
            float(self.is_hearsay),
            float(self.is_episodic_entity),
            float(self.has_same_utt_episodic_entity),
            float(self.has_direct_isa),
            float(self.has_winning_claim),
            *[float(x) for x in raw_slice],
            float(self.sub_same),
            float(self.sub_ent),
            float(self.sub_neg),
            float(self.sub_exc),
            float(self.sub_unr),
            float(self.sub_opposes_parent),
            float(self.sub_via_direct_isa),
            float(self.sub_via_same_utt_episodic),
            float(self.sub_via_trait_only),
            float(self.has_exact_excluded_subtype),
            float(self.has_any_chat_neg_isa),
            float(self.has_condition_rule),
            float(self.condition_exclusive),
            float(self.c_eff_same),
            float(self.c_eff_ent),
            float(self.c_eff_neg),
            float(self.c_eff_exc),
            float(self.c_unr),
            float(self.c_subj_compat),
            float(self.a_eff_same),
            float(self.a_eff_ent),
            float(self.a_eff_neg),
            float(self.a_eff_exc),
            float(self.a_unr),
            float(self.a_subj_compat),
            float(self.cross_entity_hit),
        ]


@dataclass
class ProvenanceTrace:
    """Continuous internal hand-feel distinguishing external memory from self-constructed hypotheses."""

    directness: float = 1.0          # 1.0=direct LTM, 0.85^h=strict chain, 0.65^h=default, 0.35=abduced hypothesis
    exception_ratio: float = 0.0     # >0 when subtype counterexamples exist (Op #1)
    is_self_constructed: float = 0.0 # 1.0 when assembled via abductive hypothesis chaining (Op #8)
    hop_count: int = 0

    def to_list(self) -> list[float]:
        return [
            float(self.directness),
            float(self.exception_ratio),
            float(self.is_self_constructed),
            min(1.0, float(self.hop_count) / 4.0),
        ]


@dataclass
class TensionVector:
    """Minimal innate conflict/gap sensor over the active `ConceptualScratchpad`."""

    conflict_energy: float = 0.0       # Opposite polarity or incompatible claims on same (entity, element) (Op #4)
    gap_energy: float = 0.0            # Unclosed explanatory gap toward goal (entity, goal_element, goal_pol) (Op #7)
    sign_mismatch_energy: float = 0.0  # Active branch reinforces -goal_pol instead of +goal_pol (Op #2)
    irrelevance_energy: float = 0.0    # Active branch has zero causal reachability to goal_element (Op #5)

    def to_list(self) -> list[float]:
        return [
            float(self.conflict_energy),
            float(self.gap_energy),
            float(self.sign_mismatch_energy),
            float(self.irrelevance_energy),
        ]


@dataclass
class ScratchpadItem:
    """Single formal concept proposition or causal chain living on `ConceptualScratchpad`."""

    item_id: int
    kind: str  # "goal" | "recalled_attr" | "sibling_shared" | "sibling_delta" | "hypothesis_chain" | "conflict_fix"
    entity_id: int | None
    element_id: int | None
    polarity: int
    target_entity_id: int | None = None
    provenance: ProvenanceTrace = field(default_factory=ProvenanceTrace)
    sign_towards_goal: int = 0
    goal_reachable: bool = True
    pruned: bool = False
    prune_reason: str = ""
    chain_nodes: list[tuple[int, int]] = field(default_factory=list)
    dual_tradeoff_elements: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class ConceptualLoopResult:
    """Result of running the multi-step `IterativeConceptualEngine` prior to speaking."""

    goal_entity_id: int | None
    goal_element_id: int | None
    goal_polarity: int
    closed_explanation: bool
    actions_taken: list[int]
    items: list[ScratchpadItem]
    final_tension: TensionVector
    final_provenance: ProvenanceTrace
    active_chain_elements: list[tuple[int, int]]
    pruned_elements: list[tuple[int, str]]
    corrected_mixups: list[tuple[int, int, int]]
    dual_tradeoff_elements: list[tuple[int, int]] = field(default_factory=list)
    controller_log_probs: list[torch.Tensor] = field(default_factory=list)

    def summary_dict(self, registry: Any | None = None) -> dict[str, Any]:
        def _el(eid: int | None) -> str:
            if registry is None or eid is None:
                return str(eid)
            return registry.element_surface(eid) or registry.element_name(eid)

        def _ent(cid: int | None) -> str:
            if registry is None or cid is None:
                return str(cid)
            return registry.concept_name(cid)

        return {
            "goal": (_ent(self.goal_entity_id), _el(self.goal_element_id), self.goal_polarity),
            "closed_explanation": self.closed_explanation,
            "actions": [LOOP_ACT_NAMES.get(a, str(a)) for a in self.actions_taken],
            "active_chain": [(_el(e), p) for e, p in self.active_chain_elements],
            "dual_tradeoffs": [(_el(e), p) for e, p in self.dual_tradeoff_elements],
            "pruned": [(_el(e), r) for e, r in self.pruned_elements],
            "corrected_mixups": [(_ent(c), _el(e), p) for c, e, p in self.corrected_mixups],
            "provenance": {
                "directness": round(self.final_provenance.directness, 4),
                "exception_ratio": round(self.final_provenance.exception_ratio, 4),
                "is_self_constructed": round(self.final_provenance.is_self_constructed, 4),
                "hop_count": self.final_provenance.hop_count,
            },
            "tension": {
                "conflict": round(self.final_tension.conflict_energy, 4),
                "gap": round(self.final_tension.gap_energy, 4),
                "sign_mismatch": round(self.final_tension.sign_mismatch_energy, 4),
                "irrelevance": round(self.final_tension.irrelevance_energy, 4),
            },
        }


class MetacognitiveController(nn.Module):
    """Developmental neural policy & continuous prefix calibrator trained from dialogue feedback / RL."""

    FEAT_DIM = 12
    GATE_HIDDEN = 24
    # keys absent from checkpoints written before the confidence calibrator existed (default init is the identity map)
    LEGACY_OPTIONAL_STATE_KEYS = frozenset({"conf_temperature", "conf_bias"})
    OPTIONAL_NEW_STATE_KEYS = frozenset({
        "epistemic_gate_linear.weight",
        "epistemic_gate_linear.bias",
        "epistemic_gate_mlp.0.weight",
        "epistemic_gate_mlp.0.bias",
        "epistemic_gate_mlp.2.weight",
        "epistemic_gate_mlp.2.bias",
        "hearsay_penalty_raw",
        "epistemic_gate_ready",
        "epistemic_gate_use_mlp",
        "epistemic_gate_use_raw_text",
    })

    def __init__(self, d_model: int = 2048, hidden_dim: int = 64, *, calibrated_init: bool = False) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.policy_net = nn.Sequential(
            nn.Linear(self.FEAT_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, N_LOOP_ACTS),
        )
        self.calibration_net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.cal_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.calibration_net[-1].weight, std=0.02)
        nn.init.zeros_(self.calibration_net[-1].bias)
        self.calibration_scale = nn.Parameter(torch.tensor(0.25 if calibrated_init else 0.0))
        self.conf_temperature = nn.Parameter(torch.tensor(1.0))
        self.conf_bias = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("policy_ready", torch.tensor(bool(calibrated_init), dtype=torch.bool))

        # Step 3A: Self-developmental epistemic gate replacing fixed AQ/condition branching
        self.epistemic_gate_linear = nn.Linear(EpistemicSensorPacket.TOTAL_FEAT_DIM, N_EPISTEMIC_GATE_ACTS)
        self.epistemic_gate_mlp = nn.Sequential(
            nn.Linear(EpistemicSensorPacket.TOTAL_FEAT_DIM, self.GATE_HIDDEN),
            nn.SiLU(),
            nn.Linear(self.GATE_HIDDEN, N_EPISTEMIC_GATE_ACTS),
        )
        self.hearsay_penalty_raw = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("epistemic_gate_ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("epistemic_gate_use_mlp", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("epistemic_gate_use_raw_text", torch.tensor(False, dtype=torch.bool))
        self.eval_frozen: bool = False
        self._frozen_snapshot: dict[str, torch.Tensor] | None = None

    def set_eval_frozen(self, frozen: bool = True) -> None:
        """Freeze controller parameters for P0-3 evaluation hygiene & snapshot weights for conversation resets."""
        self.eval_frozen = bool(frozen)
        if self.eval_frozen:
            self.eval()
            self._frozen_snapshot = {k: v.detach().clone() for k, v in self.state_dict().items()}
        else:
            self._frozen_snapshot = None

    def restore_frozen_snapshot(self) -> None:
        """Restore eval snapshot across `reset_conversation` guarantees zero state drift during evaluation."""
        if self.eval_frozen and self._frozen_snapshot is not None:
            self.load_state_dict(self._frozen_snapshot, strict=True)
            self.eval()

    def apply_hearsay_discount(self, conf: float, is_hearsay: bool) -> float:
        """P1-5 monotonic trainable hearsay discount: `exp(-softplus(w).clamp_min(1e-4)) < 1.0` strictly."""
        c = float(conf)
        if not is_hearsay or c <= 0.0:
            return c
        factor = float(torch.exp(-F.softplus(self.hearsay_penalty_raw.float()).clamp_min(1e-4)).item())
        return c * factor

    def epistemic_logits(self, feat: torch.Tensor) -> torch.Tensor:
        if bool(self.epistemic_gate_use_mlp.item()):
            return self.epistemic_gate_mlp(feat)
        return self.epistemic_gate_linear(feat)

    def decide_epistemic_action(self, packet: EpistemicSensorPacket) -> tuple[int, list[float]]:
        use_raw = bool(self.epistemic_gate_use_raw_text.item())
        p_param = self.epistemic_gate_linear.weight
        with torch.no_grad():
            x = torch.tensor(
                packet.to_feature_vector(use_raw_text=use_raw),
                dtype=p_param.dtype,
                device=p_param.device,
            ).unsqueeze(0)
            logits = self.epistemic_logits(x)[0]
            probs = torch.softmax(logits.float(), dim=-1)
            act = int(torch.argmax(probs).item())
            return act, [float(v) for v in probs.tolist()]

    def update_epistemic_from_feedback(
        self,
        packet: EpistemicSensorPacket,
        target_action: int,
        *,
        lr: float = 0.05,
        steps: int = 1,
    ) -> float:
        """Online weight update from dialogue feedback; strict no-op when `eval_frozen=True`."""
        if self.eval_frozen or steps <= 0:
            return 0.0
        use_mlp = bool(self.epistemic_gate_use_mlp.item())
        use_raw = bool(self.epistemic_gate_use_raw_text.item())
        head = self.epistemic_gate_mlp if use_mlp else self.epistemic_gate_linear
        p_param = next(head.parameters())
        was_training = self.training
        self.train()
        opt = torch.optim.SGD(head.parameters(), lr=float(lr))
        x = torch.tensor(
            packet.to_feature_vector(use_raw_text=use_raw),
            dtype=p_param.dtype,
            device=p_param.device,
        ).unsqueeze(0)
        tgt = torch.tensor([int(target_action)], dtype=torch.long, device=p_param.device)
        last_loss = 0.0
        try:
            with torch.enable_grad():
                for _ in range(int(steps)):
                    opt.zero_grad()
                    logits = head(x).float()
                    loss = F.cross_entropy(logits, tgt)
                    loss.backward()
                    opt.step()
                    last_loss = float(loss.item())
        finally:
            self.train(was_training)
        return last_loss

    def epistemic_gate_state_dict(self) -> dict[str, torch.Tensor]:
        sd = self.state_dict()
        return {k: v.detach().cpu().clone() for k, v in sd.items() if k in self.OPTIONAL_NEW_STATE_KEYS}

    def load_epistemic_gate_state(self, src: Any) -> None:
        """Load epistemic gate weights/buffers strictly checking key allowlist."""
        if not isinstance(src, dict):
            from pathlib import Path
            p = next(self.parameters())
            raw = torch.load(Path(src), map_location=p.device, weights_only=True)
        else:
            raw = src
        if "state_dict" in raw and isinstance(raw["state_dict"], dict):
            raw = raw["state_dict"]
        unknown = sorted(k for k in raw.keys() if k not in self.OPTIONAL_NEW_STATE_KEYS)
        if unknown:
            raise RuntimeError(f"Unexpected keys in epistemic gate state: {unknown}")
        cur = self.state_dict()
        p_dev = next(self.parameters()).device
        for k, v in raw.items():
            tgt = cur[k]
            if v.dim() == 2 and tgt.dim() == 2 and v.shape[0] == tgt.shape[0] and v.shape[1] < tgt.shape[1]:
                # The sensor vector grew (new channels are appended at the end): the new input columns start at zero,
                # so a gate trained before the growth decides exactly as before until it is trained again.
                grown = torch.zeros_like(tgt)
                grown[:, : v.shape[1]] = v.to(device=p_dev, dtype=tgt.dtype)
                cur[k] = grown
            else:
                cur[k] = v.to(device=p_dev, dtype=tgt.dtype)
        self.load_state_dict(cur, strict=True)
        if self.eval_frozen:
            self._frozen_snapshot = {k: v.detach().clone() for k, v in self.state_dict().items()}

    def calibrate_confidence(self, raw_conf: float) -> float:
        """Apply learned monotonic Platt/temperature scaling mapping raw certainty `[0, 1]` -> calibrated probability."""
        p = max(1e-4, min(1.0 - 1e-4, float(raw_conf)))
        logit = math.log(p / (1.0 - p))
        temp = max(0.25, float(self.conf_temperature.item()))
        z = logit / temp + float(self.conf_bias.item())
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z)))))

    @staticmethod
    def build_step_features(
        tension: TensionVector,
        prov: ProvenanceTrace,
        *,
        expanded: bool,
        contrasted: bool,
        chained: bool,
        step_idx: int,
        max_steps: int = 6,
    ) -> torch.Tensor:
        vals = (
            tension.to_list()
            + prov.to_list()
            + [
                1.0 if expanded else 0.0,
                1.0 if contrasted else 0.0,
                1.0 if chained else 0.0,
                min(1.0, float(step_idx) / float(max(1, max_steps))),
            ]
        )
        return torch.tensor(vals, dtype=torch.float32)

    def action_logits(self, feat: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.policy_net(feat)
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask.bool(), -1e9)
        return logits

    def calibration_vector_batch(self, tension_b: torch.Tensor, prov_b: torch.Tensor) -> torch.Tensor:
        """Batched `(B, 1, d_model)` modulation from `tension_b: (B, 4)` and `prov_b: (B, 4)`."""
        p_dtype = self.calibration_net[0].weight.dtype
        vec8 = torch.cat([tension_b, prov_b], dim=-1).to(p_dtype)
        out = self.cal_norm(self.calibration_net(vec8)).unsqueeze(1)
        rms_match = 0.25 * math.sqrt(self.d_model)
        return self.calibration_scale.to(out.dtype) * out * rms_match

    def calibration_vector(self, tension: TensionVector, prov: ProvenanceTrace, device: torch.device) -> torch.Tensor:
        """Continuous `(1, 1, d_model)` modulation RMS-matched to `ThoughtBoxEmbedder` (`0.25 * sqrt(d_model)`)."""
        t_t = torch.tensor([tension.to_list()], dtype=torch.float32, device=device)
        p_t = torch.tensor([prov.to_list()], dtype=torch.float32, device=device)
        return self.calibration_vector_batch(t_t, p_t)

    def perturbed_copy(self, sigma: float = 0.03, seed: int | None = None) -> tuple["MetacognitiveController", dict[str, torch.Tensor]]:
        """Create a parameter-perturbed twin `(controller_perturbed, eps_dict)` for differential RL distillation."""
        twin = copy.deepcopy(self)
        dev = next(self.parameters()).device
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))
        eps_map: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in twin.named_parameters():
                eps = torch.randn(p.shape, generator=gen, dtype=torch.float32).to(dev)
                eps_map[name] = eps
                p.add_((sigma * eps).to(p.dtype))
        return twin, eps_map


class CausalConceptGraph:
    """Language-independent directional influence graph `(src_el, src_pol) -> (dst_el, dst_pol)`."""

    def __init__(self) -> None:
        self.edges: dict[tuple[int, int], dict[tuple[int, int], float]] = defaultdict(dict)

    def add_link(self, src_el: int, src_pol: int, dst_el: int, dst_pol: int, weight: float = 1.0) -> None:
        s_p = 1 if src_pol >= 0 else -1
        d_p = 1 if dst_pol >= 0 else -1
        cur = self.edges[(int(src_el), s_p)].get((int(dst_el), d_p), 0.0)
        self.edges[(int(src_el), s_p)][(int(dst_el), d_p)] = max(cur, float(weight))

    def to_list(self) -> list[list[float | int]]:
        out: list[list[float | int]] = []
        for (se, sp), dsts in sorted(self.edges.items()):
            for (de, dp), w in sorted(dsts.items()):
                out.append([int(se), int(sp), int(de), int(dp), float(w)])
        return out

    @classmethod
    def from_list(cls, items: list[list[float | int]]) -> "CausalConceptGraph":
        g = cls()
        for row in items:
            if len(row) >= 4:
                w = float(row[4]) if len(row) >= 5 else 1.0
                g.add_link(int(row[0]), int(row[1]), int(row[2]), int(row[3]), w)
        return g

    def induce_from_ltm(self, ltm: Any, min_cooccur: int = 2, min_precision: float = 0.75) -> int:
        """Induce statistical directional links across concept claims in `LongTermMemory` without lexical rules."""
        ent_props: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for (ent_id, el_id), recs in ltm.claims.items():
            if el_id < 0:
                continue
            pol, _ = ltm.belief_state(ent_id, el_id)
            if pol != 0:
                ent_props[ent_id].append((el_id, pol))
        co_pos: dict[tuple[int, int, int, int], int] = defaultdict(int)
        src_tot: dict[tuple[int, int], int] = defaultdict(int)
        for props in ent_props.values():
            for e1, p1 in props:
                src_tot[(e1, p1)] += 1
                for e2, p2 in props:
                    if e1 != e2:
                        co_pos[(e1, p1, e2, p2)] += 1
        added = 0
        for (e1, p1, e2, p2), cnt in co_pos.items():
            if cnt < min_cooccur:
                continue
            opp = co_pos.get((e1, p1, e2, -p2), 0)
            prec = cnt / float(max(1, cnt + opp))
            if prec >= min_precision and (e2, p2) not in self.edges[(e1, p1)]:
                self.edges[(e1, p1)][(e2, p2)] = round(0.6 * prec, 4)
                added += 1
        return added

    def sign_and_reachability(
        self,
        start_el: int,
        start_pol: int,
        goal_el: int,
        goal_pol: int,
        *,
        max_hops: int = 5,
    ) -> tuple[int, bool, list[tuple[int, int]]]:
        """Return `(sign_towards_goal in {-1, 0, +1}, can_reach_goal_axis, shortest_chain_to_goal_pol)`."""
        s_node = (int(start_el), 1 if start_pol >= 0 else -1)
        g_pos = (int(goal_el), 1 if goal_pol >= 0 else -1)
        g_opp = (int(goal_el), -(1 if goal_pol >= 0 else -1))
        if s_node == g_pos:
            return 1, True, [s_node]
        if s_node == g_opp:
            return -1, True, []

        q: deque[tuple[tuple[int, int], list[tuple[int, int]]]] = deque([(s_node, [s_node])])
        visited = {s_node}
        hit_pos_chain: list[tuple[int, int]] = []
        hit_opp = False
        while q:
            cur, path = q.popleft()
            if len(path) > max_hops + 1:
                continue
            for nxt, _ in sorted(self.edges.get(cur, {}).items(), key=lambda kv: -kv[1]):
                if nxt == g_pos and not hit_pos_chain:
                    hit_pos_chain = path + [nxt]
                if nxt == g_opp:
                    hit_opp = True
                if nxt not in visited and len(path) <= max_hops:
                    visited.add(nxt)
                    q.append((nxt, path + [nxt]))

        if hit_pos_chain:
            return 1, True, hit_pos_chain
        if hit_opp:
            return -1, True, []
        return 0, False, []

    def dual_effects(self, node: tuple[int, int]) -> list[tuple[int, int]]:
        """Return immediate downstream consequences of `node` (e.g. `+blubber -> {+floats, +heavy}`, Op #3)."""
        return [dst for dst, _ in sorted(self.edges.get(node, {}).items(), key=lambda kv: -kv[1])]


class IterativeConceptualEngine:
    """Multi-step conceptual scratchpad engine executing all 8 operations of `human_thought_exemplar.md`."""

    def __init__(self, causal_graph: CausalConceptGraph | None = None, max_steps: int = 6) -> None:
        self.causal = causal_graph if causal_graph is not None else CausalConceptGraph()
        self.max_steps = int(max_steps)

    @staticmethod
    def _subtype_exception_ratio(ltm: Any, entity_id: int, element_id: int, expected_pol: int) -> float:
        """Check whether subtypes of `entity_id` (or siblings under its parent) have counterexamples (Op #1)."""
        children = [child for child, pars in ltm.is_a.items() if entity_id in pars]
        if not children:
            return 0.0
        obs = 0
        cex = 0
        for ch in children:
            p, _ = ltm.belief_state(ch, element_id)
            if p != 0:
                obs += 1
                if p == -expected_pol:
                    cex += 1
        return (cex / float(obs)) if obs > 0 else 0.0

    def compute_tension_and_provenance(
        self,
        items: list[ScratchpadItem],
        goal_el: int | None,
        goal_pol: int,
    ) -> tuple[TensionVector, ProvenanceTrace]:
        active = [it for it in items if not it.pruned and it.kind != "goal"]
        conflict_e = 0.0
        by_pair: dict[tuple[int | None, int | None], set[int]] = defaultdict(set)
        for it in active:
            if it.entity_id is not None and it.element_id is not None and it.polarity != 0:
                by_pair[(it.entity_id, it.element_id)].add(1 if it.polarity > 0 else -1)
        if any(len(pols) >= 2 for pols in by_pair.values()):
            conflict_e = 1.0

        sign_mis = 1.0 if any(it.sign_towards_goal < 0 for it in active) else 0.0
        irrel = 1.0 if any((not it.goal_reachable) and it.kind in ("recalled_attr", "sibling_shared") for it in active) else 0.0
        has_closure = any(it.kind == "hypothesis_chain" and it.sign_towards_goal > 0 for it in active)
        if goal_el is None:
            gap_e = 0.0
        else:
            direct_hit = any(it.element_id == goal_el and it.polarity == goal_pol and it.kind == "recalled_attr" for it in active)
            gap_e = 0.0 if (has_closure or (direct_hit and goal_pol != 0 and not any(it.kind == "goal" for it in items))) else (0.0 if has_closure else 1.0)

        chain_items = [it for it in active if it.kind == "hypothesis_chain"]
        if chain_items:
            prov = chain_items[-1].provenance
        elif active:
            min_d = min(it.provenance.directness for it in active)
            max_ex = max(it.provenance.exception_ratio for it in active)
            max_sc = max(it.provenance.is_self_constructed for it in active)
            max_h = max(it.provenance.hop_count for it in active)
            prov = ProvenanceTrace(directness=min_d, exception_ratio=max_ex, is_self_constructed=max_sc, hop_count=max_h)
        else:
            prov = ProvenanceTrace(directness=0.0, exception_ratio=0.0, is_self_constructed=0.0, hop_count=0)

        return TensionVector(conflict_e, gap_e, sign_mis, irrel), prov

    def run(
        self,
        ltm: Any,
        goal_entity_id: int,
        goal_element_id: int,
        goal_polarity: int = -1,
        *,
        controller: MetacognitiveController | None = None,
        tentative_associations: list[tuple[int, int, int]] | None = None,
        greedy: bool = True,
        temperature: float = 1.0,
    ) -> ConceptualLoopResult:
        """Run up to `max_steps` conceptual scratchpad steps for `Why(goal_entity_id, goal_element_id, goal_polarity)`."""
        active_causal = (
            ltm.causal_graph
            if (not self.causal.edges and hasattr(ltm, "causal_graph") and ltm.causal_graph.edges)
            else self.causal
        )
        prev_causal = self.causal
        self.causal = active_causal
        try:
            return self._run_with_active_causal(
                ltm,
                goal_entity_id,
                goal_element_id,
                goal_polarity,
                controller=controller,
                tentative_associations=tentative_associations,
                greedy=greedy,
                temperature=temperature,
            )
        finally:
            self.causal = prev_causal

    def _run_with_active_causal(
        self,
        ltm: Any,
        goal_entity_id: int,
        goal_element_id: int,
        goal_polarity: int = -1,
        *,
        controller: MetacognitiveController | None = None,
        tentative_associations: list[tuple[int, int, int]] | None = None,
        greedy: bool = True,
        temperature: float = 1.0,
    ) -> ConceptualLoopResult:
        self.causal.induce_from_ltm(ltm)
        items: list[ScratchpadItem] = [
            ScratchpadItem(
                item_id=0,
                kind="goal",
                entity_id=goal_entity_id,
                element_id=goal_element_id,
                polarity=goal_polarity,
                provenance=ProvenanceTrace(directness=1.0),
            )
        ]
        next_id = 1
        expanded = False
        contrasted = False
        chained = False
        actions_taken: list[int] = []
        pruned_elements: list[tuple[int, str]] = []
        corrected_mixups: list[tuple[int, int, int]] = []
        log_probs: list[torch.Tensor] = []

        dev = next(controller.parameters()).device if controller is not None else torch.device("cpu")

        for step_idx in range(self.max_steps):
            tension, prov = self.compute_tension_and_provenance(items, goal_element_id, goal_polarity)
            can_prune = any(
                (not it.pruned)
                and it.kind != "goal"
                and (it.sign_towards_goal < 0 or (not it.goal_reachable and it.kind in ("recalled_attr", "sibling_shared")) or it.provenance.exception_ratio > 0.0)
                for it in items
            )
            has_delta = any((not it.pruned) and it.kind in ("sibling_delta", "recalled_attr") and it.sign_towards_goal >= 0 for it in items)
            valid = torch.tensor(
                [
                    not expanded,
                    can_prune,
                    expanded and (not contrasted),
                    expanded and has_delta and (not chained),
                    step_idx > 0 or (expanded and tension.gap_energy == 0.0),
                ],
                dtype=torch.bool,
                device=dev,
            )
            if not valid.any():
                valid[LOOP_ACT_COMMIT_SPEAK] = True

            use_neural_policy = controller is not None and (
                bool(controller.policy_ready.item()) or (not greedy)
            )
            if use_neural_policy and controller is not None:
                feat = MetacognitiveController.build_step_features(
                    tension, prov, expanded=expanded, contrasted=contrasted, chained=chained, step_idx=step_idx, max_steps=self.max_steps
                ).to(dev)
                logits = controller.action_logits(feat, valid_mask=valid)
                lp_dist = F.log_softmax(logits, dim=-1)
                if greedy or temperature <= 0.0:
                    act = int(logits.argmax().item())
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    act = int(torch.multinomial(probs, 1).item())
                log_probs.append(lp_dist[act])
            else:
                # Default deterministic developmental policy when no neural controller is supplied
                if not expanded:
                    act = LOOP_ACT_EXPAND
                elif can_prune:
                    act = LOOP_ACT_PRUNE
                elif not contrasted and tension.gap_energy > 0.0:
                    act = LOOP_ACT_CONTRAST_SIBLINGS
                elif not chained and tension.gap_energy > 0.0 and has_delta:
                    act = LOOP_ACT_CHAIN_ABDUCTION
                else:
                    act = LOOP_ACT_COMMIT_SPEAK

            actions_taken.append(act)
            if act == LOOP_ACT_COMMIT_SPEAK:
                break

            if act == LOOP_ACT_EXPAND:
                expanded = True
                # Gather direct + inherited attributes of `goal_entity_id` + optional tentative working associations
                cand_attrs: list[tuple[int, int, float]] = []
                for el_id in sorted(ltm.entity_elements.get(goal_entity_id, ())):
                    if el_id < 0 or el_id == goal_element_id:
                        continue
                    pol, _ = ltm.belief_state(goal_entity_id, el_id)
                    if pol != 0:
                        ex_r = self._subtype_exception_ratio(ltm, goal_entity_id, el_id, pol)
                        cand_attrs.append((el_id, pol, ex_r))
                for par_id in sorted(ltm.is_a.get(goal_entity_id, ())):
                    for el_id in sorted(ltm.entity_elements.get(par_id, ())):
                        if el_id < 0 or el_id == goal_element_id:
                            continue
                        if any(e == el_id for e, _, _ in cand_attrs):
                            continue
                        p_par, _ = ltm.belief_state(par_id, el_id)
                        if p_par != 0:
                            ex_r = self._subtype_exception_ratio(ltm, par_id, el_id, p_par)
                            cand_attrs.append((el_id, p_par, ex_r))
                for t_ent, t_el, t_pol in (tentative_associations or []):
                    if t_ent == goal_entity_id and t_el != goal_element_id:
                        gt_pol, _ = ltm.belief_state(t_ent, t_el)
                        if gt_pol != 0 and gt_pol == -t_pol:
                            corrected_mixups.append((t_ent, t_el, gt_pol))
                            continue
                        if not any(e == t_el for e, _, _ in cand_attrs):
                            cand_attrs.append((t_el, t_pol, 0.0))

                for el_id, pol, ex_r in cand_attrs:
                    sgn, reach, _ = self.causal.sign_and_reachability(el_id, pol, goal_element_id, goal_polarity)
                    items.append(
                        ScratchpadItem(
                            item_id=next_id,
                            kind="recalled_attr",
                            entity_id=goal_entity_id,
                            element_id=el_id,
                            polarity=pol,
                            provenance=ProvenanceTrace(
                                directness=1.0 if ex_r == 0.0 else 0.65,
                                exception_ratio=ex_r,
                                is_self_constructed=0.0,
                                hop_count=0,
                            ),
                            sign_towards_goal=sgn,
                            goal_reachable=reach,
                        )
                    )
                    next_id += 1

            elif act == LOOP_ACT_PRUNE:
                for it in items:
                    if it.pruned or it.kind == "goal":
                        continue
                    if it.provenance.exception_ratio > 0.0:
                        it.pruned = True
                        it.prune_reason = "exception_overgeneralization"
                        if it.element_id is not None:
                            pruned_elements.append((it.element_id, it.prune_reason))
                    elif it.sign_towards_goal < 0:
                        it.pruned = True
                        it.prune_reason = "reverse_goal_sign"
                        if it.element_id is not None:
                            pruned_elements.append((it.element_id, it.prune_reason))
                    elif (not it.goal_reachable) and it.kind in ("recalled_attr", "sibling_shared"):
                        it.pruned = True
                        it.prune_reason = "goal_irrelevant"
                        if it.element_id is not None:
                            pruned_elements.append((it.element_id, it.prune_reason))

            elif act == LOOP_ACT_CONTRAST_SIBLINGS:
                contrasted = True
                # Check any tentative sibling associations against LTM first (Op #4: Dodo vs Ostrich mixup fix)
                for t_ent, t_el, t_pol in (tentative_associations or []):
                    if t_ent != goal_entity_id:
                        gt_pol, _ = ltm.belief_state(t_ent, t_el)
                        if gt_pol != 0 and gt_pol == -t_pol:
                            corrected_mixups.append((t_ent, t_el, gt_pol))

                # Find sibling concepts sharing `(goal_element_id, goal_polarity)`
                siblings: list[int] = []
                for (ent_id, el_id), _ in ltm.claims.items():
                    if ent_id != goal_entity_id and el_id == goal_element_id:
                        p_s, _ = ltm.belief_state(ent_id, goal_element_id)
                        if p_s == goal_polarity:
                            siblings.append(ent_id)
                siblings = sorted(set(siblings))

                sib_attr_counts: dict[tuple[int, int], int] = defaultdict(int)
                sib_els: set[int] = set()
                for s_id in siblings:
                    for el_id in ltm.entity_elements.get(s_id, ()):
                        if el_id < 0 or el_id == goal_element_id:
                            continue
                        ps, _ = ltm.belief_state(s_id, el_id)
                        if ps != 0:
                            sib_attr_counts[(el_id, ps)] += 1
                            sib_els.add(el_id)

                for (el_id, ps), cnt in sorted(sib_attr_counts.items(), key=lambda kv: -kv[1]):
                    if cnt >= max(1, len(siblings) // 2):
                        sgn, reach, _ = self.causal.sign_and_reachability(el_id, ps, goal_element_id, goal_polarity)
                        items.append(
                            ScratchpadItem(
                                item_id=next_id,
                                kind="sibling_shared",
                                entity_id=None,
                                element_id=el_id,
                                polarity=ps,
                                provenance=ProvenanceTrace(directness=0.80, hop_count=1),
                                sign_towards_goal=sgn,
                                goal_reachable=reach,
                            )
                        )
                        next_id += 1

                # Extract Contrastive Delta (Op #6): attributes true of `goal_entity_id` where siblings differ or lack them
                for el_id in sorted(ltm.entity_elements.get(goal_entity_id, ())):
                    if el_id < 0 or el_id == goal_element_id:
                        continue
                    pg, _ = ltm.belief_state(goal_entity_id, el_id)
                    if pg == 0:
                        continue
                    if sib_attr_counts.get((el_id, pg), 0) == 0:
                        sgn, reach, _ = self.causal.sign_and_reachability(el_id, pg, goal_element_id, goal_polarity)
                        if sgn >= 0 and (reach or not sib_els or el_id not in sib_els):
                            items.append(
                                ScratchpadItem(
                                    item_id=next_id,
                                    kind="sibling_delta",
                                    entity_id=goal_entity_id,
                                    element_id=el_id,
                                    polarity=pg,
                                    provenance=ProvenanceTrace(directness=0.75, hop_count=1),
                                    sign_towards_goal=sgn,
                                    goal_reachable=True,
                                )
                            )
                            next_id += 1

            elif act == LOOP_ACT_CHAIN_ABDUCTION:
                chained = True
                best_chain: list[tuple[int, int]] = []
                best_dual: list[tuple[int, int]] = []
                # Prefer chains originating from contrastive `sibling_delta`, then surviving `recalled_attr`
                seeds = [
                    it for it in items
                    if (not it.pruned) and it.kind == "sibling_delta" and it.element_id is not None
                ] + [
                    it for it in items
                    if (not it.pruned) and it.kind == "recalled_attr" and it.element_id is not None and it.sign_towards_goal >= 0
                ]
                for sd in seeds:
                    assert sd.element_id is not None
                    sgn, _, ch_path = self.causal.sign_and_reachability(
                        sd.element_id, sd.polarity, goal_element_id, goal_polarity, max_hops=6
                    )
                    if sgn > 0 and len(ch_path) >= 2:
                        # Check upstream habitat/context predecessor if uniquely linked into `ch_path[0]`
                        preds = [
                            src for src, dsts in self.causal.edges.items()
                            if ch_path[0] in dsts and src != (goal_element_id, goal_polarity) and src not in ch_path
                        ]
                        full_path = ([preds[0]] + ch_path) if len(preds) == 1 else ch_path
                        duals: list[tuple[int, int]] = []
                        for node in full_path[:-1]:
                            effs = self.causal.dual_effects(node)
                            if len(effs) >= 2:
                                for ef in effs:
                                    if ef not in full_path and ef not in duals:
                                        duals.append(ef)
                        best_chain = full_path
                        best_dual = duals
                        break

                if best_chain:
                    items.append(
                        ScratchpadItem(
                            item_id=next_id,
                            kind="hypothesis_chain",
                            entity_id=goal_entity_id,
                            element_id=best_chain[0][0],
                            polarity=best_chain[0][1],
                            provenance=ProvenanceTrace(
                                directness=0.35,
                                exception_ratio=0.0,
                                is_self_constructed=1.0,
                                hop_count=max(1, len(best_chain) - 1),
                            ),
                            sign_towards_goal=1,
                            goal_reachable=True,
                            chain_nodes=best_chain,
                            dual_tradeoff_elements=best_dual,
                        )
                    )
                    next_id += 1

        final_tension, final_prov = self.compute_tension_and_provenance(items, goal_element_id, goal_polarity)
        chain_items = [it for it in items if (not it.pruned) and it.kind == "hypothesis_chain"]
        active_chain = chain_items[-1].chain_nodes if chain_items else [
            (it.element_id, it.polarity)
            for it in items
            if (not it.pruned) and it.kind in ("sibling_delta", "recalled_attr") and it.element_id is not None and it.sign_towards_goal > 0
        ]
        dual_els = list(chain_items[-1].dual_tradeoff_elements) if chain_items else []
        return ConceptualLoopResult(
            goal_entity_id=goal_entity_id,
            goal_element_id=goal_element_id,
            goal_polarity=goal_polarity,
            closed_explanation=(final_tension.gap_energy == 0.0 and len(active_chain) > 0),
            actions_taken=actions_taken,
            items=items,
            final_tension=final_tension,
            final_provenance=final_prov,
            active_chain_elements=active_chain,
            pruned_elements=pruned_elements,
            corrected_mixups=corrected_mixups,
            dual_tradeoff_elements=dual_els,
            controller_log_probs=log_probs,
        )


def train_controller_from_feedback(
    controller: MetacognitiveController,
    engine: IterativeConceptualEngine,
    episodes: list[dict[str, Any]],
    *,
    epochs: int = 40,
    lr: float = 1e-2,
) -> dict[str, float]:
    """Train `MetacognitiveController` via developmental 'ツッコミ' (feedback) reward signals without hardcoded policy rules."""
    opt = torch.optim.Adam(controller.parameters(), lr=lr)
    init_rewards: list[float] = []
    final_rewards: list[float] = []

    def _episode_reward(res: ConceptualLoopResult) -> float:
        r = 0.0
        # Social/caregiver feedback rewards closing the explanation without leaving reverse-sign or exception leaks
        active_non_goal = [it for it in res.items if (not it.pruned) and it.kind != "goal"]
        if any(it.sign_towards_goal < 0 for it in active_non_goal):
            r -= 1.5  # Caregiver pushback: "それは逆方向（飛べる方）の理由だよ！"
        if any(it.provenance.exception_ratio > 0.0 for it in active_non_goal):
            r -= 1.0  # Caregiver pushback: "種類によるから一概には言えないよ！"
        if any((not it.goal_reachable) and it.kind in ("recalled_attr", "sibling_shared") for it in active_non_goal):
            r -= 0.6  # Caregiver pushback: "その話は今の質問に関係ないよ"
        if res.closed_explanation:
            r += 2.0  # Coherent causal closure achieved
        r -= 0.05 * len(res.actions_taken)  # Mild thinking effort cost ("これ以上補強は必要ない")
        return r

    with torch.no_grad():
        controller.policy_ready.fill_(True)
        for ep in episodes:
            r0 = engine.run(
                ep["ltm"], ep["entity_id"], ep["goal_el"], ep["goal_pol"],
                controller=controller, tentative_associations=ep.get("tentative"), greedy=True,
            )
            init_rewards.append(_episode_reward(r0))

    baseline = sum(init_rewards) / max(1, len(init_rewards))
    for _ in range(epochs):
        opt.zero_grad()
        batch_loss = torch.zeros((), device=next(controller.parameters()).device)
        ep_rews: list[float] = []
        for ep in episodes:
            res = engine.run(
                ep["ltm"], ep["entity_id"], ep["goal_el"], ep["goal_pol"],
                controller=controller, tentative_associations=ep.get("tentative"), greedy=False, temperature=0.8,
            )
            rew = _episode_reward(res)
            ep_rews.append(rew)
            adv = rew - baseline
            if res.controller_log_probs:
                logp_sum = torch.stack(res.controller_log_probs).sum()
                batch_loss = batch_loss - adv * logp_sum
        if episodes:
            batch_loss = batch_loss / float(len(episodes))
            batch_loss.backward()
            opt.step()
            baseline = 0.8 * baseline + 0.2 * (sum(ep_rews) / len(ep_rews))

    with torch.no_grad():
        controller.policy_ready.fill_(True)
        for ep in episodes:
            rf = engine.run(
                ep["ltm"], ep["entity_id"], ep["goal_el"], ep["goal_pol"],
                controller=controller, tentative_associations=ep.get("tentative"), greedy=True,
            )
            final_rewards.append(_episode_reward(rf))

    return {
        "init_mean_reward": round(sum(init_rewards) / max(1, len(init_rewards)), 4),
        "final_mean_reward": round(sum(final_rewards) / max(1, len(final_rewards)), 4),
    }
