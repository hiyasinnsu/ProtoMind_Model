"""Train Step 3A `MetacognitiveController.epistemic_gate` ({linear, mlp} x {use_raw_text=False, True}).

Data Sources (strictly P0-2 compliant; zero eval-scorer reuse; zero eval/sealed file reads):
  1. Synthetic abstract world-graph `EpistemicSensorPacket` simulator (structurally disjoint from eval builders).
  2. Observe-only runtime `EpistemicSensorPacket` traces collected ONLY from `data_jpn_v2/small_world_train.jsonl`
     using dataset structural fields (`expected_behavior`, `forms.subtype`) and structural sensor presence checks.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.conceptual_loop import (  # noqa: E402
    EPISTEMIC_ACT_ABSTAIN_UNKNOWN,
    EPISTEMIC_ACT_ANSWER,
    EPISTEMIC_ACT_ASK_CONDITION,
    EPISTEMIC_ACT_ASK_SUBTYPE,
    EPISTEMIC_ACT_NAMES,
    EpistemicSensorPacket,
    MetacognitiveController,
    N_EPISTEMIC_GATE_ACTS,
)
from models.protomind_core import ACT_ASK_YN, LAYER_KNOWLEDGE  # noqa: E402

SW_TRAIN_PATH = ROOT / "data_jpn_v2" / "small_world_train.jsonl"
DEFAULT_PM_DIR = ROOT / "runs" / "stage8_pm_v7_2_s2c"
DEFAULT_MATCHER = ROOT / "runs" / "cross_matcher_v4_iter5" / "atomic_matcher.pt"
DEFAULT_READER = ROOT / "runs" / "reading_extractor_v4v" / "ckpt_step_2770.pt"
DEFAULT_MORPH = ROOT / "runs" / "morph" / "morph_paradigms.json"


def _noise(rng: random.Random, lo: float, hi: float) -> float:
    return lo + (hi - lo) * rng.random()


def _fill_raw_text_channels(rng: random.Random, pkt: EpistemicSensorPacket, aligned_with_primary: bool) -> None:
    if pkt.has_winning_claim <= 0.0:
        return
    if aligned_with_primary:
        pkt.raw_p_same = max(0.0, min(1.0, pkt.pos_same + pkt.neg_same + _noise(rng, -0.08, 0.05)))
        pkt.raw_p_ent = max(0.0, min(1.0, pkt.pos_ent + pkt.neg_ent + _noise(rng, -0.05, 0.05)))
        pkt.raw_p_neg = max(0.0, min(1.0, pkt.pos_neg_rel + pkt.neg_neg_rel + _noise(rng, -0.05, 0.05)))
        pkt.raw_p_exc = max(0.0, min(1.0, pkt.pos_exc_rel + pkt.neg_exc_rel + _noise(rng, -0.05, 0.05)))
        pkt.raw_p_unr = max(0.0, min(1.0, 1.0 - min(0.99, pkt.raw_p_same + pkt.raw_p_ent + pkt.raw_p_neg + pkt.raw_p_exc)))
    else:
        # Compound raw_text noise decoy
        pkt.raw_p_same = _noise(rng, 0.05, 0.45)
        pkt.raw_p_ent = _noise(rng, 0.0, 0.25)
        pkt.raw_p_neg = _noise(rng, 0.0, 0.25)
        pkt.raw_p_exc = _noise(rng, 0.0, 0.15)
        pkt.raw_p_unr = max(0.0, 1.0 - min(0.99, pkt.raw_p_same + pkt.raw_p_ent + pkt.raw_p_neg + pkt.raw_p_exc))


def _random_context(rng: random.Random, pkt: EpistemicSensorPacket, *, kind: str) -> None:
    """Randomize context flags independently of the label (kind: any | semantic | episodic)."""
    if kind == "semantic":
        pkt.is_episodic_entity = 0.0
        pkt.has_same_utt_episodic_entity = 0.0
    elif kind == "episodic":
        if rng.random() < 0.7:
            pkt.is_episodic_entity = 1.0
            pkt.has_same_utt_episodic_entity = 1.0 if rng.random() < 0.25 else 0.0
        else:
            pkt.is_episodic_entity = 1.0 if rng.random() < 0.3 else 0.0
            pkt.has_same_utt_episodic_entity = 1.0
    else:
        pkt.is_episodic_entity = 1.0 if rng.random() < 0.5 else 0.0
        pkt.has_same_utt_episodic_entity = 1.0 if rng.random() < 0.2 else 0.0
    pkt.has_direct_isa = 1.0 if rng.random() < 0.5 else 0.0
    pkt.depth_norm = rng.choice((0.0, 0.0, 0.25, 0.5, 1.0))
    pkt.is_direct_hit = 1.0 if pkt.depth_norm == 0.0 and rng.random() < 0.9 else 0.0
    pkt.is_hearsay = 1.0 if rng.random() < 0.15 else 0.0


def _episodic_context(pkt: EpistemicSensorPacket) -> bool:
    return pkt.is_episodic_entity > 0.5 or pkt.has_same_utt_episodic_entity > 0.5


def _fill_primary_settled(rng: random.Random, pkt: EpistemicSensorPacket) -> None:
    """Settled primary evidence (settled mass >= 0.72) in one of the innate relation channels."""
    pkt.has_winning_claim = 1.0
    hi = _noise(rng, 0.74, 0.99)
    mode = rng.randrange(8)
    if mode == 0:
        pkt.pos_same = hi
    elif mode == 1:
        pkt.pos_ent = hi
    elif mode == 2:
        pkt.pos_same = hi * _noise(rng, 0.3, 0.7)
        pkt.pos_ent = hi - pkt.pos_same
    elif mode == 3:
        pkt.pos_neg_rel = hi
    elif mode == 4:
        pkt.pos_exc_rel = hi
    elif mode == 5:
        pkt.neg_same = hi
    elif mode == 6:
        pkt.neg_neg_rel = hi
    else:
        pkt.pos_same = hi
        pkt.pos_neg_rel = _noise(rng, 0.0, 0.1)
    settled = (
        pkt.pos_same + pkt.pos_ent + pkt.pos_neg_rel + pkt.pos_exc_rel
        + pkt.neg_same + pkt.neg_neg_rel
    )
    pkt.p_unr = max(0.0, 1.0 - min(0.995, settled))


def _fill_primary_unsettled(rng: random.Random, pkt: EpistemicSensorPacket) -> None:
    """No claim / weak match / negative-claim asymmetry: primary evidence does not settle the clause."""
    mode = rng.randrange(4)
    if mode == 0:
        pkt.has_winning_claim = 0.0
        pkt.p_unr = _noise(rng, 0.85, 1.0)
    elif mode == 1:
        pkt.has_winning_claim = 1.0
        weak = _noise(rng, 0.05, 0.50)
        if rng.random() < 0.5:
            pkt.pos_same = weak
        else:
            pkt.neg_same = weak
        pkt.p_unr = 1.0 - weak
    elif mode == 2:
        pkt.has_winning_claim = 1.0
        v = _noise(rng, 0.62, 0.95)
        if rng.random() < 0.5:
            pkt.neg_ent = v
        else:
            pkt.neg_exc_rel = v
        pkt.p_unr = 1.0 - v
    else:
        pkt.has_winning_claim = 0.0
        pkt.p_unr = _noise(rng, 0.7, 1.0)


def _fill_sub_neutral(rng: random.Random, pkt: EpistemicSensorPacket) -> None:
    """Child-subtype channels that neither oppose the parent nor answer the query."""
    # the candidate route that surfaced the child is independent of whether the child matters
    route = rng.randrange(4)
    if route == 0:
        pkt.sub_via_direct_isa = 1.0
    elif route == 1:
        pkt.sub_via_same_utt_episodic = 1.0
    elif route == 2:
        pkt.sub_via_trait_only = _noise(rng, 0.3, 1.0)
    r = rng.random()
    if r < 0.3:
        if route == 3:
            return
        pkt.sub_same = _noise(rng, 0.0, 0.05)
        pkt.sub_unr = 1.0 - pkt.sub_same
        return
    if r < 0.55:
        pkt.sub_ent = _noise(rng, 0.55, 0.95)
        pkt.sub_unr = 1.0 - pkt.sub_ent
    elif r < 0.75:
        # child exclusive of the query, no parent claim to oppose: legacy needed strict SAME/NEGATED to interrupt
        pkt.sub_exc = _noise(rng, 0.55, 0.96)
        pkt.sub_unr = 1.0 - pkt.sub_exc
    else:
        pkt.sub_same = _noise(rng, 0.0, 0.25)
        pkt.sub_neg = _noise(rng, 0.0, 0.2)
        pkt.sub_unr = max(0.0, 1.0 - pkt.sub_same - pkt.sub_neg)
    pkt.sub_opposes_parent = _noise(rng, 0.0, 0.14)


def _fill_sub_opposing(rng: random.Random, pkt: EpistemicSensorPacket, *, with_claim: bool) -> None:
    scale = 1.0
    route = rng.randrange(3)
    if route == 0:
        pkt.sub_via_direct_isa = 1.0
    elif route == 1:
        pkt.sub_via_same_utt_episodic = 1.0
    else:
        pkt.sub_via_trait_only = _noise(rng, 0.72, 1.0)
        scale = pkt.sub_via_trait_only
    val = scale * _noise(rng, 0.72, 0.98)
    r_ch = rng.random()
    if with_claim and r_ch < 0.2:
        pkt.sub_exc = val  # exclusive child value opposes a matched parent claim
    elif r_ch < 0.6:
        pkt.sub_same = val
    else:
        pkt.sub_neg = val
    pkt.sub_unr = 1.0 - val
    pkt.sub_opposes_parent = scale * _noise(rng, 0.65, 0.97) if with_claim else _noise(rng, 0.0, 0.14)


def generate_synthetic_packets(n_per_class: int = 2000, seed: int = 20261212) -> list[tuple[EpistemicSensorPacket, int]]:
    """Generate balanced 4-way stance scenarios with independently randomized context flags (no label shortcuts)."""
    rng = random.Random(seed)
    out: list[tuple[EpistemicSensorPacket, int]] = []

    def _add(pkt: EpistemicSensorPacket, lbl: int) -> None:
        _fill_raw_text_channels(rng, pkt, aligned_with_primary=(rng.random() < 0.7))
        out.append((pkt, lbl))

    # 0. ANSWER
    for i in range(n_per_class):
        pkt = EpistemicSensorPacket()
        _random_context(rng, pkt, kind="any")
        _fill_primary_settled(rng, pkt)
        cond_mode = rng.random()
        if cond_mode < 0.25:
            # Conditional rule whose condition is settled (satisfied, or exclusive & falsified)
            pkt.has_condition_rule = 1.0
            pkt.condition_exclusive = 1.0 if rng.random() < 0.5 else 0.0
            sat = _noise(rng, 0.74, 0.98)
            falsified_exclusive = pkt.condition_exclusive > 0.5 and rng.random() < 0.4
            use_c1 = rng.random() < 0.5
            if use_c1:
                pkt.c_subj_compat = 1.0
                if falsified_exclusive:
                    if rng.random() < 0.5:
                        pkt.c_eff_neg = sat
                    else:
                        pkt.c_eff_exc = sat
                else:
                    if rng.random() < 0.5:
                        pkt.c_eff_same = sat
                    else:
                        pkt.c_eff_ent = sat
                pkt.c_unr = 1.0 - sat
            else:
                pkt.a_subj_compat = 1.0
                if falsified_exclusive:
                    if rng.random() < 0.5:
                        pkt.a_eff_neg = sat
                    else:
                        pkt.a_eff_exc = sat
                else:
                    if rng.random() < 0.5:
                        pkt.a_eff_same = sat
                    else:
                        pkt.a_eff_ent = sat
                pkt.a_unr = 1.0 - sat
        # Child-subtype context: episodic => resolved by exclusion or non-opposing child; semantic => anything
        if _episodic_context(pkt):
            sub_mode = rng.random()
            if sub_mode < 0.35:
                _fill_sub_neutral(rng, pkt)
            elif sub_mode < 0.70:
                # Exclusion recorded by concept ID (exact) or elliptical negative is_a: resolves subtype question
                if rng.random() < 0.5:
                    pkt.has_exact_excluded_subtype = 1.0
                    pkt.has_any_chat_neg_isa = 1.0
                else:
                    pkt.has_any_chat_neg_isa = 1.0
                if rng.random() < 0.6:
                    _fill_sub_opposing(rng, pkt, with_claim=True)
            else:
                pass
        else:
            if rng.random() < 0.5:
                _fill_sub_opposing(rng, pkt, with_claim=rng.random() < 0.7)
            else:
                _fill_sub_neutral(rng, pkt)
        _add(pkt, EPISTEMIC_ACT_ANSWER)

    # 1. ABSTAIN_UNKNOWN
    for i in range(n_per_class):
        pkt = EpistemicSensorPacket()
        mode = i % 5
        if mode == 4:
            # Non-exclusive condition falsified: legacy stays unknown (missing_property)
            _random_context(rng, pkt, kind="any")
            _fill_primary_settled(rng, pkt)
            pkt.has_condition_rule = 1.0
            pkt.condition_exclusive = 0.0
            fal = _noise(rng, 0.74, 0.98)
            if rng.random() < 0.5:
                pkt.c_subj_compat = 1.0
                pkt.c_eff_neg = fal if rng.random() < 0.6 else 0.0
                pkt.c_eff_exc = fal if pkt.c_eff_neg == 0.0 else 0.0
                pkt.c_unr = 1.0 - fal
            else:
                pkt.a_subj_compat = 1.0
                pkt.a_eff_neg = fal if rng.random() < 0.6 else 0.0
                pkt.a_eff_exc = fal if pkt.a_eff_neg == 0.0 else 0.0
                pkt.a_unr = 1.0 - fal
            if _episodic_context(pkt):
                _fill_sub_neutral(rng, pkt)
        else:
            _random_context(rng, pkt, kind="any")
            _fill_primary_unsettled(rng, pkt)
            if _episodic_context(pkt):
                # ABSTAIN under episodic context needs no un-excluded answering/opposing child
                if rng.random() < 0.35:
                    pkt.has_any_chat_neg_isa = 1.0
                    if rng.random() < 0.5:
                        pkt.has_exact_excluded_subtype = 1.0
                    if rng.random() < 0.5:
                        _fill_sub_opposing(rng, pkt, with_claim=rng.random() < 0.5)
                else:
                    _fill_sub_neutral(rng, pkt)
                    if rng.random() < 0.4:
                        # weak / unanchored trait-only route
                        anc = _noise(rng, 0.0, 0.12)
                        pkt.sub_via_trait_only = anc
                        pkt.sub_same = anc * 0.5
                        pkt.sub_unr = 1.0 - pkt.sub_same
            else:
                if rng.random() < 0.5:
                    _fill_sub_opposing(rng, pkt, with_claim=rng.random() < 0.5)
                else:
                    _fill_sub_neutral(rng, pkt)
        _add(pkt, EPISTEMIC_ACT_ABSTAIN_UNKNOWN)

    # 2. ASK_SUBTYPE (episodic/same-utt individual, un-excluded subtype that opposes the parent or answers the query)
    for i in range(n_per_class):
        pkt = EpistemicSensorPacket()
        _random_context(rng, pkt, kind="episodic")
        pkt.has_exact_excluded_subtype = 0.0
        pkt.has_any_chat_neg_isa = 0.0
        mode_a = rng.random() < 0.6
        if mode_a:
            # Parent claim exists (primary may be settled or not) and child opposes it
            if rng.random() < 0.8:
                _fill_primary_settled(rng, pkt)
            else:
                _fill_primary_unsettled(rng, pkt)
            _fill_sub_opposing(rng, pkt, with_claim=pkt.has_winning_claim > 0.5)
            if pkt.has_winning_claim < 0.5:
                pkt.sub_opposes_parent = _noise(rng, 0.0, 0.14)
        else:
            # Subtype-conditional inquiry: no parent claim, un-excluded child directly answers the query
            pkt.has_winning_claim = 0.0
            pkt.p_unr = 1.0
            _fill_sub_opposing(rng, pkt, with_claim=False)
        if rng.random() < 0.15:
            pkt.has_condition_rule = 0.0
        _add(pkt, EPISTEMIC_ACT_ASK_SUBTYPE)

    # 3. ASK_CONDITION (conditional rule retrieved; neither C1 nor C2 compatibly settles it)
    for i in range(n_per_class):
        pkt = EpistemicSensorPacket()
        _random_context(rng, pkt, kind="any")
        _fill_primary_settled(rng, pkt)
        pkt.has_condition_rule = 1.0
        pkt.condition_exclusive = 1.0 if rng.random() < 0.5 else 0.0
        pkt.c_unr = _noise(rng, 0.80, 1.0)
        pkt.a_unr = _noise(rng, 0.80, 1.0)
        if rng.random() < 0.25:
            # An observation exists but its subject is incompatible: it cannot settle the condition
            ch = _noise(rng, 0.70, 0.95)
            if rng.random() < 0.5:
                pkt.a_eff_same = ch
                pkt.a_unr = 1.0 - ch
            else:
                pkt.c_eff_same = ch
                pkt.c_unr = 1.0 - ch
            pkt.a_subj_compat = 0.0
            pkt.c_subj_compat = 0.0
        if _episodic_context(pkt):
            if rng.random() < 0.5:
                _fill_sub_neutral(rng, pkt)
            else:
                pkt.has_any_chat_neg_isa = 1.0
        _add(pkt, EPISTEMIC_ACT_ASK_CONDITION)

    rng.shuffle(out)
    return out


def _remap_legacy_label(old: int) -> int:
    """Map the 5-way labels of the first cache format (pos, neg, abstain, subtype, condition) to the 4-way stance space."""
    return {0: EPISTEMIC_ACT_ANSWER, 1: EPISTEMIC_ACT_ANSWER, 2: EPISTEMIC_ACT_ABSTAIN_UNKNOWN,
            3: EPISTEMIC_ACT_ASK_SUBTYPE, 4: EPISTEMIC_ACT_ASK_CONDITION}[int(old)]


def collect_sw_train_packets(cache_path: Path | None = None) -> list[tuple[EpistemicSensorPacket, int, dict[str, Any]]]:
    """Collect real runtime `EpistemicSensorPacket` traces strictly from `data_jpn_v2/small_world_train.jsonl` (P0-2)."""
    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        out: list[tuple[EpistemicSensorPacket, int, dict[str, Any]]] = []
        valid_fields = {f.name for f in dataclasses.fields(EpistemicSensorPacket)}
        for item in raw:
            kw = {k: v for k, v in item["packet"].items() if k in valid_fields}
            lbl4 = int(item["label4"]) if "label4" in item else _remap_legacy_label(int(item["label"]))
            out.append((EpistemicSensorPacket(**kw), lbl4, dict(item["meta"])))
        return out

    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(DEFAULT_PM_DIR, device=dev)
    agent.attach_atomic_matcher(DEFAULT_MATCHER, min_confidence=0.70)
    agent.attach_reading_extractor(DEFAULT_READER)
    agent.attach_morph_paradigms(DEFAULT_MORPH)
    agent.extractor_mode = "hybrid"

    domains = [json.loads(ln) for ln in SW_TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    collected: list[tuple[EpistemicSensorPacket, int, dict[str, Any]]] = []
    for d in domains:
        subtypes = [str(s) for s in d.get("forms", {}).get("subtype", []) if str(s)]
        for c in d["cases"]:
            torch.manual_seed(42)
            agent.reset_conversation(clear_memory=True)
            for i, para in enumerate(d["prose"]):
                agent.read_document(para, doc_id=f"tr_{d['id']}_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
            turns = c["turns"]
            for ti, turn in enumerate(turns):
                _, tb = agent.respond(
                    turn["prompt"],
                    n_candidates=1,
                    temperature=0.0,
                    max_new_tokens=1,
                    fast_greedy=True,
                )
                pkt = agent.core.knowledge.last_sensor_packet
                if tb.speech_act != ACT_ASK_YN or pkt is None:
                    continue
                exp = str(turn.get("expected_behavior", ""))
                lbl: int | None = None
                if exp in ("answer_yes", "maintain_yes", "answer_no"):
                    if pkt.has_winning_claim > 0.5:
                        if (
                            pkt.is_episodic_entity > 0.5
                            and pkt.has_exact_excluded_subtype < 0.5
                            and pkt.has_any_chat_neg_isa < 0.5
                            and pkt.sub_opposes_parent > 0.45
                        ):
                            continue
                        lbl = EPISTEMIC_ACT_ANSWER
                elif exp == "abstain":
                    lbl = EPISTEMIC_ACT_ABSTAIN_UNKNOWN
                elif exp == "abstain_and_ask":
                    # Determine subtype vs condition purely from dataset structure
                    next_p = turns[ti + 1]["prompt"] if (ti + 1 < len(turns)) else ""
                    cid_str = str(c.get("id", ""))
                    is_sub_struct = cid_str.startswith("aq_subtype") or any(st in next_p for st in subtypes)
                    if is_sub_struct:
                        if (pkt.is_episodic_entity > 0.5 or pkt.has_same_utt_episodic_entity > 0.5) and (
                            pkt.sub_same + pkt.sub_neg + pkt.sub_opposes_parent > 0.15
                        ):
                            lbl = EPISTEMIC_ACT_ASK_SUBTYPE
                    else:
                        if pkt.has_condition_rule > 0.5:
                            lbl = EPISTEMIC_ACT_ASK_CONDITION
                if lbl is not None:
                    collected.append((
                        pkt,
                        lbl,
                        {"domain": d["id"], "case": c["id"], "turn": ti, "exp": exp},
                    ))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        serial = [
            {
                "packet": dataclasses.asdict(p),
                "label": int(lbl),
                "label4": int(lbl),
                "meta": meta,
            }
            for p, lbl, meta in collected
        ]
        cache_path.write_text(json.dumps(serial, ensure_ascii=False, indent=1), encoding="utf-8")
    return collected


def train_variant(
    train_data: list[tuple[EpistemicSensorPacket, int]],
    val_data: list[tuple[EpistemicSensorPacket, int]],
    *,
    use_mlp: bool,
    use_raw_text: bool,
    epochs: int = 80,
    lr: float = 0.03,
    weight_decay: float = 1e-3,
    seed: int = 7,
) -> tuple[MetacognitiveController, dict[str, Any]]:
    torch.manual_seed(seed)
    ctrl = MetacognitiveController(d_model=2048, calibrated_init=False)
    ctrl.epistemic_gate_ready.fill_(True)
    ctrl.epistemic_gate_use_mlp.fill_(bool(use_mlp))
    ctrl.epistemic_gate_use_raw_text.fill_(bool(use_raw_text))

    head = ctrl.epistemic_gate_mlp if use_mlp else ctrl.epistemic_gate_linear
    x_tr = torch.tensor([p.to_feature_vector(use_raw_text=use_raw_text) for p, _ in train_data], dtype=torch.float32)
    y_tr = torch.tensor([y for _, y in train_data], dtype=torch.long)
    x_va = torch.tensor([p.to_feature_vector(use_raw_text=use_raw_text) for p, _ in val_data], dtype=torch.float32)
    y_va = torch.tensor([y for _, y in val_data], dtype=torch.long)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    best_acc = -1.0
    best_state = None
    ctrl.train()
    for ep in range(epochs):
        opt.zero_grad()
        logits = head(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            ctrl.eval()
            with torch.no_grad():
                v_logits = head(x_va)
                v_acc = float((v_logits.argmax(dim=-1) == y_va).float().mean().item())
            if v_acc >= best_acc:
                best_acc = v_acc
                best_state = {k: v.detach().clone() for k, v in ctrl.epistemic_gate_state_dict().items()}
            ctrl.train()

    if best_state is not None:
        ctrl.load_epistemic_gate_state(best_state)
    ctrl.eval()
    with torch.no_grad():
        preds = head(x_va).argmax(dim=-1)
        val_acc = float((preds == y_va).float().mean().item())
        per_class = {}
        for cid, cname in EPISTEMIC_ACT_NAMES.items():
            m = y_va == cid
            n_c = int(m.sum().item())
            per_class[cname] = f"{int((preds[m] == y_va[m]).sum().item())}/{n_c}" if n_c > 0 else "0/0"
    return ctrl, {"val_acc": round(val_acc, 4), "per_class": per_class}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(DEFAULT_PM_DIR / "sw_train_packets_cache.json"))
    ap.add_argument("--out-dir", default=str(DEFAULT_PM_DIR))
    ap.add_argument("--n-per-class", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--sw-weight", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    cache_p = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sw_tr = collect_sw_train_packets(cache_p)
    sw_counts = {EPISTEMIC_ACT_NAMES[k]: sum(1 for _, lbl, _ in sw_tr if lbl == k) for k in EPISTEMIC_ACT_NAMES}
    print(f"[sw_train_packets] total={len(sw_tr)} counts={sw_counts}", flush=True)

    synth_all = generate_synthetic_packets(n_per_class=args.n_per_class, seed=20261212)
    split = int(0.85 * len(synth_all))
    synth_tr, synth_va = synth_all[:split], synth_all[split:]
    sw_pairs = [(p, lbl) for p, lbl, _ in sw_tr]
    train_data = synth_tr + sw_pairs * max(1, int(args.sw_weight))
    val_data = synth_va

    summary: dict[str, Any] = {
        "sw_train_collected": len(sw_tr),
        "sw_train_counts": sw_counts,
        "synth_train": len(synth_tr),
        "synth_val": len(synth_va),
        "variants": {},
    }
    for use_mlp in (False, True):
        for use_raw in (False, True):
            tag = f"{'mlp' if use_mlp else 'linear'}_{'raw1' if use_raw else 'raw0'}"
            ctrl, metrics = train_variant(
                train_data,
                val_data,
                use_mlp=use_mlp,
                use_raw_text=use_raw,
                epochs=args.epochs,
                lr=0.02 if use_mlp else 0.05,
            )
            sw_ok = 0
            for p, lbl, _ in sw_tr:
                act, _ = ctrl.decide_epistemic_action(p)
                if act == lbl:
                    sw_ok += 1
            metrics["sw_train_acc"] = f"{sw_ok}/{len(sw_tr)}"
            save_p = out_dir / f"epistemic_gate_{tag}.pt"
            torch.save(ctrl.epistemic_gate_state_dict(), save_p)
            summary["variants"][tag] = {**metrics, "path": str(save_p)}
            print(f"[{tag}] synth_val={metrics['val_acc']} per_class={metrics['per_class']} sw_train={metrics['sw_train_acc']}", flush=True)

    rep_p = out_dir / "epistemic_gate_train_report.json"
    summary["elapsed_s"] = round(time.time() - t0, 1)
    rep_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved training report to {rep_p} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
