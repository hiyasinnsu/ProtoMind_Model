"""Unified ProtoMind Thinking Core for Dialogue & Document Reading (docs/designs/unified_protomind_plan.md v2.1 §5).

Explicit component provenance (§5.1 auditability requirement):
- Reused real ProtoMind / Phase 1-12 components:
  1. `PartitionLattice` (`models/concept_lattice.py`): 3-state (+1/-1/0) concept-element subdivision by MDL split/merge.
  2. `ProtoMindV2` & 3-way metacognition (`META_SOLVABLE`, `META_AMBIGUOUS`, `META_CONTRADICTORY`) from `models/protomind_v2.py`
     via `TransitionEngine` for before->after rule induction (Phase 1-10 tests stay untouched and passing).
  3. Shannon Expected Information Gain (EIG) criterion matching `models/active_inquiry.py` for ambiguous inquiry selection.
- Newly implemented conversation/knowledge-management layer:
  1. `ConceptRegistry`: many-to-many language-independent concept/element ID registry supporting multilingual aliases.
  2. `WorkingDesk`: bounded short-term dialogue buffer tracking active entity (zero-anaphora) and pending conflicts.
  3. `LongTermMemory`: scalable sparse claim & relation/inheritance store (`is_a`, `claims`, `relations`) + `PartitionLattice`
     with JSON save/load for persistent accumulation (dialogue + silent `read_document()` reading for Wikipedia scaling).
  4. `KnowledgeEngine`: verification-gated memory write, contradiction hold & revision, inheritance/WH derivation, EIG inquiry.

Zero hardcoded Japanese words, negation markers, particles, or grammar rules live in the thinking logic;
`ThoughtBox.render_debug()` is strictly a human-inspection rendering view.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch

from config import ModelConfigV2
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, NUM_ATTRS, NUM_EDGE_TYPES
from models.concept_lattice import LatticeConfig, PartitionLattice
from models.conceptual_loop import (
    CausalConceptGraph,
    ConceptualLoopResult,
    EpistemicSensorPacket,
    EPISTEMIC_ACT_ABSTAIN_UNKNOWN,
    EPISTEMIC_ACT_ANSWER,
    EPISTEMIC_ACT_ASK_CONDITION,
    EPISTEMIC_ACT_ASK_SUBTYPE,
    IterativeConceptualEngine,
    MetacognitiveController,
    N_EPISTEMIC_GATE_ACTS,
)
from models.protomind_v2 import (
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_SOLVABLE,
    ProtoMindV2,
)
from models.reflective_logic import (
    InducedRule,
    InferenceTrace,
    MDLRuleInducer,
    MetaConstraint,
    ReflectiveVerifier,
)

# Innate workspace speech-act slots (Plan §3, Rule 6)
ACT_ASSERT = 0
ACT_ASK_YN = 1
ACT_ASK_WH = 2
ACT_SOCIAL = 3
ACT_REVISE = 4
ACT_INVITE = 5
N_ACTS = 6

# Innate epistemic outcome states (Plan §5.4)
STATE_KNOWN = 0
STATE_DERIVED = 1
STATE_UNKNOWN = 2
STATE_CONTRADICTORY = 3
STATE_ACCEPT = 4
STATE_REVISED = 5
STATE_SOCIAL = 6
N_STATES = 7

# Physical WorkingDesk interface signals (v5.0: zero discrete mode routing on casual/ungrounded turns)
DESK_EMPTY = 0
DESK_ANSWER = 1
DESK_CONFLICT = 2
DESK_REVISED = 3
DESK_INQUIRY = 4
N_DESK_MODES = 5

# Language-independent unknown-awareness modes (Principles #3)
UNKNOWN_NONE = 0
UNKNOWN_MISSING_PROPERTY = 1
UNKNOWN_UNVERIFIED_IDENTITY = 2
UNKNOWN_UNRESOLVED_DIFFERENCE = 3
N_UNKNOWN_KINDS = 4
UNKNOWN_KIND_TO_ID = {
    "": UNKNOWN_NONE,
    "missing_property": UNKNOWN_MISSING_PROPERTY,
    "missing_condition": UNKNOWN_MISSING_PROPERTY,
    "unverified_identity": UNKNOWN_UNVERIFIED_IDENTITY,
    "unresolved_difference": UNKNOWN_UNRESOLVED_DIFFERENCE,
    "invalid_inference": UNKNOWN_MISSING_PROPERTY,
}

# Reserved innate element ID for category membership ("X is a Y")
REL_IS_A = -1
# Marker element ID for an inheritance step through a TENTATIVE_MORPH hypothesis (morphological meta-cognition,
# 2026-12-05). Never stored as a claim: it only appears in inheritance chains so the provenance shows the step.
REL_MORPH = -2

# 1-to-1 atomic proposition matcher relations (clause content vs ONE remembered atomic content).
# The matcher (`models/atomic_matcher.py`) is polarity-free on the memory side; combining the relation
# with the stored polarity is ProtoMind's job (`atomic_verdict_polarity`).
MATCH_SAME = 0
MATCH_NEGATED = 1
MATCH_EXCLUSIVE = 2
MATCH_UNRELATED = 3
# Asymmetric entailment (cross_matcher_v4, 2026-12-06): the remembered content is MORE specific than the clause and
# implies it (e.g. remembered "move about slowly at night", asked "move about at night"); the reverse direction (the
# clause adds a detail the memory lacks) is UNRELATED. Index 4 keeps the 4-way ids 0..3 of earlier checkpoints.
MATCH_ENTAILED = 4
N_MATCH = 5
# Relations that can settle a clause (everything but UNRELATED), in index order.
SETTLING_MATCHES = (MATCH_SAME, MATCH_NEGATED, MATCH_EXCLUSIVE, MATCH_ENTAILED)


def atomic_verdict_polarity(relation: int, claim_polarity: int) -> int:
    """+1: memory makes the clause content true, -1: memory makes it false, 0: memory does not settle it."""
    if claim_polarity == 0 or relation == MATCH_UNRELATED:
        return 0
    if relation == MATCH_SAME:
        return 1 if claim_polarity > 0 else -1
    if relation == MATCH_NEGATED:
        return -1 if claim_polarity > 0 else 1
    if relation == MATCH_EXCLUSIVE:
        # An incompatible alternative is ruled out by a positive claim; a negative claim says nothing about it.
        return -1 if claim_polarity > 0 else 0
    if relation == MATCH_ENTAILED:
        # The exact dual of EXCLUSIVE: a positive specific claim makes the coarser clause true; denying the specific
        # content says nothing about the coarser one (it may hold in another way), so the clause stays unsettled.
        return 1 if claim_polarity > 0 else 0
    return 0


def verdict_from_probs(probs: Sequence[float], claim_polarity: int, min_confidence: float = 0.0) -> tuple[int, float]:
    """Marginalize softmax probabilities into a memory-polarity-aware settling verdict `(relation, conf)`.

    For positive memories (`claim_polarity > 0`), `SAME + ENTAILED` affirm (+1) while `NEGATED + EXCLUSIVE`
    deny (-1). For negative memories (`claim_polarity < 0`), `ENTAILED` and `EXCLUSIVE` leave the clause
    unsettled and are folded into `p_unsettled`, preserving strict semantic asymmetry.
    """
    if len(probs) < 4:
        return MATCH_UNRELATED, 0.0
    p_same = float(probs[MATCH_SAME])
    p_neg = float(probs[MATCH_NEGATED])
    p_exc = float(probs[MATCH_EXCLUSIVE])
    p_unr = float(probs[MATCH_UNRELATED])
    p_ent = float(probs[MATCH_ENTAILED]) if len(probs) >= 5 else 0.0
    if claim_polarity == 0:
        return MATCH_UNRELATED, p_unr
    thr = float(min_confidence)
    if claim_polarity > 0:
        p_pos = p_same + p_ent
        p_vneg = p_neg + p_exc
        if p_pos >= p_vneg and p_pos > p_unr and (thr <= 0.0 or p_pos >= thr):
            return (MATCH_SAME if p_same >= p_ent else MATCH_ENTAILED), p_pos
        if p_vneg > p_pos and p_vneg > p_unr and (thr <= 0.0 or p_vneg >= thr):
            return (MATCH_NEGATED if p_neg >= p_exc else MATCH_EXCLUSIVE), p_vneg
        return MATCH_UNRELATED, p_unr
    p_unset = p_unr + p_exc + p_ent
    if p_same >= p_neg and p_same > p_unset and (thr <= 0.0 or p_same >= thr):
        return MATCH_SAME, p_same
    if p_neg > p_same and p_neg > p_unset and (thr <= 0.0 or p_neg >= thr):
        return MATCH_NEGATED, p_neg
    return MATCH_UNRELATED, p_unset


def _relate_with_polarities(
    matcher: Any,
    pairs: Sequence[tuple[str, str]],
    clause: str,
    polarities: Sequence[int],
    rows_out: list | None = None,
) -> list[tuple[int, float]]:
    if not pairs:
        return []
    if hasattr(matcher, "relate_many_probs"):
        min_conf = float(getattr(matcher, "min_confidence", 0.0))
        prob_rows = matcher.relate_many_probs(pairs, clause)
        if rows_out is not None:
            rows_out.extend(list(r) for r in prob_rows)
        return [verdict_from_probs(pr, int(mp), min_conf) for pr, mp in zip(prob_rows, polarities, strict=True)]
    return list(matcher.relate_many(pairs, clause))


@dataclass
class MemoryAtom:
    """One remembered atomic content seen from `subject_id` (directly, or inherited through `chain`)."""

    subject_id: int
    claim: "ClaimRecord"
    depth: int = 0
    chain: list = field(default_factory=list)

# Nominal 3-layer LongTermMemory tags sharing the unified concept graph
LAYER_PERSONALITY = "personality"
LAYER_KNOWLEDGE = "knowledge"
LAYER_EPISODIC = "episodic"
VALID_LTM_LAYERS = (LAYER_PERSONALITY, LAYER_KNOWLEDGE, LAYER_EPISODIC)


def default_layer_for_doc(doc_id: str) -> str:
    """Infer nominal memory layer from document provenance for legacy/default records."""
    if doc_id.startswith("personality"):
        return LAYER_PERSONALITY
    if doc_id in ("", "chat"):
        return LAYER_EPISODIC
    return LAYER_KNOWLEDGE

STATE_TO_META = {
    STATE_KNOWN: META_SOLVABLE,
    STATE_DERIVED: META_SOLVABLE,
    STATE_ACCEPT: META_SOLVABLE,
    STATE_REVISED: META_SOLVABLE,
    STATE_SOCIAL: META_SOLVABLE,
    STATE_UNKNOWN: META_AMBIGUOUS,
    STATE_CONTRADICTORY: META_CONTRADICTORY,
}

_ACT_NAMES = {
    ACT_ASSERT: "述べ",
    ACT_ASK_YN: "問い(はい/いいえ)",
    ACT_ASK_WH: "問い(なに)",
    ACT_SOCIAL: "あいさつ",
    ACT_REVISE: "訂正・確認",
    ACT_INVITE: "誘い",
}
_STATE_NAMES = {
    STATE_KNOWN: "知っている",
    STATE_DERIVED: "導ける",
    STATE_UNKNOWN: "知らない",
    STATE_CONTRADICTORY: "食い違い",
    STATE_ACCEPT: "受け取る",
    STATE_REVISED: "考えを改めた",
    STATE_SOCIAL: "応じる",
}


class ConceptRegistry:
    """Language-independent many-to-many mapping from surface strings to immutable concept/element IDs."""

    def __init__(self) -> None:
        self.concept_labels: list[str] = []
        self.surface_to_concept: dict[str, int] = {}
        self.element_labels: list[str] = []
        self.surface_to_element: dict[str, int] = {}
        self.element_surfaces: dict[int, str] = {}
        self.element_tokens: dict[int, list[str]] = {}
        self.concept_tokens: dict[int, list[str]] = {}

    def get_or_create_concept(self, surface: str) -> int:
        if surface in self.surface_to_concept:
            return self.surface_to_concept[surface]
        cid = len(self.concept_labels)
        self.concept_labels.append(surface)
        self.surface_to_concept[surface] = cid
        return cid

    def bind_alias(self, surface: str, concept_id: int) -> None:
        if not (0 <= concept_id < len(self.concept_labels)):
            raise ValueError(f"Unknown concept_id: {concept_id}")
        self.surface_to_concept[surface] = concept_id

    def get_or_create_element(self, surface: str) -> int:
        if surface in self.surface_to_element:
            return self.surface_to_element[surface]
        eid = len(self.element_labels)
        self.element_labels.append(surface)
        self.surface_to_element[surface] = eid
        return eid

    def register_element_surface(self, eid: int | None, surface: str, *, prefer: bool = True) -> None:
        """Associate canonical `eid` with a full inflected/unstripped surface string (preferring positive citation form)."""
        if eid is None or eid == REL_IS_A:
            return
        clean = surface.strip()
        if not clean or clean in ("?", "IS_A"):
            return
        if eid not in self.element_surfaces or prefer:
            self.element_surfaces[eid] = clean

    def element_surface(self, eid: int | None) -> str:
        """Return preferred full surface for `eid`, falling back to canonical `element_name(eid)`."""
        if eid is not None and eid in self.element_surfaces:
            return self.element_surfaces[eid]
        return self.element_name(eid)

    def concept_name(self, cid: int | None) -> str:
        if cid is None or not (0 <= cid < len(self.concept_labels)):
            return "?"
        return self.concept_labels[cid]

    def element_name(self, eid: int | None) -> str:
        if eid == REL_IS_A:
            return "IS_A"
        if eid is None or not (0 <= eid < len(self.element_labels)):
            return "?"
        return self.element_labels[eid]

    def register_element_tokens(self, eid: int | None, tokens: Iterable[str]) -> None:
        """Associate canonical `eid` with normalized language-agnostic content tokens for retrieval/conflict matching."""
        if eid is None or eid == REL_IS_A:
            return
        cur = list(self.element_tokens.get(eid, ()))
        seen = set(cur)
        for t in tokens:
            ct = str(t).strip().lower()
            if ct and ct not in seen:
                seen.add(ct)
                cur.append(ct)
        if cur:
            self.element_tokens[eid] = cur

    def register_concept_tokens(self, cid: int | None, tokens: Iterable[str]) -> None:
        """Associate canonical concept `cid` with normalized content tokens (compound attribute awareness)."""
        if cid is None or cid < 0:
            return
        cur = list(self.concept_tokens.get(cid, ()))
        seen = set(cur)
        for t in tokens:
            ct = str(t).strip().lower()
            if ct and ct not in seen:
                seen.add(ct)
                cur.append(ct)
        if cur:
            self.concept_tokens[cid] = cur

    def merge_concept_alias(self, alias_cid: int, canonical_cid: int, ltm: "LongTermMemory | None" = None) -> bool:
        """Merge `alias_cid` into `canonical_cid` across registry mappings and `LongTermMemory` stores."""
        if (
            alias_cid == canonical_cid
            or not (0 <= alias_cid < len(self.concept_labels))
            or not (0 <= canonical_cid < len(self.concept_labels))
        ):
            return False
        for surf, cid in list(self.surface_to_concept.items()):
            if cid == alias_cid:
                self.surface_to_concept[surf] = canonical_cid
        a_lbl = self.concept_labels[alias_cid]
        if a_lbl:
            self.surface_to_concept[a_lbl] = canonical_cid
        toks = self.concept_tokens.get(alias_cid, ())
        if toks:
            self.register_concept_tokens(canonical_cid, toks)
        if ltm is None:
            return True

        # Migrate claims dict
        moved_claims: list[tuple[tuple[int, int], list["ClaimRecord"]]] = []
        for (ent_id, el_id), recs in list(ltm.claims.items()):
            for r in recs:
                if r.entity_id == alias_cid:
                    r.entity_id = canonical_cid
                if r.target_entity_id == alias_cid:
                    r.target_entity_id = canonical_cid
            if ent_id == alias_cid:
                moved_claims.append(((canonical_cid, el_id), ltm.claims.pop((ent_id, el_id))))
        for k_new, recs in moved_claims:
            ltm.claims[k_new].extend(recs)
        for r_list in ltm.claims.values():
            for r in r_list:
                if r.entity_id == alias_cid:
                    r.entity_id = canonical_cid
                if r.target_entity_id == alias_cid:
                    r.target_entity_id = canonical_cid

        # Migrate is_a sets and claims
        if alias_cid in ltm.is_a:
            parents = ltm.is_a.pop(alias_cid)
            for par in parents:
                if par != canonical_cid:
                    ltm.is_a[canonical_cid].add(par)
        for ch, ps in list(ltm.is_a.items()):
            if alias_cid in ps:
                ps.discard(alias_cid)
                if ch != canonical_cid:
                    ps.add(canonical_cid)
        for (s_id, p_id), r_isa in list(ltm.is_a_claims.items()):
            ns = canonical_cid if s_id == alias_cid else s_id
            np = canonical_cid if p_id == alias_cid else p_id
            if (ns, np) != (s_id, p_id):
                ltm.is_a_claims.pop((s_id, p_id), None)
                if ns != np:
                    r_isa.entity_id = ns
                    r_isa.target_entity_id = np
                    ltm.is_a_claims.setdefault((ns, np), r_isa)

        # Migrate relational claims & active entity element index
        moved_rels: list[tuple[tuple[int, int], list["ClaimRecord"]]] = []
        for (ent_id, el_id), recs in list(ltm.relations.items()):
            for r in recs:
                if r.entity_id == alias_cid:
                    r.entity_id = canonical_cid
                if r.target_entity_id == alias_cid:
                    r.target_entity_id = canonical_cid
            if ent_id == alias_cid:
                moved_rels.append(((canonical_cid, el_id), ltm.relations.pop((ent_id, el_id))))
        for k_new, recs in moved_rels:
            ltm.relations[k_new].extend(recs)
        if alias_cid in ltm.entity_elements:
            ltm.entity_elements[canonical_cid].update(ltm.entity_elements.pop(alias_cid))
        return True

    def auto_unify_aliases(
        self,
        ltm: "LongTermMemory",
        embed_fn: Any,
        *,
        threshold: float = 0.82,
    ) -> list[tuple[str, str, float]]:
        """Discover and merge multilingual/orthographic alias concepts via continuous embeddings."""
        active_cids = sorted({
            r.entity_id
            for recs in ltm.claims.values()
            for r in recs
            if not r.superseded and 0 <= r.entity_id < len(self.concept_labels)
        } | set(ltm.is_a.keys()))
        if len(active_cids) < 2:
            return []
        vecs: dict[int, torch.Tensor] = {}
        for cid in active_cids:
            lbl = self.concept_labels[cid].strip()
            if not lbl or lbl == "?":
                continue
            v = embed_fn(lbl).detach().float().cpu()
            nrm = float(v.norm().item())
            if nrm > 1e-6:
                vecs[cid] = v / nrm
        cids_v = sorted(vecs.keys())
        merged: list[tuple[str, str, float]] = []
        retired: set[int] = set()
        for i, c1 in enumerate(cids_v):
            if c1 in retired:
                continue
            for c2 in cids_v[i + 1 :]:
                if c2 in retired:
                    continue
                sim = float(torch.dot(vecs[c1], vecs[c2]).item())
                if sim >= threshold:
                    # Prefer keeping the concept with more existing LTM claims (c1 as tie-break)
                    n1 = sum(len(v) for (e, _), v in ltm.claims.items() if e == c1)
                    n2 = sum(len(v) for (e, _), v in ltm.claims.items() if e == c2)
                    canon, alias = (c1, c2) if n1 >= n2 else (c2, c1)
                    if self.merge_concept_alias(alias, canon, ltm):
                        retired.add(alias)
                        merged.append((self.concept_labels[alias], self.concept_labels[canon], round(sim, 4)))
        return merged

    def to_dict(self) -> dict:
        return {
            "concept_labels": self.concept_labels,
            "surface_to_concept": self.surface_to_concept,
            "element_labels": self.element_labels,
            "surface_to_element": self.surface_to_element,
            "element_surfaces": {str(k): v for k, v in self.element_surfaces.items()},
            "element_tokens": {str(k): list(v) for k, v in self.element_tokens.items()},
            "concept_tokens": {str(k): list(v) for k, v in self.concept_tokens.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> ConceptRegistry:
        reg = cls()
        reg.concept_labels = list(d["concept_labels"])
        reg.surface_to_concept = {str(k): int(v) for k, v in d["surface_to_concept"].items()}
        reg.element_labels = list(d["element_labels"])
        reg.surface_to_element = {str(k): int(v) for k, v in d["surface_to_element"].items()}
        reg.element_surfaces = {int(k): str(v) for k, v in d.get("element_surfaces", {}).items()}
        reg.element_tokens = {int(k): [str(x) for x in v] for k, v in d.get("element_tokens", {}).items()}
        reg.concept_tokens = {int(k): [str(x) for x in v] for k, v in d.get("concept_tokens", {}).items()}
        return reg


@dataclass
class Proposition:
    speech_act: int
    entity_id: int | None = None
    element_id: int | None = None
    polarity: int = 0                  # +1 (present), -1 (absent), 0 (unset/query)
    target_entity_id: int | None = None
    speaker_id: int = 0
    turn_id: int = 0
    doc_id: str = "chat"
    raw_text: str = ""
    surface_element: str = ""
    utterance_id: int = 0
    block_zero_anaphora: bool = False
    sent_idx: int = -1
    is_topic_frame: bool = False
    memory_layer: str = LAYER_EPISODIC
    surprise_score: float = 0.0
    # Whole sentence the clause came from (the atomic matcher reads this; clause splitting at commas can cut a
    # question or a statement into fragments that carry no complete content).
    context_text: str = ""
    source_frame: str = "direct"         # direct | correction | hearsay_or_draft
    condition_subject: str = ""
    condition_text: str = ""
    condition_exclusive: bool = False
    explicit_uncertain: bool = False
    is_condition_obs: bool = False
    affirmed_context: bool = False


@dataclass
class ClaimRecord:
    entity_id: int
    element_id: int
    polarity: int
    target_entity_id: int | None = None
    speaker_id: int = 0
    turn_id: int = 0
    doc_id: str = "chat"
    raw_text: str = ""
    superseded: bool = False
    utterance_id: int = 0
    sent_idx: int = -1
    memory_layer: str = LAYER_EPISODIC
    surprise_score: float = 0.0
    source_frame: str = "direct"
    condition_subject: str = ""
    condition_text: str = ""
    condition_exclusive: bool = False

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "element_id": self.element_id,
            "polarity": self.polarity,
            "target_entity_id": self.target_entity_id,
            "speaker_id": self.speaker_id,
            "turn_id": self.turn_id,
            "doc_id": self.doc_id,
            "raw_text": self.raw_text,
            "superseded": self.superseded,
            "utterance_id": self.utterance_id,
            "sent_idx": self.sent_idx,
            "memory_layer": self.memory_layer,
            "surprise_score": self.surprise_score,
            "source_frame": self.source_frame,
            "condition_subject": self.condition_subject,
            "condition_text": self.condition_text,
            "condition_exclusive": self.condition_exclusive,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ClaimRecord:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "memory_layer" not in valid or valid["memory_layer"] not in VALID_LTM_LAYERS:
            valid["memory_layer"] = default_layer_for_doc(str(valid.get("doc_id", "chat")))
        return cls(**valid)


@dataclass
class UnknownItem:
    """Structured self-awareness record of what ProtoMind knows it does not know."""

    kind: str  # unverified_identity | unresolved_difference | missing_property
    concept_a: int | None = None
    concept_b: int | None = None
    element_id: int | None = None
    block_id: int | None = None
    detail: str = ""


@dataclass
class ThoughtBox:
    """Language-independent thinking output passed to ProtoMindLM (and rendered only for human debug view)."""
    speech_act: int
    epistemic_state: int
    meta_class: int
    entity_id: int | None = None
    element_id: int | None = None
    polarity: int = 0
    answer_entity_id: int | None = None
    inquiry_element_id: int | None = None
    evidence_turns: list[int] = field(default_factory=list)
    evidence_docs: list[str] = field(default_factory=list)
    confidence: float = 1.0
    unknown_kind: str = ""
    candidate_concept_id: int | None = None
    surface_element: str = ""
    inference_provenance: str = ""
    rule_id: str = ""
    meta_violations: list[str] = field(default_factory=list)
    provenance_trace: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    tension_trace: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    loop_chain_elements: list[tuple[int, int]] = field(default_factory=list)
    loop_dual_elements: list[tuple[int, int]] = field(default_factory=list)
    inquiry_entity_id: int | None = None
    inquiry_text: str = ""
    evidence_text: str = ""
    evidence_polarity: int = 0
    evidence_source_frame: str = ""
    match_relation: int = -1
    candidate_atom_count: int = 0
    min_unrelated_prob: float = 0.0
    raw_match_confidence: float = 0.0
    raw_epistemic_confidence: float | None = None
    atomic_match_attempted: bool = False
    # The participant the question was about (as read from the utterance). Reasoning may settle the answer on
    # another memory subject (an inherited or whole/part atom); speech names the asked participant.
    query_entity_id: int | None = None

    def to_discrete_tuple(self) -> tuple[int, int, int]:
        """Language-independent discrete tuple: (speech_act, epistemic_state, polarity_index in {0,1,2})."""
        pol_idx = 0 if self.polarity < 0 else (2 if self.polarity > 0 else 1)
        return (self.speech_act, self.epistemic_state, pol_idx)

    def unknown_kind_id(self) -> int:
        """Language-independent discrete ID for unknown-awareness mode."""
        return UNKNOWN_KIND_TO_ID.get(self.unknown_kind, UNKNOWN_NONE)

    def has_desk_evidence(self) -> bool:
        """True iff WorkingDesk holds a physical LTM answer, conflict, revision, or lattice/reflective inquiry memo."""
        is_ans = self.epistemic_state in (STATE_KNOWN, STATE_DERIVED) and self.speech_act in (ACT_ASK_YN, ACT_ASK_WH)
        is_con = self.epistemic_state == STATE_CONTRADICTORY
        is_rev = self.epistemic_state == STATE_REVISED
        is_inq = self.unknown_kind in ("unverified_identity", "unresolved_difference", "invalid_inference")
        return bool(is_ans or is_con or is_rev or is_inq)

    def to_desk_tuple(self) -> tuple[int, int, int]:
        """Language-independent physical Desk signal tuple `(desk_sig, pol_idx, unk_kind_id)`."""
        if not self.has_desk_evidence():
            return (DESK_EMPTY, 1, UNKNOWN_NONE)
        pol_idx = 0 if self.polarity < 0 else (2 if self.polarity > 0 else 1)
        if self.epistemic_state == STATE_CONTRADICTORY:
            return (DESK_CONFLICT, pol_idx, UNKNOWN_NONE)
        if self.epistemic_state == STATE_REVISED:
            return (DESK_REVISED, pol_idx, UNKNOWN_NONE)
        if self.epistemic_state in (STATE_KNOWN, STATE_DERIVED) and self.speech_act in (ACT_ASK_YN, ACT_ASK_WH):
            return (DESK_ANSWER, pol_idx, UNKNOWN_NONE)
        return (DESK_INQUIRY, 1, self.unknown_kind_id())

    def render_debug(self, registry: ConceptRegistry, turn_texts: dict[int, str] | None = None) -> str:
        """Human-readable audit display view only (NEVER fed as model representation in multilingual path)."""
        act_s = _ACT_NAMES.get(self.speech_act, str(self.speech_act))
        st_s = _STATE_NAMES.get(self.epistemic_state, str(self.epistemic_state))
        ent_s = registry.concept_name(self.entity_id)
        el_s = registry.element_name(self.element_id)
        pol_s = "／ある" if self.polarity > 0 else ("／ない" if self.polarity < 0 else "")
        ans_s = f" 答え:{registry.concept_name(self.answer_entity_id)}" if self.answer_entity_id is not None else ""
        inq_s = f" 聞く:{registry.element_name(self.inquiry_element_id)}" if self.inquiry_element_id is not None else ""
        ev_parts = []
        for t in self.evidence_turns:
            if turn_texts and t in turn_texts:
                ev_parts.append(f"{t}番「{turn_texts[t]}」")
            else:
                ev_parts.append(f"{t}番")
        ev_s = f" 根拠:{'・'.join(ev_parts)}" if ev_parts else ""
        return f"〈考え〉{act_s}：{ent_s}／{el_s}{pol_s}　{st_s}{ans_s}{inq_s}{ev_s}〈/考え〉"


class WorkingDesk:
    """Bounded short-term workspace tracking current conversation focus, pending conflicts, and reified inference traces."""

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = capacity
        self.propositions: deque[Proposition] = deque(maxlen=capacity)
        self.traces: deque[InferenceTrace] = deque(maxlen=capacity)
        self.turn_texts: dict[int, str] = {}
        self.active_entity_id: int | None = None
        self.pending_conflict: tuple[Proposition, ClaimRecord] | None = None
        self.last_loop_result: ConceptualLoopResult | None = None
        self.turn_counter: int = 0
        self._trace_seq: int = 0

    def record(self, prop: Proposition) -> None:
        self.turn_counter = max(self.turn_counter + 1, prop.turn_id)
        if prop.turn_id <= 0:
            prop.turn_id = self.turn_counter
        self.propositions.append(prop)
        if prop.raw_text:
            self.turn_texts[prop.turn_id] = prop.raw_text
        if prop.entity_id is not None:
            self.active_entity_id = prop.entity_id

    def record_trace(self, trace: InferenceTrace) -> InferenceTrace:
        if trace.trace_id <= 0:
            self._trace_seq += 1
            trace.trace_id = self._trace_seq
        else:
            self._trace_seq = max(self._trace_seq, trace.trace_id)
        self.traces.append(trace)
        return trace

    def reified_items(self) -> list[dict]:
        """Return external propositions and internal inference traces together in unified workspace form."""
        items: list[dict] = []
        for p in self.propositions:
            items.append({"kind": "proposition", "turn_id": p.turn_id, "item": p})
        for tr in self.traces:
            items.append({"kind": "inference_trace", "turn_id": tr.turn_id, "item": tr})
        items.sort(key=lambda x: (x["turn_id"], 0 if x["kind"] == "proposition" else 1))
        return items

    def reset(self) -> None:
        """Clear active conversation turns and traces without touching LongTermMemory."""
        self.propositions.clear()
        self.traces.clear()
        self.turn_texts.clear()
        self.active_entity_id = None
        self.pending_conflict = None
        self.last_loop_result = None
        self.turn_counter = 0
        self._trace_seq = 0


class LongTermMemory:
    """Scalable persistent sparse memory + live PartitionLattice for concept subdivision."""

    def __init__(self, lattice_cfg: LatticeConfig | None = None) -> None:
        cfg = lattice_cfg or LatticeConfig(k_ev=1, p_ev=0.5, tau_block_min=1)
        self.lattice = PartitionLattice(cfg)
        self.claims: dict[tuple[int, int], list[ClaimRecord]] = defaultdict(list)
        self.relations: dict[tuple[int, int], list[ClaimRecord]] = defaultdict(list)
        self.is_a: dict[int, set[int]] = defaultdict(set)
        self.is_a_claims: dict[tuple[int, int], ClaimRecord] = {}
        self.entity_elements: dict[int, set[int]] = defaultdict(set)
        self.tentative_identity_pairs: dict[tuple[int, int], str] = {}
        # Step 3A (A)-2: concept pairs linked because one's memory settled a question about the other, with the
        # matcher's situation-level probability. A hypothesis only: nothing is merged or inherited through it.
        self.identity_links: dict[tuple[int, int], float] = {}
        # Morphological meta-cognition: productive endings learned without supervision (data, not rules) and the
        # log of hypotheses raised / rejected (`refresh_morph_hypotheses`).
        self.morph_suffixes: frozenset[str] = frozenset()
        self.morph_log: list[dict] = []
        self.recent_unknown_queries: list[tuple[int | None, int | None]] = []
        self.induced_rules: dict[str, InducedRule] = {}
        self.meta_constraints: dict[str, MetaConstraint] = {}
        self.causal_graph = CausalConceptGraph()
        self.explicit_uncertain_entities: set[int] = set()
        self.chat_introduced_is_a_entities: set[int] = set()
        self.episode_conditions: list[tuple] = []  # (subject, condition text, polarity[, utterance clause])

    def _has_non_chat_claims(self, entity_id: int) -> bool:
        return any(
            not c.superseded and c.doc_id != "chat"
            for (eid, _), recs in self.claims.items()
            if eid == entity_id
            for c in recs
        )

    def _is_is_a_parent(self, entity_id: int) -> bool:
        return any(entity_id in pars for pars in self.is_a.values())

    @staticmethod
    def _cid_key(entity_id: int) -> str:
        return f"c{entity_id}"

    @staticmethod
    def _el_key(element_id: int) -> str:
        return f"e{element_id}"

    def add_verified_claim(self, rec: ClaimRecord) -> None:
        key = (rec.entity_id, rec.element_id)
        self.claims[key].append(rec)
        self.entity_elements[rec.entity_id].add(rec.element_id)
        if rec.doc_id != "chat":
            self.chat_introduced_is_a_entities.discard(rec.entity_id)
        if rec.target_entity_id is not None:
            self.relations[key].append(rec)
            if rec.element_id == REL_IS_A and rec.polarity >= 0:
                tgt_id = int(rec.target_entity_id)
                self.is_a[rec.entity_id].add(tgt_id)
                self.is_a_claims[(rec.entity_id, tgt_id)] = rec
                self.chat_introduced_is_a_entities.discard(tgt_id)
                if (
                    rec.doc_id == "chat"
                    and rec.source_frame != "hearsay_or_draft"
                    and not self._has_non_chat_claims(rec.entity_id)
                    and not self._is_is_a_parent(rec.entity_id)
                ):
                    self.chat_introduced_is_a_entities.add(rec.entity_id)
            return
        if rec.element_id >= 0:
            # Do not let another speaker's episodic preference corrupt an existing personality lattice state
            if rec.memory_layer == LAYER_EPISODIC and any(
                not c.superseded
                and c.memory_layer == LAYER_PERSONALITY
                and c.speaker_id != rec.speaker_id
                and c.polarity == -rec.polarity
                for c in self.claims.get(key, ())
                if c is not rec
            ):
                return
            if rec.source_frame == "hearsay_or_draft" or bool(rec.condition_text):
                return
            cid_s, el_s = self._cid_key(rec.entity_id), self._el_key(rec.element_id)
            if rec.polarity > 0:
                self.lattice.observe_concept_turn(cid_s, [el_s], [])
            elif rec.polarity < 0:
                self.lattice.observe_concept_turn(cid_s, [], [el_s])

    def claims_by_layer(self, layer: str, *, active_only: bool = True) -> list[ClaimRecord]:
        """Return claims tagged with nominal `layer` (`personality` | `knowledge` | `episodic`)."""
        return [
            c
            for recs in self.claims.values()
            for c in recs
            if c.memory_layer == layer and (not active_only or not c.superseded)
        ]

    def layer_counts(self, *, active_only: bool = True) -> dict[str, int]:
        """Count stored claims across the three nominal LTM layers."""
        counts = {lyr: 0 for lyr in VALID_LTM_LAYERS}
        for recs in self.claims.values():
            for c in recs:
                if active_only and c.superseded:
                    continue
                lyr = c.memory_layer if c.memory_layer in counts else default_layer_for_doc(c.doc_id)
                counts[lyr] += 1
        return counts

    def promote_claim(
        self,
        rec: ClaimRecord,
        target_layer: str,
        *,
        require_uncontested: bool = True,
        pending_conflict: tuple[Proposition, ClaimRecord] | None = None,
    ) -> bool:
        """Promote an uncontested claim into `knowledge` or `personality` after verification."""
        if target_layer not in (LAYER_PERSONALITY, LAYER_KNOWLEDGE) or rec.superseded:
            return False
        if require_uncontested:
            if pending_conflict is not None:
                p_prop, p_old = pending_conflict
                if (
                    p_old is rec
                    or (p_prop.entity_id == rec.entity_id and p_prop.element_id == rec.element_id)
                    or (p_old.entity_id == rec.entity_id and p_old.element_id == rec.element_id)
                ):
                    return False
            for c in self.claims.get((rec.entity_id, rec.element_id), ()):
                if c is rec or c.superseded:
                    continue
                if c.memory_layer == target_layer and c.target_entity_id == rec.target_entity_id and c.polarity == -rec.polarity:
                    return False
        rec.memory_layer = target_layer
        return True

    def consolidate_episodic(
        self,
        *,
        min_confirmations: int = 2,
        min_surprise: float = 0.0,
        self_entity_ids: set[int] | None = None,
        pending_conflict: tuple[Proposition, ClaimRecord] | None = None,
    ) -> dict[str, int]:
        """Promote uncontested episodic claims confirmed across `>= min_confirmations` turns and meeting `min_surprise`."""
        grouped: dict[tuple[int, int, int, int | None], list[ClaimRecord]] = defaultdict(list)
        for c in self.claims_by_layer(LAYER_EPISODIC, active_only=True):
            if c.polarity == 0 or c.source_frame == "hearsay_or_draft" or bool(c.condition_text):
                continue
            grouped[(c.entity_id, c.element_id, c.polarity, c.target_entity_id)].append(c)
        self_ids = self_entity_ids or set()
        out = {"promoted_personality": 0, "promoted_knowledge": 0}
        for (ent_id, _, _, _), group in grouped.items():
            turns = {c.turn_id for c in group if c.turn_id > 0}
            if len(turns) < min_confirmations:
                continue
            if min_surprise > 0.0 and max(float(getattr(c, "surprise_score", 0.0)) for c in group) < min_surprise:
                continue
            tgt_layer = (
                LAYER_PERSONALITY
                if (ent_id in self_ids or any(c.speaker_id == 1 for c in group))
                else LAYER_KNOWLEDGE
            )
            for c in group:
                if self.promote_claim(c, tgt_layer, require_uncontested=True, pending_conflict=pending_conflict):
                    if tgt_layer == LAYER_PERSONALITY:
                        out["promoted_personality"] += 1
                    else:
                        out["promoted_knowledge"] += 1
        return out

    def supersede_claim(
        self,
        old: ClaimRecord,
        replacement: ClaimRecord,
        registry: ConceptRegistry | None = None,
    ) -> None:
        """Verification-gated revision: mark old opposite claim superseded, prune stale `is_a`, and commit."""
        old.superseded = True
        if replacement.polarity < 0:
            if old.element_id == REL_IS_A and old.target_entity_id is not None:
                self.is_a.get(old.entity_id, set()).discard(old.target_entity_id)
                stale = self.is_a_claims.pop((old.entity_id, old.target_entity_id), None)
                if stale is not None:
                    stale.superseded = True
            elif registry is not None:
                old_el_name = registry.element_name(old.element_id)
                for tgt_id in list(self.is_a.get(old.entity_id, ())):
                    if registry.concept_name(tgt_id) == old_el_name:
                        self.is_a[old.entity_id].discard(tgt_id)
                        stale = self.is_a_claims.pop((old.entity_id, tgt_id), None)
                        if stale is not None:
                            stale.superseded = True
        if replacement.element_id >= 0:
            cid_s, el_s = self._cid_key(old.entity_id), self._el_key(old.element_id)
            # Clear prior opposite lattice tally before observing revised polarity
            self.lattice.evidence[(cid_s, el_s)] = [0, 0]
        self.add_verified_claim(replacement)

    def active_claims(self, entity_id: int, element_id: int) -> list[ClaimRecord]:
        return [c for c in self.claims.get((entity_id, element_id), []) if not c.superseded]

    def belief_state(self, entity_id: int, element_id: int) -> tuple[int, list[ClaimRecord]]:
        act = [c for c in self.active_claims(entity_id, element_id) if c.target_entity_id is None]
        if not act:
            return 0, []
        if element_id >= 0:
            st = self.lattice.state(self._cid_key(entity_id), self._el_key(element_id))
            if st != 0:
                return st, [c for c in act if c.polarity == st] or act[-1:]
        last = act[-1]
        return last.polarity, [last]

    def relation_state(self, entity_id: int, element_id: int, target_entity_id: int) -> tuple[int, list[ClaimRecord]]:
        """Return `(polarity, evidence)` for an explicit binary relation `(entity_id, element_id, target_entity_id)`."""
        hits = [
            c for c in self.relations.get((entity_id, element_id), [])
            if not c.superseded and c.target_entity_id == target_entity_id and c.polarity != 0
        ]
        if hits:
            return hits[-1].polarity, [hits[-1]]
        if element_id == REL_IS_A and target_entity_id in self.is_a.get(entity_id, ()):
            rec_rel = self.is_a_claims.get((entity_id, target_entity_id))
            return 1, ([rec_rel] if rec_rel is not None else [])
        return 0, []

    def conflicting_relation_claims(
        self, entity_id: int, element_id: int, target_entity_id: int
    ) -> list[ClaimRecord]:
        """Return active positive claims on functional predicate `(entity_id, element_id)` with a differing target."""
        if element_id == REL_IS_A:
            return []
        for (eid_any, el_any), recs_any in self.relations.items():
            if el_any != element_id:
                continue
            distinct_tgts = {
                c.target_entity_id
                for c in recs_any
                if not c.superseded and c.polarity > 0 and c.target_entity_id is not None
            }
            if len(distinct_tgts) >= 2:
                return []
        out: list[ClaimRecord] = []
        for (eid_c, el_c), recs in self.relations.items():
            if eid_c != entity_id or el_c != element_id:
                continue
            for c in recs:
                if not c.superseded and c.polarity > 0 and c.target_entity_id is not None and c.target_entity_id != target_entity_id:
                    is_chain_link = any(
                        not c2.superseded and c2.polarity > 0
                        for c2 in self.relations.get((c.target_entity_id, element_id), ())
                    )
                    if not is_chain_link:
                        out.append(c)
        return out

    @staticmethod
    def _token_match_pair(a: str, b: str) -> bool:
        if a == b:
            return True
        if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)):
            return True
        if (
            not a.isascii()
            and not b.isascii()
            and min(len(a), len(b)) >= 2
            and abs(len(a) - len(b)) <= 2
            and (a.startswith(b) or b.startswith(a))
        ):
            return True
        return False

    def match_content_claims(
        self,
        entity_id: int,
        element_id: int,
        registry: ConceptRegistry | None,
        *,
        target_entity_id: int | None = None,
    ) -> list[tuple[ClaimRecord, set[str], set[str], set[str]]]:
        """Rank active claims on `entity_id` sharing normalized non-function content tokens with `element_id`."""
        if registry is None or element_id < 0:
            return []
        ent_self_toks: set[str] = set()
        raw_ent_names = [registry.concept_name(entity_id)] + [
            s for s, cid in registry.surface_to_concept.items() if cid == entity_id
        ]
        for enm_s in raw_ent_names:
            if enm_s and enm_s != "?":
                enm_low = enm_s.strip().lower()
                ent_self_toks.add(enm_low)
                for piece in enm_low.split():
                    if piece:
                        ent_self_toks.add(piece)

        def _strip_self_toks(toks: set[str]) -> set[str]:
            if not ent_self_toks:
                return toks
            return {t for t in toks if not any(self._token_match_pair(t, et) for et in ent_self_toks)}

        q_toks = _strip_self_toks(set(registry.element_tokens.get(element_id, ())))
        if target_entity_id is not None:
            q_tgt = registry.concept_name(target_entity_id)
            if q_tgt and q_tgt != "?":
                for piece in q_tgt.strip().lower().split():
                    if piece:
                        q_toks.add(piece)
                q_toks = _strip_self_toks(q_toks)
        if not q_toks:
            return []
        ranked: list[tuple[tuple[int, int, int], ClaimRecord, set[str], set[str], set[str]]] = []
        for el_cand in sorted(self.entity_elements.get(entity_id, ())):
            if el_cand < 0 or el_cand == element_id:
                continue
            act = [c for c in self.active_claims(entity_id, el_cand) if c.polarity != 0]
            if not act:
                continue
            c_rec = next((c for c in reversed(act) if c.target_entity_id is None), act[-1])
            c_toks = _strip_self_toks(set(registry.element_tokens.get(el_cand, ())))
            if c_rec.target_entity_id is not None:
                tgt_nm = registry.concept_name(c_rec.target_entity_id)
                if tgt_nm and tgt_nm != "?":
                    for piece in tgt_nm.strip().lower().split():
                        if piece:
                            c_toks.add(piece)
                    c_toks = _strip_self_toks(c_toks)
            if not c_toks:
                continue
            shared: set[str] = set()
            matched_q: set[str] = set()
            matched_c: set[str] = set()
            for qt in q_toks:
                for ct in c_toks:
                    if self._token_match_pair(qt, ct):
                        shared.add(qt if len(qt) <= len(ct) else ct)
                        matched_q.add(qt)
                        matched_c.add(ct)
            if not shared:
                continue
            q_diff = q_toks - matched_q
            c_diff = c_toks - matched_c
            score = (len(shared), -(len(q_diff) + len(c_diff)), c_rec.turn_id)
            ranked.append((score, c_rec, shared, q_diff, c_diff))
        if element_id != REL_IS_A:
            for c_isa in self.relations.get((entity_id, REL_IS_A), ()):
                if c_isa.superseded or c_isa.polarity == 0 or c_isa.target_entity_id is None:
                    continue
                tgt_nm = registry.concept_name(c_isa.target_entity_id)
                if not tgt_nm or tgt_nm == "?":
                    continue
                c_toks = _strip_self_toks({piece for piece in tgt_nm.strip().lower().split() if piece})
                if not c_toks:
                    continue
                shared_i: set[str] = set()
                matched_qi: set[str] = set()
                matched_ci: set[str] = set()
                for qt in q_toks:
                    for ct in c_toks:
                        if self._token_match_pair(qt, ct):
                            shared_i.add(qt if len(qt) <= len(ct) else ct)
                            matched_qi.add(qt)
                            matched_ci.add(ct)
                if not shared_i:
                    continue
                qd_i = q_toks - matched_qi
                cd_i = c_toks - matched_ci
                score_i = (len(shared_i), -(len(qd_i) + len(cd_i)), c_isa.turn_id)
                ranked.append((score_i, c_isa, shared_i, qd_i, cd_i))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return [(c, sh, qd, cd) for _, c, sh, qd, cd in ranked]

    @staticmethod
    def _concept_tokens(cid: int, registry: ConceptRegistry | None) -> list[str]:
        if registry is None:
            return []
        toks = list(registry.concept_tokens.get(cid) or ())
        if toks:
            return toks
        nm = (registry.concept_name(cid) or "").strip().lower()
        if not nm or nm == "?":
            return []
        parts = [w for w in nm.split() if len(w) >= 2]
        return parts or ([nm] if len(nm) >= 2 else [])

    def _ancestor_walk(self, entity_id: int, registry: ConceptRegistry | None, max_depth: int):
        """The ONE inheritance traversal of ProtoMind: BFS over `is_a`, plus the existing alias bridge from a
        category with no properties of its own to the same-named category that has them. Yields
        `(node, depth, chain_of_is_a_claims)`, starting with `entity_id` itself at depth 0. Used by
        `derive_inherited` and by `memory_atoms`, so both always see the same ancestors."""

        morph_adj = self._morph_partners()

        def _is_redundant_parent(cand_parent: int, direct_pars: set[int]) -> bool:
            if len(direct_pars) <= 1:
                return False
            seeds = [p for p in direct_pars if p != cand_parent]
            seen_r = set(seeds)
            dq_r = deque(seeds)
            while dq_r:
                u = dq_r.popleft()
                if u == cand_parent:
                    return True
                for nxt in self.is_a.get(u, ()):
                    if nxt not in seen_r:
                        seen_r.add(nxt)
                        dq_r.append(nxt)
                for m_nxt in morph_adj.get(u, ()):
                    if m_nxt not in seen_r:
                        seen_r.add(m_nxt)
                        dq_r.append(m_nxt)
            return False

        best_depth: dict[int, int] = {entity_id: 0}
        yielded: set[int] = set()
        q: deque[tuple[int, int, list[ClaimRecord]]] = deque([(entity_id, 0, [])])
        while q:
            cur, depth, chain = q.popleft()
            if cur in yielded or depth > best_depth.get(cur, max_depth + 1):
                continue
            yielded.add(cur)
            yield cur, depth, chain
            # Expand zero-cost TENTATIVE_MORPH hops before +1 edges (0-1 BFS, preserves exact min taxonomic depth)
            for partner in sorted(morph_adj.get(cur, ())):
                if partner not in yielded and depth < best_depth.get(partner, max_depth + 1):
                    best_depth[partner] = depth
                    marker = ClaimRecord(entity_id=cur, element_id=REL_MORPH, polarity=1, target_entity_id=partner,
                                         doc_id="tentative_morph", raw_text="TENTATIVE_MORPH")
                    q.appendleft((partner, depth, chain + [marker]))
            if depth >= max_depth:
                continue
            direct_pars = self.is_a.get(cur, set())
            for parent in sorted(direct_pars):
                if _is_redundant_parent(parent, direct_pars):
                    continue
                if parent not in yielded and (depth + 1) < best_depth.get(parent, max_depth + 1):
                    best_depth[parent] = depth + 1
                    link = self.is_a_claims.get((cur, parent))
                    q.append((parent, depth + 1, chain + ([link] if link is not None else [])))

    def _morph_partners(self) -> dict[int, set[int]]:
        adj: dict[int, set[int]] = defaultdict(set)
        for (a, b), st in self.tentative_identity_pairs.items():
            if st == "TENTATIVE_MORPH":
                adj[a].add(b)
                adj[b].add(a)
        return adj

    @staticmethod
    def morph_decomposition(name_a: str, name_b: str, suffixes: frozenset[str] | set[str]) -> tuple[str, str, str] | None:
        """`(stem, ending_a, ending_b)` when the two names differ only by productive endings (`stem + ending`, an
        ending possibly empty, stem >= 2 characters, case folded); otherwise None. Pure data-driven: the endings are
        the unsupervised paradigm table, no ending is written by hand."""
        a, b = name_a.strip().casefold(), name_b.strip().casefold()
        if not a or not b or a == b:
            return None
        for ea in [e for e in suffixes if e and a.endswith(e)] + [""]:
            stem = a[: len(a) - len(ea)]
            if len(stem) < 2 or not b.startswith(stem):
                continue
            eb = b[len(stem):]
            if eb != ea and (eb == "" or eb in suffixes):
                return stem, ea, eb
        return None

    def refresh_morph_hypotheses(
        self,
        registry: ConceptRegistry | None,
        *,
        extra_cids: Iterable[int | None] = (),
    ) -> dict[str, int]:
        """Morphological meta-cognition (2026-12-05): two remembered concepts whose names differ only by productive
        endings are PROBABLY the same word in two inflected forms -> `TENTATIVE_MORPH` (never merged outright).
        The hypothesis is rejected (`DIFFERENT`) as soon as grounded knowledge contradicts it: an explicit `is_a`
        between the two (a parent and its child are different things), or non-hearsay knowledge claims with opposite
        polarity."""
        out = {"raised": 0, "rejected": 0}
        if registry is None or not self.morph_suffixes:
            return out
        cids: set[int] = set(self.entity_elements.keys())
        for ecid in extra_cids:
            if ecid is not None:
                cids.add(int(ecid))
        for child, parents in self.is_a.items():
            cids.add(child)
            cids.update(parents)
        for recs in self.relations.values():
            for rec in recs:
                if not rec.superseded and rec.target_entity_id is not None:
                    cids.add(rec.target_entity_id)
        names = {c: (registry.concept_name(c) or "").strip().casefold() for c in cids}
        buckets: dict[str, set[int]] = defaultdict(set)
        for c, n in names.items():
            if len(n) < 2:
                continue
            for e in [x for x in self.morph_suffixes if x and n.endswith(x)] + [""]:
                stem = n[: len(n) - len(e)]
                if len(stem) >= 2:
                    buckets[stem].add(c)
        pairs: set[tuple[int, int]] = set()
        for members in buckets.values():
            ms = sorted(members)
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    if names[ms[i]] != names[ms[j]] and self.morph_decomposition(names[ms[i]], names[ms[j]], self.morph_suffixes):
                        pairs.add((ms[i], ms[j]))
        for pk in sorted(pairs):
            st = self.tentative_identity_pairs.get(pk)
            if st in ("SAME", "DIFFERENT", "TENTATIVE"):
                continue
            a, b = pk
            reason = ""
            if (
                b in self.is_a.get(a, set())
                or a in self.is_a.get(b, set())
                or self.relation_state(a, REL_IS_A, b)[0] != 0
                or self.relation_state(b, REL_IS_A, a)[0] != 0
            ):
                reason = "explicit_is_a"
            else:
                for el in set(self.entity_elements.get(a, ())) & set(self.entity_elements.get(b, ())):
                    if el == REL_IS_A:
                        continue
                    pa = {
                        c.polarity for c in self.claims.get((a, el), ())
                        if not c.superseded and c.polarity != 0
                        and c.source_frame != "hearsay_or_draft"
                        and (c.memory_layer == LAYER_KNOWLEDGE or c.doc_id != "chat")
                    }
                    pb = {
                        c.polarity for c in self.claims.get((b, el), ())
                        if not c.superseded and c.polarity != 0
                        and c.source_frame != "hearsay_or_draft"
                        and (c.memory_layer == LAYER_KNOWLEDGE or c.doc_id != "chat")
                    }
                    if any(-x in pb for x in pa):
                        reason = "contradictory_property"
                        break
            if reason:
                if st == "TENTATIVE_MORPH" or st is None:
                    self.tentative_identity_pairs[pk] = "DIFFERENT"
                    out["rejected"] += 1
                    self.morph_log.append({"pair": [names[a], names[b]], "status": "DIFFERENT", "reason": reason})
            elif st is None:
                self.tentative_identity_pairs[pk] = "TENTATIVE_MORPH"
                out["raised"] += 1
                self.morph_log.append({"pair": [names[a], names[b]], "status": "TENTATIVE_MORPH",
                                       "decomposition": list(self.morph_decomposition(names[a], names[b], self.morph_suffixes) or ())})
        return out

    def derive_inherited(
        self,
        entity_id: int,
        element_id: int,
        max_depth: int = 3,
        *,
        registry: ConceptRegistry | None = None,
        target_entity_id: int | None = None,
        content_match: bool = True,
    ) -> tuple[int, list[ClaimRecord]]:
        """BFS inheritance across `is_a` ancestors (`ころろ -> くじら -> うみにいる`).

        `content_match=False` disables the provisional token-overlap comparison of predicate contents at each
        ancestor (used when a learned 1-to-1 atomic matcher judges contents instead, see `memory_atoms`).
        """
        target_cid = target_entity_id
        if target_cid is None and element_id != REL_IS_A and registry is not None:
            cand_surf = (registry.element_surface(element_id) or "").strip().lower()
            cand_name = (registry.element_name(element_id) or "").strip().lower()
            target_cid = registry.surface_to_concept.get(cand_surf) or registry.surface_to_concept.get(cand_name)

        def _concept_toks(cid: int) -> list[str]:
            return self._concept_tokens(cid, registry)

        q_el_toks: list[str] = []
        cand_surf_low = ""
        if target_entity_id is None and element_id != REL_IS_A and registry is not None:
            cand_surf_low = (registry.element_surface(element_id) or registry.element_name(element_id) or "").strip().lower()
            # Every query unit must be accounted for: dropping short units (digits, 1-char stems) lets
            # a partial overlap (`呼吸` / `hearts`) masquerade as inheritance and hides the specifier.
            q_el_toks = [t for t in (registry.element_tokens.get(element_id) or ()) if t]
            if not q_el_toks and len(cand_surf_low) >= 2:
                q_el_toks = [cand_surf_low]

        for cur, depth, chain in self._ancestor_walk(entity_id, registry, max_depth):
            if cur != entity_id:
                if target_cid is not None and cur == target_cid:
                    return 1, chain
                if target_entity_id is None and element_id != REL_IS_A and registry is not None:
                    cur_toks_t = [t for t in _concept_toks(cur) if t]
                    cur_nm_low = (registry.concept_name(cur) or "").strip().lower()
                    tok_hit = bool(q_el_toks and cur_toks_t and all(any(self._token_match_pair(qt, ct) for ct in cur_toks_t) for qt in q_el_toks))
                    surf_hit = False
                    if len(cand_surf_low) >= 2 and cur_nm_low:
                        if " " in cur_nm_low:
                            if " " not in cand_surf_low:
                                surf_hit = any(self._token_match_pair(cand_surf_low, w) for w in cur_nm_low.split())
                            else:
                                surf_hit = cand_surf_low in cur_nm_low
                        else:
                            surf_hit = cand_surf_low in cur_nm_low
                    if tok_hit or surf_hit:
                        return 1, chain
                pol, ev = self.belief_state(cur, element_id)
                if pol != 0:
                    return pol, chain + ev
                if content_match and registry is not None and element_id != REL_IS_A:
                    matches = self.match_content_claims(
                        cur, element_id, registry, target_entity_id=target_entity_id
                    )
                    for old_c, shared, q_diff, c_diff in matches:
                        q_nums = {
                            unicodedata.numeric(ch)
                            for t in q_diff for ch in t
                            if unicodedata.numeric(ch, None) is not None
                        }
                        c_nums = {
                            unicodedata.numeric(ch)
                            for t in c_diff for ch in t
                            if unicodedata.numeric(ch, None) is not None
                        }
                        if q_nums and c_nums and q_nums.isdisjoint(c_nums):
                            continue
                        if (not q_diff) or (len(shared) >= 2 and len(q_diff) <= 2):
                            return old_c.polarity, chain + [old_c]
        return 0, []

    def memory_atoms(
        self, *, include_inherited: bool, max_depth: int = 3, registry: ConceptRegistry | None = None,
        eligible: Callable[[MemoryAtom], bool] | None = None,
    ) -> list[MemoryAtom]:
        """All active property atoms: each claim seen from its own subject, plus (optionally) from every
        `is_a` descendant within `max_depth` (inheritance is enumerated here, by ProtoMind, never by the matcher)."""
        direct: list[MemoryAtom] = []
        by_subject: dict[int, list[ClaimRecord]] = defaultdict(list)
        for (cid, el), recs in self.claims.items():
            if el == REL_IS_A:
                continue
            for c in recs:
                if c.superseded or c.polarity == 0:
                    continue
                a = MemoryAtom(subject_id=cid, claim=c)
                by_subject[cid].append(c)
                if eligible is None or eligible(a):
                    direct.append(a)
        if not include_inherited:
            return direct
        inherited: list[MemoryAtom] = []
        morph_keys = set(self._morph_partners().keys())
        for child in sorted(set(self.is_a.keys()) | morph_keys):
            for anc, depth, chain in self._ancestor_walk(child, registry, max_depth):
                if anc == child or any(link.superseded for link in chain):
                    continue
                for c in by_subject.get(anc, ()):
                    a = MemoryAtom(subject_id=child, claim=c, depth=depth, chain=list(chain))
                    if eligible is None or eligible(a):
                        inherited.append(a)

        def proposition(a: MemoryAtom) -> tuple[int, int, int | None]:
            return a.subject_id, a.claim.element_id, a.claim.target_entity_id

        atoms = direct + inherited
        negative_depth: dict[tuple[int, int, int | None], int] = {}
        for a in atoms:
            if a.claim.polarity < 0:
                key = proposition(a)
                negative_depth[key] = min(a.depth, negative_depth.get(key, a.depth))
        # A nearer denial blocks this detailed fact even if it cannot decide a coarser question.
        return [a for a in atoms if a.claim.polarity < 0 or negative_depth.get(proposition(a), a.depth) >= a.depth]

    def lookup_wh(self, entity_id: int, element_id: int, max_depth: int = 3) -> tuple[int | None, list[ClaimRecord], bool]:
        """Look up target entity for relational WH queries directly or through `is_a` inheritance."""
        direct = [c for c in self.relations.get((entity_id, element_id), [])
                  if not c.superseded and c.target_entity_id is not None and c.polarity > 0]
        if direct:
            return direct[-1].target_entity_id, [direct[-1]], False
        visited = {entity_id}
        q: deque[tuple[int, int, list[ClaimRecord]]] = deque([(entity_id, 0, [])])
        while q:
            cur, depth, chain = q.popleft()
            if cur != entity_id:
                rels = [c for c in self.relations.get((cur, element_id), [])
                        if not c.superseded and c.target_entity_id is not None and c.polarity > 0]
                if rels:
                    return rels[-1].target_entity_id, chain + [rels[-1]], True
            if depth >= max_depth:
                continue
            for parent in sorted(self.is_a.get(cur, ())):
                if parent not in visited:
                    visited.add(parent)
                    link = self.is_a_claims.get((cur, parent))
                    q.append((parent, depth + 1, chain + ([link] if link is not None else [])))
        return None, [], False

    def best_eig_inquiry(self, candidate_entities: Iterable[int], exclude_element: int | None = None) -> int | None:
        """Select the element maximizing exact Shannon EIG over candidate concepts' 3-state profiles."""
        cands = list(dict.fromkeys(candidate_entities))[-32:]
        n = len(cands)
        if n < 2 or not self.lattice.elements:
            return None
        cand_els: set[int] = set()
        for cid in cands:
            for eid in self.entity_elements.get(cid, ()):
                if eid >= 0 and eid != exclude_element:
                    cand_els.add(eid)
        if not cand_els:
            return None
        prior_h = math.log(n)
        best_eid: int | None = None
        best_eig = 0.0
        for eid in sorted(cand_els)[:48]:
            el_key = self._el_key(eid)
            bins = {-1: 0, 0: 0, 1: 0}
            for cid in cands:
                bins[self.lattice.state(self._cid_key(cid), el_key)] += 1
            # Must distinguish at least one confirmed +1 or -1 state across candidates
            if (bins[1] + bins[-1]) == 0 or max(bins.values()) == n:
                continue
            cond_h = sum((cnt / n) * math.log(cnt) for cnt in bins.values() if cnt > 0)
            eig = prior_h - cond_h
            # Prefer elements separating +1 vs -1 directly when tied
            bonus = 1e-3 if (bins[1] > 0 and bins[-1] > 0) else 0.0
            if eig + bonus > best_eig:
                best_eig = eig + bonus
                best_eid = eid
        return best_eid

    def candidate_concepts_for_element(self, element_id: int) -> list[int]:
        """Return concept IDs that share any evidence on `element_id` or related blocks."""
        out: set[int] = set()
        for (eid_c, el), recs in self.claims.items():
            if any(not c.superseded for c in recs):
                if el == element_id or el in self.entity_elements.get(eid_c, ()):
                    out.add(eid_c)
        return sorted(out)

    def detect_identity_ambiguity(self, cid: int) -> int | None:
        """Detect if another concept has an identical non-empty 3-state lattice vector (TENTATIVE alias)."""
        vec = self.lattice.concept_block_vector(self._cid_key(cid))
        if not vec:
            return None
        for other_key in self.lattice.concept_order:
            if not other_key.startswith("c"):
                continue
            try:
                other_id = int(other_key[1:])
            except ValueError:
                continue
            if other_id == cid:
                continue
            pk = (min(cid, other_id), max(cid, other_id))
            ovec = self.lattice.concept_block_vector(other_key)
            if ovec and any(b in ovec and vec[b] == -ovec[b] for b in vec):
                if self.tentative_identity_pairs.get(pk) in ("TENTATIVE", "TENTATIVE_MORPH"):
                    self.tentative_identity_pairs[pk] = "DIFFERENT"
                continue
            if self.tentative_identity_pairs.get(pk) in ("SAME", "DIFFERENT", "TENTATIVE_MORPH"):
                continue
            if ovec and vec == ovec:
                self.tentative_identity_pairs[pk] = "TENTATIVE"
                return other_id
        return None

    def record_unknown_query(self, entity_id: int | None, element_id: int | None) -> None:
        pair = (entity_id, element_id)
        if pair in self.recent_unknown_queries:
            self.recent_unknown_queries.remove(pair)
        self.recent_unknown_queries.append(pair)
        if len(self.recent_unknown_queries) > 32:
            self.recent_unknown_queries = self.recent_unknown_queries[-32:]

    def induce_rules(self, **kwargs) -> list[InducedRule]:
        """Discover explicit variable rules by MDL compression over active LTM chains."""
        promoted = MDLRuleInducer.induce_from_ltm(self, **kwargs)
        for r in promoted:
            self.induced_rules[r.rule_id] = r
        return promoted

    def add_meta_constraint(self, constraint: MetaConstraint) -> None:
        """Register or update a declarative meta-verification rule applied to WorkingDesk traces."""
        self.meta_constraints[constraint.constraint_id] = constraint

    def derive_by_induced_rules(self, entity_id: int, element_id: int, max_depth: int = 3) -> tuple[int, list[ClaimRecord], InducedRule | None]:
        if not self.induced_rules:
            return 0, [], None
        return MDLRuleInducer.derive_property(
            self, entity_id, element_id, list(self.induced_rules.values()), max_depth=max_depth
        )

    def derive_relation_by_induced_rules(
        self, entity_id: int, rel_id: int, target_entity_id: int, max_depth: int = 3
    ) -> tuple[int, list[ClaimRecord], InducedRule | None]:
        if not self.induced_rules:
            return 0, [], None
        return MDLRuleInducer.derive_relation(
            self, entity_id, rel_id, target_entity_id, list(self.induced_rules.values()), max_depth=max_depth
        )

    def to_dict(self) -> dict:
        all_claims = [c.to_dict() for lst in self.claims.values() for c in lst]
        return {
            "claims": all_claims,
            "tentative_identity_pairs": {f"{a},{b}": st for (a, b), st in self.tentative_identity_pairs.items()},
            "identity_links": {f"{a},{b}": float(v) for (a, b), v in self.identity_links.items()},
            "recent_unknown_queries": [[a, b] for a, b in self.recent_unknown_queries],
            "lattice": self.lattice.export_state(),
            "induced_rules": [r.to_dict() for r in self.induced_rules.values()],
            "meta_constraints": [c.to_dict() for c in self.meta_constraints.values()],
            "causal_edges": self.causal_graph.to_list(),
            "explicit_uncertain_entities": sorted(self.explicit_uncertain_entities),
            "chat_introduced_is_a_entities": sorted(self.chat_introduced_is_a_entities),
            "episode_conditions": [list(o) for o in self.episode_conditions],
        }

    @classmethod
    def from_dict(cls, d: dict) -> LongTermMemory:
        ltm = cls()
        for raw in d.get("claims", []):
            rec = ClaimRecord.from_dict(raw)
            if rec.superseded:
                ltm.claims[(rec.entity_id, rec.element_id)].append(rec)
            else:
                ltm.add_verified_claim(rec)
        for k, st in d.get("tentative_identity_pairs", {}).items():
            a_s, b_s = k.split(",", 1)
            ltm.tentative_identity_pairs[(int(a_s), int(b_s))] = str(st)
        for k, v in d.get("identity_links", {}).items():
            a_s, b_s = k.split(",", 1)
            ltm.identity_links[(int(a_s), int(b_s))] = float(v)
        ltm.recent_unknown_queries = [(a, b) for a, b in d.get("recent_unknown_queries", [])]
        if "lattice" in d:
            ltm.lattice = PartitionLattice.from_state(d["lattice"], config=ltm.lattice.cfg)
        for raw_r in d.get("induced_rules", []):
            ir = InducedRule.from_dict(raw_r)
            ltm.induced_rules[ir.rule_id] = ir
        for raw_c in d.get("meta_constraints", []):
            mc = MetaConstraint.from_dict(raw_c)
            ltm.meta_constraints[mc.constraint_id] = mc
        if "causal_edges" in d:
            ltm.causal_graph = CausalConceptGraph.from_list(d["causal_edges"])
        ltm.explicit_uncertain_entities = {int(x) for x in d.get("explicit_uncertain_entities", [])}
        if "chat_introduced_is_a_entities" in d:
            ltm.chat_introduced_is_a_entities = {int(x) for x in d.get("chat_introduced_is_a_entities", [])}
        ltm.episode_conditions = [
            (str(o[0]), str(o[1]), int(o[2])) + ((str(o[3]),) if len(o) > 3 else ())
            for o in d.get("episode_conditions", [])
        ]
        return ltm


class KnowledgeEngine:
    """Dialogue & silent-reading reasoning engine using verification gates, 3-way metacognition, and EIG."""

    def __init__(self, *, enable_innate_inheritance: bool = True) -> None:
        self.enable_innate_inheritance = enable_innate_inheritance
        # Learned 1-to-1 atomic proposition matcher (`relate_many(atoms, clause) -> [(relation, prob)]`).
        # When set, it is the only judge of "does this remembered content settle this clause" for
        # yes/no questions, inheritance contents and assertion conflicts. When None, the provisional
        # token-overlap heuristics (`match_content_claims` & co.) are used instead; they are kept only for
        # LM-less runs and are to be removed once every runtime path carries a trained matcher.
        self.atomic_matcher: Any = None
        self.metacog: Any = None
        self.last_sensor_packet: EpistemicSensorPacket | None = None
        self._last_obs_win_claim: ClaimRecord | None = None
        self._last_obs_sel_atom: MemoryAtom | None = None
        self._last_obs_sel_rel: int = -1
        self._last_obs_sel_prob: float = 0.0
        self._last_obs_sel_probs: list | None = None
        self._atom_prob_rows: dict[int, list] = {}
        # (asked concept, concept whose memory was read as the same thing, identity score) of the last selection
        self._last_identity_hyp: tuple[int, int, float] | None = None
        self._last_atomic_diag: dict[str, Any] = {
            "candidate_atom_count": 0,
            "min_unrelated_prob": 0.0,
            "best_prob": 0.0,
        }

    @staticmethod
    def _atom_predicate_surface(claim: ClaimRecord, registry: ConceptRegistry) -> str:
        el_s = (registry.element_surface(claim.element_id) or registry.element_name(claim.element_id) or "").strip()
        if claim.target_entity_id is not None:
            tgt = (registry.concept_name(claim.target_entity_id) or "").strip()
            if tgt and tgt != "?":
                return f"{el_s} {tgt}".strip()
        return el_s

    @classmethod
    def _claim_evidence_surface(
        cls,
        claim: ClaimRecord | None,
        registry: ConceptRegistry | None,
        fallback_surf: str = "",
    ) -> str:
        if claim is None:
            return fallback_surf
        return (claim.raw_text or "").strip() or fallback_surf

    @staticmethod
    def _same_condition_scope(old_c: ClaimRecord, prop: Proposition) -> bool:
        oc = (old_c.condition_text or "").strip().lower()
        pc = (prop.condition_text or "").strip().lower()
        return (bool(oc) == bool(pc)) and (oc == pc)

    def _eval_claim_condition(
        self,
        claim: ClaimRecord,
        prop: Proposition,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
    ) -> tuple[int, float]:
        """Evaluate `claim`'s condition against query conditions, explicit episode observations, and active chat assertions."""
        cond_txt = (claim.condition_text or "").strip()
        if not cond_txt:
            return 0, 0.0
        explicit_cs = (claim.condition_subject or "").strip()
        fallback_subj = (registry.concept_name(claim.entity_id) if registry is not None else "").strip()
        if fallback_subj == "?":
            fallback_subj = ""
        query_subj = (registry.concept_name(prop.entity_id) if registry is not None else "").strip()
        if query_subj == "?":
            query_subj = ""
        if (prop.condition_text or "").strip():
            q_cs = (prop.condition_subject or "").strip()
            q_pol, q_conf = self._eval_condition_state(
                explicit_cs,
                cond_txt,
                [(q_cs, prop.condition_text.strip(), 1)],
                fallback_subj=fallback_subj,
                query_subj=query_subj,
                ltm=ltm,
                registry=registry,
            )
            if q_pol != 0:
                return q_pol, q_conf
        if ltm.episode_conditions:
            ep_pol, ep_conf = self._eval_condition_state(
                explicit_cs,
                cond_txt,
                ltm.episode_conditions,
                fallback_subj=fallback_subj,
                query_subj=query_subj,
                ltm=ltm,
                registry=registry,
            )
            if ep_pol != 0:
                return ep_pol, ep_conf
        if registry is not None:
            target_owner_fb = (query_subj or fallback_subj).strip()
            chat_recs: list[ClaimRecord] = []
            for (ek, lk), recs in ltm.claims.items():
                if lk == REL_IS_A:
                    continue
                if (ek, lk) == (claim.entity_id, claim.element_id):
                    continue
                if prop.entity_id is not None and prop.element_id is not None and (ek, lk) == (prop.entity_id, prop.element_id):
                    continue
                obs_subj_k = (registry.concept_name(ek) or "").strip()
                if obs_subj_k == "?":
                    obs_subj_k = ""
                if not obs_subj_k:
                    continue
                if explicit_cs:
                    subj_compat = self._cond_subjects_compatible(explicit_cs, obs_subj_k, ltm, registry) or (
                        bool(target_owner_fb)
                        and self._is_same_or_ancestor(target_owner_fb, obs_subj_k, ltm, registry)
                        and self._cond_subjects_compatible(explicit_cs, target_owner_fb, ltm, registry)
                    )
                    if not subj_compat:
                        continue
                elif target_owner_fb and not self._is_same_or_ancestor(target_owner_fb, obs_subj_k, ltm, registry):
                    continue
                for c in recs:
                    if c.superseded or c.doc_id != "chat" or c.source_frame == "hearsay_or_draft" or c.polarity == 0:
                        continue
                    if (c.condition_text or "").strip():
                        continue
                    if prop.utterance_id > 0 and c.utterance_id == prop.utterance_id:
                        if c.sent_idx < 0 or prop.sent_idx < 0 or c.sent_idx >= prop.sent_idx:
                            continue
                    chat_recs.append(c)
            if chat_recs:
                chat_recs.sort(key=lambda c: (c.turn_id, c.sent_idx))
                chat_obs: list[tuple[str, str, int]] = []
                for c in chat_recs:
                    obs_subj = (registry.concept_name(c.entity_id) or "").strip()
                    if obs_subj == "?":
                        obs_subj = ""
                    obs_txt = self._atom_predicate_surface(c, registry)
                    if obs_txt:
                        chat_obs.append((obs_subj, obs_txt, c.polarity, (c.raw_text or "").strip()))
                if chat_obs:
                    return self._eval_condition_state(
                        explicit_cs,
                        cond_txt,
                        chat_obs,
                        fallback_subj=fallback_subj,
                        query_subj=query_subj,
                        ltm=ltm,
                        registry=registry,
                    )
        return 0, 0.0

    def _select_claim_by_condition(
        self,
        claims: list[ClaimRecord],
        prop: Proposition,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
    ) -> ClaimRecord | None:
        if not claims:
            return None
        cond_claims = [c for c in claims if (c.condition_text or "").strip()]
        uncond_claims = [c for c in claims if not (c.condition_text or "").strip()]
        for c in reversed(cond_claims):
            pol, _ = self._eval_claim_condition(c, prop, ltm, registry)
            if pol > 0:
                return c
        if uncond_claims:
            return max(uncond_claims, key=lambda c: (0 if c.source_frame == "hearsay_or_draft" else 1, c.turn_id))
        return max(cond_claims, key=lambda c: (0 if c.source_frame == "hearsay_or_draft" else 1, c.turn_id))

    def _atomic_select(
        self,
        prop: Proposition,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        *,
        include_inherited: bool,
    ) -> tuple[int, MemoryAtom, int, float] | None:
        """Judge the clause against every remembered atom; return the settling verdict `(pol, atom, relation, prob)`.

        Precedence (ProtoMind, not the matcher): per subject, a direct claim beats an inherited one and a nearer
        ancestor beats a farther one (subtype exceptions); active conditions beat defaults; direct beats hearsay.
        """
        self._last_atomic_diag = {"candidate_atom_count": 0, "min_unrelated_prob": 0.0, "best_prob": 0.0}
        self._last_identity_hyp = None
        clause = (prop.context_text or prop.raw_text or "").strip()
        if self.atomic_matcher is None or registry is None or not clause:
            return None
        is_write_check = prop.speech_act in (ACT_ASSERT, ACT_REVISE)

        def eligible(a: MemoryAtom) -> bool:
            if prop.utterance_id > 0 and a.claim.utterance_id == prop.utterance_id:
                return False
            if self._is_cross_speaker_personality_diff(a.claim, prop):
                return False
            if is_write_check and not self._same_condition_scope(a.claim, prop):
                return False
            return True

        atoms = ltm.memory_atoms(include_inherited=include_inherited, registry=registry, eligible=eligible)
        if not atoms:
            return None
        pair_inputs = [
            ((registry.concept_name(a.subject_id) or "").strip(), self._atom_predicate_surface(a.claim, registry))
            for a in atoms
        ]
        rows_buf: list = []
        rels = _relate_with_polarities(
            self.atomic_matcher, pair_inputs, clause, [a.claim.polarity for a in atoms], rows_out=rows_buf
        )
        self._atom_prob_rows = {id(a): r for a, r in zip(atoms, rows_buf)}
        n_subj = sum(1 for a in atoms if prop.entity_id is not None and a.subject_id == prop.entity_id)
        subj_unr = [
            float(p)
            for a, (rel, p) in zip(atoms, rels)
            if int(rel) == MATCH_UNRELATED and (prop.entity_id is None or a.subject_id == prop.entity_id)
        ]
        min_unr = min(subj_unr) if (subj_unr and (prop.entity_id is None or n_subj > 0)) else 0.0
        max_match = max(
            (
                float(p)
                for a, (rel, p) in zip(atoms, rels)
                if int(rel) != MATCH_UNRELATED
                and (prop.entity_id is None or n_subj == 0 or a.subject_id == prop.entity_id)
            ),
            default=0.0,
        )
        self._last_atomic_diag = {
            "candidate_atom_count": n_subj if prop.entity_id is not None else len(atoms),
            "min_unrelated_prob": float(min_unr),
            "best_prob": float(max_match),
        }

        cond_cache: dict[tuple[int, int, str, str], int] = {}
        best_by_subject: dict[int, tuple[tuple[int, int, int, int, float], int, MemoryAtom, int, float]] = {}
        for a, (rel, p) in zip(atoms, rels):
            pol = atomic_verdict_polarity(int(rel), a.claim.polarity)
            if pol == 0:
                continue
            ct_s = (a.claim.condition_text or "").strip()
            if not ct_s:
                cond_tier = 0
            elif not is_write_check:
                ck = (a.claim.entity_id, a.claim.element_id, (a.claim.condition_subject or "").strip(), ct_s.lower())
                if ck not in cond_cache:
                    cond_cache[ck] = 1 if self._eval_claim_condition(a.claim, prop, ltm, registry)[0] > 0 else -1
                cond_tier = cond_cache[ck]
            else:
                cond_tier = 0
            prov_rank = 0 if a.claim.source_frame == "hearsay_or_draft" else 1
            self_rank = 1 if (not a.chain and a.claim.entity_id == a.subject_id) else 0
            rank = (prov_rank, self_rank, -a.depth, cond_tier, float(p))
            cur = best_by_subject.get(a.subject_id)
            if cur is None or rank > cur[0]:
                best_by_subject[a.subject_id] = (rank, pol, a, int(rel), float(p))
        if prop.entity_id is not None and not is_write_check:
            m_adj = ltm._morph_partners()
            if not ((prop.entity_id in ltm.is_a) or (prop.entity_id in ltm.entity_elements) or (prop.entity_id in m_adj)):
                hyp = self._identity_hypothesis_select(prop, clause, atoms, ltm, registry)
                if hyp is not None:
                    return hyp
        if not best_by_subject:
            return None
        if prop.entity_id is not None:
            morph_adj = ltm._morph_partners()
            in_ltm_or_morph = (
                (prop.entity_id in ltm.is_a)
                or (prop.entity_id in ltm.entity_elements)
                or (prop.entity_id in morph_adj)
            )
            if prop.entity_id in best_by_subject:
                if in_ltm_or_morph:
                    _, pol, atom, rel, p = best_by_subject[prop.entity_id]
                    return pol, atom, rel, p
            elif in_ltm_or_morph or is_write_check:
                return None
        _, pol, atom, rel, p = max(best_by_subject.values(), key=lambda v: (v[0][0], v[0][1], v[4]))
        return pol, atom, rel, p

    def _identity_hypothesis_select(
        self,
        prop: Proposition,
        clause: str,
        atoms: list[MemoryAtom],
        ltm: LongTermMemory,
        registry: ConceptRegistry,
    ) -> tuple[int, MemoryAtom, int, float] | None:
        """(A)-2: a concept with no memory of its own may be another remembered concept under a new description.

        Identity is a continuous score from the matcher itself: how strongly "<asked concept> <their predicate>" restates
        a remembered atom of the other concept (1 - P(UNR)). Only when that identity reaches the matcher's own
        confidence level is the clause re-read with the other concept as its subject, and the verdict must reach it too.
        Nothing is merged; the score is kept in `ltm.identity_links` and the answer is DERIVED, never KNOWN.
        """
        asked_name = (registry.concept_name(prop.entity_id) or "").strip() if prop.entity_id is not None else ""
        if not asked_name or asked_name == "?" or asked_name not in clause:
            return None
        tau = float(getattr(self.atomic_matcher, "min_confidence", 0.0))
        by_subj: dict[int, list[MemoryAtom]] = {}
        for a in atoms:
            if a.subject_id != prop.entity_id and not a.chain:
                by_subj.setdefault(int(a.subject_id), []).append(a)
        best: tuple[float, int] | None = None
        for sid, s_atoms in by_subj.items():
            s_name = (registry.concept_name(sid) or "").strip()
            if not s_name or s_name == "?":
                continue
            ident = 0.0
            for a in s_atoms:
                pred = self._atom_predicate_surface(a.claim, registry)
                if not pred:
                    continue
                id_clause = f"{asked_name} {pred}"
                if hasattr(self.atomic_matcher, "relate_many_probs"):
                    probs = self.atomic_matcher.relate_many_probs([(s_name, pred)], id_clause)
                    if probs:
                        ident = max(ident, 1.0 - float(probs[0][MATCH_UNRELATED]))
                else:
                    rr = _relate_with_polarities(self.atomic_matcher, [(s_name, pred)], id_clause, [a.claim.polarity])
                    if rr:
                        r_id, p_id = rr[0]
                        ident = max(ident, float(p_id) if int(r_id) != MATCH_UNRELATED else 1.0 - float(p_id))
            pk = (min(int(prop.entity_id), sid), max(int(prop.entity_id), sid))
            ltm.identity_links[pk] = max(float(ltm.identity_links.get(pk, 0.0)), ident)
            if best is None or ident > best[0]:
                best = (ident, sid)
        if best is None or best[0] < tau:
            return None
        ident, sid = best
        s_name = (registry.concept_name(sid) or "").strip()
        s_atoms = by_subj[sid]
        hyp_clause = clause.replace(asked_name, s_name, 1)
        pairs = [(s_name, self._atom_predicate_surface(a.claim, registry)) for a in s_atoms]
        rows: list = []
        rels = _relate_with_polarities(self.atomic_matcher, pairs, hyp_clause, [a.claim.polarity for a in s_atoms], rows_out=rows)
        cands = []
        for a, (rel, p), row in zip(s_atoms, rels, rows):
            pol = atomic_verdict_polarity(int(rel), a.claim.polarity)
            if pol != 0 and float(p) >= tau:
                prov_rank = 0 if a.claim.source_frame == "hearsay_or_draft" else 1
                cands.append(((prov_rank, float(p)), pol, a, int(rel), float(p), row))
        if not cands:
            return None
        _, pol, atom, rel, p, row = max(cands, key=lambda v: v[0])
        self._atom_prob_rows[id(atom)] = row
        self._last_identity_hyp = (int(prop.entity_id), sid, float(ident))
        return pol, atom, rel, p

    @staticmethod
    def _can_supersede(existing: ClaimRecord, incoming: Proposition, *, depth: int = 0) -> bool:
        """Provenance gate (Principle 4): hearsay/draft can be superseded by ground-truth correction;
        same-speaker corrections can supersede own prior depth-0 assertions; direct knowledge resists hearsay/pushback."""
        if depth != 0 or existing.entity_id != incoming.entity_id:
            return False
        if existing.source_frame == "hearsay_or_draft":
            return incoming.source_frame in ("direct", "correction")
        if incoming.source_frame == "correction" and existing.speaker_id == incoming.speaker_id:
            return existing.memory_layer != LAYER_KNOWLEDGE
        return False

    @staticmethod
    def _find_cond_cid(nm: str, registry: ConceptRegistry) -> int | None:
        cid = registry.surface_to_concept.get(nm)
        if cid is None:
            cid = registry.surface_to_concept.get(nm.casefold())
        if cid is None:
            nf = nm.casefold()
            for k, v in registry.surface_to_concept.items():
                if k.casefold() == nf:
                    return v
        return cid

    @classmethod
    def _cond_subjects_compatible(
        cls,
        cs: str,
        os_clean: str,
        ltm: LongTermMemory | None,
        registry: ConceptRegistry | None,
    ) -> bool:
        if cs.casefold() == os_clean.casefold():
            return True
        if ltm is None or registry is None:
            return False
        cid_c = cls._find_cond_cid(cs, registry)
        cid_o = cls._find_cond_cid(os_clean, registry)
        if cid_c is None or cid_o is None:
            return False
        if cid_c == cid_o:
            return True
        anc_o = {a for a, _, _ in ltm._ancestor_walk(cid_o, registry, 3)}
        if cid_c in anc_o:
            return True
        anc_c = {a for a, _, _ in ltm._ancestor_walk(cid_c, registry, 3)}
        return cid_o in anc_c

    @classmethod
    def _is_same_or_ancestor(
        cls,
        target_subj: str,
        cand_subj: str,
        ltm: LongTermMemory | None,
        registry: ConceptRegistry | None,
    ) -> bool:
        """True iff `cand_subj` is `target_subj` itself or an ancestor category of `target_subj`."""
        if target_subj.casefold() == cand_subj.casefold():
            return True
        if ltm is None or registry is None:
            return False
        cid_t = cls._find_cond_cid(target_subj, registry)
        cid_c = cls._find_cond_cid(cand_subj, registry)
        if cid_t is None or cid_c is None:
            return False
        if cid_t == cid_c:
            return True
        return cid_c in {a for a, _, _ in ltm._ancestor_walk(cid_t, registry, 3)}

    def _eval_condition_state(
        self,
        cond_subj: str,
        cond_txt: str,
        obs_list: Sequence[tuple],
        *,
        fallback_subj: str = "",
        query_subj: str = "",
        ltm: LongTermMemory | None = None,
        registry: ConceptRegistry | None = None,
    ) -> tuple[int, float]:
        """Evaluate whether `cond_txt` holds (+1), fails (-1), or is unobserved (0) given newest settling observation.

        Each observation is shown to the matcher in two views and the more settled verdict wins:
        the reassembled atom (`subject predicate` with the observation's polarity; participant identity
        by the concept-graph subject check) and the utterance clause it was read from (polarity stays inside
        the clause; participant identity is judged by the matcher in context).
        """
        tgt_l = cond_txt.strip().lower()
        if not tgt_l or not obs_list:
            return 0, 0.0
        explicit_cs = (cond_subj or "").strip()
        fb_cs = (fallback_subj or "").strip()
        target_owner = (query_subj or "").strip() or fb_cs
        if explicit_cs:
            cand_pairs = [(explicit_cs, cond_txt)]
        else:
            cand_pairs = [("", cond_txt)]
            if fb_cs:
                cand_pairs.append((fb_cs, cond_txt))
        for obs in reversed(list(obs_list)):
            obs_subj, obs_t, obs_p = obs[0], obs[1], obs[2]
            obs_raw = (obs[3] if len(obs) > 3 else "") or ""
            os_clean = (obs_subj or "").strip()
            op_clean = (obs_t or "").strip()
            raw_clean = obs_raw.strip()
            if not op_clean and not raw_clean:
                continue
            obs_clause = f"{os_clean} {op_clean}".strip() if os_clean else op_clean
            atom_ok = bool(op_clean)
            if atom_ok and explicit_cs and os_clean:
                atom_ok = self._cond_subjects_compatible(explicit_cs, os_clean, ltm, registry) or (
                    bool(target_owner)
                    and self._is_same_or_ancestor(target_owner, os_clean, ltm, registry)
                    and self._cond_subjects_compatible(explicit_cs, target_owner, ltm, registry)
                )
            if atom_ok and (op_clean.lower() == tgt_l or obs_clause.lower() == tgt_l):
                return (1 if obs_p >= 0 else -1), 1.0
            if self.atomic_matcher is None:
                continue
            best_pol = 0
            best_conf = 0.0
            views: list[tuple[str, int]] = []
            if atom_ok:
                views.append((obs_clause, 1 if obs_p >= 0 else -1))
            if raw_clean and raw_clean != obs_clause:
                views.append((raw_clean, 1))
            for clause_v, pol_v in views:
                rels = _relate_with_polarities(self.atomic_matcher, cand_pairs, clause_v, [pol_v] * len(cand_pairs))
                for rel, p in rels:
                    pol = atomic_verdict_polarity(int(rel), pol_v)
                    if pol != 0 and float(p) > best_conf:
                        best_conf = float(p)
                        best_pol = pol
            if best_pol != 0:
                return best_pol, best_conf
        return 0, 0.0

    def _attach_claim_evidence(self, tb: ThoughtBox, claim: ClaimRecord | None, registry: ConceptRegistry | None) -> ThoughtBox:
        """Record which claim settled `tb` (surface slot, polarity, provenance); no answer-changing logic here."""
        if claim is None or tb.epistemic_state == STATE_UNKNOWN:
            return tb
        if not tb.evidence_text:
            tb.evidence_text = self._claim_evidence_surface(claim, registry)
        tb.evidence_polarity = claim.polarity
        tb.evidence_source_frame = claim.source_frame
        return tb

    def _finalize_epistemic_yn(
        self,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        resolved_el_surf: str,
        base_tb: ThoughtBox,
        *,
        controller: MetacognitiveController | None,
    ) -> ThoughtBox:
        """Route an ACT_ASK_YN answer through the learned epistemic stance gate (answer / abstain / ask).

        Polarity stays innate (matcher verdict x claim polarity); the gate only chooses the stance. Without a ready
        gate (LM-less / bare core) the condition state is read from the same sensor packet with exact comparisons.
        """
        use_atomic = self.atomic_matcher is not None and registry is not None and bool((prop.raw_text or "").strip())
        winning_claim = self._last_obs_win_claim
        sel_rel = self._last_obs_sel_rel
        sel_prob = self._last_obs_sel_prob
        packet = self.build_epistemic_sensor_packet(
            prop,
            desk,
            ltm,
            registry,
            resolved_el_surf,
            winning_tb=base_tb,
            winning_claim=winning_claim,
            sel_atom=self._last_obs_sel_atom,
            sel_rel=sel_rel,
            sel_prob=sel_prob,
            use_atomic=use_atomic,
        )
        self.last_sensor_packet = packet
        ctrl = controller if controller is not None else self.metacog
        if base_tb.speech_act != ACT_ASK_YN or base_tb.unknown_kind == "invalid_inference":
            return base_tb

        cond_pos = max(
            packet.c_subj_compat * (packet.c_eff_same + packet.c_eff_ent),
            packet.a_subj_compat * (packet.a_eff_same + packet.a_eff_ent),
        )
        cond_neg = max(
            packet.c_subj_compat * (packet.c_eff_neg + packet.c_eff_exc),
            packet.a_subj_compat * (packet.a_eff_neg + packet.a_eff_exc),
        )
        cond_unr = min(
            packet.c_unr if packet.c_subj_compat > 0.0 else 1.0,
            packet.a_unr if packet.a_subj_compat > 0.0 else 1.0,
        )
        has_cond = winning_claim is not None and packet.has_condition_rule > 0.5
        hearsay = winning_claim is not None and winning_claim.source_frame == "hearsay_or_draft"

        def _discount(conf: float) -> float:
            if not hearsay or conf <= 0.0:
                return float(conf)
            if ctrl is not None:
                return float(ctrl.apply_hearsay_discount(conf, True))
            return float(conf) * math.exp(-math.log1p(math.exp(0.5)))

        def _unknown(kind: str, **kw: Any) -> ThoughtBox:
            return ThoughtBox(
                speech_act=ACT_ASK_YN,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=kw.pop("entity_id", prop.entity_id),
                element_id=prop.element_id,
                polarity=0,
                confidence=0.0,
                unknown_kind=kind,
                raw_match_confidence=float(kw.pop("raw_match_confidence", sel_prob or base_tb.raw_match_confidence)),
                atomic_match_attempted=bool(use_atomic),
                surface_element=resolved_el_surf,
                **kw,
            )

        def _answer(pol: int, rule: str = "") -> ThoughtBox:
            assert winning_claim is not None
            return replace(
                base_tb,
                rule_id=(rule or base_tb.rule_id),
                epistemic_state=(
                    STATE_DERIVED
                    if (packet.depth_norm > 0.0 or has_cond or base_tb.epistemic_state == STATE_DERIVED)
                    else STATE_KNOWN
                ),
                meta_class=META_SOLVABLE,
                polarity=pol,
                confidence=_discount(float(base_tb.confidence)),
                unknown_kind="",
                inquiry_text="",
                inquiry_entity_id=None,
                evidence_text=(
                    winning_claim.raw_text if has_cond else self._claim_evidence_surface(winning_claim, registry, resolved_el_surf)
                ),
                evidence_polarity=winning_claim.polarity,
                evidence_source_frame=winning_claim.source_frame,
            )

        def _innate_pol() -> int:
            pol = int(base_tb.polarity)
            if pol == 0:
                yes_mass = packet.pos_same + packet.pos_ent + packet.neg_neg_rel
                no_mass = packet.pos_neg_rel + packet.pos_exc_rel + packet.neg_same
                pol = 1 if yes_mass >= no_mass else -1
            if has_cond and packet.condition_exclusive > 0.5 and sel_rel != MATCH_EXCLUSIVE and cond_neg > cond_pos:
                pol = -pol
            return pol

        def _cond_rule(pol: int) -> str:
            if not has_cond:
                return ""
            if pol != int(base_tb.polarity) and int(base_tb.polarity) != 0:
                return "exclusive_condition_falsified"
            if packet.condition_exclusive > 0.5 and cond_neg > cond_pos and sel_rel != MATCH_EXCLUSIVE:
                return "exclusive_condition_falsified"
            return "conditional_satisfied" if cond_pos > cond_neg else ""

        gate_ready = ctrl is not None and bool(getattr(ctrl, "epistemic_gate_ready", False))
        if gate_ready:
            act, _ = ctrl.decide_epistemic_action(packet)
            if winning_claim is None:
                # Answers not grounded in a claim (relation conflict, content match) are left as they are;
                # only an unresolved-subtype inquiry may still interrupt an unanswered question.
                if act == EPISTEMIC_ACT_ASK_SUBTYPE and packet.top_subtype_id is not None and base_tb.epistemic_state == STATE_UNKNOWN:
                    act_final = act
                else:
                    return base_tb
            else:
                act_final = act
            if act_final == EPISTEMIC_ACT_ANSWER:
                pol_ans = _innate_pol()
                return _answer(pol_ans, _cond_rule(pol_ans))
            if act_final == EPISTEMIC_ACT_ASK_SUBTYPE and packet.top_subtype_id is not None:
                return _unknown(
                    "unresolved_difference",
                    entity_id=(
                        packet.top_subtype_target_entity_id
                        if packet.top_subtype_target_entity_id is not None
                        else prop.entity_id
                    ),
                    inquiry_entity_id=packet.top_subtype_id,
                    inquiry_text=packet.top_subtype_name,
                    evidence_text=(packet.top_subtype_parent_evidence_text or packet.top_subtype_evidence_text),
                    evidence_polarity=(packet.top_subtype_parent_claim_pol or packet.top_subtype_evidence_pol),
                    evidence_source_frame=packet.top_subtype_evidence_sf,
                    raw_match_confidence=packet.top_subtype_raw_conf,
                )
            if act_final == EPISTEMIC_ACT_ASK_CONDITION and packet.condition_inquiry_text and winning_claim is not None:
                return _unknown(
                    "missing_condition",
                    inquiry_text=packet.condition_inquiry_text,
                    evidence_text=winning_claim.raw_text,
                    evidence_polarity=winning_claim.polarity,
                    evidence_source_frame=winning_claim.source_frame,
                )
            if base_tb.epistemic_state == STATE_UNKNOWN:
                return base_tb
            return _unknown("missing_property")

        # No ready gate: exact comparisons on the same packet (no subtype inquiry, no fixed confidence caps)
        if winning_claim is None or base_tb.epistemic_state == STATE_UNKNOWN:
            return base_tb
        if has_cond:
            if cond_pos > cond_neg and cond_pos > cond_unr:
                return _answer(int(base_tb.polarity), "conditional_satisfied")
            if cond_neg > cond_pos and cond_neg > cond_unr:
                if packet.condition_exclusive > 0.5 and sel_rel != MATCH_EXCLUSIVE:
                    return _answer(-int(base_tb.polarity), "exclusive_condition_falsified")
                return _unknown(
                    "missing_property",
                    evidence_text=winning_claim.raw_text,
                    evidence_polarity=winning_claim.polarity,
                    evidence_source_frame=winning_claim.source_frame,
                )
            return _unknown(
                "missing_condition",
                inquiry_text=packet.condition_inquiry_text,
                evidence_text=winning_claim.raw_text,
                evidence_polarity=winning_claim.polarity,
                evidence_source_frame=winning_claim.source_frame,
            )
        if hearsay:
            return replace(base_tb, confidence=_discount(float(base_tb.confidence)))
        return base_tb

    def _matcher_probs(self, pairs: list[tuple[str, str]], clause: str) -> list[list[float]]:
        """Query `atomic_matcher.relate_many_probs`, expanding legacy 2-tuple `relate_many` mocks to 5-way probs."""
        matcher = self.atomic_matcher
        if matcher is None:
            return [[0.0, 0.0, 0.0, 1.0, 0.0] for _ in pairs]
        if hasattr(matcher, "relate_many_probs"):
            return [list(r) for r in matcher.relate_many_probs(pairs, clause)]
        rels = matcher.relate_many(pairs, clause)
        out: list[list[float]] = []
        for rel, prob in rels:
            vec = [0.0, 0.0, 0.0, 0.0, 0.0]
            ri = int(rel)
            pv = max(0.0, min(1.0, float(prob)))
            if 0 <= ri < N_MATCH:
                vec[ri] = pv
            if ri != MATCH_UNRELATED:
                vec[MATCH_UNRELATED] = max(0.0, 1.0 - pv)
            out.append(vec)
        return out

    @staticmethod
    def _polarize_match_probs(probs: Sequence[float], pol: int) -> tuple[float, float, float, float, float]:
        if len(probs) < 4:
            return 0.0, 0.0, 0.0, 0.0, 1.0
        p_same = float(probs[MATCH_SAME])
        p_neg = float(probs[MATCH_NEGATED])
        p_exc = float(probs[MATCH_EXCLUSIVE])
        p_unr = float(probs[MATCH_UNRELATED])
        p_ent = float(probs[MATCH_ENTAILED]) if len(probs) >= 5 else 0.0
        if pol > 0:
            return p_same, p_ent, p_neg, p_exc, p_unr
        if pol < 0:
            return p_neg, 0.0, p_same, 0.0, (p_unr + p_ent + p_exc)
        return 0.0, 0.0, 0.0, 0.0, 1.0

    @classmethod
    def _cond_obs_subj_compat(
        cls,
        explicit_cs: str,
        target_owner: str,
        obs_subj: str,
        ltm: LongTermMemory | None,
        registry: ConceptRegistry | None,
    ) -> float:
        os_clean = (obs_subj or "").strip()
        if not os_clean:
            return 1.0
        if explicit_cs:
            if cls._cond_subjects_compatible(explicit_cs, os_clean, ltm, registry):
                return 1.0
            if (
                target_owner
                and cls._is_same_or_ancestor(target_owner, os_clean, ltm, registry)
                and cls._cond_subjects_compatible(explicit_cs, target_owner, ltm, registry)
            ):
                return 1.0
            return 0.0
        if not target_owner:
            return 1.0
        return 1.0 if cls._is_same_or_ancestor(target_owner, os_clean, ltm, registry) else 0.0

    @staticmethod
    def _has_knowledge_claims(eid: int, ltm: LongTermMemory) -> bool:
        has_pers_only = False
        for (ceid, _), recs in ltm.claims.items():
            if ceid == eid:
                if any((not c.superseded) and c.memory_layer == LAYER_KNOWLEDGE for c in recs):
                    return True
                if any((not c.superseded) and c.memory_layer == LAYER_PERSONALITY for c in recs):
                    has_pers_only = True
        for (_, tgt), r_isa in ltm.is_a_claims.items():
            if tgt == eid and not r_isa.superseded:
                if r_isa.memory_layer == LAYER_KNOWLEDGE:
                    return True
                if r_isa.memory_layer == LAYER_PERSONALITY:
                    has_pers_only = True
        if has_pers_only:
            return False
        return any(eid in pars for pars in ltm.is_a.values())

    @classmethod
    def _is_episodic_entity(
        cls,
        eid: int | None,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
    ) -> bool:
        if eid is None:
            return False
        if eid in ltm.explicit_uncertain_entities or eid in ltm.chat_introduced_is_a_entities:
            return True
        if cls._has_knowledge_claims(eid, ltm):
            return False
        if any(cls._has_knowledge_claims(m, ltm) for m in ltm._morph_partners().get(eid, ())):
            return False
        for (ceid, _), recs in ltm.claims.items():
            if ceid == eid and any((not c.superseded) and c.doc_id == "chat" for c in recs):
                return True
        if prop.utterance_id > 0:
            for p2 in desk.propositions:
                if p2 is not prop and p2.utterance_id == prop.utterance_id and (p2.entity_id == eid or p2.target_entity_id == eid):
                    return True
        return False

    def build_epistemic_sensor_packet(
        self,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        resolved_el_surf: str,
        *,
        winning_tb: ThoughtBox | None = None,
        winning_claim: ClaimRecord | None = None,
        sel_atom: MemoryAtom | None = None,
        sel_rel: int = -1,
        sel_prob: float = 0.0,
        use_atomic: bool = True,
    ) -> EpistemicSensorPacket:
        """Build language-independent 46-dim continuous/graph-structural sensors + slot pointers (P0-1/P1-2/P1-3)."""
        pkt = EpistemicSensorPacket()
        ent_id = prop.entity_id
        eff_ent_id = ent_id if ent_id is not None else (sel_atom.subject_id if sel_atom is not None else None)
        morph_adj = ltm._morph_partners()

        is_ep = self._is_episodic_entity(eff_ent_id, prop, desk, ltm)
        pkt.is_episodic_entity = 1.0 if is_ep else 0.0
        same_utt_eps: list[int] = []
        if prop.utterance_id > 0:
            seen_ep: set[int] = set()
            for p2 in desk.propositions:
                if (
                    p2 is not prop
                    and p2.utterance_id == prop.utterance_id
                    and p2.entity_id is not None
                    and p2.entity_id != eff_ent_id
                    and p2.entity_id not in seen_ep
                    and self._is_episodic_entity(p2.entity_id, prop, desk, ltm)
                ):
                    seen_ep.add(p2.entity_id)
                    same_utt_eps.append(p2.entity_id)
        pkt.has_same_utt_episodic_entity = 1.0 if same_utt_eps else 0.0
        pkt.has_direct_isa = (
            1.0
            if (
                eff_ent_id is not None
                and (bool(ltm.is_a.get(eff_ent_id)) or any(bool(ltm.is_a.get(m)) for m in morph_adj.get(eff_ent_id, ())))
            )
            else 0.0
        )

        q_clause = (prop.context_text or prop.raw_text or "").strip()
        if not q_clause and registry is not None and prop.entity_id is not None:
            q_subj_fb = (registry.concept_name(prop.entity_id) or "").strip()
            q_clause = f"{q_subj_fb} {resolved_el_surf}".strip()

        def _unpack_5(probs: Sequence[float]) -> tuple[float, float, float, float, float]:
            if len(probs) < 4:
                return 0.0, 0.0, 0.0, 0.0, 1.0
            ps = float(probs[MATCH_SAME])
            pn = float(probs[MATCH_NEGATED])
            px = float(probs[MATCH_EXCLUSIVE])
            pu = float(probs[MATCH_UNRELATED])
            pe = float(probs[MATCH_ENTAILED]) if len(probs) >= 5 else 0.0
            return ps, pe, pn, px, pu

        primary_probs = (0.0, 0.0, 0.0, 0.0, 1.0)
        if winning_claim is not None:
            pkt.has_winning_claim = 1.0
            if sel_atom is not None:
                depth = int(sel_atom.depth)
                via_morph = any(link.element_id == REL_MORPH for link in sel_atom.chain)
            else:
                via_morph = False
                depth = 0 if (winning_tb is None or winning_tb.inference_provenance == "direct") else 1
            pkt.depth_norm = min(1.0, float(depth) / 4.0)
            pkt.is_direct_hit = 1.0 if (depth == 0 and not via_morph) else 0.0
            if (
                sel_atom is not None
                and eff_ent_id is not None
                and int(sel_atom.subject_id) != int(eff_ent_id)
                and int(sel_atom.subject_id) not in morph_adj.get(eff_ent_id, ())
            ):
                pkt.cross_entity_hit = 1.0
            pkt.is_hearsay = 1.0 if winning_claim.source_frame == "hearsay_or_draft" else 0.0

            c_subj_id = sel_atom.subject_id if sel_atom is not None else winning_claim.entity_id
            c_subj = (registry.concept_name(c_subj_id) or "").strip() if registry is not None else ""
            if c_subj == "?":
                c_subj = ""
            if winning_claim.element_id == REL_IS_A and winning_claim.target_entity_id is not None and registry is not None:
                c_pred = f"is_a {(registry.concept_name(winning_claim.target_entity_id) or '').strip()}".strip()
            elif registry is not None:
                c_pred = self._atom_predicate_surface(winning_claim, registry)
            else:
                c_pred = (winning_claim.raw_text or "").strip()

            if self._last_obs_sel_probs is not None and sel_atom is self._last_obs_sel_atom:
                primary_probs = _unpack_5(self._last_obs_sel_probs)
            elif winning_tb is not None and winning_tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED):
                if winning_tb.polarity == winning_claim.polarity:
                    primary_probs = (1.0, 0.0, 0.0, 0.0, 0.0)
                else:
                    primary_probs = (0.0, 0.0, 1.0, 0.0, 0.0)

            ps, pe, pn, px, pu = primary_probs
            if winning_claim.polarity >= 0:
                pkt.pos_same, pkt.pos_ent, pkt.pos_neg_rel, pkt.pos_exc_rel = ps, pe, pn, px
            else:
                pkt.neg_same, pkt.neg_ent, pkt.neg_neg_rel, pkt.neg_exc_rel = ps, pe, pn, px
            pkt.p_unr = pu
            if pkt.cross_entity_hit > 0.0 and sel_atom is not None and eff_ent_id is not None and self._last_identity_hyp is None:
                # Identity hypothesis between the asked concept and the concept whose memory settled the clause,
                # kept as the matcher's continuous situation-level probability (no identity is asserted).
                pk_link = (min(int(eff_ent_id), int(sel_atom.subject_id)), max(int(eff_ent_id), int(sel_atom.subject_id)))
                ltm.identity_links[pk_link] = max(float(ltm.identity_links.get(pk_link, 0.0)), 1.0 - float(pu))

        # Subtype-conflict 11 dims (P1-2: exclusion strictly via concept ID + TENTATIVE_MORPH; zero is_a matcher queries)
        if (
            registry is not None
            and prop.element_id != REL_IS_A
            and not (winning_claim is not None and winning_claim.element_id == REL_IS_A)
            and (pkt.is_episodic_entity > 0.5 or bool(same_utt_eps))
        ):
            q_pred = (
                resolved_el_surf
                or (registry.element_surface(prop.element_id) if prop.element_id is not None else "")
                or ""
            ).strip()
            if not q_pred:
                q_pred = q_clause

            # Check chat neg_isa signals on eff_ent_id & same-utt episodic entities
            subj_check_ids: set[int] = set()
            if eff_ent_id is not None:
                subj_check_ids.add(eff_ent_id)
                subj_check_ids.update(morph_adj.get(eff_ent_id, ()))
            for ep_id in same_utt_eps:
                subj_check_ids.add(ep_id)
                subj_check_ids.update(morph_adj.get(ep_id, ()))
            for sid in subj_check_ids:
                for rec in ltm.claims.get((sid, REL_IS_A), ()):
                    if (not rec.superseded) and rec.doc_id == "chat" and rec.polarity < 0:
                        pkt.has_any_chat_neg_isa = 1.0
                        break
                if pkt.has_any_chat_neg_isa > 0.0:
                    break

            # Assemble candidate (parent_id, target_subject_id, via_tag, anchor_weight)
            # Priority when deduplicating: direct_isa > same_utt_ep > trait_only
            cand_routes: dict[tuple[int, int], tuple[str, float]] = {}

            def _add_route(pid: int, sid: int, via_tag: str, weight: float) -> None:
                if pid == sid:
                    return
                prio = {"direct_isa": 3, "same_utt_ep": 2, "trait_only": 1}[via_tag]
                cur = cand_routes.get((pid, sid))
                if cur is None:
                    cand_routes[(pid, sid)] = (via_tag, weight)
                else:
                    cur_prio = {"direct_isa": 3, "same_utt_ep": 2, "trait_only": 1}[cur[0]]
                    if prio > cur_prio or (prio == cur_prio and weight > cur[1]):
                        cand_routes[(pid, sid)] = (via_tag, weight)

            # Path S1: direct/inherited is_a of eff_ent_id
            if eff_ent_id is not None:
                for m_id in ({eff_ent_id} | set(morph_adj.get(eff_ent_id, ()))):
                    for pid in ltm.is_a.get(m_id, ()):
                        _add_route(pid, eff_ent_id, "direct_isa", 1.0)
                for anc, _, _ in ltm._ancestor_walk(eff_ent_id, registry, 3):
                    _add_route(anc, eff_ent_id, "direct_isa", 1.0)
                if winning_claim is not None and winning_claim.entity_id != eff_ent_id:
                    _add_route(winning_claim.entity_id, eff_ent_id, "direct_isa", 1.0)

            # Path S1b: companion episodic entity in the same utterance
            if same_utt_eps and eff_ent_id is not None:
                for ep_id in same_utt_eps:
                    _add_route(eff_ent_id, ep_id, "same_utt_ep", 1.0)
                    for pid in ltm.is_a.get(ep_id, ()):
                        _add_route(pid, ep_id, "same_utt_ep", 1.0)
                    for anc, _, _ in ltm._ancestor_walk(ep_id, registry, 3):
                        _add_route(anc, ep_id, "same_utt_ep", 1.0)

            # Path S2: trait_only when eff_ent_id is episodic without direct is_a (chat/trait anchored only)
            if pkt.has_direct_isa == 0.0 and pkt.is_episodic_entity > 0.0 and eff_ent_id is not None:
                sem_parents = sorted({
                    p for pars in ltm.is_a.values() for p in pars
                    if p != eff_ent_id and self._has_knowledge_claims(p, ltm)
                })
                if sem_parents:
                    chat_anchor_ids: set[int] = {
                        p.entity_id for p in desk.propositions if p.entity_id is not None
                    } | {
                        p.target_entity_id for p in desk.propositions if p.target_entity_id is not None
                    }
                    for (ceid, _), recs in ltm.claims.items():
                        if any((not r.superseded) and r.doc_id == "chat" for r in recs):
                            chat_anchor_ids.add(ceid)
                    unanchored_parents: list[int] = []
                    for pid in sem_parents:
                        pg = {pid} | set(morph_adj.get(pid, ()))
                        if pg & chat_anchor_ids:
                            _add_route(pid, eff_ent_id, "trait_only", 1.0)
                        else:
                            unanchored_parents.append(pid)
                    if unanchored_parents:
                        eff_chat_claims: list[tuple[ClaimRecord, str]] = []
                        for (ceid, celid), recs in ltm.claims.items():
                            if ceid == eff_ent_id and celid != REL_IS_A:
                                for ec in recs:
                                    if (
                                        (not ec.superseded)
                                        and ec.doc_id == "chat"
                                        and ec.source_frame != "hearsay_or_draft"
                                        and not (ec.condition_text or "").strip()
                                    ):
                                        ep_s = self._atom_predicate_surface(ec, registry)
                                        if ep_s:
                                            eff_chat_claims.append((ec, ep_s))
                        if eff_chat_claims:
                            parent_children: dict[int, set[int]] = {}
                            for pid in unanchored_parents:
                                pg = {pid} | set(morph_adj.get(pid, ()))
                                subs_p = {
                                    sub for sub, pars in ltm.is_a.items()
                                    if (pg & set(pars)) and sub != eff_ent_id
                                }
                                parent_children[pid] = pg | subs_p
                            sem_pairs: list[tuple[str, str]] = []
                            sem_pair_pids: list[int] = []
                            sem_pair_elids: list[int] = []
                            for pid, eids_p in parent_children.items():
                                for (ceid, celid), recs in ltm.claims.items():
                                    if ceid in eids_p and celid != REL_IS_A:
                                        for sc in recs:
                                            if (
                                                (not sc.superseded)
                                                and sc.source_frame != "hearsay_or_draft"
                                                and not (sc.condition_text or "").strip()
                                            ):
                                                sp_s = self._atom_predicate_surface(sc, registry)
                                                if sp_s:
                                                    sem_pairs.append(("", sp_s))
                                                    sem_pair_pids.append(pid)
                                                    sem_pair_elids.append(celid)
                            if sem_pairs:
                                max_anc_by_pid: dict[int, float] = defaultdict(float)
                                if use_atomic and self.atomic_matcher is not None:
                                    for _, ep_s in eff_chat_claims:
                                        anc_probs = self._matcher_probs(sem_pairs, ep_s)
                                        for pid, apr in zip(sem_pair_pids, anc_probs):
                                            ps, pe, _, _, _ = _unpack_5(apr)
                                            sc_w = min(1.0, ps + pe)
                                            if sc_w > max_anc_by_pid[pid]:
                                                max_anc_by_pid[pid] = sc_w
                                else:
                                    eff_elids = {ec.element_id for ec, _ in eff_chat_claims}
                                    for pid, celid in zip(sem_pair_pids, sem_pair_elids):
                                        if celid in eff_elids:
                                            max_anc_by_pid[pid] = 1.0
                                for pid, aw in max_anc_by_pid.items():
                                    if aw > 0.0:
                                        _add_route(pid, eff_ent_id, "trait_only", aw)

            # Evaluate parent claims & un-excluded child claims across all routes
            best_sub_cand: tuple[tuple[float, float, int, int], dict[str, Any]] | None = None
            seen_excl_pairs: set[tuple[int, int]] = set()
            for (pid, subj_id), (via_tag, anchor_w) in sorted(cand_routes.items()):
                parent_group = {pid} | set(morph_adj.get(pid, ()))
                subj_group = {subj_id} | set(morph_adj.get(subj_id, ()))
                ancestors = {anc for anc, _, _ in ltm._ancestor_walk(subj_id, registry, 3)}
                cand_subs = sorted(
                    sub for sub, pars in ltm.is_a.items()
                    if (parent_group & set(pars)) and sub != subj_id and sub not in subj_group
                )
                if not cand_subs:
                    continue

                # Determine parent claim & its match to query
                pc: ClaimRecord | None = None
                pq_same = pq_ent = pq_neg = pq_exc = 0.0
                if winning_claim is not None and winning_claim.entity_id in parent_group and winning_claim.element_id != REL_IS_A:
                    pc = winning_claim
                    p_s_name = (registry.concept_name(pc.entity_id) or "").strip()
                    p_s_pred = self._atom_predicate_surface(pc, registry)
                    if use_atomic and self.atomic_matcher is not None and p_s_name and p_s_pred and q_pred:
                        pq_probs = self._matcher_probs([(p_s_name, p_s_pred)], f"{p_s_name} {q_pred}")[0]
                        pq_same, pq_ent, pq_neg, pq_exc, _ = _unpack_5(pq_probs)
                    else:
                        pq_same, pq_ent, pq_neg, pq_exc, _ = primary_probs
                else:
                    p_claims: list[ClaimRecord] = []
                    for pg_id in sorted(parent_group):
                        for (ceid, celid), recs in ltm.claims.items():
                            if ceid == pg_id and celid != REL_IS_A:
                                p_claims.extend(
                                    c for c in recs
                                    if (not c.superseded)
                                    and c.polarity != 0
                                    and c.source_frame != "hearsay_or_draft"
                                    and not (c.condition_text or "").strip()
                                    and not (prop.utterance_id > 0 and c.utterance_id == prop.utterance_id)
                                )
                    if p_claims:
                        p_name_rep = (registry.concept_name(pid) or "").strip()
                        if use_atomic and self.atomic_matcher is not None and p_name_rep and q_pred:
                            p_items = [
                                (c, ((registry.concept_name(c.entity_id) or p_name_rep).strip(), self._atom_predicate_surface(c, registry)))
                                for c in p_claims
                            ]
                            p_items = [(c, pr) for c, pr in p_items if pr[0] and pr[1]]
                            if p_items:
                                pq_list = self._matcher_probs([pr for _, pr in p_items], f"{p_name_rep} {q_pred}")
                                best_pq = (-1.0, None, 0.0, 0.0, 0.0, 0.0)
                                for (c, _), ppr in zip(p_items, pq_list):
                                    ps, pe, pn, px, _ = _unpack_5(ppr)
                                    sm = ps + pe + pn + px
                                    if sm > best_pq[0]:
                                        best_pq = (sm, c, ps, pe, pn, px)
                                if best_pq[1] is not None:
                                    pc = best_pq[1]
                                    _, _, pq_same, pq_ent, pq_neg, pq_exc = best_pq
                        else:
                            for c in p_claims:
                                if c.element_id == prop.element_id:
                                    pc = c
                                    pq_same = 1.0
                                    break

                for sub in cand_subs:
                    sub_group = {sub} | set(morph_adj.get(sub, ()))
                    if ancestors & sub_group:
                        continue
                    is_excluded = any(
                        ltm.relation_state(sid, REL_IS_A, sg)[0] == -1
                        for sid in subj_group
                        for sg in sub_group
                    )
                    if is_excluded:
                        if (subj_id, sub) not in seen_excl_pairs:
                            seen_excl_pairs.add((subj_id, sub))
                            pkt.has_exact_excluded_subtype = 1.0
                        continue

                    sub_s = (registry.concept_name(sub) or "").strip()
                    if not sub_s or sub_s == "?":
                        continue
                    sub_claims: list[ClaimRecord] = []
                    for sg in sorted(sub_group):
                        for (ceid, celid), recs in ltm.claims.items():
                            if ceid == sg and celid != REL_IS_A:
                                sub_claims.extend(
                                    sc for sc in recs
                                    if (not sc.superseded)
                                    and sc.polarity != 0
                                    and sc.source_frame != "hearsay_or_draft"
                                    and not (sc.condition_text or "").strip()
                                    and not (prop.utterance_id > 0 and sc.utterance_id == prop.utterance_id)
                                )
                    if not sub_claims:
                        continue

                    sub_items: list[tuple[ClaimRecord, tuple[str, str]]] = []
                    for sc in sub_claims:
                        sc_pred = self._atom_predicate_surface(sc, registry)
                        if sc_pred:
                            sub_items.append((sc, (sub_s, sc_pred)))
                    if not sub_items:
                        continue

                    if use_atomic and self.atomic_matcher is not None and q_pred:
                        sub_probs_list = self._matcher_probs(
                            [pr for _, pr in sub_items],
                            f"{sub_s} {q_pred}",
                        )
                    else:
                        sub_probs_list = []
                        for sc, _ in sub_items:
                            if sc.element_id == prop.element_id or (pc is not None and sc.element_id == pc.element_id):
                                sub_probs_list.append([1.0, 0.0, 0.0, 0.0, 0.0])
                            else:
                                sub_probs_list.append([0.0, 0.0, 0.0, 1.0, 0.0])

                    for (sc, _), sprobs in zip(sub_items, sub_probs_list):
                        p_s, p_e, p_n, p_x, p_u = _unpack_5(sprobs)
                        s_same = anchor_w * p_s
                        s_ent = anchor_w * p_e
                        s_neg = anchor_w * p_n
                        s_exc = anchor_w * p_x
                        s_unr = 1.0 - anchor_w * (1.0 - p_u)
                        if pc is not None:
                            pq_match = pq_same + pq_ent
                            pq_opp = pq_neg + pq_exc
                            sc_match = s_same + s_ent
                            sc_opp = s_neg + s_exc
                            if pc.polarity == sc.polarity:
                                opp_score = pq_match * sc_opp + pq_opp * sc_match
                            else:
                                opp_score = pq_match * sc_match + pq_opp * sc_opp
                        else:
                            opp_score = 0.0

                        # Argmax relation on unscaled child distribution purely for ThoughtBox metadata tracking
                        best_rel_sub = max(
                            (
                                (p_s, MATCH_SAME),
                                (p_e, MATCH_ENTAILED),
                                (p_n, MATCH_NEGATED),
                                (p_x, MATCH_EXCLUSIVE),
                                (p_u, MATCH_UNRELATED),
                            ),
                            key=lambda kv: kv[0],
                        )
                        rank_key = (
                            float(opp_score) + 0.25 * float(s_same + s_neg),
                            float(s_same + s_ent + s_neg + s_exc),
                            int(sc.turn_id),
                            -int(sub),
                        )
                        if best_sub_cand is None or rank_key > best_sub_cand[0]:
                            best_sub_cand = (
                                rank_key,
                                {
                                    "sub_same": s_same,
                                    "sub_ent": s_ent,
                                    "sub_neg": s_neg,
                                    "sub_exc": s_exc,
                                    "sub_unr": s_unr,
                                    "sub_opposes_parent": float(opp_score),
                                    "via_tag": via_tag,
                                    "anchor_w": float(anchor_w),
                                    "sub_id": int(sub),
                                    "sub_name": sub_s,
                                    "sc": sc,
                                    "raw_conf": float(best_rel_sub[0]),
                                    "match_rel": int(best_rel_sub[1]),
                                    "parent_id": int(pid),
                                    "pc": pc,
                                    "target_subj_id": int(subj_id),
                                },
                            )

            if best_sub_cand is not None:
                info = best_sub_cand[1]
                pkt.sub_same = float(info["sub_same"])
                pkt.sub_ent = float(info["sub_ent"])
                pkt.sub_neg = float(info["sub_neg"])
                pkt.sub_exc = float(info["sub_exc"])
                pkt.sub_unr = float(info["sub_unr"])
                pkt.sub_opposes_parent = float(info["sub_opposes_parent"])
                if info["via_tag"] == "direct_isa":
                    pkt.sub_via_direct_isa = 1.0
                elif info["via_tag"] == "same_utt_ep":
                    pkt.sub_via_same_utt_episodic = 1.0
                else:
                    pkt.sub_via_trait_only = float(info["anchor_w"])
                sc = info["sc"]
                pc_win = info["pc"]
                pkt.top_subtype_id = info["sub_id"]
                pkt.top_subtype_name = info["sub_name"]
                pkt.top_subtype_evidence_text = self._claim_evidence_surface(sc, registry)
                pkt.top_subtype_evidence_pol = int(sc.polarity)
                pkt.top_subtype_evidence_sf = str(sc.source_frame)
                pkt.top_subtype_raw_conf = float(info["raw_conf"])
                pkt.top_subtype_match_rel = int(info["match_rel"])
                pkt.top_subtype_parent_id = info["parent_id"]
                pkt.top_subtype_parent_claim_pol = int(pc_win.polarity) if pc_win is not None else 0
                pkt.top_subtype_parent_evidence_text = self._claim_evidence_surface(pc_win, registry) if pc_win is not None else ""
                pkt.top_subtype_target_entity_id = info["target_subj_id"]

        # Conditional-rule 14 dims (P0-1 strict self-satisfaction block, P1-3 continuous)
        cond_txt = (winning_claim.condition_text or "").strip() if winning_claim is not None else ""
        if winning_claim is not None and cond_txt:
            pkt.has_condition_rule = 1.0
            pkt.condition_exclusive = 1.0 if winning_claim.condition_exclusive else 0.0
            explicit_cs = (winning_claim.condition_subject or "").strip()
            pkt.condition_inquiry_text = cond_txt
            fb_cs = (registry.concept_name(winning_claim.entity_id) or "").strip() if registry is not None else ""
            if fb_cs == "?":
                fb_cs = ""
            q_subj = (registry.concept_name(prop.entity_id) or "").strip() if (registry is not None and prop.entity_id is not None) else ""
            if q_subj == "?":
                q_subj = ""
            target_owner = q_subj or fb_cs
            tgt_l = cond_txt.lower()

            def _eval_cond_obs(
                obs_subj: str, obs_pred: str, obs_pol: int, obs_raw: str = ""
            ) -> tuple[float, float, float, float, float, float]:
                """Two views of one observation (see `_eval_condition_state`); the more settled one is reported.

                Atom view: `subject predicate` + observation polarity, participant identity from the concept graph
                (`compat`). Clause view: the utterance clause itself, polarity and participants judged in context by
                the matcher (`compat` 1).
                """
                os_clean = (obs_subj or "").strip()
                op_clean = (obs_pred or "").strip()
                raw_clean = (obs_raw or "").strip()
                if not op_clean and not raw_clean:
                    return 0.0, 0.0, 0.0, 0.0, 1.0, 0.0
                compat = self._cond_obs_subj_compat(explicit_cs, target_owner, os_clean, ltm, registry) if op_clean else 0.0
                obs_clause = f"{os_clean} {op_clean}".strip() if os_clean else op_clean
                if use_atomic and self.atomic_matcher is not None:
                    if explicit_cs:
                        cand_pairs = [(explicit_cs, cond_txt)]
                    else:
                        cand_pairs = [("", cond_txt)]
                        if fb_cs:
                            cand_pairs.append((fb_cs, cond_txt))
                    views: list[tuple[str, int, float]] = []
                    if op_clean:
                        views.append((obs_clause, obs_pol, compat))
                    if raw_clean and raw_clean != obs_clause:
                        views.append((raw_clean, 1, 1.0))
                    best_eff = (0.0, 0.0, 0.0, 0.0, 1.0)
                    best_compat = compat
                    best_score = -1.0
                    for clause_v, pol_v, compat_v in views:
                        for rpr in self._matcher_probs(cand_pairs, clause_v):
                            eff = self._polarize_match_probs(rpr, pol_v)
                            score = compat_v * (eff[0] + eff[1] + eff[2] + eff[3])
                            if score > best_score:
                                best_score = score
                                best_eff = eff
                                best_compat = compat_v
                    return best_eff[0], best_eff[1], best_eff[2], best_eff[3], best_eff[4], best_compat
                # LM-less mode
                if op_clean.lower() == tgt_l or obs_clause.lower() == tgt_l:
                    eff = self._polarize_match_probs([1.0, 0.0, 0.0, 0.0, 0.0], obs_pol)
                    return eff[0], eff[1], eff[2], eff[3], eff[4], compat
                return 0.0, 0.0, 0.0, 0.0, 1.0, compat

            # Path C1: episode_conditions + prop.condition_text
            c1_obs: list[tuple] = []
            if ltm.episode_conditions:
                c1_obs.extend(ltm.episode_conditions)
            if (prop.condition_text or "").strip():
                c1_obs.append(((prop.condition_subject or "").strip(), prop.condition_text.strip(), 1))
            if c1_obs:
                best_c1_score = -1.0
                best_c1_ev = ""
                n_c1 = max(1, len(c1_obs) - 1)
                for idx_o, obs_o in enumerate(c1_obs):
                    os_i, op_i, opol_i = obs_o[0], obs_o[1], obs_o[2]
                    es, ee, en, ex, eu, compat = _eval_cond_obs(os_i, op_i, opol_i, obs_o[3] if len(obs_o) > 3 else "")
                    settled = es + ee + en + ex
                    rank_c1 = 2.0 * compat + settled + 0.05 * (float(idx_o) / float(n_c1))
                    if rank_c1 > best_c1_score:
                        best_c1_score = rank_c1
                        pkt.c_eff_same, pkt.c_eff_ent, pkt.c_eff_neg, pkt.c_eff_exc, pkt.c_unr = es, ee, en, ex, eu
                        pkt.c_subj_compat = compat
                        best_c1_ev = f"{os_i} {op_i}".strip() if os_i else op_i.strip()
                if best_c1_ev:
                    pkt.condition_evidence_text = best_c1_ev

            # Path C2: chat ACT_ASSERT claims strictly guarded by P0-1
            c2_candidates: list[ClaimRecord] = []
            for (_, _), recs in ltm.claims.items():
                for rec in recs:
                    if (
                        rec.superseded
                        or rec.doc_id != "chat"
                        or rec.source_frame == "hearsay_or_draft"
                        or rec.polarity == 0
                        or rec.element_id == REL_IS_A
                    ):
                        continue
                    # P0-1 invariants
                    if (rec.condition_text or "").strip() or (rec.condition_subject or "").strip():
                        pkt.p0_1_filtered_candidates += 1
                        continue
                    if (rec is winning_claim) or (
                        (rec.entity_id, rec.element_id) == (winning_claim.entity_id, winning_claim.element_id)
                    ):
                        pkt.p0_1_filtered_candidates += 1
                        continue
                    if winning_claim.utterance_id > 0 and rec.utterance_id == winning_claim.utterance_id:
                        pkt.p0_1_filtered_candidates += 1
                        continue
                    if winning_claim.doc_id == "chat" and rec.turn_id <= winning_claim.turn_id:
                        pkt.p0_1_filtered_candidates += 1
                        continue
                    if (
                        prop.utterance_id > 0
                        and rec.utterance_id == prop.utterance_id
                        and (rec.sent_idx < 0 or prop.sent_idx < 0 or rec.sent_idx >= prop.sent_idx)
                    ):
                        pkt.p0_1_filtered_candidates += 1
                        continue
                    c2_candidates.append(rec)

            if c2_candidates:
                c2_candidates.sort(key=lambda r: (r.turn_id, r.sent_idx))
                best_c2_score = -1.0
                best_c2_ev = ""
                best_c2_turn = 0
                n_c2 = max(1, len(c2_candidates) - 1)
                for idx_c, rec in enumerate(c2_candidates):
                    os_i = (registry.concept_name(rec.entity_id) or "").strip() if registry is not None else ""
                    if os_i == "?":
                        os_i = ""
                    op_i = self._atom_predicate_surface(rec, registry) if registry is not None else (rec.raw_text or "").strip()
                    if not op_i:
                        continue
                    es, ee, en, ex, eu, compat = _eval_cond_obs(os_i, op_i, rec.polarity, (rec.raw_text or "").strip())
                    settled = es + ee + en + ex
                    rank_c2 = 2.0 * compat + settled + 0.05 * (float(idx_c) / float(n_c2))
                    if rank_c2 > best_c2_score:
                        best_c2_score = rank_c2
                        pkt.a_eff_same, pkt.a_eff_ent, pkt.a_eff_neg, pkt.a_eff_exc, pkt.a_unr = es, ee, en, ex, eu
                        pkt.a_subj_compat = compat
                        best_c2_ev = self._claim_evidence_surface(rec, registry)
                        best_c2_turn = int(rec.turn_id)
                if best_c2_ev and (
                    (pkt.a_eff_same + pkt.a_eff_ent + pkt.a_eff_neg + pkt.a_eff_exc)
                    >= (pkt.c_eff_same + pkt.c_eff_ent + pkt.c_eff_neg + pkt.c_eff_exc)
                ):
                    pkt.condition_evidence_text = best_c2_ev
                    if best_c2_turn > 0:
                        pkt.condition_obs_turns = [best_c2_turn]

        return pkt

    def _atomic_answer_yn(
        self,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        resolved_el_surf: str,
    ) -> ThoughtBox | None:
        sel = self._atomic_select(prop, ltm, registry, include_inherited=self.enable_innate_inheritance)
        if sel is None or registry is None:
            return None
        pol, atom, rel, p = sel
        c = atom.claim
        self._last_obs_win_claim = c
        self._last_obs_sel_atom = atom
        self._last_obs_sel_rel = int(rel)
        self._last_obs_sel_prob = float(p)
        self._last_obs_sel_probs = self._atom_prob_rows.get(id(atom))
        via_isa = any(link.element_id == REL_IS_A for link in atom.chain)
        via_morph = any(link.element_id == REL_MORPH for link in atom.chain)
        ident_hyp = self._last_identity_hyp
        inherited = (atom.depth > 0) or via_morph or ident_hyp is not None
        c_surf = registry.element_surface(c.element_id) or ""
        q_surf = resolved_el_surf or c_surf
        rule = ("innate_is_a_inheritance" if via_isa else ("tentative_morph_identity" if via_morph else "atomic_match")) if inherited else "atomic_match"
        if via_isa and via_morph:
            rule += "+tentative_morph"
        if ident_hyp is not None:
            rule = "identity_hypothesis"
            p = float(p) * float(ident_hyp[2])
        tb = self._reify_and_verify(
            prop=replace(prop, entity_id=atom.subject_id, element_id=c.element_id, target_entity_id=c.target_entity_id),
            ev_claims=list(atom.chain) + [c],
            pol=pol,
            provenance="innate" if inherited else "direct",
            rule_id=rule,
            direction="forward" if inherited else "direct",
            relation_id=REL_IS_A if via_isa else (REL_MORPH if via_morph else (c.element_id if c.target_entity_id is not None else None)),
            desk=desk,
            ltm=ltm,
            resolved_el_surf=q_surf,
            epistemic_state=STATE_DERIVED if inherited else STATE_KNOWN,
            confidence=p,
        )
        tb.evidence_text = self._claim_evidence_surface(c, registry, c_surf)
        tb.evidence_polarity = c.polarity
        tb.evidence_source_frame = c.source_frame
        tb.match_relation = int(rel)
        tb.raw_match_confidence = float(p)
        return self._attach_claim_evidence(tb, c, registry)

    @staticmethod
    def _premises_from_claims(claims: list[ClaimRecord]) -> list[Proposition]:
        return [
            Proposition(
                speech_act=ACT_ASSERT,
                entity_id=c.entity_id,
                element_id=c.element_id,
                polarity=c.polarity,
                target_entity_id=c.target_entity_id,
                speaker_id=c.speaker_id,
                turn_id=c.turn_id,
                doc_id=c.doc_id,
                raw_text=c.raw_text,
            )
            for c in claims
        ]

    @staticmethod
    def _reify_and_verify(
        *,
        prop: Proposition,
        ev_claims: list[ClaimRecord],
        pol: int,
        provenance: str,
        rule_id: str,
        direction: str,
        relation_id: int | None,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        resolved_el_surf: str,
        epistemic_state: int,
        confidence: float = 1.0,
    ) -> ThoughtBox:
        premises = KnowledgeEngine._premises_from_claims(ev_claims)
        conclusion = Proposition(
            speech_act=ACT_ASSERT,
            entity_id=prop.entity_id,
            element_id=prop.element_id,
            polarity=pol,
            target_entity_id=prop.target_entity_id,
            turn_id=prop.turn_id,
            doc_id=prop.doc_id,
            surface_element=resolved_el_surf,
        )
        ents: list[int] = []
        for c in ev_claims:
            if c.entity_id not in ents:
                ents.append(c.entity_id)
            if c.target_entity_id is not None and c.target_entity_id not in ents:
                ents.append(c.target_entity_id)
        if prop.entity_id is not None and prop.entity_id not in ents:
            ents.append(prop.entity_id)
        if prop.target_entity_id is not None and prop.target_entity_id not in ents:
            ents.append(prop.target_entity_id)

        trace = desk.record_trace(InferenceTrace(
            trace_id=0,
            turn_id=prop.turn_id,
            premises=premises,
            conclusion=conclusion,
            rule_id=rule_id,
            provenance=provenance,
            direction=direction,
            relation_id=relation_id,
            involved_entities=ents,
        ))
        ok, violations = ReflectiveVerifier.verify(
            trace, desk, ltm, list(ltm.induced_rules.values()), list(ltm.meta_constraints.values())
        )
        if not ok:
            return ThoughtBox(
                speech_act=prop.speech_act,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                answer_entity_id=prop.target_entity_id,
                confidence=0.0,
                unknown_kind="invalid_inference",
                surface_element=resolved_el_surf,
                inference_provenance="meta_rejected",
                rule_id=rule_id,
                meta_violations=violations,
            )
        return ThoughtBox(
            speech_act=prop.speech_act,
            epistemic_state=epistemic_state,
            meta_class=META_SOLVABLE,
            entity_id=prop.entity_id,
            element_id=prop.element_id,
            polarity=pol,
            answer_entity_id=prop.target_entity_id,
            evidence_turns=[c.turn_id for c in ev_claims if c.turn_id > 0 and c.doc_id == "chat"],
            evidence_docs=[c.doc_id for c in ev_claims],
            confidence=confidence,
            surface_element=resolved_el_surf,
            inference_provenance=provenance,
            rule_id=rule_id,
        )

    @staticmethod
    def _is_cross_speaker_personality_diff(old_c: ClaimRecord, prop: Proposition) -> bool:
        """User stating a different personal preference does not contradict assistant personality memory."""
        return (
            old_c.memory_layer == LAYER_PERSONALITY
            and prop.memory_layer == LAYER_EPISODIC
            and prop.speaker_id != old_c.speaker_id
        )

    @staticmethod
    def _open_chat_recall_tb(
        *,
        prop: Proposition,
        ent_id: int,
        resolved_el_surf: str,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        el_id: int | None = None,
        utt_props: list[Proposition] | None = None,
    ) -> ThoughtBox | None:
        """Recall the earliest salient active chat claim (or personality/knowledge fallback) for an open recall question."""
        prior_chat_claims = [
            r
            for (ek, lk), recs in ltm.claims.items()
            if ek == ent_id and lk != REL_IS_A
            for r in recs
            if not r.superseded
            and r.doc_id == "chat"
            and r.speaker_id == 0
            and r.polarity != 0
            and (prop.turn_id <= 0 or r.turn_id < prop.turn_id)
        ]
        if not prior_chat_claims:
            prior_chat_claims = [
                r
                for (ek, lk), recs in ltm.claims.items()
                if ek == ent_id and lk != REL_IS_A
                for r in recs
                if not r.superseded
                and r.memory_layer == LAYER_PERSONALITY
                and r.polarity > 0
            ]
        prior_chat_claims.sort(
            key=lambda r: (
                r.turn_id,
                -len(registry.element_tokens.get(r.element_id, ())) if registry is not None else 0,
            )
        )
        prior_pos = [r for r in prior_chat_claims if r.polarity > 0] or list(prior_chat_claims)
        if registry is not None:
            ent_nm_rec = registry.concept_name(ent_id).strip().lower()
            if ent_nm_rec and ent_nm_rec != "?":
                non_meta_pos = [
                    r for r in prior_pos
                    if not any(
                        t.lower() == ent_nm_rec or (len(ent_nm_rec) >= 2 and ent_nm_rec in t.lower())
                        for t in registry.element_tokens.get(r.element_id, ())
                    )
                ]
                if non_meta_pos:
                    prior_pos = non_meta_pos
        utt_raw_low = " ".join(
            (p_u.raw_text or "")
            for p_u in (utt_props or ())
            if prop.utterance_id > 0 and p_u.utterance_id == prop.utterance_id
        ).lower()
        isa_recs = [
            (cat_cid, r_isa)
            for (sub_cid, cat_cid), r_isa in ltm.is_a_claims.items()
            if sub_cid == ent_id
            and not r_isa.superseded
            and r_isa.doc_id == "chat"
            and r_isa.speaker_id == 0
            and r_isa.polarity > 0
            and (prop.turn_id <= 0 or r_isa.turn_id < prop.turn_id)
        ]
        if not isa_recs and not [
            r for (ek, lk), recs in ltm.claims.items() if ek == ent_id and lk != REL_IS_A
            for r in recs if not r.superseded and r.doc_id == "chat" and r.speaker_id == 0 and r.polarity != 0 and (prop.turn_id <= 0 or r.turn_id < prop.turn_id)
        ]:
            isa_recs = [
                (cat_cid, r_isa)
                for (sub_cid, cat_cid), r_isa in ltm.is_a_claims.items()
                if sub_cid == ent_id
                and not r_isa.superseded
                and r_isa.memory_layer == LAYER_PERSONALITY
                and r_isa.polarity > 0
            ]
        isa_recs.sort(key=lambda it: it[1].turn_id)
        def _claim_already_quoted(r_chk: ClaimRecord) -> bool:
            if registry is None or not utt_raw_low:
                return False
            el_s = (registry.element_surface(r_chk.element_id) or "").strip().lower()
            if el_s and el_s in utt_raw_low:
                return True
            et_s = registry.element_tokens.get(r_chk.element_id, ())
            return bool(et_s and all(t.lower() in utt_raw_low for t in et_s))

        if isa_recs and (
            el_id == REL_IS_A
            or not prior_chat_claims
            or isa_recs[0][1].turn_id <= prior_chat_claims[0].turn_id
        ):
            cat_cid, r_isa = isa_recs[0]
            cat_nm = registry.concept_name(cat_cid) if registry is not None else resolved_el_surf
            same_turn_desc = next(
                (
                    r
                    for r in prior_pos
                    if r.turn_id == r_isa.turn_id
                    and registry is not None
                    and cat_nm != "?"
                    and cat_nm.lower() in (registry.element_surface(r.element_id) or "").lower()
                ),
                None,
            )
            cat_toks = (
                [t for t in registry.element_tokens.get(same_turn_desc.element_id, ()) if len(t) >= 2]
                if (same_turn_desc is not None and registry is not None)
                else []
            )
            cat_already_quoted = bool(
                utt_raw_low
                and (
                    (cat_nm and cat_nm != "?" and cat_nm.lower() in utt_raw_low)
                    or (cat_toks and all(t.lower() in utt_raw_low for t in cat_toks))
                )
            )
            if cat_already_quoted and prior_pos:
                novel_r = next((r for r in prior_pos if not _claim_already_quoted(r)), None)
                if novel_r is not None:
                    rec_surf = registry.element_surface(novel_r.element_id) if registry is not None else resolved_el_surf
                    return ThoughtBox(
                        speech_act=ACT_ASK_WH,
                        epistemic_state=STATE_KNOWN,
                        meta_class=META_SOLVABLE,
                        entity_id=ent_id,
                        element_id=novel_r.element_id,
                        polarity=novel_r.polarity,
                        answer_entity_id=novel_r.target_entity_id,
                        evidence_turns=[novel_r.turn_id] if novel_r.turn_id > 0 else [],
                        evidence_docs=[novel_r.doc_id],
                        surface_element=rec_surf,
                    )
            if same_turn_desc is not None:
                rec_surf = registry.element_surface(same_turn_desc.element_id) if registry is not None else cat_nm
                return ThoughtBox(
                    speech_act=ACT_ASK_WH,
                    epistemic_state=STATE_KNOWN,
                    meta_class=META_SOLVABLE,
                    entity_id=ent_id,
                    element_id=same_turn_desc.element_id,
                    polarity=same_turn_desc.polarity,
                    answer_entity_id=cat_cid,
                    evidence_turns=[same_turn_desc.turn_id] if same_turn_desc.turn_id > 0 else [],
                    evidence_docs=[same_turn_desc.doc_id],
                    surface_element=rec_surf,
                )
            return ThoughtBox(
                speech_act=ACT_ASK_WH,
                epistemic_state=STATE_KNOWN,
                meta_class=META_SOLVABLE,
                entity_id=ent_id,
                element_id=REL_IS_A,
                polarity=1,
                answer_entity_id=cat_cid,
                evidence_turns=[r_isa.turn_id] if r_isa.turn_id > 0 else [],
                evidence_docs=[r_isa.doc_id],
                surface_element=cat_nm if cat_nm != "?" else resolved_el_surf,
            )
        if not prior_pos:
            return None
        first_c = next((r for r in prior_pos if not _claim_already_quoted(r)), prior_pos[0])
        rec_surf = registry.element_surface(first_c.element_id) if registry is not None else resolved_el_surf
        return ThoughtBox(
            speech_act=ACT_ASK_WH,
            epistemic_state=STATE_KNOWN,
            meta_class=META_SOLVABLE,
            entity_id=ent_id,
            element_id=first_c.element_id,
            polarity=first_c.polarity,
            answer_entity_id=first_c.target_entity_id,
            evidence_turns=[first_c.turn_id] if first_c.turn_id > 0 else [],
            evidence_docs=[first_c.doc_id],
            surface_element=rec_surf,
        )

    def _detect_subtype_conflict_yn(
        self,
        *,
        ent_id: int,
        el_id: int,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        resolved_el_surf: str,
    ) -> ThoughtBox | None:
        """Return `STATE_UNKNOWN(unresolved_difference)` when child subtypes disagree and parent has no direct claim."""
        if el_id == REL_IS_A:
            return None
        sub_cids = sorted(sub for sub, pars in ltm.is_a.items() if ent_id in pars)
        if len(sub_cids) < 2:
            return None
        pol_claims: list[tuple[int, int, set[str]]] = []
        for sub in sub_cids:
            pol_s, _ = ltm.belief_state(sub, el_id)
            if pol_s != 0:
                sh_toks = set(registry.element_tokens.get(el_id, ())) if registry is not None else set()
                pol_claims.append((sub, pol_s, sh_toks))
                continue
            if registry is not None:
                for old_c, sh_s, qd_s, cd_s in ltm.match_content_claims(sub, el_id, registry):
                    if (not qd_s) or (len(sh_s) >= 2 and (len(qd_s) <= 4 or not cd_s)):
                        pol_claims.append((sub, old_c.polarity, set(sh_s)))
                        break
        if len(pol_claims) < 2:
            return None
        has_pos = any(p > 0 for _, p, _ in pol_claims)
        has_neg = any(p < 0 for _, p, _ in pol_claims)
        has_disj = any(
            sub_a != sub_b and len(sh_a) >= 2 and len(sh_b) >= 2 and sh_a.isdisjoint(sh_b)
            for idx_a, (sub_a, _, sh_a) in enumerate(pol_claims)
            for sub_b, _, sh_b in pol_claims[idx_a + 1 :]
        )
        if (has_pos and has_neg) or has_disj:
            return ThoughtBox(
                speech_act=ACT_ASK_YN,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=ent_id,
                element_id=el_id,
                polarity=0,
                unknown_kind="unresolved_difference",
                surface_element=resolved_el_surf,
            )
        return None

    def _match_direct_content_yn(
        self,
        *,
        prop: Proposition,
        ent_id: int,
        el_id: int,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        registry: ConceptRegistry | None,
        resolved_el_surf: str,
        allow_spec_mismatch: bool,
    ) -> ThoughtBox | None:
        """Match `ACT_ASK_YN` against `ent_id`'s direct claims using normalized content tokens."""
        if el_id == REL_IS_A:
            return None
        matches = [
            m for m in ltm.match_content_claims(
                ent_id, el_id, registry, target_entity_id=prop.target_entity_id
            )
            if not (prop.utterance_id > 0 and m[0].utterance_id == prop.utterance_id)
            and not self._is_cross_speaker_personality_diff(m[0], prop)
        ]
        if not matches:
            return None
        all_ent_toks: set[str] = set()
        if registry is not None:
            for ec in ltm.entity_elements.get(ent_id, ()):
                if ec < 0:
                    continue
                act_ec = [c for c in ltm.active_claims(ent_id, ec) if c.polarity > 0]
                if not act_ec:
                    continue
                all_ent_toks.update(registry.element_tokens.get(ec, ()))
                for c_ec in act_ec:
                    if c_ec.target_entity_id is not None:
                        t_nm = registry.concept_name(c_ec.target_entity_id)
                        if t_nm and t_nm != "?":
                            for pc in t_nm.strip().lower().split():
                                if pc:
                                    all_ent_toks.add(pc)

        def _diff_span_len(ds: set[str]) -> int:
            if not ds:
                return 0
            non_num = sum(1 for t in ds if not t.isdigit())
            return non_num if non_num > 0 else len(ds)

        for old_c, shared, q_diff, c_diff in matches:
            old_surf = (
                registry.concept_name(old_c.target_entity_id)
                if (old_c.element_id == REL_IS_A and old_c.target_entity_id is not None and registry is not None)
                else (registry.element_surface(old_c.element_id) if registry is not None else resolved_el_surf)
            )
            q_nums_c = {
                unicodedata.numeric(ch)
                for t in q_diff for ch in t
                if unicodedata.numeric(ch, None) is not None
            }
            c_nums_c = {
                unicodedata.numeric(ch)
                for t in c_diff for ch in t
                if unicodedata.numeric(ch, None) is not None
            }
            if q_nums_c:
                num_contra_ok = (
                    bool(c_nums_c)
                    and q_nums_c.isdisjoint(c_nums_c)
                    and max(_diff_span_len(q_diff), _diff_span_len(c_diff)) <= 6
                )
            else:
                num_contra_ok = (
                    not q_diff
                    or not c_diff
                    or (min(_diff_span_len(q_diff), _diff_span_len(c_diff)) <= 2 and max(_diff_span_len(q_diff), _diff_span_len(c_diff)) <= 3)
                )
            if (
                prop.polarity < 0
                and old_c.polarity > 0
                and len(shared) >= 1
                and num_contra_ok
            ):
                return ThoughtBox(
                    speech_act=ACT_ASK_YN,
                    epistemic_state=STATE_CONTRADICTORY,
                    meta_class=META_CONTRADICTORY,
                    entity_id=ent_id,
                    element_id=old_c.element_id,
                    polarity=old_c.polarity,
                    answer_entity_id=old_c.target_entity_id,
                    evidence_turns=[old_c.turn_id] if old_c.turn_id > 0 and old_c.doc_id == "chat" else [],
                    evidence_docs=[old_c.doc_id],
                    surface_element=old_surf,
                    tension_trace=(1.0, 0.0, 0.0, 0.0),
                )
            shared_nums_m = {
                unicodedata.numeric(ch)
                for t in shared for ch in t
                if unicodedata.numeric(ch, None) is not None
            }
            q_nums_m = {
                unicodedata.numeric(ch)
                for t in q_diff for ch in t
                if unicodedata.numeric(ch, None) is not None
            }
            c_nums_m = {
                unicodedata.numeric(ch)
                for t in c_diff for ch in t
                if unicodedata.numeric(ch, None) is not None
            }
            is_spec_swap = (
                bool(q_diff)
                and bool(c_diff)
                and q_diff.isdisjoint(c_diff)
                and not (bool(shared_nums_m) and not q_nums_m and not c_nums_m)
                and (
                    (bool(q_nums_m) and bool(c_nums_m) and q_nums_m.isdisjoint(c_nums_m))
                    or (len(shared) >= 2 and min(len(q_diff), len(c_diff)) <= 2 and len(q_diff) <= 3 and len(c_diff) <= 5)
                    or (min(len(q_diff), len(c_diff)) == 1 and max(len(q_diff), len(c_diff)) <= 2)
                )
                and not q_diff.issubset(all_ent_toks)
            )
            has_stronger_shared = any(len(sh_m) >= 2 for _, sh_m, _, _ in matches)
            if prop.polarity == 0 and not is_spec_swap and (
                not q_diff
                or (len(shared) >= 2 and q_diff.issubset(all_ent_toks))
                or (len(shared) >= 2 and len(q_diff) <= 3 and len(c_diff) <= 8)
                or (
                    not has_stronger_shared
                    and prop.target_entity_id is None
                    and old_c.target_entity_id is None
                    and len(shared) == 1
                    and bool(c_nums_m)
                    and not q_nums_m
                    and len(q_diff) <= 2
                    and len(c_diff) <= 5
                    and old_c.polarity > 0
                )
            ):
                return self._reify_and_verify(
                    prop=replace(prop, element_id=old_c.element_id, target_entity_id=old_c.target_entity_id),
                    ev_claims=[old_c],
                    pol=old_c.polarity,
                    provenance="direct",
                    rule_id="content_token_match",
                    direction="direct",
                    relation_id=old_c.element_id if old_c.target_entity_id is not None else None,
                    desk=desk,
                    ltm=ltm,
                    resolved_el_surf=old_surf,
                    epistemic_state=STATE_KNOWN,
                )

        if allow_spec_mismatch and not any(not qd2 for _, _, qd2, _ in matches):
            for old_c, shared, q_diff, c_diff in matches:
                shared_nums_c = {
                    unicodedata.numeric(ch)
                    for t in shared for ch in t
                    if unicodedata.numeric(ch, None) is not None
                }
                q_nums = {
                    unicodedata.numeric(ch)
                    for t in q_diff for ch in t
                    if unicodedata.numeric(ch, None) is not None
                }
                c_nums = {
                    unicodedata.numeric(ch)
                    for t in c_diff for ch in t
                    if unicodedata.numeric(ch, None) is not None
                }
                has_num_mismatch = (
                    len(shared) >= 1
                    and bool(q_nums)
                    and bool(c_nums)
                    and q_nums.isdisjoint(c_nums)
                    and len(q_diff) <= 3
                    and len(c_diff) <= 12
                )
                ent_nm_yn_low = (
                    registry.concept_name(ent_id).strip().lower()
                    if registry is not None
                    else ""
                )
                raw_q_toks_yn = (
                    registry.element_tokens.get(el_id, ())
                    if (registry is not None and el_id is not None and el_id >= 0)
                    else ()
                )
                raw_c_toks_yn = (
                    registry.element_tokens.get(old_c.element_id, ())
                    if (registry is not None and old_c.element_id >= 0)
                    else ()
                )
                raw_both_have_self_ent = bool(
                    ent_nm_yn_low
                    and ent_nm_yn_low != "?"
                    and any(
                        t.lower() == ent_nm_yn_low
                        or (len(ent_nm_yn_low) >= 2 and ent_nm_yn_low in t.lower())
                        for t in raw_q_toks_yn
                    )
                    and any(
                        t.lower() == ent_nm_yn_low
                        or (len(ent_nm_yn_low) >= 2 and ent_nm_yn_low in t.lower())
                        for t in raw_c_toks_yn
                    )
                )
                if (
                    prop.polarity == 0
                    and old_c.polarity > 0
                    and len(shared) >= 1
                    and not raw_both_have_self_ent
                    and bool(q_diff)
                    and bool(c_diff)
                    and q_diff.isdisjoint(c_diff)
                    and not (bool(shared_nums_c) and not q_nums and not c_nums)
                    and (
                        (len(shared) >= 2 and min(len(q_diff), len(c_diff)) <= 2 and len(q_diff) <= 3 and len(c_diff) <= 5)
                        or (min(len(q_diff), len(c_diff)) == 1 and max(len(q_diff), len(c_diff)) <= 2)
                        or has_num_mismatch
                    )
                    and not q_diff.issubset(all_ent_toks)
                ):
                    return self._reify_and_verify(
                        prop=replace(prop, element_id=old_c.element_id, target_entity_id=prop.target_entity_id),
                        ev_claims=[old_c],
                        pol=-1,
                        provenance="direct",
                        rule_id="content_specifier_mismatch",
                        direction="direct",
                        relation_id=old_c.element_id if prop.target_entity_id is not None else None,
                        desk=desk,
                        ltm=ltm,
                        resolved_el_surf=resolved_el_surf,
                        epistemic_state=STATE_KNOWN,
                    )
        return None

    def process(
        self,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        *,
        silent: bool = False,
        registry: ConceptRegistry | None = None,
        controller: MetacognitiveController | None = None,
    ) -> ThoughtBox:
        self._last_obs_win_claim = None
        self._last_obs_sel_atom = None
        self._last_obs_sel_rel = -1
        self._last_obs_sel_prob = 0.0
        self._last_obs_sel_probs = None
        tb = self._process_impl(
            prop,
            desk,
            ltm,
            silent=silent,
            registry=registry,
            controller=controller,
        )
        if prop.speech_act == ACT_ASK_YN and not silent:
            resolved_el_surf = ""
            if prop.element_id is not None and prop.element_id != REL_IS_A:
                if prop.surface_element and prop.polarity >= 0:
                    resolved_el_surf = prop.surface_element
                elif registry is not None and prop.element_id in registry.element_surfaces:
                    resolved_el_surf = registry.element_surfaces[prop.element_id]
                else:
                    resolved_el_surf = prop.surface_element
            tb = self._finalize_epistemic_yn(
                prop, desk, ltm, registry, resolved_el_surf, tb, controller=controller
            )
        return tb

    def _process_impl(
        self,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        *,
        silent: bool = False,
        registry: ConceptRegistry | None = None,
        controller: MetacognitiveController | None = None,
    ) -> ThoughtBox:
        # Resolve omitted subject from recent desk focus when applicable
        if (
            prop.entity_id is None
            and not prop.block_zero_anaphora
            and prop.speech_act in (ACT_ASSERT, ACT_ASK_YN, ACT_ASK_WH, ACT_REVISE)
        ):
            prop.entity_id = desk.active_entity_id

        if not silent:
            desk.record(prop)
        if registry is not None and prop.element_id is not None and prop.element_id != REL_IS_A and prop.surface_element:
            registry.register_element_surface(prop.element_id, prop.surface_element, prefer=(prop.polarity >= 0))

        resolved_el_surf = ""
        if prop.element_id is not None and prop.element_id != REL_IS_A:
            if prop.surface_element and prop.polarity >= 0:
                resolved_el_surf = prop.surface_element
            elif registry is not None and prop.element_id in registry.element_surfaces:
                resolved_el_surf = registry.element_surfaces[prop.element_id]
            else:
                resolved_el_surf = prop.surface_element

        if prop.is_topic_frame:
            return ThoughtBox(
                speech_act=ACT_SOCIAL,
                epistemic_state=STATE_SOCIAL,
                meta_class=META_SOLVABLE,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                evidence_turns=[prop.turn_id],
                surface_element=resolved_el_surf,
            )

        if prop.speech_act in (ACT_SOCIAL, ACT_INVITE):
            return ThoughtBox(
                speech_act=prop.speech_act,
                epistemic_state=STATE_SOCIAL,
                meta_class=META_SOLVABLE,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                evidence_turns=[prop.turn_id],
                surface_element=resolved_el_surf,
            )

        if prop.is_condition_obs and prop.speech_act in (ACT_ASSERT, ACT_REVISE):
            obs_subj = (
                prop.condition_subject
                or (registry.concept_name(prop.entity_id) if (registry is not None and prop.entity_id is not None) else "")
            ).strip()
            obs_txt = (prop.condition_text or prop.raw_text or "").strip()
            if obs_txt:
                ltm.episode_conditions.append(
                    (obs_subj, obs_txt, prop.polarity if prop.polarity != 0 else 1, (prop.raw_text or "").strip())
                )
            return ThoughtBox(
                speech_act=ACT_ASSERT,
                epistemic_state=STATE_ACCEPT,
                meta_class=META_SOLVABLE,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                polarity=prop.polarity if prop.polarity != 0 else 1,
                evidence_turns=[prop.turn_id],
                surface_element=resolved_el_surf,
            )

        # Pending conflict resolution (verification-gated belief revision)
        if not silent and desk.pending_conflict is not None and prop.speech_act in (ACT_REVISE, ACT_ASSERT):
            pending_prop, old_claim = desk.pending_conflict
            same_slot = (
                prop.entity_id == old_claim.entity_id
                and prop.element_id == old_claim.element_id
                and prop.target_entity_id == old_claim.target_entity_id
            )
            is_opp_same_slot = (
                pending_prop.entity_id == old_claim.entity_id
                and pending_prop.element_id == old_claim.element_id
                and pending_prop.target_entity_id == old_claim.target_entity_id
                and pending_prop.polarity == -old_claim.polarity
            )
            if (
                not same_slot
                and not (prop.utterance_id > 0 and prop.utterance_id == pending_prop.utterance_id)
                and prop.entity_id == pending_prop.entity_id
                and prop.polarity < 0
                and pending_prop.element_id is not None
                and prop.element_id is not None
                and prop.element_id != REL_IS_A
                and registry is not None
            ):
                pend_toks = set(registry.element_tokens.get(pending_prop.element_id, ()))
                prop_toks = set(registry.element_tokens.get(prop.element_id, ()))
                if prop.element_id == pending_prop.element_id or (
                    pend_toks
                    and prop_toks
                    and any(ltm._token_match_pair(pt, qt) for pt in pend_toks for qt in prop_toks)
                ):
                    desk.pending_conflict = None
            if is_opp_same_slot and same_slot:
                if prop.polarity != 0:
                    rev_surf = resolved_el_surf
                    if not rev_surf and pending_prop.surface_element:
                        rev_surf = pending_prop.surface_element
                    if prop.polarity == pending_prop.polarity:
                        new_rec = ClaimRecord(
                            entity_id=pending_prop.entity_id,
                            element_id=pending_prop.element_id,
                            polarity=pending_prop.polarity,
                            target_entity_id=pending_prop.target_entity_id,
                            speaker_id=prop.speaker_id,
                            turn_id=prop.turn_id,
                            doc_id=prop.doc_id,
                            raw_text=pending_prop.raw_text or prop.raw_text,
                            utterance_id=pending_prop.utterance_id or prop.utterance_id,
                            memory_layer=old_claim.memory_layer,
                        )
                        ltm.supersede_claim(old_claim, new_rec, registry=registry)
                        desk.pending_conflict = None
                        return ThoughtBox(
                            speech_act=ACT_REVISE,
                            epistemic_state=STATE_REVISED,
                            meta_class=META_SOLVABLE,
                            entity_id=new_rec.entity_id,
                            element_id=new_rec.element_id,
                            polarity=new_rec.polarity,
                            evidence_turns=[prop.turn_id, old_claim.turn_id],
                            surface_element=rev_surf,
                        )
                    if prop.polarity == old_claim.polarity:
                        desk.pending_conflict = None
                        return ThoughtBox(
                            speech_act=ACT_REVISE,
                            epistemic_state=STATE_KNOWN,
                            meta_class=META_SOLVABLE,
                            entity_id=old_claim.entity_id,
                            element_id=old_claim.element_id,
                            polarity=old_claim.polarity,
                            evidence_turns=[old_claim.turn_id],
                            surface_element=rev_surf,
                        )
            else:
                reaffirm_old = (
                    prop.entity_id == old_claim.entity_id
                    and prop.element_id == old_claim.element_id
                    and prop.target_entity_id == old_claim.target_entity_id
                    and prop.polarity == old_claim.polarity
                )
                if (
                    not reaffirm_old
                    and registry is not None
                    and prop.entity_id == old_claim.entity_id
                    and prop.polarity == old_claim.polarity
                    and prop.element_id is not None
                    and old_claim.element_id is not None
                    and prop.element_id >= 0
                    and old_claim.element_id >= 0
                ):
                    for mc, msh, mqd, mcd in ltm.match_content_claims(
                        prop.entity_id, prop.element_id, registry, target_entity_id=prop.target_entity_id
                    ):
                        if mc is not old_claim:
                            continue
                        mq_nums = {
                            unicodedata.numeric(ch)
                            for t in (msh | mqd) for ch in t
                            if unicodedata.numeric(ch, None) is not None
                        }
                        mc_nums = {
                            unicodedata.numeric(ch)
                            for t in (msh | mcd) for ch in t
                            if unicodedata.numeric(ch, None) is not None
                        }
                        if (
                            (
                                len(msh) >= 2
                                and min(len(mqd), len(mcd)) <= 1
                                and (not mq_nums or not mc_nums or mq_nums == mc_nums)
                            )
                            or (len(msh) >= 1 and bool(mq_nums) and mq_nums == mc_nums and len(mqd) <= 1)
                        ):
                            reaffirm_old = True
                            break
                if not reaffirm_old and registry is not None and prop.entity_id == old_claim.entity_id and prop.polarity > 0 and old_claim.polarity > 0:
                    q_sc_t = registry.element_tokens.get(prop.element_id, ()) if (prop.element_id is not None and prop.element_id >= 0) else ()
                    c_sc_t = registry.element_tokens.get(old_claim.element_id, ()) if (old_claim.element_id is not None and old_claim.element_id >= 0) else ()
                    if (
                        len(q_sc_t) == 1
                        and len(c_sc_t) == 1
                        and not c_sc_t[0].isascii()
                        and len(c_sc_t[0]) >= 2
                        and (c_sc_t[0].startswith(q_sc_t[0]) or q_sc_t[0].startswith(c_sc_t[0]))
                    ):
                        reaffirm_old = True
                pend_toks_cr = (
                    set(registry.element_tokens.get(pending_prop.element_id, ()))
                    if (registry is not None and pending_prop.element_id is not None and pending_prop.element_id >= 0)
                    else set()
                )
                prop_toks_cr = (
                    set(registry.element_tokens.get(prop.element_id, ()))
                    if (registry is not None and prop.element_id is not None and prop.element_id >= 0)
                    else set()
                )
                is_distinct_replacement = not (
                    pend_toks_cr
                    and prop_toks_cr
                    and any(ltm._token_match_pair(pt, qt) for pt in pend_toks_cr for qt in prop_toks_cr)
                )
                matches_pending_alt = False
                if (
                    prop.utterance_id > 0
                    and pending_prop.utterance_id > 0
                    and prop.utterance_id != pending_prop.utterance_id
                    and prop.entity_id == old_claim.entity_id
                    and pending_prop.polarity < 0
                    and old_claim.polarity > 0
                    and prop.polarity > 0
                    and prop.element_id is not None
                    and prop.element_id != REL_IS_A
                    and prop.element_id != old_claim.element_id
                    and is_distinct_replacement
                ):
                    if any(
                        not r.superseded and r.utterance_id == pending_prop.utterance_id and r.polarity > 0
                        for r in ltm.claims.get((old_claim.entity_id, prop.element_id), ())
                    ):
                        matches_pending_alt = True
                    elif registry is not None:
                        for mc_r, msh_r, _, _ in ltm.match_content_claims(
                            old_claim.entity_id, prop.element_id, registry, target_entity_id=prop.target_entity_id
                        ):
                            if mc_r.utterance_id == pending_prop.utterance_id and mc_r.polarity > 0 and len(msh_r) >= 1:
                                matches_pending_alt = True
                                break
                confirm_replacement = matches_pending_alt
                if confirm_replacement:
                    rev_surf_cr = resolved_el_surf or prop.surface_element
                    new_rec_cr = ClaimRecord(
                        entity_id=prop.entity_id,
                        element_id=prop.element_id,
                        polarity=prop.polarity,
                        target_entity_id=prop.target_entity_id,
                        speaker_id=prop.speaker_id,
                        turn_id=prop.turn_id,
                        doc_id=prop.doc_id,
                        raw_text=prop.raw_text or pending_prop.raw_text,
                        utterance_id=prop.utterance_id,
                        memory_layer=old_claim.memory_layer,
                    )
                    ltm.supersede_claim(old_claim, new_rec_cr, registry=registry)
                    for tgt_id in list(ltm.is_a.get(old_claim.entity_id, ())):
                        r_isa = ltm.is_a_claims.get((old_claim.entity_id, tgt_id))
                        if r_isa is None or r_isa.superseded or r_isa.turn_id != old_claim.turn_id or r_isa.polarity <= 0:
                            continue
                        t_nm = registry.concept_name(tgt_id).strip().lower() if registry is not None else ""
                        if pend_toks_cr and t_nm and t_nm != "?" and any(
                            pt in t_nm or ltm._token_match_pair(pt, t_nm) for pt in pend_toks_cr
                        ):
                            ltm.is_a[old_claim.entity_id].discard(tgt_id)
                            stale_isa = ltm.is_a_claims.pop((old_claim.entity_id, tgt_id), None)
                            if stale_isa is not None:
                                stale_isa.superseded = True
                    desk.pending_conflict = None
                    return ThoughtBox(
                        speech_act=ACT_REVISE,
                        epistemic_state=STATE_REVISED,
                        meta_class=META_SOLVABLE,
                        entity_id=new_rec_cr.entity_id,
                        element_id=new_rec_cr.element_id,
                        polarity=new_rec_cr.polarity,
                        evidence_turns=[
                            t for t, d in ((prop.turn_id, prop.doc_id), (old_claim.turn_id, old_claim.doc_id))
                            if t > 0 and d == "chat"
                        ],
                        evidence_text=new_rec_cr.raw_text,
                        evidence_polarity=new_rec_cr.polarity,
                        evidence_source_frame=new_rec_cr.source_frame,
                        surface_element=rev_surf_cr,
                    )
                confirm_pending = (
                    prop.source_frame != "hearsay_or_draft"
                    and (
                        old_claim.memory_layer != LAYER_KNOWLEDGE
                        or old_claim.source_frame == "hearsay_or_draft"
                        or prop.speaker_id == old_claim.speaker_id
                    )
                    and prop.entity_id == pending_prop.entity_id
                    and prop.element_id == pending_prop.element_id
                    and (
                        prop.target_entity_id == pending_prop.target_entity_id
                        or (
                            prop.element_id == REL_IS_A
                            and registry is not None
                            and prop.target_entity_id is not None
                            and pending_prop.target_entity_id is not None
                            and any(
                                ltm._token_match_pair(t1, t2)
                                for t1 in registry.concept_tokens.get(prop.target_entity_id, ())
                                for t2 in registry.concept_tokens.get(pending_prop.target_entity_id, ())
                            )
                        )
                    )
                    and prop.polarity == pending_prop.polarity
                    and (prop.speech_act == ACT_REVISE or (prop.utterance_id > 0 and prop.utterance_id != pending_prop.utterance_id))
                )
                if reaffirm_old:
                    desk.pending_conflict = None
                    old_el_surf = resolved_el_surf or (registry.element_surface(old_claim.element_id) if registry is not None else "")
                    return ThoughtBox(
                        speech_act=ACT_REVISE,
                        epistemic_state=STATE_KNOWN,
                        meta_class=META_SOLVABLE,
                        entity_id=old_claim.entity_id,
                        element_id=old_claim.element_id,
                        polarity=old_claim.polarity,
                        evidence_turns=[old_claim.turn_id] if old_claim.turn_id > 0 and old_claim.doc_id == "chat" else [],
                        evidence_docs=[old_claim.doc_id],
                        surface_element=old_el_surf,
                    )
                if confirm_pending:
                    rev_surf = resolved_el_surf or pending_prop.surface_element
                    new_rec = ClaimRecord(
                        entity_id=pending_prop.entity_id,
                        element_id=pending_prop.element_id,
                        polarity=pending_prop.polarity,
                        target_entity_id=prop.target_entity_id if prop.target_entity_id is not None else pending_prop.target_entity_id,
                        speaker_id=prop.speaker_id,
                        turn_id=prop.turn_id,
                        doc_id=prop.doc_id,
                        raw_text=pending_prop.raw_text or prop.raw_text,
                        utterance_id=pending_prop.utterance_id or prop.utterance_id,
                        memory_layer=old_claim.memory_layer,
                    )
                    ltm.supersede_claim(old_claim, new_rec, registry=registry)
                    if registry is not None and old_claim.element_id != REL_IS_A:
                        old_sc_toks = set(registry.element_tokens.get(old_claim.element_id, ()))
                        if len(old_sc_toks) == 1:
                            for tgt_sc in list(ltm.is_a.get(old_claim.entity_id, ())):
                                r_isa_sc = ltm.is_a_claims.get((old_claim.entity_id, tgt_sc))
                                if r_isa_sc is not None and not r_isa_sc.superseded and r_isa_sc.turn_id == old_claim.turn_id:
                                    tgt_sc_toks = set(registry.concept_tokens.get(tgt_sc, ()))
                                    if tgt_sc_toks & old_sc_toks:
                                        ltm.is_a[old_claim.entity_id].discard(tgt_sc)
                                        stale_sc = ltm.is_a_claims.pop((old_claim.entity_id, tgt_sc), None)
                                        if stale_sc is not None:
                                            stale_sc.superseded = True
                    desk.pending_conflict = None
                    return ThoughtBox(
                        speech_act=ACT_REVISE,
                        epistemic_state=STATE_REVISED,
                        meta_class=META_SOLVABLE,
                        entity_id=new_rec.entity_id,
                        element_id=new_rec.element_id,
                        polarity=new_rec.polarity,
                        evidence_turns=[t for t, d in ((prop.turn_id, prop.doc_id), (old_claim.turn_id, old_claim.doc_id)) if t > 0 and d == "chat"],
                        evidence_text=new_rec.raw_text,
                        evidence_polarity=new_rec.polarity,
                        evidence_source_frame=new_rec.source_frame,
                        surface_element=rev_surf,
                    )

        if prop.entity_id is None or prop.element_id is None:
            if prop.speech_act == ACT_ASK_YN:
                self._last_atomic_diag = {"candidate_atom_count": 0, "min_unrelated_prob": 0.0, "best_prob": 0.0}
                # The matcher reads the clause itself, so an unfilled subject/predicate slot does not stop it.
                tb_atomic_unslotted = self._atomic_answer_yn(prop, desk, ltm, registry, resolved_el_surf)
                if tb_atomic_unslotted is not None:
                    return tb_atomic_unslotted
            return ThoughtBox(
                speech_act=prop.speech_act,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                confidence=0.0,
                unknown_kind="missing_property" if (prop.speech_act == ACT_ASK_WH and prop.element_id is None) else "",
                candidate_atom_count=int(self._last_atomic_diag.get("candidate_atom_count", 0)) if prop.speech_act == ACT_ASK_YN else 0,
                min_unrelated_prob=float(self._last_atomic_diag.get("min_unrelated_prob", 0.0)) if prop.speech_act == ACT_ASK_YN else 0.0,
                raw_match_confidence=float(self._last_atomic_diag.get("best_prob", 0.0)) if prop.speech_act == ACT_ASK_YN else 0.0,
                atomic_match_attempted=bool(prop.speech_act == ACT_ASK_YN and self.atomic_matcher is not None),
                surface_element=resolved_el_surf,
            )

        ent_id, el_id = prop.entity_id, prop.element_id

        if prop.speech_act in (ACT_ASSERT, ACT_REVISE):
            if prop.explicit_uncertain and ent_id is not None:
                ltm.explicit_uncertain_entities.add(ent_id)
            if prop.target_entity_id is not None:
                existing, ev = ltm.relation_state(ent_id, el_id, prop.target_entity_id)
            else:
                existing, ev = ltm.belief_state(ent_id, el_id)
            if existing != 0 and prop.polarity != 0 and existing == -prop.polarity:
                same_persp_ev = [
                    c for c in ev
                    if not self._is_cross_speaker_personality_diff(c, prop) and self._same_condition_scope(c, prop)
                ]
                if same_persp_ev:
                    old_rec = same_persp_ev[0]
                    if not silent and prop.source_frame != "hearsay_or_draft" and self._can_supersede(old_rec, prop, depth=0):
                        rev_rec_d = ClaimRecord(
                            entity_id=ent_id,
                            element_id=el_id,
                            polarity=prop.polarity,
                            target_entity_id=prop.target_entity_id,
                            speaker_id=prop.speaker_id,
                            turn_id=prop.turn_id,
                            doc_id=prop.doc_id,
                            raw_text=prop.raw_text,
                            utterance_id=prop.utterance_id,
                            memory_layer=old_rec.memory_layer,
                            source_frame="direct",
                            condition_subject=prop.condition_subject,
                            condition_text=prop.condition_text,
                            condition_exclusive=prop.condition_exclusive,
                        )
                        ltm.supersede_claim(old_rec, rev_rec_d, registry=registry)
                        desk.pending_conflict = None
                        return ThoughtBox(
                            speech_act=ACT_REVISE,
                            epistemic_state=STATE_REVISED,
                            meta_class=META_SOLVABLE,
                            entity_id=ent_id,
                            element_id=el_id,
                            polarity=prop.polarity,
                            evidence_turns=[prop.turn_id, old_rec.turn_id],
                            evidence_docs=[prop.doc_id],
                            evidence_text=rev_rec_d.raw_text,
                            evidence_polarity=rev_rec_d.polarity,
                            evidence_source_frame=rev_rec_d.source_frame,
                            surface_element=resolved_el_surf,
                        )
                    if not silent and prop.source_frame != "hearsay_or_draft" and not (
                        desk.pending_conflict is not None
                        and prop.utterance_id > 0
                        and desk.pending_conflict[0].utterance_id == prop.utterance_id
                        and prop.element_id == REL_IS_A
                    ):
                        desk.pending_conflict = (prop, old_rec)
                    return ThoughtBox(
                        speech_act=ACT_ASSERT,
                        epistemic_state=STATE_CONTRADICTORY,
                        meta_class=META_CONTRADICTORY,
                        entity_id=ent_id,
                        element_id=el_id,
                        polarity=existing,
                        evidence_turns=[c.turn_id for c in same_persp_ev if c.turn_id > 0 and c.doc_id == "chat"],
                        evidence_docs=[c.doc_id for c in same_persp_ev],
                        evidence_text=old_rec.raw_text,
                        evidence_polarity=old_rec.polarity,
                        evidence_source_frame=old_rec.source_frame,
                        surface_element=resolved_el_surf,
                    )
            if prop.target_entity_id is not None and el_id == REL_IS_A and existing == 0 and prop.polarity > 0 and registry is not None:
                ent_comp_toks = registry.concept_tokens.get(ent_id, ())
                new_cat_toks = registry.concept_tokens.get(prop.target_entity_id, ())
                if len(ent_comp_toks) >= 2 and 1 <= len(new_cat_toks) <= 2:
                    for (sub_k, cat_k), old_isa in list(ltm.is_a_claims.items()):
                        if (
                            sub_k != ent_id
                            or cat_k == prop.target_entity_id
                            or old_isa.superseded
                            or old_isa.polarity <= 0
                            or old_isa.doc_id != "chat"
                            or self._is_cross_speaker_personality_diff(old_isa, prop)
                            or (prop.turn_id > 0 and old_isa.turn_id >= prop.turn_id)
                        ):
                            continue
                        old_cat_toks = registry.concept_tokens.get(cat_k, ())
                        if len(old_cat_toks) != 1:
                            continue
                        if any(
                            ltm._token_match_pair(nt, ot)
                            or (
                                not nt.isascii()
                                and not ot.isascii()
                                and len(nt) >= 1
                                and (ot.startswith(nt) or nt.startswith(ot))
                            )
                            for nt in new_cat_toks
                            for ot in old_cat_toks
                        ):
                            continue
                        scalar_preds = [
                            c_sc
                            for (ek_s, lk_s), recs_s in ltm.claims.items()
                            if ek_s == ent_id and lk_s != REL_IS_A
                            for c_sc in recs_s
                            if not c_sc.superseded
                            and c_sc.polarity > 0
                            and c_sc.doc_id == "chat"
                            and c_sc.turn_id == old_isa.turn_id
                            and len(registry.element_tokens.get(lk_s, ())) == 1
                            and registry.element_tokens[lk_s][0] == old_cat_toks[0]
                        ]
                        if not scalar_preds:
                            continue
                        old_sc_rec = scalar_preds[-1]
                        # Rollback unconfirmed same-utterance positive claims on `ent_id` so LTM stays clean
                        if prop.utterance_id > 0:
                            cid_s = ltm._cid_key(ent_id)
                            for el_rb in list(ltm.entity_elements.get(ent_id, ())):
                                if el_rb < 0:
                                    continue
                                rb_recs = ltm.claims.get((ent_id, el_rb), ())
                                changed_rb = False
                                for r_rb in rb_recs:
                                    if not r_rb.superseded and r_rb.utterance_id == prop.utterance_id:
                                        r_rb.superseded = True
                                        changed_rb = True
                                if changed_rb and not ltm.active_claims(ent_id, el_rb):
                                    ltm.entity_elements[ent_id].discard(el_rb)
                                    ltm.lattice.evidence.pop((cid_s, ltm._el_key(el_rb)), None)
                        old_sc_surf = registry.concept_name(cat_k) or registry.element_surface(old_sc_rec.element_id)
                        pend_pred_prop = next(
                            (
                                p_s for p_s in reversed(desk.propositions)
                                if p_s is not prop
                                and p_s.utterance_id == prop.utterance_id
                                and prop.utterance_id > 0
                                and p_s.entity_id == ent_id
                                and p_s.element_id != REL_IS_A
                                and p_s.speech_act == ACT_ASSERT
                            ),
                            prop,
                        )
                        if not silent:
                            desk.pending_conflict = (pend_pred_prop, old_sc_rec)
                        return ThoughtBox(
                            speech_act=ACT_ASSERT,
                            epistemic_state=STATE_CONTRADICTORY,
                            meta_class=META_CONTRADICTORY,
                            entity_id=ent_id,
                            element_id=old_sc_rec.element_id,
                            polarity=1,
                            answer_entity_id=cat_k,
                            evidence_turns=[old_sc_rec.turn_id] if old_sc_rec.turn_id > 0 else [],
                            evidence_docs=[old_sc_rec.doc_id],
                            surface_element=old_sc_surf,
                        )
            if prop.target_entity_id is not None and el_id != REL_IS_A and existing == 0 and prop.polarity > 0:
                conf_rels = [
                    c for c in ltm.conflicting_relation_claims(ent_id, el_id, prop.target_entity_id)
                    if not (prop.utterance_id > 0 and c.utterance_id == prop.utterance_id)
                    and not self._is_cross_speaker_personality_diff(c, prop)
                ]
                if conf_rels:
                    old_rel = conf_rels[-1]
                    if not silent:
                        desk.pending_conflict = (prop, old_rel)
                    return ThoughtBox(
                        speech_act=ACT_ASSERT,
                        epistemic_state=STATE_CONTRADICTORY,
                        meta_class=META_CONTRADICTORY,
                        entity_id=ent_id,
                        element_id=el_id,
                        polarity=1,
                        answer_entity_id=old_rel.target_entity_id,
                        evidence_turns=[c.turn_id for c in conf_rels if c.turn_id > 0 and c.doc_id == "chat"],
                        evidence_docs=[c.doc_id for c in conf_rels],
                        surface_element=resolved_el_surf,
                    )
            # Check inherited belief for contradiction if innate inheritance is enabled and no direct belief exists
            use_atomic_a = self.atomic_matcher is not None and registry is not None and bool((prop.raw_text or "").strip())
            atomic_supported = False
            if use_atomic_a:
                # Inherited atoms only in dialogue: while silently reading, a subtype exception must be stored, not
                # flagged (same scope as the token-overlap inheritance check below).
                sel_a = self._atomic_select(
                    prop, ltm, registry, include_inherited=(not silent and self.enable_innate_inheritance)
                )
                eff_pol_a = (
                    (sel_a[0] * prop.polarity)
                    if (sel_a is not None and prop.affirmed_context and prop.polarity != 0)
                    else (sel_a[0] if sel_a is not None else 0)
                )
                if sel_a is not None and eff_pol_a < 0:
                    _, atom_a, _, p_a = sel_a
                    old_c = atom_a.claim
                    ev_a = list(atom_a.chain) + [old_c]
                    old_surf = registry.element_surface(old_c.element_id) or resolved_el_surf
                    if not silent and prop.source_frame != "hearsay_or_draft" and self._can_supersede(old_c, prop, depth=atom_a.depth):
                        rev_rec_a = ClaimRecord(
                            entity_id=ent_id,
                            element_id=el_id,
                            polarity=prop.polarity if prop.polarity != 0 else 1,
                            target_entity_id=prop.target_entity_id,
                            speaker_id=prop.speaker_id,
                            turn_id=prop.turn_id,
                            doc_id=prop.doc_id,
                            raw_text=prop.raw_text,
                            utterance_id=prop.utterance_id,
                            memory_layer=old_c.memory_layer,
                            source_frame="direct",
                            condition_subject=prop.condition_subject,
                            condition_text=prop.condition_text,
                            condition_exclusive=prop.condition_exclusive,
                        )
                        ltm.supersede_claim(old_c, rev_rec_a, registry=registry)
                        desk.pending_conflict = None
                        return ThoughtBox(
                            speech_act=ACT_REVISE,
                            epistemic_state=STATE_REVISED,
                            meta_class=META_SOLVABLE,
                            entity_id=ent_id,
                            element_id=el_id,
                            polarity=rev_rec_a.polarity,
                            evidence_turns=[prop.turn_id, old_c.turn_id],
                            evidence_docs=[prop.doc_id],
                            evidence_text=rev_rec_a.raw_text,
                            evidence_polarity=rev_rec_a.polarity,
                            evidence_source_frame=rev_rec_a.source_frame,
                            surface_element=old_surf,
                        )
                    if not silent and prop.source_frame != "hearsay_or_draft":
                        desk.pending_conflict = (prop, old_c)
                    return ThoughtBox(
                        speech_act=ACT_ASSERT,
                        epistemic_state=STATE_CONTRADICTORY,
                        meta_class=META_CONTRADICTORY,
                        entity_id=atom_a.subject_id,
                        element_id=old_c.element_id,
                        polarity=old_c.polarity,
                        answer_entity_id=old_c.target_entity_id,
                        evidence_turns=[c.turn_id for c in ev_a if c.turn_id > 0 and c.doc_id == "chat"],
                        evidence_docs=[c.doc_id for c in ev_a],
                        evidence_text=old_c.raw_text,
                        evidence_polarity=old_c.polarity,
                        evidence_source_frame=old_c.source_frame,
                        confidence=p_a,
                        raw_match_confidence=p_a,
                        surface_element=old_surf,
                    )
                atomic_supported = sel_a is not None and eff_pol_a > 0
            if not use_atomic_a and not silent and self.enable_innate_inheritance and existing == 0 and prop.polarity != 0 and prop.target_entity_id is None:
                inh_pol, inh_ev = ltm.derive_inherited(
                    ent_id, el_id, registry=registry, target_entity_id=prop.target_entity_id
                )
                if (
                    inh_pol != 0
                    and inh_pol == -prop.polarity
                    and inh_ev
                    and not (prop.utterance_id > 0 and all(c.utterance_id == prop.utterance_id for c in inh_ev))
                ):
                    if not silent:
                        desk.pending_conflict = (prop, inh_ev[-1])
                    return ThoughtBox(
                        speech_act=ACT_ASSERT,
                        epistemic_state=STATE_CONTRADICTORY,
                        meta_class=META_CONTRADICTORY,
                        entity_id=ent_id,
                        element_id=el_id,
                        polarity=inh_pol,
                        evidence_turns=[c.turn_id for c in inh_ev if c.turn_id > 0 and c.doc_id == "chat"],
                        evidence_docs=[c.doc_id for c in inh_ev],
                        surface_element=resolved_el_surf,
                    )
            if not use_atomic_a and existing == 0 and prop.polarity != 0 and prop.target_entity_id is None and el_id != REL_IS_A:
                matches = [
                    m for m in ltm.match_content_claims(
                        ent_id, el_id, registry, target_entity_id=prop.target_entity_id
                    )
                    if not (prop.utterance_id > 0 and m[0].utterance_id == prop.utterance_id)
                    and not self._is_cross_speaker_personality_diff(m[0], prop)
                ]
                for old_c, shared, q_diff, c_diff in matches:
                    non_num_shared = sum(1 for t in shared if not t.isdigit())
                    max_opp_diff = 6 if non_num_shared >= 2 else 3
                    min_opp_diff = 2 if non_num_shared >= 2 else 1
                    opp_conflict = (
                        old_c.polarity * prop.polarity < 0
                        and len(shared) >= 1
                        and min(len(q_diff), len(c_diff)) <= min_opp_diff
                        and max(len(q_diff), len(c_diff)) <= max_opp_diff
                    )
                    q_nums = {
                        unicodedata.numeric(ch)
                        for t in q_diff for ch in t
                        if unicodedata.numeric(ch, None) is not None
                    }
                    c_nums = {
                        unicodedata.numeric(ch)
                        for t in c_diff for ch in t
                        if unicodedata.numeric(ch, None) is not None
                    }
                    has_num_conflict = (
                        len(shared) >= 1
                        and bool(q_nums)
                        and bool(c_nums)
                        and q_nums.isdisjoint(c_nums)
                        and len(q_diff) <= 3
                        and len(c_diff) <= 12
                    )
                    if prop.polarity < 0 and old_c.polarity > 0 and bool(c_diff) and bool(q_nums) and not bool(c_nums) and len(shared) == 1:
                        opp_conflict = False
                    if has_num_conflict and old_c.turn_id > 0 and registry is not None:
                        for sib_el in ltm.entity_elements.get(ent_id, ()):
                            if sib_el < 0:
                                continue
                            for sib_c in ltm.claims.get((ent_id, sib_el), ()):
                                if (
                                    sib_c is not old_c
                                    and not sib_c.superseded
                                    and sib_c.polarity > 0
                                    and sib_c.turn_id == old_c.turn_id
                                    and sib_c.doc_id == old_c.doc_id
                                ):
                                    sib_nums = {
                                        unicodedata.numeric(ch)
                                        for t in registry.element_tokens.get(sib_c.element_id, ())
                                        for ch in t
                                        if unicodedata.numeric(ch, None) is not None
                                    }
                                    if sib_nums == q_nums:
                                        has_num_conflict = False
                                        break
                            if not has_num_conflict:
                                break
                    spec_conflict = (
                        old_c.polarity > 0
                        and len(shared) >= 1
                        and bool(q_diff)
                        and bool(c_diff)
                        and q_diff.isdisjoint(c_diff)
                        and (
                            (
                                prop.polarity > 0
                                and not (bool(q_nums) ^ bool(c_nums))
                                and (
                                    (len(shared) <= 2 and len(q_diff) == 1 and len(c_diff) == 1)
                                    or (len(shared) == 1 and min(len(q_diff), len(c_diff)) == 1 and max(len(q_diff), len(c_diff)) <= 2)
                                )
                            )
                            or has_num_conflict
                        )
                    )
                    if opp_conflict or spec_conflict:
                        def _pu_reaffirms_earlier(p_u: Proposition) -> bool:
                            if (
                                p_u is prop
                                or p_u.utterance_id != prop.utterance_id
                                or p_u.speech_act not in (ACT_ASSERT, ACT_REVISE)
                                or p_u.polarity <= 0
                                or p_u.entity_id != ent_id
                                or p_u.element_id is None
                            ):
                                return False
                            if p_u.target_entity_id is not None:
                                _, ev_rel = ltm.relation_state(ent_id, p_u.element_id, p_u.target_entity_id)
                                if any(c.turn_id < old_c.turn_id and c.polarity > 0 for c in ev_rel):
                                    return True
                            if any(
                                (not c.superseded) and c.polarity > 0 and c.turn_id < old_c.turn_id
                                for c in ltm.claims.get((ent_id, p_u.element_id), ())
                            ):
                                return True
                            if p_u.element_id != REL_IS_A:
                                for c_pr, sh_pr, qd_pr, _ in ltm.match_content_claims(
                                    ent_id, p_u.element_id, registry, target_entity_id=p_u.target_entity_id
                                ):
                                    if c_pr.turn_id < old_c.turn_id and c_pr.polarity > 0 and len(sh_pr) >= 1 and len(qd_pr) <= 1:
                                        return True
                            return False

                        same_utt_pos = (
                            opp_conflict
                            and prop.polarity < 0
                            and old_c.polarity > 0
                            and old_c.doc_id == "chat"
                            and prop.speaker_id == old_c.speaker_id
                            and old_c.turn_id > 1
                            and prop.utterance_id > 0
                            and any(_pu_reaffirms_earlier(p_u) for p_u in desk.propositions)
                        )
                        if prop.source_frame != "hearsay_or_draft" and (
                            self._can_supersede(old_c, prop, depth=0) or same_utt_pos
                        ):
                            rev_rec = ClaimRecord(
                                entity_id=ent_id,
                                element_id=el_id,
                                polarity=prop.polarity,
                                target_entity_id=prop.target_entity_id,
                                speaker_id=prop.speaker_id,
                                turn_id=prop.turn_id,
                                doc_id=prop.doc_id,
                                raw_text=prop.raw_text,
                                utterance_id=prop.utterance_id,
                                memory_layer=old_c.memory_layer,
                                source_frame="direct",
                                condition_subject=prop.condition_subject,
                                condition_text=prop.condition_text,
                                condition_exclusive=prop.condition_exclusive,
                            )
                            ltm.supersede_claim(old_c, rev_rec, registry=registry)
                            desk.pending_conflict = None
                            return ThoughtBox(
                                speech_act=ACT_REVISE,
                                epistemic_state=STATE_REVISED,
                                meta_class=META_SOLVABLE,
                                entity_id=ent_id,
                                element_id=el_id,
                                polarity=prop.polarity,
                                evidence_turns=[prop.turn_id, old_c.turn_id],
                                evidence_docs=[prop.doc_id],
                                evidence_text=rev_rec.raw_text,
                                evidence_polarity=rev_rec.polarity,
                                evidence_source_frame=rev_rec.source_frame,
                                surface_element=resolved_el_surf,
                            )
                        old_surf = (
                            registry.concept_name(old_c.target_entity_id)
                            if (old_c.element_id == REL_IS_A and old_c.target_entity_id is not None and registry is not None)
                            else (registry.element_surface(old_c.element_id) if registry is not None else resolved_el_surf)
                        )
                        if not silent and prop.source_frame != "hearsay_or_draft":
                            desk.pending_conflict = (prop, old_c)
                        return ThoughtBox(
                            speech_act=ACT_ASSERT,
                            epistemic_state=STATE_CONTRADICTORY,
                            meta_class=META_CONTRADICTORY,
                            entity_id=ent_id,
                            element_id=old_c.element_id,
                            polarity=old_c.polarity,
                            answer_entity_id=old_c.target_entity_id,
                            evidence_turns=[old_c.turn_id] if old_c.turn_id > 0 and old_c.doc_id == "chat" else [],
                            evidence_docs=[old_c.doc_id],
                            evidence_text=old_c.raw_text,
                            surface_element=old_surf,
                        )
            rec = ClaimRecord(
                entity_id=ent_id,
                element_id=el_id,
                polarity=prop.polarity if prop.polarity != 0 else 1,
                target_entity_id=prop.target_entity_id,
                speaker_id=prop.speaker_id,
                turn_id=prop.turn_id,
                doc_id=prop.doc_id,
                raw_text=prop.raw_text,
                utterance_id=prop.utterance_id,
                sent_idx=prop.sent_idx,
                memory_layer=prop.memory_layer,
                surprise_score=prop.surprise_score,
                source_frame="direct" if prop.source_frame == "correction" else prop.source_frame,
                condition_subject=prop.condition_subject,
                condition_text=prop.condition_text,
                condition_exclusive=prop.condition_exclusive,
            )
            ltm.add_verified_claim(rec)
            ambig_other = ltm.detect_identity_ambiguity(ent_id) if not silent else None
            return ThoughtBox(
                speech_act=ACT_ASSERT,
                epistemic_state=STATE_ACCEPT if (existing == 0 and not atomic_supported) else STATE_KNOWN,
                meta_class=META_SOLVABLE,
                entity_id=ent_id,
                element_id=el_id,
                polarity=rec.polarity,
                answer_entity_id=prop.target_entity_id,
                evidence_turns=[prop.turn_id],
                evidence_docs=[prop.doc_id],
                unknown_kind="unverified_identity" if ambig_other is not None else "",
                candidate_concept_id=ambig_other,
                surface_element=resolved_el_surf,
            )

        if prop.speech_act == ACT_ASK_YN:
            self._last_atomic_diag = {"candidate_atom_count": 0, "min_unrelated_prob": 0.0, "best_prob": 0.0}
            if prop.target_entity_id is not None:
                direct, ev = ltm.relation_state(ent_id, el_id, prop.target_entity_id)
                win_dir = ev[-1] if ev else None
            else:
                direct, ev = ltm.belief_state(ent_id, el_id)
                all_dir = [
                    c for c in ltm.active_claims(ent_id, el_id)
                    if c.target_entity_id is None and not (prop.utterance_id > 0 and c.utterance_id == prop.utterance_id)
                ]
                win_dir = self._select_claim_by_condition(all_dir, prop, ltm, registry) if len(all_dir) > 1 else (ev[-1] if ev else None)
                if win_dir is not None and len(all_dir) > 1:
                    direct = win_dir.polarity
                    ev = [win_dir]
            use_atomic = self.atomic_matcher is not None and registry is not None and bool((prop.raw_text or "").strip())
            if direct != 0 and (
                not ev or any(not (prop.utterance_id > 0 and c.utterance_id == prop.utterance_id) for c in ev)
            ):
                dir_is_hearsay = bool(
                    (win_dir is not None and win_dir.source_frame == "hearsay_or_draft")
                    or (ev and all(c.source_frame == "hearsay_or_draft" for c in ev))
                )
                if win_dir is not None:
                    self._last_obs_win_claim = win_dir
                    self._last_obs_sel_atom = MemoryAtom(subject_id=ent_id, claim=win_dir, chain=(), depth=0)
                    self._last_obs_sel_rel = MATCH_SAME
                    self._last_obs_sel_prob = 1.0
                tb_dir = self._reify_and_verify(
                    prop=prop,
                    ev_claims=ev,
                    pol=direct,
                    provenance="direct",
                    rule_id="direct_lookup",
                    direction="direct",
                    relation_id=el_id if prop.target_entity_id is not None else None,
                    desk=desk,
                    ltm=ltm,
                    resolved_el_surf=resolved_el_surf,
                    epistemic_state=STATE_KNOWN,
                )
                tb_dir = self._attach_claim_evidence(tb_dir, win_dir, registry)
                if dir_is_hearsay and use_atomic:
                    tb_atomic_ov = self._atomic_answer_yn(prop, desk, ltm, registry, resolved_el_surf)
                    if tb_atomic_ov is not None and tb_atomic_ov.evidence_source_frame != "hearsay_or_draft":
                        return tb_atomic_ov
                return tb_dir

            if use_atomic:
                tb_atomic = self._atomic_answer_yn(prop, desk, ltm, registry, resolved_el_surf)
                if tb_atomic is not None:
                    return tb_atomic

            tb_direct_content = None if use_atomic else self._match_direct_content_yn(
                prop=prop,
                ent_id=ent_id,
                el_id=el_id,
                desk=desk,
                ltm=ltm,
                registry=registry,
                resolved_el_surf=resolved_el_surf,
                allow_spec_mismatch=False,
            )
            if tb_direct_content is not None:
                return tb_direct_content

            tb_sub_conflict = None if use_atomic else self._detect_subtype_conflict_yn(
                ent_id=ent_id,
                el_id=el_id,
                ltm=ltm,
                registry=registry,
                resolved_el_surf=resolved_el_surf,
            )
            if tb_sub_conflict is not None:
                return tb_sub_conflict

            if prop.target_entity_id is not None:
                rel_der, ev_rel, rel_rule = ltm.derive_relation_by_induced_rules(ent_id, el_id, prop.target_entity_id)
                if rel_der != 0 and rel_rule is not None:
                    if ev_rel:
                        self._last_obs_win_claim = ev_rel[-1]
                    return self._reify_and_verify(
                        prop=prop,
                        ev_claims=ev_rel,
                        pol=rel_der,
                        provenance=rel_rule.provenance,
                        rule_id=rel_rule.rule_id,
                        direction="forward",
                        relation_id=el_id,
                        desk=desk,
                        ltm=ltm,
                        resolved_el_surf=resolved_el_surf,
                        epistemic_state=STATE_DERIVED,
                        confidence=rel_rule.confidence,
                    )

            ind_pol, ind_ev, ind_rule = ltm.derive_by_induced_rules(ent_id, el_id)
            if ind_pol == 0 and registry is not None:
                cand_name = registry.element_surface(el_id)
                target_cid = registry.surface_to_concept.get(cand_name) or registry.surface_to_concept.get(registry.element_name(el_id))
                if target_cid is not None:
                    ind_pol, ind_ev, ind_rule = ltm.derive_relation_by_induced_rules(ent_id, REL_IS_A, target_cid)
            if ind_pol != 0 and ind_rule is not None:
                leaf_ev = ind_ev[-1] if ind_ev else None
                if leaf_ev is not None:
                    self._last_obs_win_claim = leaf_ev
                tb_ind = self._reify_and_verify(
                    prop=prop,
                    ev_claims=ind_ev,
                    pol=ind_pol,
                    provenance=ind_rule.provenance,
                    rule_id=ind_rule.rule_id,
                    direction="forward",
                    relation_id=ind_rule.rel1,
                    desk=desk,
                    ltm=ltm,
                    resolved_el_surf=resolved_el_surf,
                    epistemic_state=STATE_DERIVED,
                    confidence=ind_rule.confidence,
                )
                return self._attach_claim_evidence(tb_ind, leaf_ev, registry)

            if self.enable_innate_inheritance:
                derived, ev_d = ltm.derive_inherited(
                    ent_id, el_id, registry=registry, target_entity_id=prop.target_entity_id,
                    content_match=not use_atomic,
                )
                if derived != 0:
                    leaf_ev = ev_d[-1] if ev_d else None
                    if leaf_ev is not None:
                        self._last_obs_win_claim = leaf_ev
                    if leaf_ev is not None:
                        sib_inh = [
                            c for c in ltm.active_claims(leaf_ev.entity_id, leaf_ev.element_id)
                            if c.target_entity_id == leaf_ev.target_entity_id
                        ]
                        if len(sib_inh) > 1:
                            picked_inh = self._select_claim_by_condition(sib_inh, prop, ltm, registry)
                            if picked_inh is not None:
                                leaf_ev = picked_inh
                                derived = picked_inh.polarity
                                ev_d = ev_d[:-1] + [picked_inh]
                    tb_inh = self._reify_and_verify(
                        prop=prop,
                        ev_claims=ev_d,
                        pol=derived,
                        provenance="innate",
                        rule_id="innate_is_a_inheritance",
                        direction="forward",
                        relation_id=REL_IS_A,
                        desk=desk,
                        ltm=ltm,
                        resolved_el_surf=resolved_el_surf,
                        epistemic_state=STATE_DERIVED,
                    )
                    return self._attach_claim_evidence(tb_inh, leaf_ev, registry)

            if prop.target_entity_id is not None and el_id != REL_IS_A:
                conf_rels = [
                    c for c in ltm.conflicting_relation_claims(ent_id, el_id, prop.target_entity_id)
                    if not (prop.utterance_id > 0 and c.utterance_id == prop.utterance_id)
                ]
                if conf_rels:
                    old_rel = conf_rels[-1]
                    q_tgt_nm = registry.concept_name(prop.target_entity_id) if registry is not None else ""
                    rel_surf_q = (
                        f"{resolved_el_surf} {q_tgt_nm}".strip()
                        if (q_tgt_nm and q_tgt_nm != "?" and q_tgt_nm not in resolved_el_surf)
                        else resolved_el_surf
                    )
                    tb_rel = self._reify_and_verify(
                        prop=replace(prop, target_entity_id=old_rel.target_entity_id),
                        ev_claims=conf_rels,
                        pol=-1,
                        provenance="direct",
                        rule_id="functional_relation_conflict",
                        direction="direct",
                        relation_id=el_id,
                        desk=desk,
                        ltm=ltm,
                        resolved_el_surf=rel_surf_q,
                        epistemic_state=STATE_KNOWN,
                    )
                    tb_rel.answer_entity_id = old_rel.target_entity_id
                    return tb_rel

            tb_spec_or_content = None if use_atomic else self._match_direct_content_yn(
                prop=prop,
                ent_id=ent_id,
                el_id=el_id,
                desk=desk,
                ltm=ltm,
                registry=registry,
                resolved_el_surf=resolved_el_surf,
                allow_spec_mismatch=True,
            )
            if tb_spec_or_content is not None:
                return tb_spec_or_content

            # Comma-framed topic-NP recall for short zero-overlap ACT_ASK_YN (`タコの血の色、覚えていますか？` / `The color of octopus blood, do you remember?`)
            if not silent and registry is not None:
                q_toks_yn = registry.element_tokens.get(el_id, ()) if (el_id is not None and el_id >= 0) else ()
                has_num_yn = any(ch.isdigit() for ch in (prop.raw_text or ""))
                prop_raw_st = (prop.raw_text or "").strip()
                has_same_clause_yn = any(
                    p2 is not prop
                    and p2.utterance_id == prop.utterance_id
                    and prop.utterance_id > 0
                    and (p2.raw_text or "").strip() == prop_raw_st
                    for p2 in desk.propositions
                )
                ent_has_ltm_yn = ent_id is not None and (bool(ltm.entity_elements.get(ent_id)) or bool(ltm.is_a.get(ent_id)))
                has_same_utt_conflict = (
                    desk.pending_conflict is not None
                    and prop.utterance_id > 0
                    and desk.pending_conflict[0].utterance_id == prop.utterance_id
                )
                if len(q_toks_yn) <= 2 and not has_num_yn and not has_same_clause_yn and not has_same_utt_conflict:
                    for p_prev in reversed(desk.propositions):
                        p_prev_st = (p_prev.raw_text or "").strip()
                        prev_ent_yn = p_prev.entity_id
                        ent_ok_yn = (
                            prev_ent_yn is not None
                            and (prev_ent_yn == ent_id or not ent_has_ltm_yn)
                        )
                        if (
                            p_prev is not prop
                            and p_prev.speech_act == ACT_ASSERT
                            and p_prev_st != prop_raw_st
                            and p_prev.utterance_id > 0
                            and p_prev.utterance_id == prop.utterance_id
                            and (prop.sent_idx < 0 or p_prev.sent_idx < 0 or p_prev.sent_idx == prop.sent_idx)
                            and ent_ok_yn
                            and p_prev.element_id is not None
                            and p_prev.element_id >= 0
                            and not p_prev_st.endswith(("。", ".", "!", "！", "?", "？"))
                        ):
                            yn_topic_matches = sorted(
                                (
                                    m
                                    for m in ltm.match_content_claims(prev_ent_yn, p_prev.element_id, registry)
                                    if not (prop.utterance_id > 0 and m[0].utterance_id == prop.utterance_id)
                                    and m[0].polarity > 0
                                    and bool(m[3])
                                ),
                                key=lambda m: len(m[1]),
                                reverse=True,
                            )
                            if yn_topic_matches:
                                old_c = yn_topic_matches[0][0]
                                old_surf = registry.element_surface(old_c.element_id) or resolved_el_surf
                                return ThoughtBox(
                                    speech_act=ACT_ASK_WH,
                                    epistemic_state=STATE_KNOWN,
                                    meta_class=META_SOLVABLE,
                                    entity_id=prev_ent_yn,
                                    element_id=old_c.element_id,
                                    polarity=old_c.polarity,
                                    answer_entity_id=old_c.target_entity_id,
                                    evidence_turns=[old_c.turn_id] if old_c.turn_id > 0 and old_c.doc_id == "chat" else [],
                                    evidence_docs=[old_c.doc_id],
                                    surface_element=old_surf,
                                )
                            elif p_prev.is_topic_frame:
                                prev_ent_nm = registry.concept_name(prev_ent_yn) if registry is not None else ""
                                p_prev_extra = (
                                    [
                                        t
                                        for t in registry.element_tokens.get(p_prev.element_id, ())
                                        if not (
                                            prev_ent_nm
                                            and prev_ent_nm != "?"
                                            and (
                                                ltm._token_match_pair(t, prev_ent_nm)
                                                or t.lower() in prev_ent_nm.lower()
                                            )
                                        )
                                    ]
                                    if registry is not None
                                    else []
                                )
                                n_ent_claims = sum(
                                    1
                                    for (eid_k, lid_k), recs in ltm.claims.items()
                                    if eid_k == prev_ent_yn
                                    and lid_k != REL_IS_A
                                    and any((not r.superseded) and r.polarity > 0 and r.doc_id == "chat" for r in recs)
                                )
                                if n_ent_claims <= 1 or len(p_prev_extra) <= 1:
                                    rec_tf = self._open_chat_recall_tb(
                                        prop=prop,
                                        ent_id=prev_ent_yn,
                                        resolved_el_surf=resolved_el_surf,
                                        ltm=ltm,
                                        registry=registry,
                                        el_id=el_id,
                                        utt_props=list(desk.propositions),
                                    )
                                    if rec_tf is not None:
                                        return rec_tf

            # Open conversational recall: if `ent_id` has prior chat claims and structural companion topic/WH frames occur in this utterance, surface the remembered fact.
            has_same_utt_conf_rc = (
                desk.pending_conflict is not None
                and prop.utterance_id > 0
                and desk.pending_conflict[0].utterance_id == prop.utterance_id
            )
            if not silent and ent_id is not None and not has_same_utt_conf_rc and any(
                p2 is not prop
                and p2.utterance_id > 0
                and p2.utterance_id == prop.utterance_id
                and p2.entity_id == ent_id
                and (
                    (
                        p2.is_topic_frame
                        and (prop.sent_idx < 0 or p2.sent_idx < 0 or p2.sent_idx == prop.sent_idx)
                        and (p2.element_id is None or p2.element_id == REL_IS_A)
                    )
                    or (
                        p2.speech_act == ACT_ASK_WH
                        and (p2.element_id is None or p2.element_id == REL_IS_A)
                    )
                )
                for p2 in desk.propositions
            ):
                rec_tb = self._open_chat_recall_tb(
                    prop=prop, ent_id=ent_id, resolved_el_surf=resolved_el_surf, ltm=ltm, registry=registry, el_id=el_id,
                    utt_props=list(desk.propositions),
                )
                if rec_tb is not None:
                    return rec_tb

            # Ambiguous/unknown -> select informative follow-up element via O(1)-bounded Shannon EIG
            if not silent:
                ltm.record_unknown_query(ent_id, el_id)
            desk_ents = [p.entity_id for p in desk.propositions if p.entity_id is not None]
            if not desk_ents:
                desk_ents = list(ltm.entity_elements.keys())[:32]
            cand_entities = list(dict.fromkeys(desk_ents + [ent_id]))[-32:]
            inq = ltm.best_eig_inquiry(cand_entities, exclude_element=el_id)
            return ThoughtBox(
                speech_act=ACT_ASK_YN,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=ent_id,
                element_id=el_id,
                inquiry_element_id=inq,
                confidence=0.0,
                unknown_kind="missing_property",
                candidate_atom_count=int(self._last_atomic_diag.get("candidate_atom_count", 0)) if use_atomic else 0,
                min_unrelated_prob=float(self._last_atomic_diag.get("min_unrelated_prob", 0.0)) if use_atomic else 0.0,
                raw_match_confidence=float(self._last_atomic_diag.get("best_prob", 0.0)) if use_atomic else 0.0,
                atomic_match_attempted=bool(use_atomic and self.atomic_matcher is not None),
                surface_element=resolved_el_surf,
                provenance_trace=(0.0, 0.0, 0.0, 0.0),
                tension_trace=(0.0, 1.0, 0.0, 0.0),
            )

        if prop.speech_act == ACT_ASK_WH:
            ans, ev_w, is_der = ltm.lookup_wh(ent_id, el_id)
            if ans is not None:
                return ThoughtBox(
                    speech_act=ACT_ASK_WH,
                    epistemic_state=STATE_DERIVED if is_der else STATE_KNOWN,
                    meta_class=META_SOLVABLE,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=1,
                    answer_entity_id=ans,
                    evidence_turns=[c.turn_id for c in ev_w if c.turn_id > 0 and c.doc_id == "chat"],
                    evidence_docs=[c.doc_id for c in ev_w],
                    surface_element=resolved_el_surf,
                    provenance_trace=(0.80, 0.0, 0.0, 0.25) if is_der else (1.0, 0.0, 0.0, 0.0),
                )
            if el_id != REL_IS_A:
                q_toks_2 = registry.element_tokens.get(el_id, ()) if registry is not None else ()

                def _is_parallel_slot_wh(m: tuple[ClaimRecord, set[str], set[str], set[str]]) -> bool:
                    if (
                        registry is None
                        or m[0].target_entity_id is not None
                        or len(m[1]) != 1
                        or len(m[2]) != 1
                        or len(m[3]) != 1
                        or len(q_toks_2) != 2
                    ):
                        return False
                    c_toks_2 = registry.element_tokens.get(m[0].element_id, ())
                    return len(c_toks_2) == 2 and any(
                        ltm._token_match_pair(q_toks_2[i], c_toks_2[i]) for i in (0, 1)
                    )

                wh_matches = [
                    m
                    for m in ltm.match_content_claims(ent_id, el_id, registry)
                    if not (prop.utterance_id > 0 and m[0].utterance_id == prop.utterance_id)
                    and m[0].polarity > 0
                    and (
                        (len(m[1]) >= 2 and len(m[2]) <= 3)
                        or (
                            len(m[1]) == 1
                            and (
                                not m[2]
                                or (
                                    len(m[2]) <= 2
                                    and any(unicodedata.numeric(ch, None) is not None for t in m[3] for ch in t)
                                )
                                or _is_parallel_slot_wh(m)
                            )
                        )
                    )
                    and (bool(m[3]) or m[0].target_entity_id is not None)
                ]
                if wh_matches:
                    old_c, _, _, c_diff_wh = wh_matches[0]
                    old_surf = registry.element_surface(old_c.element_id) if registry is not None else resolved_el_surf
                    if registry is not None and c_diff_wh:
                        ord_novel = [t for t in registry.element_tokens.get(old_c.element_id, ()) if t in c_diff_wh]
                        if ord_novel and old_surf and not old_surf.lower().startswith(ord_novel[0].lower()):
                            old_surf = f"{' '.join(ord_novel[:3])} {old_surf}".strip()
                    return ThoughtBox(
                        speech_act=ACT_ASK_WH,
                        epistemic_state=STATE_KNOWN,
                        meta_class=META_SOLVABLE,
                        entity_id=ent_id,
                        element_id=old_c.element_id,
                        polarity=old_c.polarity,
                        answer_entity_id=old_c.target_entity_id,
                        evidence_turns=[old_c.turn_id] if old_c.turn_id > 0 and old_c.doc_id == "chat" else [],
                        evidence_docs=[old_c.doc_id],
                        surface_element=old_surf,
                    )

            # Iterative Conceptual Scratchpad Loop for explanatory/abductive WH queries (`Why(entity, element, pol)`)
            if not silent:
                cand_goals: list[tuple[int, int, int]] = []
                if ent_id is not None and el_id is not None and el_id != REL_IS_A:
                    known_pol, _ = ltm.belief_state(ent_id, el_id)
                    if prop.polarity != 0 or known_pol != 0:
                        cand_goals.append((ent_id, el_id, prop.polarity if prop.polarity != 0 else known_pol))
                    elif registry is not None:
                        for old_c, sh_w, qd_w, _ in ltm.match_content_claims(ent_id, el_id, registry):
                            if sh_w and (not qd_w or len(sh_w) >= 2):
                                gk_m = (ent_id, old_c.element_id, old_c.polarity)
                                if gk_m not in cand_goals:
                                    cand_goals.append(gk_m)
                                break
                    if ltm.causal_graph.edges and registry is not None:
                        g_toks_w = set(registry.element_tokens.get(el_id, ()))
                        if g_toks_w:
                            causal_scored: list[tuple[float, int, int, int]] = []
                            for outs_c in ltm.causal_graph.edges.values():
                                for dst_el_c, dst_pol_c in outs_c:
                                    if dst_pol_c == 0:
                                        continue
                                    d_toks_c = set(registry.element_tokens.get(dst_el_c, ()))
                                    if not d_toks_c:
                                        continue
                                    hits_c = sum(
                                        1 for gt in g_toks_w
                                        if any(ltm._token_match_pair(gt, dt) for dt in d_toks_c)
                                    )
                                    ratio_c = hits_c / float(max(1, min(len(g_toks_w), len(d_toks_c))))
                                    if hits_c >= 1 and ratio_c >= 0.5:
                                        causal_scored.append((ratio_c, hits_c, dst_el_c, dst_pol_c))
                            causal_scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                            for _, _, dst_el_c, dst_pol_c in causal_scored[:2]:
                                gk_c = (ent_id, dst_el_c, dst_pol_c)
                                if gk_c not in cand_goals:
                                    cand_goals.append(gk_c)
                ent_has_ltm = ent_id is not None and bool(ltm.entity_elements.get(ent_id))
                is_anaphoric_wh = (
                    ent_id is None
                    or el_id is None
                    or el_id == REL_IS_A
                    or not ent_has_ltm
                    or any(
                        p is not prop and p.speech_act == ACT_ASSERT and p.turn_id == prop.turn_id
                        for p in desk.propositions
                    )
                )
                recent_asserts = (
                    [
                        p for p in desk.propositions
                        if p is not prop
                        and p.speech_act == ACT_ASSERT
                        and p.entity_id is not None
                        and p.element_id is not None
                        and p.element_id != REL_IS_A
                        and p.polarity != 0
                        and (prop.turn_id <= 0 or p.turn_id >= max(1, prop.turn_id - 1))
                    ]
                    if is_anaphoric_wh
                    else []
                )
                recent_asserts.sort(key=lambda p: (1 if p.polarity < 0 else 0, p.turn_id), reverse=True)
                for p_a in recent_asserts:
                    assert p_a.entity_id is not None and p_a.element_id is not None
                    gk = (p_a.entity_id, p_a.element_id, p_a.polarity)
                    if gk not in cand_goals:
                        cand_goals.append(gk)

                if cand_goals and (ltm.causal_graph.edges or len(ltm.claims) >= 4):
                    engine = IterativeConceptualEngine(ltm.causal_graph)
                    expanded_goals: list[tuple[int, int, int]] = []
                    for g_ent, g_el, g_pol in cand_goals[:2]:
                        if (g_ent, g_el, g_pol) not in expanded_goals:
                            expanded_goals.append((g_ent, g_el, g_pol))
                        if registry is not None:
                            for old_c, sh_g, qd_g, cd_g in ltm.match_content_claims(g_ent, g_el, registry):
                                if sh_g and not qd_g and not cd_g:
                                    alt_g = (g_ent, old_c.element_id, g_pol)
                                    if alt_g not in expanded_goals:
                                        expanded_goals.append(alt_g)
                            g_toks = registry.element_tokens.get(g_el) or set()
                            if g_toks and ltm.causal_graph.edges:
                                dst_cands = {
                                    dst_el
                                    for outs in ltm.causal_graph.edges.values()
                                    for dst_el, dst_pol in outs
                                    if dst_pol != 0 and (g_pol == 0 or dst_pol == g_pol)
                                }
                                for dst_el in sorted(dst_cands):
                                    d_toks = registry.element_tokens.get(dst_el) or set()
                                    if not d_toks:
                                        continue
                                    hits = sum(
                                        1 for gt in g_toks
                                        if any(ltm._token_match_pair(gt, dt) for dt in d_toks)
                                    )
                                    if hits >= 1 and (hits == len(g_toks) or hits == len(d_toks)):
                                        alt_dst = (g_ent, dst_el, g_pol)
                                        if alt_dst not in expanded_goals:
                                            expanded_goals.append(alt_dst)
                    for g_ent, g_el, g_pol in expanded_goals[:5]:
                        loop_res = engine.run(ltm, g_ent, g_el, g_pol, controller=controller)
                        if loop_res.closed_explanation:
                            desk.last_loop_result = loop_res
                            desk.active_entity_id = g_ent
                            g_surf = registry.element_surface(g_el) if registry is not None else resolved_el_surf
                            return ThoughtBox(
                                speech_act=ACT_ASK_WH,
                                epistemic_state=STATE_DERIVED,
                                meta_class=META_SOLVABLE,
                                entity_id=g_ent,
                                element_id=g_el,
                                polarity=g_pol,
                                confidence=loop_res.final_provenance.directness,
                                surface_element=g_surf,
                                inference_provenance=(
                                    "abductive_hypothesis"
                                    if loop_res.final_provenance.is_self_constructed >= 0.5
                                    else "causal_chain"
                                ),
                                rule_id="iterative_conceptual_loop",
                                provenance_trace=tuple(loop_res.final_provenance.to_list()),  # type: ignore[arg-type]
                                tension_trace=tuple(loop_res.final_tension.to_list()),        # type: ignore[arg-type]
                                loop_chain_elements=list(loop_res.active_chain_elements),
                                loop_dual_elements=list(loop_res.dual_tradeoff_elements),
                            )

            if not silent and ent_id is not None:
                q_toks_wh = (
                    registry.element_tokens.get(el_id, ())
                    if (registry is not None and el_id is not None and el_id >= 0)
                    else ()
                )
                if (
                    el_id == REL_IS_A
                    or not q_toks_wh
                    or any(
                        p2 is not prop
                        and p2.utterance_id > 0
                        and p2.utterance_id == prop.utterance_id
                        and p2.speech_act == ACT_ASK_YN
                        and p2.entity_id == ent_id
                        for p2 in desk.propositions
                    )
                ):
                    rec_tb = self._open_chat_recall_tb(
                        prop=prop, ent_id=ent_id, resolved_el_surf=resolved_el_surf, ltm=ltm, registry=registry, el_id=el_id,
                        utt_props=list(desk.propositions),
                    )
                    if rec_tb is not None:
                        return rec_tb

            return ThoughtBox(
                speech_act=ACT_ASK_WH,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=ent_id,
                element_id=el_id,
                confidence=0.0,
                surface_element=resolved_el_surf,
                provenance_trace=(0.0, 0.0, 0.0, 0.0),
                tension_trace=(0.0, 1.0, 0.0, 0.0),
            )

        return ThoughtBox(
            speech_act=prop.speech_act,
            epistemic_state=STATE_UNKNOWN,
            meta_class=META_AMBIGUOUS,
            entity_id=ent_id,
            element_id=el_id,
            confidence=0.0,
            surface_element=resolved_el_surf,
        )

    def read_document(
        self,
        props: Iterable[Proposition],
        desk: WorkingDesk,
        ltm: LongTermMemory,
        doc_id: str,
        *,
        memory_layer: str | None = None,
    ) -> dict:
        """Silently ingest non-dialogue text propositions into LongTermMemory under `memory_layer`."""
        eff_layer = memory_layer if memory_layer in VALID_LTM_LAYERS else default_layer_for_doc(doc_id)
        accepted = 0
        contradictions = 0
        prev_active = desk.active_entity_id
        desk.active_entity_id = None
        last_doc_ent: int | None = None
        for p in props:
            p.doc_id = doc_id
            p.memory_layer = eff_layer
            if p.entity_id is not None:
                last_doc_ent = p.entity_id
            elif not p.block_zero_anaphora and last_doc_ent is not None:
                p.entity_id = last_doc_ent
            tb = self.process(p, desk, ltm, silent=True)
            if tb.epistemic_state == STATE_CONTRADICTORY:
                contradictions += 1
            elif tb.epistemic_state in (STATE_ACCEPT, STATE_KNOWN):
                accepted += 1
        desk.active_entity_id = prev_active
        return {
            "doc_id": doc_id,
            "memory_layer": eff_layer,
            "accepted": accepted,
            "contradictions_held": contradictions,
        }


class TransitionEngine:
    """Before->after world rule induction backed by real ProtoMindV2 (Phase 1-10 tests preserved untouched)."""

    def __init__(self, model: ProtoMindV2 | None = None, cfg: ModelConfigV2 | None = None) -> None:
        self.model = model if model is not None else ProtoMindV2(cfg or ModelConfigV2())

    def induce_transition(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        query_x: torch.Tensor,
        query_edges: torch.Tensor,
        query_mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Run ProtoMindV2 directly on <= 8x4 boards or project dynamic workspaces onto 8x4 slots."""
        _, _, N, F_dim = support_x.shape
        if N <= MAX_ENTITIES and F_dim <= NUM_ATTRS:
            sx, sy, qx = support_x, support_y, query_x
            se, sm, qe, qm = support_edges, support_mask, query_edges, query_mask
            if N < MAX_ENTITIES or F_dim < NUM_ATTRS:
                # Pad safely to (MAX_ENTITIES, NUM_ATTRS)
                B, K = sx.shape[:2]
                pad_n = MAX_ENTITIES - N
                pad_f = NUM_ATTRS - F_dim
                if pad_f > 0:
                    sx = torch.cat([sx, torch.zeros(*sx.shape[:3], pad_f, dtype=sx.dtype, device=sx.device)], dim=-1)
                    sy = torch.cat([sy, torch.zeros(*sy.shape[:3], pad_f, dtype=sy.dtype, device=sy.device)], dim=-1)
                    qx = torch.cat([qx, torch.zeros(*qx.shape[:2], pad_f, dtype=qx.dtype, device=qx.device)], dim=-1)
                if pad_n > 0:
                    sx = torch.cat([sx, torch.zeros(B, K, pad_n, NUM_ATTRS, dtype=sx.dtype, device=sx.device)], dim=2)
                    sy = torch.cat([sy, torch.zeros(B, K, pad_n, NUM_ATTRS, dtype=sy.dtype, device=sy.device)], dim=2)
                    sm = torch.cat([sm, torch.zeros(B, K, pad_n, dtype=sm.dtype, device=sm.device)], dim=2)
                    qx = torch.cat([qx, torch.zeros(B, pad_n, NUM_ATTRS, dtype=qx.dtype, device=qx.device)], dim=1)
                    qm = torch.cat([qm, torch.zeros(B, pad_n, dtype=qm.dtype, device=qm.device)], dim=1)
                    se_p = torch.zeros(B, K, MAX_ENTITIES, MAX_ENTITIES, dtype=se.dtype, device=se.device)
                    se_p[:, :, :N, :N] = se
                    se = se_p
                    qe_p = torch.zeros(B, MAX_ENTITIES, MAX_ENTITIES, dtype=qe.dtype, device=qe.device)
                    qe_p[:, :N, :N] = qe
                    qe = qe_p
            return self.model(
                sx.long().clamp(0, ATTR_CARD - 1),
                sy.long().clamp(0, ATTR_CARD - 1),
                se.long().clamp(0, NUM_EDGE_TYPES - 1),
                sm.bool(),
                qx.long().clamp(0, ATTR_CARD - 1),
                qe.long().clamp(0, NUM_EDGE_TYPES - 1),
                qm.bool(),
                **kwargs,
            )

        # Dynamic workspace adapter: select top-MAX_ENTITIES changed/active entities and top-NUM_ATTRS attributes
        chg_score = (support_x != support_y).float().sum(dim=(1, 3)) + query_x.ne(0).float().sum(dim=-1)
        chg_score = chg_score.masked_fill(~query_mask.bool(), -1.0)
        top_nodes = torch.topk(chg_score, k=MAX_ENTITIES, dim=1).indices   # (B, 8)

        attr_score = (support_x != support_y).float().sum(dim=(1, 2)) + query_x.ne(0).float().sum(dim=1)
        top_attrs = torch.topk(attr_score, k=min(NUM_ATTRS, F_dim), dim=1).indices   # (B, <=4)
        B, K = support_x.shape[:2]

        b_idx = torch.arange(B, device=support_x.device)
        sx_s = support_x[b_idx[:, None, None], torch.arange(K, device=support_x.device)[None, :, None], top_nodes[:, None, :]]
        sy_s = support_y[b_idx[:, None, None], torch.arange(K, device=support_x.device)[None, :, None], top_nodes[:, None, :]]
        sm_s = support_mask[b_idx[:, None, None], torch.arange(K, device=support_x.device)[None, :, None], top_nodes[:, None, :]]
        qx_s = query_x[b_idx[:, None], top_nodes]
        qm_s = query_mask[b_idx[:, None], top_nodes]

        a_idx = top_attrs[:, None, None, :].expand(B, K, MAX_ENTITIES, -1)
        sx_p = sx_s.gather(-1, a_idx).long().clamp(0, ATTR_CARD - 1)
        sy_p = sy_s.gather(-1, a_idx).long().clamp(0, ATTR_CARD - 1)
        qx_p = qx_s.gather(-1, top_attrs[:, None, :].expand(B, MAX_ENTITIES, -1)).long().clamp(0, ATTR_CARD - 1)

        se_row = support_edges[b_idx[:, None, None], torch.arange(K, device=support_x.device)[None, :, None], top_nodes[:, None, :]]
        se_p = se_row.gather(-1, top_nodes[:, None, None, :].expand(B, K, MAX_ENTITIES, MAX_ENTITIES)).long().clamp(0, NUM_EDGE_TYPES - 1)
        qe_row = query_edges[b_idx[:, None], top_nodes]
        qe_p = qe_row.gather(-1, top_nodes[:, None, :].expand(B, MAX_ENTITIES, MAX_ENTITIES)).long().clamp(0, NUM_EDGE_TYPES - 1)

        return self.model(sx_p, sy_p, se_p, sm_s.bool(), qx_p, qe_p, qm_s.bool(), **kwargs)


class ProtoMindCore:
    """Single-system unified ProtoMind facade integrating KnowledgeEngine, LongTermMemory, and TransitionEngine."""

    def __init__(
        self,
        transition_cfg: ModelConfigV2 | None = None,
        *,
        init_transition: bool = True,
        enable_innate_inheritance: bool = True,
    ) -> None:
        self.registry = ConceptRegistry()
        self.desk = WorkingDesk(capacity=32)
        self.ltm = LongTermMemory()
        self.knowledge = KnowledgeEngine(enable_innate_inheritance=enable_innate_inheritance)
        # productive endings for morphological meta-cognition (empty = off); handed to whichever LTM is current
        self.morph_suffixes: frozenset[str] = frozenset()
        self._transition_cfg = transition_cfg
        self._transition: TransitionEngine | None = TransitionEngine(cfg=transition_cfg) if init_transition else None

    @property
    def transition(self) -> TransitionEngine:
        if self._transition is None:
            self._transition = TransitionEngine(cfg=self._transition_cfg)
        return self._transition

    @transition.setter
    def transition(self, value: TransitionEngine) -> None:
        self._transition = value

    def refresh_morph_hypotheses(self, *, extra_cids: Iterable[int | None] = ()) -> dict[str, int]:
        self.ltm.morph_suffixes = self.morph_suffixes
        return self.ltm.refresh_morph_hypotheses(self.registry, extra_cids=extra_cids)

    def _cid_in_ltm(self, cid: int) -> bool:
        if cid in self.ltm.entity_elements or cid in self.ltm.is_a:
            return True
        if any(cid in pars for pars in self.ltm.is_a.values()):
            return True
        return any(
            not rec.superseded and rec.target_entity_id == cid
            for recs in self.ltm.relations.values()
            for rec in recs
        )

    def step(self, prop: Proposition, *, controller: MetacognitiveController | None = None) -> ThoughtBox:
        extra_cids = [c for c in (prop.entity_id, prop.target_entity_id) if c is not None]
        newly_seen = [c for c in extra_cids if not self._cid_in_ltm(c)]
        if self.morph_suffixes:
            self.refresh_morph_hypotheses(extra_cids=extra_cids)
        tb = self.knowledge.process(
            prop, self.desk, self.ltm, silent=False, registry=self.registry, controller=controller
        )
        if prop.speech_act in (ACT_ASK_YN, ACT_ASK_WH) and prop.entity_id is not None and tb.query_entity_id is None:
            tb.query_entity_id = prop.entity_id
        if newly_seen:
            orphan_cids = {c for c in newly_seen if not self._cid_in_ltm(c)}
            if orphan_cids:
                for pk in [
                    k for k, st in self.ltm.tentative_identity_pairs.items()
                    if st == "TENTATIVE_MORPH" and (k[0] in orphan_cids or k[1] in orphan_cids)
                ]:
                    self.ltm.tentative_identity_pairs.pop(pk, None)
        return tb

    def add_causal_link(
        self,
        src_el: int,
        src_pol: int,
        dst_el: int,
        dst_pol: int,
        weight: float = 1.0,
    ) -> None:
        """Register a directional influence link `(src_el, src_pol) -> (dst_el, dst_pol)` in `LongTermMemory`."""
        self.ltm.causal_graph.add_link(src_el, src_pol, dst_el, dst_pol, weight=weight)

    def run_conceptual_loop(
        self,
        goal_entity_id: int,
        goal_element_id: int,
        goal_polarity: int = -1,
        *,
        controller: MetacognitiveController | None = None,
        tentative_associations: list[tuple[int, int, int]] | None = None,
        greedy: bool = True,
        temperature: float = 1.0,
    ) -> ConceptualLoopResult:
        """Execute the multi-step `IterativeConceptualEngine` on `self.ltm` and record onto `self.desk`."""
        engine = IterativeConceptualEngine(self.ltm.causal_graph)
        res = engine.run(
            self.ltm,
            goal_entity_id,
            goal_element_id,
            goal_polarity,
            controller=controller,
            tentative_associations=tentative_associations,
            greedy=greedy,
            temperature=temperature,
        )
        self.desk.last_loop_result = res
        return res

    def induce_rules(self, **kwargs) -> list[InducedRule]:
        """Induce explicit variable rules from observed chains in LTM using MDL compression."""
        return self.ltm.induce_rules(**kwargs)

    def add_meta_constraint(self, constraint: MetaConstraint) -> None:
        """Add a declarative meta-level verification rule applied to reified WorkingDesk traces."""
        self.ltm.add_meta_constraint(constraint)

    def verify_reasoning_step(
        self,
        premises: list[Proposition],
        conclusion: Proposition,
        *,
        rule_id: str = "hypothesized_step",
        provenance: str = "tentative_hypothesis",
        direction: str = "forward",
        relation_id: int | None = None,
        turn_id: int = 0,
    ) -> tuple[ThoughtBox, InferenceTrace]:
        """Reify a candidate inference step onto `WorkingDesk` and apply reflexive meta-verification."""
        ents: list[int] = []
        for pm in premises:
            if pm.entity_id is not None and pm.entity_id not in ents:
                ents.append(pm.entity_id)
            if pm.target_entity_id is not None and pm.target_entity_id not in ents:
                ents.append(pm.target_entity_id)
        if conclusion.entity_id is not None and conclusion.entity_id not in ents:
            ents.append(conclusion.entity_id)
        if conclusion.target_entity_id is not None and conclusion.target_entity_id not in ents:
            ents.append(conclusion.target_entity_id)

        tr = self.desk.record_trace(InferenceTrace(
            trace_id=0,
            turn_id=turn_id or self.desk.turn_counter + 1,
            premises=list(premises),
            conclusion=conclusion,
            rule_id=rule_id,
            provenance=provenance,
            direction=direction,
            relation_id=relation_id,
            involved_entities=ents,
        ))
        ok, violations = ReflectiveVerifier.verify(
            tr,
            self.desk,
            self.ltm,
            list(self.ltm.induced_rules.values()),
            list(self.ltm.meta_constraints.values()),
        )
        el_surf = ""
        if conclusion.element_id is not None and conclusion.element_id != REL_IS_A:
            el_surf = conclusion.surface_element or self.registry.element_surface(conclusion.element_id)

        if not ok:
            tb = ThoughtBox(
                speech_act=conclusion.speech_act,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=conclusion.entity_id,
                element_id=conclusion.element_id,
                answer_entity_id=conclusion.target_entity_id,
                confidence=0.0,
                unknown_kind="invalid_inference",
                surface_element=el_surf,
                inference_provenance="meta_rejected",
                rule_id=rule_id,
                meta_violations=violations,
            )
            return tb, tr

        tb = ThoughtBox(
            speech_act=conclusion.speech_act,
            epistemic_state=STATE_DERIVED,
            meta_class=META_SOLVABLE,
            entity_id=conclusion.entity_id,
            element_id=conclusion.element_id,
            polarity=conclusion.polarity if conclusion.polarity != 0 else 1,
            answer_entity_id=conclusion.target_entity_id,
            surface_element=el_surf,
            inference_provenance=provenance,
            rule_id=rule_id,
        )
        return tb, tr

    def resolve_identity(self, surface_a: str, surface_b: str, *, same: bool) -> ThoughtBox:
        """Resolve whether two concepts share identity (`same=True`) or differ via a latent variable (`same=False`)."""
        cid_a = self.registry.get_or_create_concept(surface_a)
        cid_b = self.registry.get_or_create_concept(surface_b)
        pk = (min(cid_a, cid_b), max(cid_a, cid_b))

        if same:
            if cid_a != cid_b:
                for surf, cid in list(self.registry.surface_to_concept.items()):
                    if cid == cid_b:
                        self.registry.bind_alias(surf, cid_a)
                for (e_c, el_id), recs in list(self.ltm.claims.items()):
                    if e_c != cid_b:
                        continue
                    for rec in recs:
                        if rec.superseded:
                            continue
                        rec.superseded = True
                        cur_pol, _ = self.ltm.belief_state(cid_a, el_id)
                        if cur_pol == 0:
                            self.ltm.add_verified_claim(ClaimRecord(
                                entity_id=cid_a,
                                element_id=el_id,
                                polarity=rec.polarity,
                                target_entity_id=rec.target_entity_id,
                                speaker_id=rec.speaker_id,
                                turn_id=rec.turn_id,
                                doc_id=rec.doc_id,
                                raw_text=rec.raw_text,
                                utterance_id=rec.utterance_id,
                                memory_layer=rec.memory_layer,
                            ))
                key_b = self.ltm._cid_key(cid_b)
                for (ck, el_s) in [k for k in self.ltm.lattice.evidence if k[0] == key_b]:
                    self.ltm.lattice.evidence.pop((ck, el_s), None)
                if key_b in self.ltm.lattice.concepts:
                    self.ltm.lattice.concept_order = [c for c in self.ltm.lattice.concept_order if c != key_b]
                    self.ltm.lattice.concepts = {c: i for i, c in enumerate(self.ltm.lattice.concept_order)}
                self.ltm.lattice._dirty = True
            self.ltm.tentative_identity_pairs[pk] = "SAME"
            return ThoughtBox(
                speech_act=ACT_REVISE,
                epistemic_state=STATE_REVISED if cid_a != cid_b else STATE_KNOWN,
                meta_class=META_SOLVABLE,
                entity_id=cid_a,
                answer_entity_id=cid_a,
                polarity=1,
            )

        self.ltm.tentative_identity_pairs[pk] = "DIFFERENT"
        bid = self.ltm.lattice.allocate_latent_difference(
            self.ltm._cid_key(cid_a),
            self.ltm._cid_key(cid_b),
        )
        return ThoughtBox(
            speech_act=ACT_REVISE,
            epistemic_state=STATE_UNKNOWN,
            meta_class=META_AMBIGUOUS,
            entity_id=cid_a,
            answer_entity_id=cid_b,
            polarity=-1,
            unknown_kind="unresolved_difference",
            candidate_concept_id=cid_b,
        )

    def what_is_unknown(self) -> list[UnknownItem]:
        """Return explicit ledger of what ProtoMind currently knows it does not know."""
        items: list[UnknownItem] = []
        lat = self.ltm.lattice

        for (ca, cb), status in sorted(self.ltm.tentative_identity_pairs.items()):
            if status != "TENTATIVE":
                continue
            va = lat.concept_block_vector(self.ltm._cid_key(ca))
            vb = lat.concept_block_vector(self.ltm._cid_key(cb))
            if va and vb and any(b in vb and va[b] == -vb[b] for b in va):
                self.ltm.tentative_identity_pairs[(ca, cb)] = "DIFFERENT"
                continue
            na = self.registry.concept_name(ca)
            nb = self.registry.concept_name(cb)
            items.append(UnknownItem(
                kind="unverified_identity",
                concept_a=ca,
                concept_b=cb,
                detail=f"same_or_different({na}, {nb})",
            ))

        for d in lat.unresolved_differences():
            ca_s, cb_s = d["concept_a"], d["concept_b"]
            ca = int(ca_s[1:]) if ca_s.startswith("c") and ca_s[1:].isdigit() else None
            cb = int(cb_s[1:]) if cb_s.startswith("c") and cb_s[1:].isdigit() else None
            na = self.registry.concept_name(ca)
            nb = self.registry.concept_name(cb)
            items.append(UnknownItem(
                kind="unresolved_difference",
                concept_a=ca,
                concept_b=cb,
                block_id=int(d["block_id"]),
                detail=f"known_different_cause_unknown({na}, {nb})",
            ))

        for ent_id, el_id in self.ltm.recent_unknown_queries:
            still_unknown = (
                ent_id is None
                or el_id is None
                or (
                    self.ltm.belief_state(ent_id, el_id)[0] == 0
                    and self.ltm.derive_by_induced_rules(ent_id, el_id)[0] == 0
                    and (not self.knowledge.enable_innate_inheritance or self.ltm.derive_inherited(ent_id, el_id)[0] == 0)
                )
            )
            if still_unknown:
                cname = self.registry.concept_name(ent_id)
                ename = self.registry.element_name(el_id)
                items.append(UnknownItem(
                    kind="missing_property",
                    concept_a=ent_id,
                    element_id=el_id,
                    detail=f"unknown_property({cname}, {ename})",
                ))

        for tr in self.desk.traces:
            if tr.status == "rejected_by_meta":
                ca = getattr(tr.conclusion, "entity_id", None)
                el_id = getattr(tr.conclusion, "element_id", None)
                items.append(UnknownItem(
                    kind="invalid_inference",
                    concept_a=ca,
                    element_id=el_id,
                    detail=f"rejected_inference({tr.rule_id}, {','.join(tr.violated_constraints)})",
                ))

        for rule in self.ltm.induced_rules.values():
            if not rule.active or not rule.exceptions:
                continue
            for exc in rule.exceptions:
                if not exc:
                    continue
                ca = exc[0]
                cb = exc[1] if len(exc) >= 2 else None
                el_id = exc[2] if (rule.kind == "prop_transfer" and len(exc) >= 3) else rule.rel1
                cname = self.registry.concept_name(ca)
                items.append(UnknownItem(
                    kind="unexplained_exception",
                    concept_a=ca,
                    concept_b=cb,
                    element_id=el_id,
                    detail=f"exception_cause_unknown({rule.rule_id}, {cname})",
                ))

        return items

    def read_document(
        self,
        props: Iterable[Proposition],
        doc_id: str,
        *,
        memory_layer: str | None = None,
    ) -> dict:
        rep = self.knowledge.read_document(props, self.desk, self.ltm, doc_id, memory_layer=memory_layer)
        if self.morph_suffixes:
            rep["morph_hypotheses"] = self.refresh_morph_hypotheses()
        return rep

    def promote_to_personality(self, rec: ClaimRecord, *, require_uncontested: bool = True) -> bool:
        return self.ltm.promote_claim(
            rec, LAYER_PERSONALITY, require_uncontested=require_uncontested, pending_conflict=self.desk.pending_conflict
        )

    def promote_to_knowledge(self, rec: ClaimRecord, *, require_uncontested: bool = True) -> bool:
        return self.ltm.promote_claim(
            rec, LAYER_KNOWLEDGE, require_uncontested=require_uncontested, pending_conflict=self.desk.pending_conflict
        )

    def consolidate_memory(
        self,
        *,
        min_confirmations: int = 2,
        min_surprise: float = 0.0,
        self_entity_ids: set[int] | None = None,
    ) -> dict[str, int]:
        return self.ltm.consolidate_episodic(
            min_confirmations=min_confirmations,
            min_surprise=min_surprise,
            self_entity_ids=self_entity_ids,
            pending_conflict=self.desk.pending_conflict,
        )

    def clear_memory_layers(self, *, exclude_layers: Iterable[str] = ()) -> dict[str, int]:
        """Reset LTM & registry while retaining active claims (and their concepts/tokens) in `exclude_layers`."""
        keep_set = {str(lyr) for lyr in exclude_layers if lyr in VALID_LTM_LAYERS}
        kept_recs: list[ClaimRecord] = [
            c
            for recs in self.ltm.claims.values()
            for c in recs
            if (not c.superseded) and (c.memory_layer in keep_set)
        ] if keep_set else []

        old_reg = self.registry
        new_reg = ConceptRegistry()
        new_ltm = LongTermMemory(lattice_cfg=self.ltm.lattice.cfg)
        self.desk.reset()

        if not kept_recs:
            self.registry = new_reg
            self.ltm = new_ltm
            return new_ltm.layer_counts()

        cid_map: dict[int, int] = {}
        el_map: dict[int, int] = {}

        def _remap_cid(old_cid: int) -> int:
            if old_cid in cid_map:
                return cid_map[old_cid]
            surf = old_reg.concept_name(old_cid)
            new_cid = new_reg.get_or_create_concept(surf)
            toks = old_reg.concept_tokens.get(old_cid)
            if toks:
                new_reg.register_concept_tokens(new_cid, toks)
            cid_map[old_cid] = new_cid
            return new_cid

        def _remap_el(old_el: int) -> int:
            if old_el == REL_IS_A:
                return REL_IS_A
            if old_el in el_map:
                return el_map[old_el]
            el_lbl = old_reg.element_name(old_el)
            new_el = new_reg.get_or_create_element(el_lbl)
            el_surf = old_reg.element_surfaces.get(old_el)
            if el_surf:
                new_reg.register_element_surface(new_el, el_surf, prefer=True)
            el_toks = old_reg.element_tokens.get(old_el)
            if el_toks:
                new_reg.register_element_tokens(new_el, el_toks)
            el_map[old_el] = new_el
            return new_el

        for rec in kept_recs:
            new_eid = _remap_cid(rec.entity_id)
            new_elid = _remap_el(rec.element_id)
            new_tgt = _remap_cid(rec.target_entity_id) if rec.target_entity_id is not None else None
            new_ltm.add_verified_claim(ClaimRecord(
                entity_id=new_eid,
                element_id=new_elid,
                polarity=rec.polarity,
                target_entity_id=new_tgt,
                speaker_id=rec.speaker_id,
                turn_id=rec.turn_id,
                doc_id=rec.doc_id,
                raw_text=rec.raw_text,
                superseded=False,
                utterance_id=rec.utterance_id,
                memory_layer=rec.memory_layer,
                surprise_score=rec.surprise_score,
                source_frame=rec.source_frame,
                condition_subject=rec.condition_subject,
                condition_text=rec.condition_text,
                condition_exclusive=rec.condition_exclusive,
            ))

        for surf, old_cid in old_reg.surface_to_concept.items():
            if old_cid in cid_map:
                new_reg.bind_alias(surf, cid_map[old_cid])

        self.registry = new_reg
        self.ltm = new_ltm
        return new_ltm.layer_counts()

    def reset_conversation(self) -> None:
        self.desk.reset()
        self.ltm.explicit_uncertain_entities.clear()
        self.ltm.chat_introduced_is_a_entities = {
            eid
            for eid in self.ltm.chat_introduced_is_a_entities
            if self.ltm.is_a.get(eid)
            and not self.ltm._has_non_chat_claims(eid)
            and not self.ltm._is_is_a_parent(eid)
        }
        self.ltm.episode_conditions.clear()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "registry.json").write_text(json.dumps(self.registry.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        (directory / "ltm.json").write_text(json.dumps(self.ltm.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(
        cls,
        directory: Path,
        transition_cfg: ModelConfigV2 | None = None,
        *,
        enable_innate_inheritance: bool = True,
    ) -> ProtoMindCore:
        core = cls(transition_cfg=transition_cfg, enable_innate_inheritance=enable_innate_inheritance)
        core.registry = ConceptRegistry.from_dict(json.loads((directory / "registry.json").read_text(encoding="utf-8")))
        core.ltm = LongTermMemory.from_dict(json.loads((directory / "ltm.json").read_text(encoding="utf-8")))
        return core
