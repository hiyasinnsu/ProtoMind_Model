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
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch

from config import ModelConfigV2
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, NUM_ATTRS, NUM_EDGE_TYPES
from models.concept_lattice import LatticeConfig, PartitionLattice
from models.protomind_v2 import (
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_SOLVABLE,
    ProtoMindV2,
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

# Reserved innate element ID for category membership ("X is a Y")
REL_IS_A = -1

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

    def to_dict(self) -> dict:
        return {
            "concept_labels": self.concept_labels,
            "surface_to_concept": self.surface_to_concept,
            "element_labels": self.element_labels,
            "surface_to_element": self.surface_to_element,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ConceptRegistry:
        reg = cls()
        reg.concept_labels = list(d["concept_labels"])
        reg.surface_to_concept = {str(k): int(v) for k, v in d["surface_to_concept"].items()}
        reg.element_labels = list(d["element_labels"])
        reg.surface_to_element = {str(k): int(v) for k, v in d["surface_to_element"].items()}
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
        }

    @classmethod
    def from_dict(cls, d: dict) -> ClaimRecord:
        return cls(**d)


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

    def to_discrete_tuple(self) -> tuple[int, int, int]:
        """Language-independent discrete tuple: (speech_act, epistemic_state, polarity_index in {0,1,2})."""
        pol_idx = 0 if self.polarity < 0 else (2 if self.polarity > 0 else 1)
        return (self.speech_act, self.epistemic_state, pol_idx)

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
    """Bounded short-term workspace tracking current conversation focus and pending contradiction."""

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = capacity
        self.propositions: deque[Proposition] = deque(maxlen=capacity)
        self.turn_texts: dict[int, str] = {}
        self.active_entity_id: int | None = None
        self.pending_conflict: tuple[Proposition, ClaimRecord] | None = None
        self.turn_counter: int = 0

    def record(self, prop: Proposition) -> None:
        self.turn_counter = max(self.turn_counter + 1, prop.turn_id)
        if prop.turn_id <= 0:
            prop.turn_id = self.turn_counter
        self.propositions.append(prop)
        if prop.raw_text:
            self.turn_texts[prop.turn_id] = prop.raw_text
        if prop.entity_id is not None:
            self.active_entity_id = prop.entity_id

    def reset(self) -> None:
        """Clear active conversation turns without touching LongTermMemory."""
        self.propositions.clear()
        self.turn_texts.clear()
        self.active_entity_id = None
        self.pending_conflict = None
        self.turn_counter = 0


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
        self.recent_unknown_queries: list[tuple[int | None, int | None]] = []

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
        if rec.target_entity_id is not None:
            self.relations[key].append(rec)
            if rec.element_id == REL_IS_A and rec.polarity >= 0:
                self.is_a[rec.entity_id].add(rec.target_entity_id)
                self.is_a_claims[(rec.entity_id, rec.target_entity_id)] = rec
                return
        if rec.element_id >= 0:
            cid_s, el_s = self._cid_key(rec.entity_id), self._el_key(rec.element_id)
            if rec.polarity > 0:
                self.lattice.observe_concept_turn(cid_s, [el_s], [])
            elif rec.polarity < 0:
                self.lattice.observe_concept_turn(cid_s, [], [el_s])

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
        act = self.active_claims(entity_id, element_id)
        if not act:
            return 0, []
        if element_id >= 0:
            st = self.lattice.state(self._cid_key(entity_id), self._el_key(element_id))
            if st != 0:
                return st, [c for c in act if c.polarity == st] or act[-1:]
        last = act[-1]
        return last.polarity, [last]

    def derive_inherited(self, entity_id: int, element_id: int, max_depth: int = 3) -> tuple[int, list[ClaimRecord]]:
        """BFS inheritance across `is_a` ancestors (`ころろ -> くじら -> うみにいる`)."""
        visited = {entity_id}
        q: deque[tuple[int, int, list[ClaimRecord]]] = deque([(entity_id, 0, [])])
        while q:
            cur, depth, chain = q.popleft()
            if cur != entity_id:
                pol, ev = self.belief_state(cur, element_id)
                if pol != 0:
                    return pol, chain + ev
            if depth >= max_depth:
                continue
            for parent in sorted(self.is_a.get(cur, ())):
                if parent not in visited:
                    visited.add(parent)
                    link = self.is_a_claims.get((cur, parent))
                    q.append((parent, depth + 1, chain + ([link] if link is not None else [])))
        return 0, []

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
                if self.tentative_identity_pairs.get(pk) == "TENTATIVE":
                    self.tentative_identity_pairs[pk] = "DIFFERENT"
                continue
            if self.tentative_identity_pairs.get(pk) in ("SAME", "DIFFERENT"):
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

    def to_dict(self) -> dict:
        all_claims = [c.to_dict() for lst in self.claims.values() for c in lst]
        return {
            "claims": all_claims,
            "tentative_identity_pairs": {f"{a},{b}": st for (a, b), st in self.tentative_identity_pairs.items()},
            "recent_unknown_queries": [[a, b] for a, b in self.recent_unknown_queries],
            "lattice": self.lattice.export_state(),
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
        ltm.recent_unknown_queries = [(a, b) for a, b in d.get("recent_unknown_queries", [])]
        if "lattice" in d:
            ltm.lattice = PartitionLattice.from_state(d["lattice"], config=ltm.lattice.cfg)
        return ltm


class KnowledgeEngine:
    """Dialogue & silent-reading reasoning engine using verification gates, 3-way metacognition, and EIG."""

    def process(
        self,
        prop: Proposition,
        desk: WorkingDesk,
        ltm: LongTermMemory,
        *,
        silent: bool = False,
        registry: ConceptRegistry | None = None,
    ) -> ThoughtBox:
        # Resolve omitted subject from recent desk focus when applicable
        if prop.entity_id is None and prop.speech_act in (ACT_ASSERT, ACT_ASK_YN, ACT_ASK_WH, ACT_REVISE):
            prop.entity_id = desk.active_entity_id

        desk.record(prop)

        if prop.speech_act in (ACT_SOCIAL, ACT_INVITE):
            return ThoughtBox(
                speech_act=prop.speech_act,
                epistemic_state=STATE_SOCIAL,
                meta_class=META_SOLVABLE,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                evidence_turns=[prop.turn_id],
            )

        # Pending conflict resolution (verification-gated belief revision)
        if not silent and desk.pending_conflict is not None and prop.speech_act in (ACT_REVISE, ACT_ASSERT):
            pending_prop, old_claim = desk.pending_conflict
            same_slot = (prop.entity_id == old_claim.entity_id and prop.element_id == old_claim.element_id)
            if same_slot and prop.polarity != 0:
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
                    )

        if prop.entity_id is None or prop.element_id is None:
            return ThoughtBox(
                speech_act=prop.speech_act,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=prop.entity_id,
                element_id=prop.element_id,
                confidence=0.0,
            )

        ent_id, el_id = prop.entity_id, prop.element_id

        if prop.speech_act == ACT_ASSERT:
            existing, ev = ltm.belief_state(ent_id, el_id)
            if existing != 0 and prop.polarity != 0 and existing == -prop.polarity:
                # Contradiction against established belief -> hold off write and surface conflict!
                old_rec = ev[0]
                if not silent:
                    desk.pending_conflict = (prop, old_rec)
                return ThoughtBox(
                    speech_act=ACT_ASSERT,
                    epistemic_state=STATE_CONTRADICTORY,
                    meta_class=META_CONTRADICTORY,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=existing,
                    evidence_turns=[c.turn_id for c in ev if c.turn_id > 0],
                    evidence_docs=[c.doc_id for c in ev],
                )
            # Check inherited belief for contradiction if no direct belief exists
            if existing == 0 and prop.polarity != 0:
                inh_pol, inh_ev = ltm.derive_inherited(ent_id, el_id)
                if inh_pol != 0 and inh_pol == -prop.polarity and inh_ev:
                    if not silent:
                        desk.pending_conflict = (prop, inh_ev[-1])
                    return ThoughtBox(
                        speech_act=ACT_ASSERT,
                        epistemic_state=STATE_CONTRADICTORY,
                        meta_class=META_CONTRADICTORY,
                        entity_id=ent_id,
                        element_id=el_id,
                        polarity=inh_pol,
                        evidence_turns=[c.turn_id for c in inh_ev if c.turn_id > 0],
                        evidence_docs=[c.doc_id for c in inh_ev],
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
            )
            ltm.add_verified_claim(rec)
            ambig_other = ltm.detect_identity_ambiguity(ent_id) if not silent else None
            return ThoughtBox(
                speech_act=ACT_ASSERT,
                epistemic_state=STATE_ACCEPT if existing == 0 else STATE_KNOWN,
                meta_class=META_SOLVABLE,
                entity_id=ent_id,
                element_id=el_id,
                polarity=rec.polarity,
                answer_entity_id=prop.target_entity_id,
                evidence_turns=[prop.turn_id],
                evidence_docs=[prop.doc_id],
                unknown_kind="unverified_identity" if ambig_other is not None else "",
                candidate_concept_id=ambig_other,
            )

        if prop.speech_act == ACT_ASK_YN:
            direct, ev = ltm.belief_state(ent_id, el_id)
            if direct != 0:
                return ThoughtBox(
                    speech_act=ACT_ASK_YN,
                    epistemic_state=STATE_KNOWN,
                    meta_class=META_SOLVABLE,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=direct,
                    evidence_turns=[c.turn_id for c in ev if c.turn_id > 0],
                    evidence_docs=[c.doc_id for c in ev],
                )
            derived, ev_d = ltm.derive_inherited(ent_id, el_id)
            if derived != 0:
                return ThoughtBox(
                    speech_act=ACT_ASK_YN,
                    epistemic_state=STATE_DERIVED,
                    meta_class=META_SOLVABLE,
                    entity_id=ent_id,
                    element_id=el_id,
                    polarity=derived,
                    evidence_turns=[c.turn_id for c in ev_d if c.turn_id > 0],
                    evidence_docs=[c.doc_id for c in ev_d],
                )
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
                    evidence_turns=[c.turn_id for c in ev_w if c.turn_id > 0],
                    evidence_docs=[c.doc_id for c in ev_w],
                )
            return ThoughtBox(
                speech_act=ACT_ASK_WH,
                epistemic_state=STATE_UNKNOWN,
                meta_class=META_AMBIGUOUS,
                entity_id=ent_id,
                element_id=el_id,
                confidence=0.0,
            )

        return ThoughtBox(
            speech_act=prop.speech_act,
            epistemic_state=STATE_UNKNOWN,
            meta_class=META_AMBIGUOUS,
            entity_id=ent_id,
            element_id=el_id,
            confidence=0.0,
        )

    def read_document(self, props: Iterable[Proposition], desk: WorkingDesk, ltm: LongTermMemory, doc_id: str) -> dict:
        """Silently ingest non-dialogue text propositions (stories, books, Wikipedia) into LongTermMemory."""
        accepted = 0
        contradictions = 0
        prev_active = desk.active_entity_id
        desk.active_entity_id = None
        for p in props:
            p.doc_id = doc_id
            tb = self.process(p, desk, ltm, silent=True)
            if tb.epistemic_state == STATE_CONTRADICTORY:
                contradictions += 1
            elif tb.epistemic_state in (STATE_ACCEPT, STATE_KNOWN):
                accepted += 1
        desk.active_entity_id = prev_active
        return {"doc_id": doc_id, "accepted": accepted, "contradictions_held": contradictions}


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

    def __init__(self, transition_cfg: ModelConfigV2 | None = None) -> None:
        self.registry = ConceptRegistry()
        self.desk = WorkingDesk(capacity=32)
        self.ltm = LongTermMemory()
        self.knowledge = KnowledgeEngine()
        self.transition = TransitionEngine(cfg=transition_cfg)

    def step(self, prop: Proposition) -> ThoughtBox:
        return self.knowledge.process(prop, self.desk, self.ltm, silent=False, registry=self.registry)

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
                    and self.ltm.derive_inherited(ent_id, el_id)[0] == 0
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

        return items

    def read_document(self, props: Iterable[Proposition], doc_id: str) -> dict:
        return self.knowledge.read_document(props, self.desk, self.ltm, doc_id)

    def reset_conversation(self) -> None:
        self.desk.reset()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "registry.json").write_text(json.dumps(self.registry.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        (directory / "ltm.json").write_text(json.dumps(self.ltm.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, transition_cfg: ModelConfigV2 | None = None) -> ProtoMindCore:
        core = cls(transition_cfg=transition_cfg)
        core.registry = ConceptRegistry.from_dict(json.loads((directory / "registry.json").read_text(encoding="utf-8")))
        core.ltm = LongTermMemory.from_dict(json.loads((directory / "ltm.json").read_text(encoding="utf-8")))
        return core
