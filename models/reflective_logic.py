"""Language-agnostic MDL Rule Induction, Reified Inference Traces, and Reflexive Meta-Verification.

Implements the two-layer developmental reasoning design (`docs/designs/reflective_rule_induction_plan.md`):
1. `MDLRuleInducer`: Enumerates actually observed sparse chains in `LongTermMemory` (no brute-force combinatorial
   explosion) and promotes relational transitivity (`R1(X,Y) & R2(Y,Z) -> R3(X,Z)`), property transfer
   (`R(X,Y) & P(Y,pol) -> P(X,pol)`), and relation symmetry (`R1(X,Y) -> R2(Y,X)`) strictly when
   `counterexamples == 0` and MDL compression gain > 0.
2. `InferenceTrace` & `MetaConstraint` & `ReflectiveVerifier`: Reifies every reasoning step alongside external
   facts on `WorkingDesk` so learned declarative verification rules monitor and veto fallacious steps (converse
   leaps, contradicted premises, transfers across unverified/distinct identities, or noisy hypotheses) before
   any `ThoughtBox` is committed.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

REL_IS_A_CONST = -1


@dataclass
class InducedRule:
    """Explicit variable-abstracted inference rule induced by MDL Rule+Exception compression."""

    rule_id: str
    kind: str  # "rel_chain" | "prop_transfer" | "rel_symmetry"
    rel1: int
    rel2: int | None = None
    head_rel: int | None = None
    support: int = 0
    counterexamples: int = 0
    mdl_gain: float = 0.0
    provenance: str = "induced_rule"
    active: bool = True
    strength: str = "strict"  # "strict" (0 exceptions) | "default" (>0 exceptions)
    exceptions: list[list[int]] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        if self.counterexamples <= 0:
            return 1.0
        return float(self.support) / float(max(1, self.support + self.counterexamples))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "rel1": self.rel1,
            "rel2": self.rel2,
            "head_rel": self.head_rel,
            "support": self.support,
            "counterexamples": self.counterexamples,
            "mdl_gain": round(self.mdl_gain, 4),
            "provenance": self.provenance,
            "active": self.active,
            "strength": self.strength,
            "exceptions": [list(e) for e in self.exceptions],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InducedRule:
        cex = int(d.get("counterexamples", 0))
        return cls(
            rule_id=str(d["rule_id"]),
            kind=str(d["kind"]),
            rel1=int(d["rel1"]),
            rel2=None if d.get("rel2") is None else int(d["rel2"]),
            head_rel=None if d.get("head_rel") is None else int(d["head_rel"]),
            support=int(d.get("support", 0)),
            counterexamples=cex,
            mdl_gain=float(d.get("mdl_gain", 0.0)),
            provenance=str(d.get("provenance", "induced_rule")),
            active=bool(d.get("active", True)),
            strength=str(d.get("strength", "strict" if cex == 0 else "default")),
            exceptions=[[int(v) for v in e] for e in d.get("exceptions", [])],
        )


@dataclass
class MetaConstraint:
    """Learned declarative monitoring/control constraint evaluated against reified `InferenceTrace`s."""

    constraint_id: str
    kind: str  # forbid_converse_leap | forbid_contradicted_premise | forbid_unverified_identity_transfer | require_zero_counterexample_rule
    target_rel: int | None = None
    description: str = ""
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "kind": self.kind,
            "target_rel": self.target_rel,
            "description": self.description,
            "active": self.active,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MetaConstraint:
        return cls(
            constraint_id=str(d["constraint_id"]),
            kind=str(d["kind"]),
            target_rel=None if d.get("target_rel") is None else int(d["target_rel"]),
            description=str(d.get("description", "")),
            active=bool(d.get("active", True)),
        )


@dataclass
class InferenceTrace:
    """Reified reasoning step placed onto `WorkingDesk` in the same workspace as factual propositions."""

    trace_id: int
    turn_id: int
    premises: list[Any]
    conclusion: Any
    rule_id: str
    provenance: str  # "direct" | "innate" | "induced_rule" | "tentative_hypothesis"
    direction: str   # "direct" | "forward" | "converse" | "abductive"
    relation_id: int | None = None
    involved_entities: list[int] = field(default_factory=list)
    status: str = "accepted"  # "accepted" | "rejected_by_meta" | "revised_by_meta"
    violated_constraints: list[str] = field(default_factory=list)


def _extract_ltm_snapshot(ltm: Any):
    """Extract active positive/negative relations, binary adjacency, and property maps from `LongTermMemory`."""
    pos_rels: dict[int, set[tuple[int, int]]] = defaultdict(set)
    neg_rels: dict[int, set[tuple[int, int]]] = defaultdict(set)
    rel_claims: dict[tuple[int, int, int], list[Any]] = defaultdict(list)
    concepts: set[int] = set()

    for child_id, parents in ltm.is_a.items():
        for parent_id in parents:
            pos_rels[REL_IS_A_CONST].add((child_id, parent_id))
            concepts.add(child_id)
            concepts.add(parent_id)
            rec = ltm.is_a_claims.get((child_id, parent_id))
            if rec is not None and not rec.superseded:
                rel_claims[(REL_IS_A_CONST, child_id, parent_id)].append(rec)

    for (ent_id, el_id), recs in ltm.relations.items():
        for rec in recs:
            if rec.superseded or rec.target_entity_id is None:
                continue
            concepts.add(ent_id)
            concepts.add(rec.target_entity_id)
            if rec.polarity > 0:
                pos_rels[el_id].add((ent_id, rec.target_entity_id))
                rel_claims[(el_id, ent_id, rec.target_entity_id)].append(rec)
            elif rec.polarity < 0:
                neg_rels[el_id].add((ent_id, rec.target_entity_id))

    props: dict[int, dict[int, tuple[int, Any]]] = defaultdict(dict)
    for (ent_id, el_id), recs in ltm.claims.items():
        if el_id < 0:
            continue
        act = [r for r in recs if not r.superseded and r.target_entity_id is None]
        if not act:
            continue
        pol, ev = ltm.belief_state(ent_id, el_id)
        if pol != 0:
            concepts.add(ent_id)
            props[ent_id][el_id] = (pol, ev[-1] if ev else act[-1])

    return pos_rels, neg_rels, rel_claims, props, concepts


class MDLRuleInducer:
    """Sparse MDL rule induction & bounded forward derivation over `LongTermMemory`."""

    @staticmethod
    def induce_from_ltm(
        ltm: Any,
        *,
        min_support: int = 2,
        min_precision: float = 0.70,
        rule_cost_bits: float = 2.5,
        exception_cost_bits: float = 2.0,
        max_rules: int = 64,
    ) -> list[InducedRule]:
        pos_rels, neg_rels, _, props, concepts = _extract_ltm_snapshot(ltm)
        if not concepts:
            return []

        bits_per_fact = math.log2(max(2, len(concepts)))
        out_by_r: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        for r_id, pairs in pos_rels.items():
            for src, dst in pairs:
                out_by_r[r_id][src].add(dst)

        candidates: list[InducedRule] = []

        # 1. Sparse rel_chain enumeration: (r1, x, y) & (r2, y, z) -> (r3, x, z)
        chain_support: dict[tuple[int, int, int], set[tuple[int, int, int]]] = defaultdict(set)
        all_rel_ids = sorted(pos_rels.keys())
        for r1 in all_rel_ids:
            for x, y in pos_rels[r1]:
                if x == y:
                    continue
                for r2 in all_rel_ids:
                    for z in out_by_r[r2].get(y, ()):
                        if z == y or z == x:
                            continue
                        for r3 in all_rel_ids:
                            if (x, z) in pos_rels[r3]:
                                chain_support[(r1, r2, r3)].add((x, y, z))

        for (r1, r2, r3), sup_triples in sorted(chain_support.items()):
            sup = len(sup_triples)
            if sup < min_support:
                continue
            cex_set: set[tuple[int, int, int]] = set()
            neg_r3 = neg_rels.get(r3, set())
            if neg_r3:
                for x, y in pos_rels[r1]:
                    for z in out_by_r[r2].get(y, ()):
                        if z != x and (x, z) in neg_r3:
                            cex_set.add((x, y, z))
            cex = len(cex_set)
            precision = sup / max(1, sup + cex)
            gain = sup * bits_per_fact - rule_cost_bits - cex * exception_cost_bits
            if precision >= min_precision and gain > 0.0:
                candidates.append(InducedRule(
                    rule_id=f"rel_chain:{r1}+{r2}->{r3}",
                    kind="rel_chain",
                    rel1=r1,
                    rel2=r2,
                    head_rel=r3,
                    support=sup,
                    counterexamples=cex,
                    mdl_gain=gain,
                    strength="strict" if cex == 0 else "default",
                    exceptions=[list(t) for t in sorted(cex_set)[:32]],
                ))

        # 2. Property transfer: R(x, y) & Prop(y, el, pol) -> Prop(x, el, pol)
        for r1 in all_rel_ids:
            sup_pairs: set[tuple[int, int, int]] = set()
            cex_pairs: set[tuple[int, int, int]] = set()
            for x, y in pos_rels[r1]:
                if x == y:
                    continue
                px = props.get(x)
                py = props.get(y)
                if not px or not py:
                    continue
                for el_id, (pol_y, _) in py.items():
                    if el_id in px:
                        pol_x, _ = px[el_id]
                        if pol_x == pol_y:
                            sup_pairs.add((x, y, el_id))
                        else:
                            cex_pairs.add((x, y, el_id))
            sup = len(sup_pairs)
            cex = len(cex_pairs)
            if sup < min_support:
                continue
            precision = sup / max(1, sup + cex)
            gain = sup * 1.5 - rule_cost_bits - cex * exception_cost_bits
            if precision >= min_precision and gain > 0.0:
                candidates.append(InducedRule(
                    rule_id=f"prop_transfer:{r1}",
                    kind="prop_transfer",
                    rel1=r1,
                    rel2=None,
                    head_rel=None,
                    support=sup,
                    counterexamples=cex,
                    mdl_gain=gain,
                    strength="strict" if cex == 0 else "default",
                    exceptions=[list(t) for t in sorted(cex_pairs)[:32]],
                ))

        # 3. Relation symmetry: R1(x, y) -> R2(y, x)
        for r1 in all_rel_ids:
            for r2 in all_rel_ids:
                sup_sym = 0
                cex_pairs_sym: set[tuple[int, int]] = set()
                neg_r2 = neg_rels.get(r2, set())
                for x, y in pos_rels[r1]:
                    if x == y:
                        continue
                    if (y, x) in pos_rels[r2]:
                        sup_sym += 1
                    elif (y, x) in neg_r2:
                        cex_pairs_sym.add((x, y))
                    elif r1 == r2:
                        if out_by_r[r1].get(y) and (y, x) not in pos_rels[r2]:
                            cex_pairs_sym.add((x, y))
                cex = len(cex_pairs_sym)
                if sup_sym < min_support:
                    continue
                precision = sup_sym / max(1, sup_sym + cex)
                gain = sup_sym * bits_per_fact - rule_cost_bits - cex * exception_cost_bits
                if precision >= min_precision and gain > 0.0:
                    candidates.append(InducedRule(
                        rule_id=f"rel_symmetry:{r1}->{r2}",
                        kind="rel_symmetry",
                        rel1=r1,
                        rel2=None,
                        head_rel=r2,
                        support=sup_sym,
                        counterexamples=cex,
                        mdl_gain=gain,
                        strength="strict" if cex == 0 else "default",
                        exceptions=[list(t) for t in sorted(cex_pairs_sym)[:32]],
                    ))

        candidates.sort(key=lambda r: (-r.mdl_gain, -r.support, r.rule_id))
        return candidates[:max_rules]

    @staticmethod
    def derive_property(
        ltm: Any,
        entity_id: int,
        element_id: int,
        rules: list[InducedRule],
        *,
        max_depth: int = 3,
    ) -> tuple[int, list[Any], InducedRule | None]:
        """Derive `(polarity, evidence_claims, triggering_rule)` for `(entity_id, element_id)` via active rules."""
        active_prop = {r.rel1: r for r in rules if r.active and r.kind == "prop_transfer"}
        if not active_prop:
            return 0, [], None

        pos_rels, _, rel_claims, _, _ = _extract_ltm_snapshot(ltm)
        chain_rules = [r for r in rules if r.active and r.kind == "rel_chain" and r.head_rel is not None]
        sym_rules = [r for r in rules if r.active and r.kind == "rel_symmetry" and r.head_rel is not None]

        # Expand 1-step closure on relations reachable via active chain/symmetry rules
        edge_claims: dict[tuple[int, int, int], list[Any]] = {k: list(v) for k, v in rel_claims.items()}
        for _ in range(max_depth):
            added = False
            for r in sym_rules:
                assert r.head_rel is not None
                for x, y in list(pos_rels.get(r.rel1, ())):
                    if (y, x) not in pos_rels[r.head_rel]:
                        pos_rels[r.head_rel].add((y, x))
                        edge_claims[(r.head_rel, y, x)] = list(edge_claims.get((r.rel1, x, y), ()))
                        added = True
            for r in chain_rules:
                assert r.rel2 is not None and r.head_rel is not None
                for x, y in list(pos_rels.get(r.rel1, ())):
                    for yy, z in list(pos_rels.get(r.rel2, ())):
                        if yy == y and z != x and (x, z) not in pos_rels[r.head_rel]:
                            pos_rels[r.head_rel].add((x, z))
                            edge_claims[(r.head_rel, x, z)] = (
                                list(edge_claims.get((r.rel1, x, y), ()))
                                + list(edge_claims.get((r.rel2, y, z), ()))
                            )
                            added = True
            if not added:
                break

        out_edges: dict[int, list[tuple[int, int, InducedRule]]] = defaultdict(list)
        for rel_id, pt_rule in sorted(active_prop.items()):
            for src, dst in sorted(pos_rels.get(rel_id, ())):
                out_edges[src].append((dst, rel_id, pt_rule))

        visited = {entity_id}
        q: deque[tuple[int, int, list[Any], InducedRule | None]] = deque([(entity_id, 0, [], None)])
        while q:
            cur, depth, chain, used_rule = q.popleft()
            if cur != entity_id:
                pol, ev = ltm.belief_state(cur, element_id)
                if pol != 0:
                    return pol, chain + ev, used_rule
            if depth >= max_depth:
                continue
            for nxt, rel_id, pt_rule in out_edges.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    ev_edge = edge_claims.get((rel_id, cur, nxt), [])
                    q.append((nxt, depth + 1, chain + ev_edge, used_rule or pt_rule))
        return 0, [], None

    @staticmethod
    def derive_relation(
        ltm: Any,
        entity_id: int,
        rel_id: int,
        target_entity_id: int,
        rules: list[InducedRule],
        *,
        max_depth: int = 3,
    ) -> tuple[int, list[Any], InducedRule | None]:
        """Derive whether positive relation `rel_id(entity_id, target_entity_id)` follows from active induced rules."""
        pos_rels, neg_rels, rel_claims, _, _ = _extract_ltm_snapshot(ltm)
        if (entity_id, target_entity_id) in neg_rels.get(rel_id, ()):
            return 0, [], None

        chain_rules = [r for r in rules if r.active and r.kind == "rel_chain" and r.head_rel is not None]
        sym_rules = [r for r in rules if r.active and r.kind == "rel_symmetry" and r.head_rel is not None]
        if not chain_rules and not sym_rules:
            return 0, [], None

        derived_from: dict[tuple[int, int, int], tuple[list[Any], InducedRule | None]] = {}
        for r_k, prs in pos_rels.items():
            for x, y in prs:
                derived_from[(r_k, x, y)] = (list(rel_claims.get((r_k, x, y), ())), None)

        for _ in range(max_depth):
            added = False
            for r in sym_rules:
                assert r.head_rel is not None
                for x, y in list(pos_rels.get(r.rel1, ())):
                    if (y, x) not in pos_rels[r.head_rel]:
                        ev, prev_rule = derived_from.get((r.rel1, x, y), ([], None))
                        pos_rels[r.head_rel].add((y, x))
                        derived_from[(r.head_rel, y, x)] = (list(ev), prev_rule or r)
                        added = True
            for r in chain_rules:
                assert r.rel2 is not None and r.head_rel is not None
                for x, y in list(pos_rels.get(r.rel1, ())):
                    for yy, z in list(pos_rels.get(r.rel2, ())):
                        if yy == y and z != x and (x, z) not in pos_rels[r.head_rel]:
                            ev1, pr1 = derived_from.get((r.rel1, x, y), ([], None))
                            ev2, pr2 = derived_from.get((r.rel2, y, z), ([], None))
                            pos_rels[r.head_rel].add((x, z))
                            derived_from[(r.head_rel, x, z)] = (list(ev1) + list(ev2), pr1 or pr2 or r)
                            added = True
            if (entity_id, target_entity_id) in pos_rels.get(rel_id, ()):
                ev_hit, rule_hit = derived_from[(rel_id, entity_id, target_entity_id)]
                if rule_hit is not None:
                    return 1, ev_hit, rule_hit
            if not added:
                break
        return 0, [], None


class ReflectiveVerifier:
    """Monitors reified `InferenceTrace`s on `WorkingDesk` against learned `MetaConstraint`s."""

    @staticmethod
    def verify(
        trace: InferenceTrace,
        desk: Any,
        ltm: Any,
        rules: list[InducedRule],
        constraints: list[MetaConstraint],
    ) -> tuple[bool, list[str]]:
        violations: list[str] = []
        rule_map = {r.rule_id: r for r in rules}
        active_sym_rels = {
            (r.rel1, r.head_rel)
            for r in rules
            if r.active and r.kind == "rel_symmetry" and r.head_rel is not None
        }

        for con in constraints:
            if not con.active:
                continue

            if con.kind == "forbid_converse_leap":
                if trace.direction == "converse" and (con.target_rel is None or con.target_rel == trace.relation_id):
                    rel = trace.relation_id
                    if rel is None or (rel, rel) not in active_sym_rels:
                        violations.append(con.constraint_id)

            elif con.kind == "forbid_contradicted_premise":
                conflict_hit = False
                if getattr(desk, "pending_conflict", None) is not None:
                    pending_prop, old_claim = desk.pending_conflict
                    for prem in trace.premises:
                        pe = getattr(prem, "entity_id", None)
                        pl = getattr(prem, "element_id", None)
                        if (pe, pl) == (pending_prop.entity_id, pending_prop.element_id) or (pe, pl) == (old_claim.entity_id, old_claim.element_id):
                            conflict_hit = True
                            break
                if not conflict_hit:
                    for prem in trace.premises:
                        pe = getattr(prem, "entity_id", None)
                        pl = getattr(prem, "element_id", None)
                        pp = getattr(prem, "polarity", 0)
                        if pe is not None and pl is not None and pp != 0:
                            cur_pol, _ = ltm.belief_state(pe, pl)
                            if cur_pol != 0 and cur_pol == -pp:
                                conflict_hit = True
                                break
                if conflict_hit:
                    violations.append(con.constraint_id)

            elif con.kind == "forbid_unverified_identity_transfer":
                ents = set(trace.involved_entities)
                for prem in trace.premises:
                    if getattr(prem, "entity_id", None) is not None:
                        ents.add(prem.entity_id)
                    if getattr(prem, "target_entity_id", None) is not None:
                        ents.add(prem.target_entity_id)
                if getattr(trace.conclusion, "entity_id", None) is not None:
                    ents.add(trace.conclusion.entity_id)
                if getattr(trace.conclusion, "target_entity_id", None) is not None:
                    ents.add(trace.conclusion.target_entity_id)

                id_bad = False
                ent_list = sorted(ents)
                for i, ca in enumerate(ent_list):
                    for cb in ent_list[i + 1:]:
                        st = ltm.tentative_identity_pairs.get((ca, cb))
                        if st == "TENTATIVE":
                            id_bad = True
                            break
                    if id_bad:
                        break
                if not id_bad and hasattr(ltm, "lattice"):
                    for d in ltm.lattice.unresolved_differences():
                        ca_s, cb_s = d.get("concept_a", ""), d.get("concept_b", "")
                        ca = int(ca_s[1:]) if ca_s.startswith("c") and ca_s[1:].isdigit() else None
                        cb = int(cb_s[1:]) if cb_s.startswith("c") and cb_s[1:].isdigit() else None
                        if ca in ents and cb in ents:
                            id_bad = True
                            break
                if id_bad:
                    violations.append(con.constraint_id)

            elif con.kind == "require_zero_counterexample_rule":
                if trace.provenance == "tentative_hypothesis":
                    violations.append(con.constraint_id)
                elif trace.rule_id in rule_map and rule_map[trace.rule_id].counterexamples > 0:
                    violations.append(con.constraint_id)

        trace.violated_constraints = list(dict.fromkeys(violations))
        trace.status = "accepted" if not trace.violated_constraints else "rejected_by_meta"
        return (len(trace.violated_constraints) == 0), trace.violated_constraints
