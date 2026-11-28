"""Separate Speaker/Actor/Time-Scoped Claim Memory (`concept_mind/claim_store.py`).

Addresses External Review Critical Finding #1:
Strictly separates:
1. `EPISODIC_CLAIM`: individual actor actions, preferences, or temporary events
   ("I never eat apples" vs "I just ate a 林檎"). Contradictions are checked across
   claims sharing `(subject_actor, target_concept_id, predicate)` and overlapping
   `time_scope` with opposite `polarity` — NEVER modifying the concept hub itself.
2. `CONCEPT_PROPERTY`: general essence assertions about a concept ("apples are metal"),
   checked directly against `ConceptHubSpace.conflict_energy` and prior property claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from concept_mind.concept_space import ConceptHubSpace, conflict_energy, obs_dict_to_vectors


def time_scopes_overlap(t1: str, t2: str) -> bool:
    """Return True if two temporal scopes can conflict with each other."""
    s1, s2 = t1.upper(), t2.upper()
    if s1 in ("TIMELESS", "HABITUAL") or s2 in ("TIMELESS", "HABITUAL"):
        return True
    return s1 == s2


@dataclass
class Claim:
    turn_id: int
    speaker: str
    subject_actor: str
    target_concept_id: str
    target_surface: str
    predicate: str
    polarity: int                      # +1 | -1 | 0
    time_scope: str = "TIMELESS"       # PAST | PRESENT | FUTURE | HABITUAL | TIMELESS
    certainty: float = 1.0
    claim_type: str = "EPISODIC_CLAIM" # EPISODIC_CLAIM | CONCEPT_PROPERTY
    obs_feats: dict[str, float] = field(default_factory=dict)


@dataclass
class ClaimConflict:
    kind: str                          # "EPISODIC_CONTRADICTION" | "PROPERTY_VS_HUB" | "PROPERTY_VS_PROPERTY"
    turn_a: int
    turn_b: int | None
    concept_id: str
    surface_a: str
    surface_b: str | None
    subject_actor: str
    predicate: str
    reasons: list[tuple[str, float]] = field(default_factory=list)
    conflict_score: float = 0.0


class ClaimStore:
    """Isolated claim ledger separated from ConceptHubSpace."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def clear(self) -> None:
        self.claims.clear()

    def check_and_add(
        self,
        claim: Claim,
        hub_space: ConceptHubSpace,
        tau_contra: float = 1.5,
    ) -> list[ClaimConflict]:
        conflicts: list[ClaimConflict] = []

        if claim.claim_type == "CONCEPT_PROPERTY":
            # 1. Check property claim against the concept hub itself
            if claim.target_concept_id in hub_space.hubs and claim.obs_feats:
                hub = hub_space.get_hub(claim.target_concept_id)
                omu, oconf = obs_dict_to_vectors(claim.obs_feats, default_conf=claim.certainty)
                e_conf, reasons = conflict_energy(omu, oconf, hub.mu, hub.conf)
                if e_conf >= tau_contra:
                    conflicts.append(
                        ClaimConflict(
                            kind="PROPERTY_VS_HUB",
                            turn_a=claim.turn_id,
                            turn_b=None,
                            concept_id=claim.target_concept_id,
                            surface_a=claim.target_surface,
                            surface_b=hub.display_label,
                            subject_actor=claim.subject_actor,
                            predicate=claim.predicate,
                            reasons=reasons,
                            conflict_score=e_conf,
                        )
                    )
            # 2. Check against prior CONCEPT_PROPERTY claims on the same concept
            for prev in self.claims:
                if prev.claim_type != "CONCEPT_PROPERTY":
                    continue
                if prev.target_concept_id != claim.target_concept_id:
                    continue
                if prev.obs_feats and claim.obs_feats:
                    pmu, pconf = obs_dict_to_vectors(prev.obs_feats, default_conf=prev.certainty)
                    omu, oconf = obs_dict_to_vectors(claim.obs_feats, default_conf=claim.certainty)
                    e_conf, reasons = conflict_energy(omu, oconf, pmu, pconf)
                    if e_conf >= tau_contra:
                        conflicts.append(
                            ClaimConflict(
                                kind="PROPERTY_VS_PROPERTY",
                                turn_a=prev.turn_id,
                                turn_b=claim.turn_id,
                                concept_id=claim.target_concept_id,
                                surface_a=prev.target_surface,
                                surface_b=claim.target_surface,
                                subject_actor=claim.subject_actor,
                                predicate=claim.predicate,
                                reasons=reasons,
                                conflict_score=e_conf,
                            )
                        )
        else:
            # EPISODIC_CLAIM: compare ONLY against matching (subject_actor, concept_id, predicate) + overlapping time_scope
            for prev in self.claims:
                if prev.claim_type != "EPISODIC_CLAIM":
                    continue
                if prev.subject_actor != claim.subject_actor:
                    continue
                if prev.target_concept_id != claim.target_concept_id:
                    continue
                if prev.predicate != claim.predicate:
                    continue
                if not time_scopes_overlap(prev.time_scope, claim.time_scope):
                    continue
                if prev.polarity * claim.polarity < 0 and min(prev.certainty, claim.certainty) >= 0.5:
                    conflicts.append(
                        ClaimConflict(
                            kind="EPISODIC_CONTRADICTION",
                            turn_a=prev.turn_id,
                            turn_b=claim.turn_id,
                            concept_id=claim.target_concept_id,
                            surface_a=prev.target_surface,
                            surface_b=claim.target_surface,
                            subject_actor=claim.subject_actor,
                            predicate=claim.predicate,
                            reasons=[("polarity_flip", float(abs(prev.polarity - claim.polarity)))],
                            conflict_score=2.0,
                        )
                    )

        self.claims.append(claim)
        return conflicts
