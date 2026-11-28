"""Many-to-Many Lexicon & Register Selection Layer (`concept_mind/lexicon.py`).

Decouples surface labels (orthographic/lingual variants like りんご/リンゴ/林檎/apple)
from non-verbal ConceptHubs:
- Multiple surfaces can point to one shared `concept_id` (alias convergence).
- One polysemous surface (e.g. アップル, はし, あめ, くも) can point to multiple `concept_id`s,
  disambiguated by context compatibility using calibrated thresholds `(tau_poly, delta_poly)`.
- Output surface selection combines register cosine similarity and lexical entrainment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from concept_mind.concept_space import ConceptHubSpace, compat_score, conflict_energy, obs_dict_to_vectors
from concept_mind.ontology_ref import (
    REG_EN_STD,
    REG_JA_CASUAL,
    REG_JA_CATALOG,
    REG_JA_LITERARY,
    REG_JA_MIXED,
    SEED_CONCEPT_SPECS,
)

REGISTER_BY_NAME: dict[str, list[float]] = {
    "ja_casual": REG_JA_CASUAL,
    "ja_catalog": REG_JA_CATALOG,
    "ja_literary": REG_JA_LITERARY,
    "ja_mixed": REG_JA_MIXED,
    "en_std": REG_EN_STD,
}


@dataclass
class LexicalLink:
    surface: str
    concept_id: str
    status: str                         # "CONFIRMED" | "TENTATIVE"
    confidence: float
    register_vec: np.ndarray            # float64 (9,)
    evidence_count: int = 1
    context_frames: list[tuple[str, frozenset[str]]] = field(default_factory=list)


@dataclass
class SurfaceResolution:
    surface: str
    status: str                         # "RESOLVED" | "AMBIGUOUS" | "TENTATIVE" | "UNKNOWN"
    candidates: list[str]
    probs: dict[str, float]


class LexiconRegisterLayer:
    """Bi-directional many-to-many lexicon + contextual disambiguator."""

    def __init__(self) -> None:
        self.by_surface: dict[str, list[LexicalLink]] = {}
        self.by_concept: dict[str, list[LexicalLink]] = {}

    def add_link(
        self,
        surface: str,
        concept_id: str,
        register_vec: list[float] | np.ndarray,
        *,
        status: str = "CONFIRMED",
        confidence: float = 1.0,
        evidence_count: int = 1,
    ) -> LexicalLink:
        rv = np.asarray(register_vec, dtype=np.float64)
        # Replace existing tentative or duplicate link between (surface, concept_id)
        links = self.by_surface.setdefault(surface, [])
        for lk in links:
            if lk.concept_id == concept_id:
                lk.status = status
                lk.confidence = confidence
                lk.register_vec = rv
                lk.evidence_count = max(lk.evidence_count, evidence_count)
                return lk
        link = LexicalLink(
            surface=surface,
            concept_id=concept_id,
            status=status,
            confidence=confidence,
            register_vec=rv,
            evidence_count=evidence_count,
        )
        links.append(link)
        self.by_concept.setdefault(concept_id, []).append(link)
        return link

    def all_known_surfaces(self) -> set[str]:
        return {s for s, lks in self.by_surface.items() if any(lk.status == "CONFIRMED" for lk in lks)}

    def resolve_surface(
        self,
        surface: str,
        obs_feats: dict[str, float] | None,
        hub_space: ConceptHubSpace,
        *,
        tau_poly: float = 0.78,
        delta_poly: float = 0.35,
        gamma_conflict: float = 1.5,
    ) -> SurfaceResolution:
        links = self.by_surface.get(surface, [])
        confirmed = [lk for lk in links if lk.status == "CONFIRMED"]
        if not confirmed:
            tentative = [lk for lk in links if lk.status == "TENTATIVE"]
            if tentative:
                return SurfaceResolution(
                    surface=surface,
                    status="TENTATIVE",
                    candidates=[lk.concept_id for lk in tentative],
                    probs={lk.concept_id: lk.confidence for lk in tentative},
                )
            return SurfaceResolution(surface=surface, status="UNKNOWN", candidates=[], probs={})

        if len(confirmed) == 1:
            cid = confirmed[0].concept_id
            return SurfaceResolution(surface=surface, status="RESOLVED", candidates=[cid], probs={cid: 1.0})

        # Polysemous surface (2+ confirmed hubs): score against context features
        cids = [lk.concept_id for lk in confirmed]
        if not obs_feats:
            unif = 1.0 / len(cids)
            return SurfaceResolution(
                surface=surface,
                status="AMBIGUOUS",
                candidates=cids,
                probs={cid: unif for cid in cids},
            )

        omu, oconf = obs_dict_to_vectors(obs_feats, default_conf=1.0)
        raw_scores: dict[str, float] = {}
        for cid in cids:
            hub = hub_space.get_hub(cid)
            c_ok = compat_score(omu, oconf, hub.mu, hub.conf)
            c_bad, _ = conflict_energy(omu, oconf, hub.mu, hub.conf)
            raw_scores[cid] = c_ok - gamma_conflict * c_bad

        mx = max(raw_scores.values())
        exps = {cid: math.exp(max(-30.0, min(30.0, sc - mx))) for cid, sc in raw_scores.items()}
        tot = sum(exps.values())
        probs = {cid: v / max(1e-12, tot) for cid, v in exps.items()}
        ranked = sorted(cids, key=lambda cid: -probs[cid])
        p1 = probs[ranked[0]]
        p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0

        # Require sufficient confidence, separation margin, and non-conflicting positive fit
        if p1 >= tau_poly and (p1 - p2) >= delta_poly and raw_scores[ranked[0]] > 0.25:
            return SurfaceResolution(surface=surface, status="RESOLVED", candidates=[ranked[0]], probs=probs)
        return SurfaceResolution(surface=surface, status="AMBIGUOUS", candidates=ranked, probs=probs)

    def select_surface(
        self,
        concept_id: str,
        target_register_vec: list[float] | np.ndarray,
        user_prev_surface: str | None = None,
        entrainment_bonus: float = 2.0,
    ) -> str:
        """Choose the most natural surface for `concept_id` given register & user entrainment."""
        links = [lk for lk in self.by_concept.get(concept_id, []) if lk.status == "CONFIRMED"]
        if not links:
            return concept_id

        # If target_register_vec matches user's own style/language, honor lexical entrainment strongly
        rv = np.asarray(target_register_vec, dtype=np.float64)
        rv_norm = rv / max(1e-8, float(np.linalg.norm(rv)))

        best_sf = links[0].surface
        best_score = -1e9
        for lk in links:
            lv = lk.register_vec / max(1e-8, float(np.linalg.norm(lk.register_vec)))
            sc = float(np.dot(rv_norm, lv))
            if user_prev_surface is not None and lk.surface == user_prev_surface:
                sc += entrainment_bonus
            if sc > best_score:
                best_score = sc
                best_sf = lk.surface
        return best_sf


def build_seed_lexicon() -> LexiconRegisterLayer:
    """Populate ONLY the 73 seed concept surface links."""
    lex = LexiconRegisterLayer()
    for spec in SEED_CONCEPT_SPECS:
        cid = spec["id"]
        for surf, reg_vec in spec["surfaces"]:
            lex.add_link(surf, cid, reg_vec, status="CONFIRMED", confidence=1.0, evidence_count=5)
    return lex
