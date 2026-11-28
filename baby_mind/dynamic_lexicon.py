"""Many-to-Many Dynamic Register Lexicon & Bayesian Hypothesis Assignment (`baby_mind/dynamic_lexicon.py`).

Implements Design Doc v2.0 §3.4 strictly without initial vocabulary or fixed 5 register presets:
- Starts with 0 words, 0 concepts, 0 register tables.
- Open-world log-posterior over known concepts c in C plus NEW hypothesis (`|C|==0 -> P(NEW)=1.0`).
- Independent-context Jaccard gate (`<= tau_indep`) separating repeated alias confirmation vs novel concept split.
- Online moving-average dynamic register signatures (speaker_id, context TF, Unicode script ratios) per link.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Iterable

from baby_mind.partition_lattice import PartitionLattice
from baby_mind.segmentation import char_script


@dataclass
class LexiconConfig:
    pi_new: float = 0.25
    beta_compat: float = 2.8
    gamma_conf: float = 5.2
    alpha_new: float = 1.4
    tau_indep: float = 0.55
    tau_confirm: float = 0.65
    tau_split: float = 0.50
    register_eta: float = 0.35


@dataclass
class RegisterLink:
    concept_id: str
    surface: str
    count: int = 0
    reg_vec: dict[str, float] = field(default_factory=dict)


@dataclass
class WordHypothesisState:
    word: str
    status: str = "TENTATIVE"  # TENTATIVE | CONFIRMED_ALIAS | NOVEL_CONCEPT
    assigned_concept: str | None = None
    tied_concepts: list[str] = field(default_factory=list)
    indep_contexts: list[set[str]] = field(default_factory=list)
    pos_counts: Counter[str] = field(default_factory=Counter)
    neg_counts: Counter[str] = field(default_factory=Counter)
    last_probs: dict[str, float] = field(default_factory=dict)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _context_signature(
    surface: str,
    speaker_id: str,
    context_tokens: Iterable[str],
) -> dict[str, float]:
    """Compute normalized continuous dynamic register signature (no fixed 5-register labels)."""
    vec: Counter[str] = Counter()
    vec[f"__spk__:{speaker_id}"] += 1.5
    for tk in context_tokens:
        if tk and tk != surface:
            vec[f"__tok__:{tk}"] += 1.0
    if surface:
        n_ch = len(surface)
        for ch in surface:
            vec[f"__scr__:{char_script(ch)}"] += 1.0 / n_ch
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm <= 0.0:
        return {}
    return {k: v / norm for k, v in vec.items()}


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


class DynamicLexicon:
    """Zero-prior many-to-many word<->concept registry with Bayesian alias/novel inference and moving-avg register."""

    def __init__(self, lattice: PartitionLattice, config: LexiconConfig | None = None) -> None:
        self.lattice = lattice
        self.cfg = config if config is not None else LexiconConfig()
        self.links: dict[tuple[str, str], RegisterLink] = {}
        self.surface_to_concepts: dict[str, set[str]] = defaultdict(set)
        self.concept_to_surfaces: dict[str, set[str]] = defaultdict(set)
        self.hypotheses: dict[str, WordHypothesisState] = {}
        self.novel_counter: int = 0

    def register_observation(
        self,
        concept_id: str,
        surface: str,
        speaker_id: str = "default",
        context_tokens: Iterable[str] = (),
    ) -> None:
        """Bind `surface <-> concept_id` and update moving-average dynamic register vector."""
        key = (concept_id, surface)
        sig = _context_signature(surface, speaker_id, context_tokens)
        link = self.links.get(key)
        if link is None:
            link = RegisterLink(concept_id=concept_id, surface=surface, count=1, reg_vec=dict(sig))
            self.links[key] = link
        else:
            eta = self.cfg.register_eta
            merged_keys = sorted(set(link.reg_vec.keys()) | set(sig.keys()))  # fixed order (float sums, dict order)
            new_vec: dict[str, float] = {}
            for k in merged_keys:
                val = (1.0 - eta) * link.reg_vec.get(k, 0.0) + eta * sig.get(k, 0.0)
                if abs(val) > 1e-6:
                    new_vec[k] = val
            norm = math.sqrt(sum(v * v for v in new_vec.values()))
            if norm > 0:
                new_vec = {k: v / norm for k, v in new_vec.items()}
            link.reg_vec = new_vec
            link.count += 1
        self.surface_to_concepts[surface].add(concept_id)
        self.concept_to_surfaces[concept_id].add(surface)

    def select_surface(
        self,
        concept_id: str,
        speaker_id: str = "default",
        context_tokens: Iterable[str] = (),
    ) -> str | None:
        """Pick the highest-cosine dynamic register surface linked to `concept_id`."""
        surfaces = self.concept_to_surfaces.get(concept_id)
        if not surfaces:
            return None
        query = _context_signature("", speaker_id, context_tokens)
        best_surf = None
        best_score = -1e9
        for surf in sorted(surfaces):
            link = self.links[(concept_id, surf)]
            sc = _cosine_dict(query, link.reg_vec) + 0.02 * math.log1p(link.count)
            if sc > best_score:
                best_score = sc
                best_surf = surf
        return best_surf

    def score_word_hypotheses(
        self,
        q_mu: dict[int, float],
        q_w: dict[int, float],
    ) -> tuple[dict[str, float], str | None, float]:
        """Exact §3.4 log-posterior softmax over all known concepts C and NEW.

        Returns `(probs_dict_with_NEW, best_known_cid_or_None, p_new)`.
        Base case `|C| == 0` deterministically returns `({"NEW": 1.0}, None, 1.0)`.
        """
        cids = list(self.lattice.concept_order)
        if not cids:
            return {"NEW": 1.0}, None, 1.0

        pi_new = min(0.99, max(0.01, self.cfg.pi_new))
        prior_known = math.log((1.0 - pi_new) / max(1, len(cids)))
        prior_new = math.log(pi_new)

        log_scores: dict[str, float] = {}
        active_mass = sum(q_w.get(b, 0.0) * abs(q_mu.get(b, 0.0)) for b in q_mu)
        log_scores["NEW"] = prior_new + self.cfg.alpha_new * active_mass

        best_c: str | None = None
        best_c_log = -1e18
        for cid in cids:
            c_vec = self.lattice.concept_block_vector(cid)
            compat = 0.0
            conf = 0.0
            for bid, qm in q_mu.items():
                qw = q_w.get(bid, 1.0)
                mu_cb = float(c_vec.get(bid, 0))
                if mu_cb == 0.0:
                    continue
                prod = qm * mu_cb
                if prod > 0:
                    compat += qw * prod
                elif prod < 0:
                    conf += qw * (-prod)
            lsc = prior_known + (self.cfg.beta_compat * compat) - (self.cfg.gamma_conf * conf)
            log_scores[cid] = lsc
            if lsc > best_c_log:
                best_c_log = lsc
                best_c = cid

        m_max = max(log_scores.values())
        exps = {k: math.exp(v - m_max) for k, v in log_scores.items()}
        z = sum(exps.values())
        probs = {k: v / z for k, v in exps.items()}
        return probs, best_c, probs["NEW"]

    def score_word_hypotheses_elements(
        self,
        pos_counts: Counter[str],
        neg_counts: Counter[str],
    ) -> tuple[dict[str, float], str | None, float, list[str]]:
        """Element-level §3.4 log-posterior softmax preserving intra-block conflicts & exact twin equivalence.

        Returns `(probs_dict_with_NEW, best_known_cid_or_None, p_new, tied_concepts)`.
        Base case `|C| == 0` deterministically returns `({"NEW": 1.0}, None, 1.0, [])`.
        """
        cids = list(self.lattice.concept_order)
        if not cids:
            return {"NEW": 1.0}, None, 1.0, []

        obs_elems = sorted(set(pos_counts.keys()) | set(neg_counts.keys()))
        elem_w: dict[str, float] = {}
        elem_qm: dict[str, float] = {}
        active_mass = 0.0
        for e in obs_elems:
            np_e = float(pos_counts.get(e, 0))
            nn_e = float(neg_counts.get(e, 0))
            tot_e = np_e + nn_e
            if tot_e <= 0.0:
                continue
            w_e = tot_e / (tot_e + 1.0)
            qm_e = (np_e - nn_e) / tot_e
            elem_w[e] = w_e
            elem_qm[e] = qm_e
            active_mass += w_e

        pi_new = min(0.99, max(0.01, self.cfg.pi_new))
        prior_known = math.log((1.0 - pi_new) / max(1, len(cids)))
        prior_new = math.log(pi_new)

        log_scores: dict[str, float] = {"NEW": prior_new + self.cfg.alpha_new * active_mass}
        c_vecs = {cid: self.lattice.concept_block_vector(cid) for cid in cids}

        best_c: str | None = None
        best_c_log = -1e18
        for cid in cids:
            c_vec = c_vecs[cid]
            compat = 0.0
            conf = 0.0
            for e, w_e in elem_w.items():
                bid = self.lattice.elem_to_block.get(e)
                if bid is None:
                    continue
                mu_cb = float(c_vec.get(bid, 0))
                if mu_cb == 0.0:
                    continue
                prod = elem_qm[e] * mu_cb
                if prod > 0.0:
                    compat += w_e * prod
                elif prod < 0.0:
                    conf += w_e * (-prod)
            lsc = prior_known + (self.cfg.beta_compat * compat) - (self.cfg.gamma_conf * conf)
            log_scores[cid] = lsc
            if lsc > best_c_log:
                best_c_log = lsc
                best_c = cid

        m_max = max(log_scores.values())
        exps = {k: math.exp(v - m_max) for k, v in log_scores.items()}
        z = sum(exps.values())
        probs = {k: v / z for k, v in exps.items()}

        tied_concepts: list[str] = []
        if best_c is not None:
            best_vec = c_vecs[best_c]
            # Concepts mutually non-conflicting on all confirmed blocks belong to the same observable equivalence class
            tied_concepts = [
                cid
                for cid in cids
                if not any(
                    best_vec.get(b, 0) * c_vecs[cid].get(b, 0) < 0
                    for b in (set(best_vec.keys()) | set(c_vecs[cid].keys()))
                )
            ]
        return probs, best_c, probs["NEW"], tied_concepts

    def observe_unknown_word_evidence(
        self,
        word: str,
        *,
        predicate_context: str,
        pos_events: Iterable[str],
        neg_events: Iterable[str],
        speaker_id: str = "default",
        mutate_lattice_on_novel: bool = True,
    ) -> WordHypothesisState:
        """Accumulate independent-context evidence for an unknown word and revise alias vs NEW posterior."""
        hyp = self.hypotheses.get(word)
        if hyp is None:
            hyp = WordHypothesisState(word=word)
            self.hypotheses[word] = hyp

        pos_l = list(pos_events)
        neg_l = list(neg_events)
        ctx_sig = {predicate_context} | set(pos_l) | set(neg_l)
        is_indep = all(_jaccard(ctx_sig, old) <= self.cfg.tau_indep for old in hyp.indep_contexts)
        if is_indep or not hyp.indep_contexts:
            hyp.indep_contexts.append(ctx_sig)

        for e in pos_l:
            hyp.pos_counts[e] += 1
        for e in neg_l:
            hyp.neg_counts[e] += 1

        agg_pos: list[str] = []
        agg_neg: list[str] = []
        for e, cnt in hyp.pos_counts.items():
            agg_pos.extend([e] * cnt)
        for e, cnt in hyp.neg_counts.items():
            agg_neg.extend([e] * cnt)

        probs, best_c, p_new, tied = self.score_word_hypotheses_elements(hyp.pos_counts, hyp.neg_counts)
        hyp.last_probs = probs
        hyp.tied_concepts = tied
        n_indep = len(hyp.indep_contexts)

        if n_indep >= 2:
            p_equiv = sum(probs.get(c, 0.0) for c in tied) if best_c is not None else 0.0
            if p_new >= self.cfg.tau_split and p_new > p_equiv:
                hyp.status = "NOVEL_CONCEPT"
                if hyp.assigned_concept is None or not hyp.assigned_concept.startswith("novel_"):
                    self.novel_counter += 1
                    new_cid = f"novel_{self.novel_counter:04d}"
                    hyp.assigned_concept = new_cid
                    if mutate_lattice_on_novel:
                        self.lattice.observe_concept_turn(new_cid, agg_pos, agg_neg)
                        self.register_observation(new_cid, word, speaker_id=speaker_id, context_tokens=[predicate_context])
            elif best_c is not None and p_equiv >= self.cfg.tau_confirm:
                hyp.status = "CONFIRMED_ALIAS"
                prev_assigned = hyp.assigned_concept
                hyp.assigned_concept = best_c
                if mutate_lattice_on_novel and prev_assigned != best_c:
                    self.register_observation(best_c, word, speaker_id=speaker_id, context_tokens=[predicate_context])
            else:
                hyp.status = "TENTATIVE"
                hyp.assigned_concept = None
        return hyp

    def export_state(self) -> dict:
        return {
            "novel_counter": self.novel_counter,
            "links": [
                {
                    "concept_id": lk.concept_id,
                    "surface": lk.surface,
                    "count": lk.count,
                    "reg_vec": dict(lk.reg_vec),
                }
                for lk in self.links.values()
            ],
            "hypotheses": {
                w: {
                    "status": h.status,
                    "assigned_concept": h.assigned_concept,
                    "tied_concepts": list(h.tied_concepts),
                    "indep_contexts": [sorted(c) for c in h.indep_contexts],
                    "pos_counts": dict(h.pos_counts),
                    "neg_counts": dict(h.neg_counts),
                }
                for w, h in self.hypotheses.items()
            },
        }

    @classmethod
    def from_state(
        cls,
        state: dict,
        lattice: PartitionLattice,
        config: LexiconConfig | None = None,
    ) -> DynamicLexicon:
        lex = cls(lattice=lattice, config=config)
        lex.novel_counter = int(state["novel_counter"])
        for raw in state["links"]:
            lk = RegisterLink(
                concept_id=raw["concept_id"],
                surface=raw["surface"],
                count=int(raw["count"]),
                reg_vec={k: float(v) for k, v in raw["reg_vec"].items()},
            )
            lex.links[(lk.concept_id, lk.surface)] = lk
            lex.surface_to_concepts[lk.surface].add(lk.concept_id)
            lex.concept_to_surfaces[lk.concept_id].add(lk.surface)
        for w, raw in state["hypotheses"].items():
            lex.hypotheses[w] = WordHypothesisState(
                word=w,
                status=raw["status"],
                assigned_concept=raw["assigned_concept"],
                tied_concepts=list(raw.get("tied_concepts", [])),
                indep_contexts=[set(c) for c in raw["indep_contexts"]],
                pos_counts=Counter(raw["pos_counts"]),
                neg_counts=Counter(raw["neg_counts"]),
            )
        return lex


class ExactStringLexiconBaseline:
    """Baseline: strict exact-surface memory only (always picks most frequent surface; cannot cluster registers)."""

    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)

    def register_observation(self, concept_id: str, surface: str, **_kwargs) -> None:
        self.counts[concept_id][surface] += 1

    def select_surface(self, concept_id: str, **_kwargs) -> str | None:
        cnt = self.counts.get(concept_id)
        if not cnt:
            return None
        return cnt.most_common(1)[0][0]
