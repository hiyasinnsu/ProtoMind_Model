"""Non-verbal Metacognitive Engine (`concept_mind/metacog_engine.py`).

Implements:
1. Top-Down context projection for unknown words & masked tokens `[???]`, deciding
   between smooth schema-level continuation vs noisy-channel EIG active clarification.
2. Exact Bayesian log-likelihood updates across conversation turns with explicit
   Novelty Hypothesis `NEW`, feature/predicate Jaccard independence counting, and
   noise-tolerant promotion (`CONFIRMED_ALIAS`) vs novel concept creation (`NOVEL_CONCEPT`).
3. Speaker/actor/time-aware contradiction checking via `ClaimStore`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from concept_mind.claim_store import Claim, ClaimConflict, ClaimStore
from concept_mind.concept_space import (
    ConceptHubSpace,
    SchemaResult,
    compat_score,
    conflict_energy,
    obs_dict_to_vectors,
)
from concept_mind.lexicon import LexiconRegisterLayer, REGISTER_BY_NAME
from concept_mind.ontology_ref import FEATURE_NAMES, NUM_FEATURES


@dataclass
class MetacogConfig:
    tau_contra: float = 1.50
    tau_confirm: float = 0.90
    min_indep_ctx: int = 3
    tau_noise: float = 0.85       # Max mean per-turn conflict allowed for alias promotion
    tau_new: float = 0.72         # Min P(NEW) to branch into a novel ConceptHub
    tau_split: float = 1.60       # Min cumulative conflict against best known hub to branch
    tau_indep: float = 0.60       # Max Jaccard similarity with prior contexts to count as independent
    tau_poly: float = 0.78        # Min top posterior probability for polysemy disambiguation
    delta_poly: float = 0.35      # Min probability gap over 2nd candidate for polysemy
    eps_ear: float = 0.08         # Ear observation noise error probability used in EIG & updates
    beta_compat: float = 1.35     # Log-likelihood reward per compatible feature unit
    gamma_conflict: float = 1.80  # Log-likelihood penalty per conflicting feature unit (tolerates 1 glitch)
    gamma_sys_conflict: float = 4.20  # Extra cumulative penalty when >=2 independent conflicts accumulate
    pi_new: float = 0.12          # Prior probability of a genuinely novel concept
    alpha_new: float = 0.58       # Baseline positive evidence log-likelihood scale for NEW
    schema_smooth_thresh: float = 0.35  # Min shared schema similarity to allow smooth continuation

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tau_contra": self.tau_contra,
            "tau_confirm": self.tau_confirm,
            "min_indep_ctx": self.min_indep_ctx,
            "tau_noise": self.tau_noise,
            "tau_new": self.tau_new,
            "tau_split": self.tau_split,
            "tau_indep": self.tau_indep,
            "tau_poly": self.tau_poly,
            "delta_poly": self.delta_poly,
            "eps_ear": self.eps_ear,
            "beta_compat": self.beta_compat,
            "gamma_conflict": self.gamma_conflict,
            "gamma_sys_conflict": self.gamma_sys_conflict,
            "pi_new": self.pi_new,
            "alpha_new": self.alpha_new,
            "schema_smooth_thresh": self.schema_smooth_thresh,
        }


@dataclass
class CuriosityTension:
    surface: str
    top_candidates: list[tuple[str, float]]
    p_new: float
    eig_axis: str | None
    indep_count: int


@dataclass
class TentativeTracker:
    """Bayesian belief state & independent context ledger for an unknown surface."""

    surface: str
    log_post: dict[str, float]               # keys = known concept_ids + "NEW"
    probs: dict[str, float]
    indep_frames: list[tuple[str, frozenset[str]]] = field(default_factory=list)
    cum_obs_mu: np.ndarray = field(default_factory=lambda: np.zeros((NUM_FEATURES,), dtype=np.float64))
    cum_obs_conf: np.ndarray = field(default_factory=lambda: np.zeros((NUM_FEATURES,), dtype=np.float64))
    per_hub_conflicts: dict[str, list[float]] = field(default_factory=dict)
    register_vec: np.ndarray = field(default_factory=lambda: np.asarray(REGISTER_BY_NAME["ja_catalog"], dtype=np.float64))
    resolved_status: str = "TENTATIVE_DOUBT"  # TENTATIVE_DOUBT | CONFIRMED_ALIAS | NOVEL_CONCEPT
    resolved_concept_id: str | None = None


@dataclass
class CognitiveDecision:
    status: str
    # Status values:
    # FAST_CHAT | CERTAIN | AMBIGUOUS | CONTRADICTORY |
    # SMOOTH_CONTINUATION | CLARIFY_EIG | TENTATIVE_DOUBT | CONFIRMED_ALIAS | NOVEL_CONCEPT
    target_concepts: list[str] = field(default_factory=list)
    selected_surfaces: list[str] = field(default_factory=list)
    conflicts: list[ClaimConflict] = field(default_factory=list)
    shared_schema: SchemaResult | None = None
    eig_axis: str | None = None
    curiosity: CuriosityTension | None = None
    candidate_probs: dict[str, float] = field(default_factory=dict)


def _softmax_log_dict(log_d: dict[str, float]) -> dict[str, float]:
    mx = max(log_d.values())
    exps = {k: math.exp(max(-40.0, min(40.0, v - mx))) for k, v in log_d.items()}
    tot = sum(exps.values())
    return {k: v / max(1e-12, tot) for k, v in exps.items()}


def _entropy(probs: list[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


class MetacogSchemaEngine:
    """Core non-verbal cognitive orchestrator combining ConceptHubs, Claims, Lexicon, and Bayesian EIG."""

    def __init__(
        self,
        hub_space: ConceptHubSpace,
        lexicon: LexiconRegisterLayer,
        claim_store: ClaimStore | None = None,
        config: MetacogConfig | None = None,
    ) -> None:
        self.hubs = hub_space
        self.lex = lexicon
        self.claims = claim_store if claim_store is not None else ClaimStore()
        self.cfg = config if config is not None else MetacogConfig()
        self.trackers: dict[str, TentativeTracker] = {}

    def _init_tracker(self, surface: str, register_name: str = "ja_catalog") -> TentativeTracker:
        all_cids = list(self.hubs.hubs.keys())
        n_known = max(1, len(all_cids))
        log_post: dict[str, float] = {
            cid: math.log((1.0 - self.cfg.pi_new) / n_known) for cid in all_cids
        }
        log_post["NEW"] = math.log(max(1e-6, self.cfg.pi_new))
        probs = _softmax_log_dict(log_post)
        rv = np.asarray(REGISTER_BY_NAME.get(register_name, REGISTER_BY_NAME["ja_catalog"]), dtype=np.float64)
        tr = TentativeTracker(surface=surface, log_post=log_post, probs=probs, register_vec=rv)
        self.trackers[surface] = tr
        return tr

    def _is_independent_context(
        self,
        tracker: TentativeTracker,
        predicate: str,
        feat_keys: frozenset[str],
    ) -> bool:
        if not tracker.indep_frames:
            return True
        if not feat_keys:
            return False
        for prev_pred, prev_keys in tracker.indep_frames:
            union_sz = len(prev_keys | feat_keys)
            inter_sz = len(prev_keys & feat_keys)
            jacc = inter_sz / max(1, union_sz)
            if jacc > self.cfg.tau_indep and prev_pred == predicate:
                return False
            if jacc >= 0.85:  # almost identical feature bundle even with synonym predicate
                return False
        return True

    def score_masked_context(
        self,
        obs_feats: dict[str, float],
        *,
        goal_requires_disambig: bool = True,
        excluded_axes: set[str] | None = None,
    ) -> CognitiveDecision:
        """Top-Down context projection for `[???]` or unknown context without updating lexicon permanently."""
        omu, oconf = obs_dict_to_vectors(obs_feats, default_conf=1.0)
        excl = excluded_axes or set()
        # Evaluate log posterior over all known hubs
        log_d: dict[str, float] = {}
        conflicts_map: dict[str, float] = {}
        for cid, hub in self.hubs.hubs.items():
            c_ok = compat_score(omu, oconf, hub.mu, hub.conf)
            c_bad, _ = conflict_energy(omu, oconf, hub.mu, hub.conf)
            log_d[cid] = self.cfg.beta_compat * c_ok - self.cfg.gamma_conflict * c_bad
            conflicts_map[cid] = c_bad

        probs = _softmax_log_dict(log_d)
        ranked = sorted(probs.keys(), key=lambda c: -probs[c])
        top_cids = [c for c in ranked[:5] if probs[c] >= 0.08]
        if not top_cids:
            top_cids = ranked[:2]

        # Check if already uniquely confident
        if probs[ranked[0]] >= self.cfg.tau_confirm and (len(ranked) == 1 or probs[ranked[0]] - probs[ranked[1]] >= 0.55):
            surf = self.lex.select_surface(ranked[0], REGISTER_BY_NAME["ja_casual"])
            return CognitiveDecision(
                status="CERTAIN",
                target_concepts=[ranked[0]],
                selected_surfaces=[surf],
                candidate_probs={c: probs[c] for c in ranked[:4]},
            )

        # Multiple candidates remain -> compute shared schema
        top_pair = [(self.hubs.get_hub(c).mu, self.hubs.get_hub(c).conf) for c in top_cids[:2]]
        schema = self.hubs.emerge_common_schema(top_pair) if len(top_pair) >= 2 else None

        # Smooth continuation if goal does NOT require differentiating the top candidates AND schema overlaps well
        if not goal_requires_disambig and schema is not None and schema.similarity_score >= self.cfg.schema_smooth_thresh:
            return CognitiveDecision(
                status="SMOOTH_CONTINUATION",
                target_concepts=top_cids[:2],
                shared_schema=schema,
                candidate_probs={c: probs[c] for c in ranked[:4]},
            )

        # Clarification required -> select EIG-maximizing axis under noisy Ear channel `eps_ear`
        best_ax = self.select_eig_axis({c: probs[c] for c in ranked[:6]}, excluded_axes=excl)
        return CognitiveDecision(
            status="CLARIFY_EIG",
            target_concepts=top_cids[:3],
            shared_schema=schema,
            eig_axis=best_ax,
            candidate_probs={c: probs[c] for c in ranked[:5]},
        )

    def select_eig_axis(
        self,
        cand_probs: dict[str, float],
        excluded_axes: set[str] | None = None,
    ) -> str | None:
        """Select attribute axis maximizing noisy-channel Expected Information Gain EIG_{eps}."""
        cids = [c for c, p in cand_probs.items() if p > 1e-4 and c in self.hubs.hubs]
        if len(cids) < 2:
            return None
        tot_p = sum(cand_probs[c] for c in cids)
        ps = [cand_probs[c] / max(1e-12, tot_p) for c in cids]
        h_before = _entropy(ps)
        eps = float(np.clip(self.cfg.eps_ear, 0.0, 0.45))
        excl = excluded_axes or set()

        best_ax: str | None = None
        best_eig = -1e9
        for d, fname in enumerate(FEATURE_NAMES):
            if fname in excl:
                continue
            # Skip axis if all top candidates share exact same sign
            vals = [float(self.hubs.get_hub(c).mu[d]) for c in cids]
            if max(vals) - min(vals) < 0.5:
                continue

            # Compute P(obs = YES | c) and P(obs = NO | c)
            p_yes_terms = []
            p_no_terms = []
            for p_c, v in zip(ps, vals):
                py = (1.0 - eps) if v > 0.2 else (eps if v < -0.2 else 0.5)
                p_yes_terms.append(p_c * py)
                p_no_terms.append(p_c * (1.0 - py))
            p_yes = sum(p_yes_terms)
            p_no = sum(p_no_terms)
            h_yes = _entropy([t / max(1e-12, p_yes) for t in p_yes_terms]) if p_yes > 1e-9 else h_before
            h_no = _entropy([t / max(1e-12, p_no) for t in p_no_terms]) if p_no > 1e-9 else h_before
            eig = h_before - (p_yes * h_yes + p_no * h_no)
            if eig > best_eig:
                best_eig = eig
                best_ax = fname
        return best_ax

    def apply_reply_to_probs(
        self,
        cand_probs: dict[str, float],
        axis: str,
        reply_value: str,
    ) -> dict[str, float]:
        """Update posterior probabilities over candidates from 4-value reply (`YES/NO/PARTIAL/UNKNOWN`)."""
        rv = reply_value.upper()
        if rv == "UNKNOWN":
            return dict(cand_probs)

        d = FEATURE_NAMES.index(axis)
        eps = float(np.clip(self.cfg.eps_ear, 0.01, 0.45))
        new_unnorm: dict[str, float] = {}
        for cid, p in cand_probs.items():
            if cid not in self.hubs.hubs:
                new_unnorm[cid] = p
                continue
            v = float(self.hubs.get_hub(cid).mu[d])
            if rv == "YES":
                lk = (1.0 - eps) if v > 0.2 else (eps if v < -0.2 else 0.5)
            elif rv == "NO":
                lk = eps if v > 0.2 else ((1.0 - eps) if v < -0.2 else 0.5)
            elif rv == "PARTIAL":
                lk = (1.0 - 0.6 * eps) if v > 0.2 else (0.35 if v < -0.2 else 0.55)
            else:
                lk = 1.0
            new_unnorm[cid] = p * lk
        tot = sum(new_unnorm.values())
        return {k: v / max(1e-12, tot) for k, v in new_unnorm.items()}

    def observe_unknown_word_turn(
        self,
        surface: str,
        obs_feats: dict[str, float],
        *,
        predicate: str = "describe",
        register_name: str = "ja_catalog",
        goal_requires_disambig: bool = True,
    ) -> CognitiveDecision:
        """Observe one conversational turn mentioning an unknown surface; accumulate Bayesian evidence."""
        # If already promoted to CONFIRMED in lexicon, resolve normally
        if surface in self.lex.all_known_surfaces():
            links = [lk for lk in self.lex.by_surface[surface] if lk.status == "CONFIRMED"]
            return CognitiveDecision(
                status="CERTAIN",
                target_concepts=[lk.concept_id for lk in links],
                selected_surfaces=[surface],
            )

        tr = self.trackers.get(surface) or self._init_tracker(surface, register_name=register_name)
        if tr.resolved_status != "TENTATIVE_DOUBT" and tr.resolved_concept_id is not None:
            return CognitiveDecision(
                status=tr.resolved_status,
                target_concepts=[tr.resolved_concept_id],
                selected_surfaces=[surface],
            )

        feat_keys = frozenset(obs_feats.keys())
        is_indep = self._is_independent_context(tr, predicate, feat_keys)
        omu, oconf = obs_dict_to_vectors(obs_feats, default_conf=1.0)

        if is_indep:
            tr.indep_frames.append((predicate, feat_keys))
            # Accumulate profile features into tentative cumulative vector
            act = oconf > 1e-6
            denom = tr.cum_obs_conf + oconf + 1e-8
            tr.cum_obs_mu = np.where(act, (tr.cum_obs_conf * tr.cum_obs_mu + oconf * omu) / denom, tr.cum_obs_mu)
            tr.cum_obs_conf = np.clip(tr.cum_obs_conf + oconf * (1.0 - 0.5 * tr.cum_obs_conf), 0.0, 1.0)

            # Recompute Bayesian log-posteriors over cumulative independent observations:
            # 1 isolated feature conflict is tolerated cleanly (gamma_conflict only),
            # while >=2 independent cumulative conflicts trigger super-linear systematic penalty.
            n_known = max(1, len(self.hubs.hubs))
            lp_known = math.log(max(1e-9, (1.0 - self.cfg.pi_new) / n_known))
            lp_new = math.log(max(1e-9, self.cfg.pi_new))

            for cid, hub in self.hubs.hubs.items():
                c_bad_turn, _ = conflict_energy(omu, oconf, hub.mu, hub.conf)
                tr.per_hub_conflicts.setdefault(cid, []).append(c_bad_turn)

                cum_ok = compat_score(tr.cum_obs_mu, tr.cum_obs_conf, hub.mu, hub.conf)
                cum_bad, _ = conflict_energy(tr.cum_obs_mu, tr.cum_obs_conf, hub.mu, hub.conf)
                sys_pen = self.cfg.gamma_sys_conflict * max(0.0, cum_bad - 1.0)
                tr.log_post[cid] = lp_known + self.cfg.beta_compat * cum_ok - self.cfg.gamma_conflict * cum_bad - sys_pen

            obs_strength = float(np.sum(tr.cum_obs_conf * np.abs(tr.cum_obs_mu)))
            tr.log_post["NEW"] = lp_new + self.cfg.alpha_new * obs_strength
            tr.probs = _softmax_log_dict(tr.log_post)

        # Rank known hypotheses + NEW
        known_ranked = sorted([k for k in tr.probs if k != "NEW"], key=lambda k: -tr.probs[k])
        best_cid = known_ranked[0]
        p_best = tr.probs[best_cid]
        p_new = tr.probs["NEW"]
        n_indep = len(tr.indep_frames)
        best_confs = tr.per_hub_conflicts.get(best_cid, [0.0])
        mean_conf_best = float(np.mean(best_confs))

        # Check novel-concept branching condition first: requires >=2 independent turns + sustained conflict vs closest hubs
        cum_confs_known = [sum(tr.per_hub_conflicts.get(cid, [0.0])) for cid in known_ranked[:5]]
        min_nearest_conflict = min(cum_confs_known) if cum_confs_known else 0.0

        # Evaluate cumulative accumulated profile against nearest known hub too
        cum_best_conf, _ = conflict_energy(
            tr.cum_obs_mu, tr.cum_obs_conf, self.hubs.get_hub(best_cid).mu, self.hubs.get_hub(best_cid).conf
        )
        eff_conflict = max(min_nearest_conflict, cum_best_conf)

        if n_indep >= 2 and p_new >= self.cfg.tau_new and (eff_conflict >= self.cfg.tau_split or n_indep >= self.cfg.min_indep_ctx):
            new_hub = self.hubs.mint_novel_concept(tr.cum_obs_mu, tr.cum_obs_conf, display_label=surface)
            self.lex.add_link(surface, new_hub.concept_id, tr.register_vec, status="CONFIRMED", confidence=float(p_new), evidence_count=n_indep)
            tr.resolved_status = "NOVEL_CONCEPT"
            tr.resolved_concept_id = new_hub.concept_id
            return CognitiveDecision(
                status="NOVEL_CONCEPT",
                target_concepts=[new_hub.concept_id],
                selected_surfaces=[surface],
                candidate_probs={"NEW": p_new, best_cid: p_best},
            )

        # Check noise-tolerant alias promotion: P(c*) >= tau_confirm AND >= min_indep_ctx AND mean_conflict <= tau_noise
        if p_best >= self.cfg.tau_confirm and n_indep >= self.cfg.min_indep_ctx and mean_conf_best <= self.cfg.tau_noise:
            self.lex.add_link(surface, best_cid, tr.register_vec, status="CONFIRMED", confidence=float(p_best), evidence_count=n_indep)
            tr.resolved_status = "CONFIRMED_ALIAS"
            tr.resolved_concept_id = best_cid
            return CognitiveDecision(
                status="CONFIRMED_ALIAS",
                target_concepts=[best_cid],
                selected_surfaces=[surface],
                candidate_probs={c: tr.probs[c] for c in known_ranked[:3]},
            )

        # Remain in explicit doubt (`TENTATIVE_DOUBT`) and emit CuriosityTension
        top_cands = [(cid, tr.probs[cid]) for cid in known_ranked[:3]]
        eig_ax = self.select_eig_axis({cid: tr.probs[cid] for cid in known_ranked[:5]})
        schema = None
        if len(known_ranked) >= 2:
            schema = self.hubs.emerge_common_schema([
                (self.hubs.get_hub(known_ranked[0]).mu, self.hubs.get_hub(known_ranked[0]).conf),
                (self.hubs.get_hub(known_ranked[1]).mu, self.hubs.get_hub(known_ranked[1]).conf),
            ])
        cur = CuriosityTension(surface=surface, top_candidates=top_cands, p_new=p_new, eig_axis=eig_ax, indep_count=n_indep)
        return CognitiveDecision(
            status="TENTATIVE_DOUBT",
            target_concepts=[c for c, _ in top_cands],
            selected_surfaces=[surface],
            shared_schema=schema,
            eig_axis=eig_ax if goal_requires_disambig else None,
            curiosity=cur,
            candidate_probs={**{c: tr.probs[c] for c in known_ranked[:3]}, "NEW": p_new},
        )

    def process_structured_utterance(
        self,
        *,
        turn_id: int,
        intent: str,
        mentions: list[str],
        subject_actor: str = "ユーザー",
        predicate: str = "state",
        polarity: int = 0,
        time_scope: str = "TIMELESS",
        certainty: float = 1.0,
        obs_feats: dict[str, float] | None = None,
        context_register: str = "ja_casual",
        goal_requires_disambig: bool = True,
        user_prev_surface: str | None = None,
    ) -> CognitiveDecision:
        """Main cognitive processing entry point after the Ear extracts structure."""
        if intent == "FAST_CHAT":
            return CognitiveDecision(status="FAST_CHAT")

        feats = obs_feats or {}
        reg_vec = REGISTER_BY_NAME.get(context_register, REGISTER_BY_NAME["ja_casual"])

        # Handle masked [???] token directly via Top-Down context projection
        if "[???]" in mentions:
            return self.score_masked_context(feats, goal_requires_disambig=goal_requires_disambig)

        # Analogy across two known mentions ("りんごと梨")
        if intent == "ANALOGY" and len(mentions) >= 2:
            res_list = [
                self.lex.resolve_surface(m, feats, self.hubs, tau_poly=self.cfg.tau_poly, delta_poly=self.cfg.delta_poly)
                for m in mentions[:2]
            ]
            if all(r.status == "RESOLVED" for r in res_list):
                h1 = self.hubs.get_hub(res_list[0].candidates[0])
                h2 = self.hubs.get_hub(res_list[1].candidates[0])
                schema = self.hubs.emerge_common_schema([(h1.mu, h1.conf), (h2.mu, h2.conf)])
                s1 = self.lex.select_surface(h1.concept_id, reg_vec, user_prev_surface=mentions[0])
                s2 = self.lex.select_surface(h2.concept_id, reg_vec, user_prev_surface=mentions[1])
                return CognitiveDecision(
                    status="CERTAIN",
                    target_concepts=[h1.concept_id, h2.concept_id],
                    selected_surfaces=[s1, s2],
                    shared_schema=schema,
                )

        if not mentions and feats:
            return self.score_masked_context(feats, goal_requires_disambig=goal_requires_disambig)
        if not mentions:
            return CognitiveDecision(status="FAST_CHAT")

        # Resolve mentions via Lexicon
        primary = mentions[0]
        res = self.lex.resolve_surface(
            primary,
            feats,
            self.hubs,
            tau_poly=self.cfg.tau_poly,
            delta_poly=self.cfg.delta_poly,
        )

        # Unknown or tentative surface -> Bayesian cross-situational acquisition
        if res.status in ("UNKNOWN", "TENTATIVE"):
            return self.observe_unknown_word_turn(
                primary,
                feats,
                predicate=predicate,
                register_name=context_register,
                goal_requires_disambig=goal_requires_disambig,
            )

        # Polysemy unresolved -> AMBIGUOUS + EIG axis (NEVER overconfidently commit!)
        if res.status == "AMBIGUOUS":
            eig_ax = self.select_eig_axis(res.probs)
            cands = res.candidates[:2]
            surf_opts = [self.lex.select_surface(c, reg_vec) for c in cands]
            return CognitiveDecision(
                status="AMBIGUOUS",
                target_concepts=cands,
                selected_surfaces=surf_opts,
                eig_axis=eig_ax,
                candidate_probs=res.probs,
            )

        # Unique resolved concept hub! Check ClaimStore (EPISODIC_CLAIM vs CONCEPT_PROPERTY)
        cid = res.candidates[0]
        selected_sf = self.lex.select_surface(cid, reg_vec, user_prev_surface=user_prev_surface or primary)
        ctype = "EPISODIC_CLAIM" if intent == "EPISODIC_CLAIM" else "CONCEPT_PROPERTY"
        claim = Claim(
            turn_id=turn_id,
            speaker="user",
            subject_actor=subject_actor,
            target_concept_id=cid,
            target_surface=primary,
            predicate=predicate,
            polarity=polarity if polarity != 0 else 1,
            time_scope=time_scope,
            certainty=certainty,
            claim_type=ctype,
            obs_feats=feats,
        )
        conflicts = self.claims.check_and_add(claim, self.hubs, tau_contra=self.cfg.tau_contra)
        if conflicts:
            return CognitiveDecision(
                status="CONTRADICTORY",
                target_concepts=[cid],
                selected_surfaces=[selected_sf],
                conflicts=conflicts,
            )
        return CognitiveDecision(
            status="CERTAIN",
            target_concepts=[cid],
            selected_surfaces=[selected_sf],
            candidate_probs=res.probs,
        )
