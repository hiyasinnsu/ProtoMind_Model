"""Non-verbal Conceptual Hub Space (`concept_mind/concept_space.py`).

Pure Python + NumPy non-autoregressive concept schema representation:
- Distinguishes unmentioned (`0`) from explicit negation (`-1`) and positive presence (`+1`).
- Emerges shared schemas and discriminating diffs in a single parallel step without text tokens.
- Computes signed compatibility and explicit conflict energy with causal feature attribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from concept_mind.ontology_ref import FEAT_IDX, FEATURE_NAMES, NUM_FEATURES


def obs_dict_to_vectors(
    obs_feats: dict[str, float],
    default_conf: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert `{feature_name: signed_val}` dict to `(mu[D], conf[D])` arrays."""
    mu = np.zeros((NUM_FEATURES,), dtype=np.float64)
    conf = np.zeros((NUM_FEATURES,), dtype=np.float64)
    for k, v in obs_feats.items():
        idx = FEAT_IDX.get(k)
        if idx is not None and v != 0.0:
            mu[idx] = float(np.clip(v, -1.0, 1.0))
            conf[idx] = float(np.clip(abs(v) * default_conf, 0.0, 1.0))
    return mu, conf


@dataclass
class ConceptHub:
    """Language-free concept hub holding experiential/semantic profile and relations."""

    concept_id: str
    mu: np.ndarray              # float64 (D,) in [-1, 1]
    conf: np.ndarray            # float64 (D,) in [0, 1]
    relations: set[tuple[str, str]] = field(default_factory=set)
    is_novel: bool = False
    display_label: str = ""     # metadata only; never read during reasoning

    def clone(self) -> "ConceptHub":
        return ConceptHub(
            concept_id=self.concept_id,
            mu=self.mu.copy(),
            conf=self.conf.copy(),
            relations=set(self.relations),
            is_novel=self.is_novel,
            display_label=self.display_label,
        )


@dataclass
class SchemaResult:
    """Result of non-verbal parallel superposition of two or more concepts."""

    shared_mu: np.ndarray
    shared_conf: np.ndarray
    shared_pos: tuple[str, ...]
    shared_neg: tuple[str, ...]
    diff_axes: tuple[str, ...]
    similarity_score: float


def compat_score(
    obs_mu: np.ndarray,
    obs_conf: np.ndarray,
    hub_mu: np.ndarray,
    hub_conf: np.ndarray,
) -> float:
    """Weighted same-sign agreement across co-observed axes."""
    weights = obs_conf * hub_conf
    same = np.maximum(0.0, obs_mu * hub_mu)
    return float(np.sum(weights * same))


def conflict_energy(
    obs_mu: np.ndarray,
    obs_conf: np.ndarray,
    hub_mu: np.ndarray,
    hub_conf: np.ndarray,
) -> tuple[float, list[tuple[str, float]]]:
    """Explicit opposite-sign conflict energy + sorted per-axis attribution.

    Unobserved/neutral axes (`0`) contribute ZERO conflict.
    """
    weights = obs_conf * hub_conf
    opp = np.maximum(0.0, -(obs_mu * hub_mu))
    contrib = weights * opp
    total = float(np.sum(contrib))
    nz = np.where(contrib > 1e-6)[0]
    reasons = sorted(((FEATURE_NAMES[int(i)], float(contrib[i])) for i in nz), key=lambda x: -x[1])
    return total, reasons


class ConceptHubSpace:
    """Working memory & semantic hub repository for non-verbal conceptual reasoning."""

    def __init__(self) -> None:
        self.hubs: dict[str, ConceptHub] = {}
        self._novel_seq: int = 0

    def add_hub(self, hub: ConceptHub) -> None:
        self.hubs[hub.concept_id] = hub

    def get_hub(self, concept_id: str) -> ConceptHub:
        return self.hubs[concept_id]

    def mint_novel_concept(
        self,
        mu: np.ndarray,
        conf: np.ndarray,
        relations: set[tuple[str, str]] | None = None,
        display_label: str = "",
    ) -> ConceptHub:
        self._novel_seq += 1
        cid = f"novel_{self._novel_seq:04d}"
        hub = ConceptHub(
            concept_id=cid,
            mu=np.clip(mu.astype(np.float64), -1.0, 1.0),
            conf=np.clip(conf.astype(np.float64), 0.0, 1.0),
            relations=set(relations or ()),
            is_novel=True,
            display_label=display_label or cid,
        )
        self.hubs[cid] = hub
        return hub

    def update_hub_evidence(
        self,
        concept_id: str,
        obs_mu: np.ndarray,
        obs_conf: np.ndarray,
        lr: float = 0.5,
    ) -> None:
        """Incrementally integrate new non-verbal feature observations into a hub."""
        hub = self.hubs[concept_id]
        active = obs_conf > 1e-6
        new_conf = np.clip(hub.conf + np.where(active, (1.0 - hub.conf) * lr, 0.0), 0.0, 1.0)
        denom = hub.conf + obs_conf + 1e-8
        blended = (hub.conf * hub.mu + obs_conf * obs_mu) / denom
        hub.mu = np.where(active, np.clip(blended, -1.0, 1.0), hub.mu)
        hub.conf = new_conf

    def emerge_common_schema(
        self,
        items: list[tuple[np.ndarray, np.ndarray]],
        tau_w: float = 0.45,
        tau_diff: float = 0.85,
    ) -> SchemaResult:
        """Superpose multiple `(mu, conf)` concept profiles into a shared schema & diff set."""
        assert len(items) >= 2
        mus = np.stack([it[0] for it in items], axis=0)      # (K, D)
        confs = np.stack([it[1] for it in items], axis=0)    # (K, D)

        # Pairwise or groupwise intersection: robust even with missing/noisy dimensions
        w_sum = confs.sum(axis=0)
        signed_sum = (confs * mus).sum(axis=0)
        shared_mu = np.zeros((NUM_FEATURES,), dtype=np.float64)
        shared_conf = np.zeros((NUM_FEATURES,), dtype=np.float64)

        pos_axes: list[str] = []
        neg_axes: list[str] = []
        diff_axes: list[tuple[float, str]] = []

        compat_total = 0.0
        conflict_total = 0.0
        active_union = 0

        for d in range(NUM_FEATURES):
            active_k = confs[:, d] >= tau_w
            n_act = int(active_k.sum())
            if n_act == 0:
                continue
            active_union += 1
            vals = mus[active_k, d]
            has_pos = bool(np.any(vals > 0.2))
            has_neg = bool(np.any(vals < -0.2))
            if has_pos and has_neg:
                # Explicitly conflicting polarity between concepts -> discriminating axis
                c_pair = float(abs(vals.max() - vals.min()) * min(confs[active_k, d]))
                conflict_total += c_pair
                diff_axes.append((c_pair, FEATURE_NAMES[d]))
            elif n_act >= 2 and (has_pos or has_neg):
                avg_v = float(signed_sum[d] / max(1e-8, w_sum[d]))
                avg_c = float(confs[active_k, d].mean())
                shared_mu[d] = avg_v
                shared_conf[d] = avg_c
                compat_total += avg_c
                if avg_v > 0.2:
                    pos_axes.append(FEATURE_NAMES[d])
                elif avg_v < -0.2:
                    neg_axes.append(FEATURE_NAMES[d])
            elif n_act == 1 and abs(float(vals[0])) >= tau_diff:
                diff_axes.append((0.5 * float(confs[active_k, d][0]), FEATURE_NAMES[d]))

        diff_axes.sort(key=lambda x: -x[0])
        # Normalized similarity: high positive when co-observed axes agree, negative when many conflict
        co_obs = int(((confs >= tau_w).sum(axis=0) >= 2).sum())
        sim = (compat_total - 1.75 * conflict_total) / max(1.0, float(co_obs))

        return SchemaResult(
            shared_mu=shared_mu,
            shared_conf=shared_conf,
            shared_pos=tuple(pos_axes),
            shared_neg=tuple(neg_axes),
            diff_axes=tuple(ax for _, ax in diff_axes),
            similarity_score=float(sim),
        )

    def similarity(self, a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
        return self.emerge_common_schema([a, b]).similarity_score

    def score_against_prototypes(
        self,
        obs_mu: np.ndarray,
        obs_conf: np.ndarray,
        prototypes: dict[str, tuple[np.ndarray, np.ndarray]],
        gamma: float = 1.5,
    ) -> tuple[str, dict[str, float]]:
        scores: dict[str, float] = {}
        for name, (pmu, pconf) in prototypes.items():
            c_ok = compat_score(obs_mu, obs_conf, pmu, pconf)
            c_bad, _ = conflict_energy(obs_mu, obs_conf, pmu, pconf)
            scores[name] = c_ok - gamma * c_bad
        best = max(scores, key=lambda k: scores[k])
        return best, scores

    def complete_noisy_observation(
        self,
        obs_mu: np.ndarray,
        obs_conf: np.ndarray,
        tau_min_compat: float = 3.0,
        top_k: int = 2,
        fill_weight: float = 0.72,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Non-leaky Top-Down pattern completion using stored ConceptHubs only (no GT labels)."""
        if not self.hubs:
            return obs_mu.copy(), obs_conf.copy()

        scored: list[tuple[float, float, ConceptHub]] = []
        for hub in self.hubs.values():
            c_ok = compat_score(obs_mu, obs_conf, hub.mu, hub.conf)
            c_bad, _ = conflict_energy(obs_mu, obs_conf, hub.mu, hub.conf)
            scored.append((c_ok - 2.0 * c_bad, c_ok, hub))
        scored.sort(key=lambda x: -x[0])

        best_score, best_compat, _ = scored[0]
        if best_compat < tau_min_compat:
            return obs_mu.copy(), obs_conf.copy()

        k_slice = scored[: max(1, top_k)]
        logits = np.array([s[0] for s in k_slice], dtype=np.float64)
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= max(1e-12, float(weights.sum()))
        top_prob = float(weights[0])

        hat_mu = np.zeros((NUM_FEATURES,), dtype=np.float64)
        hat_conf = np.zeros((NUM_FEATURES,), dtype=np.float64)
        for w, (_, _, hub) in zip(weights, k_slice):
            hat_mu += float(w) * hub.mu
            hat_conf += float(w) * hub.conf

        mu_out = obs_mu.copy()
        conf_out = obs_conf.copy()
        for d in range(NUM_FEATURES):
            if obs_conf[d] < 0.2:
                # Top-Down expectation restoration for dropped-out attributes
                if abs(hat_mu[d]) >= 0.45 and top_prob >= 0.40:
                    mu_out[d] = float(np.sign(hat_mu[d]))
                    conf_out[d] = float(np.clip(fill_weight * hat_conf[d], 0.0, 1.0))
            else:
                # Attenuate/correct isolated flip noise strongly contradicted by retrieved prototype
                if top_prob >= 0.65 and abs(hat_mu[d]) >= 0.75 and obs_mu[d] * hat_mu[d] < -0.4:
                    mu_out[d] = float(np.sign(hat_mu[d]))
                    conf_out[d] = float(np.clip(0.65 * hat_conf[d], 0.0, 1.0))
        return mu_out, conf_out
