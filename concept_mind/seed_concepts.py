"""Initial non-verbal seed concept builder (`concept_mind/seed_concepts.py`).

Populates ONLY `SEED_CONCEPT_SPECS` (73 everyday concepts). Held-out unseen concepts
and test novel concepts are NEVER added here.
"""

from __future__ import annotations

import numpy as np

from concept_mind.concept_space import ConceptHub, ConceptHubSpace, obs_dict_to_vectors
from concept_mind.ontology_ref import FEATURE_NAMES, NUM_FEATURES, SEED_CONCEPT_SPECS

# Mapping from seed concept subgroups -> taxonomic prototype names (seed-only, zero held-out access)
_SUBGROUP_PROTOTYPE_MAP: dict[str, str] = {
    "tree_pome_fruit": "tree_fruit_pair",
    "tree_fruit": "tree_fruit_pair",
    "tree_stone_fruit": "tree_fruit_pair",
    "citrus_fruit": "citrus_pair",
    "road_vehicle": "road_motor_vehicle_pair",
    "rail_vehicle": "rail_vehicle_pair",
    "domestic_mammal": "domestic_mammal_pair",
    "wild_mammal": "wild_mammal_pair",
    "bird": "flying_bird_pair",
    "cutting_tool": "cutting_tool_pair",
    "writing_tool": "writing_tool_pair",
    "digital_device": "digital_device_pair",
    "tech_corp": "tech_corp_pair",
    "hot_drink": "hot_drink_pair",
    "precipitation": "precipitation_pair",
    "sweet_confection": "sweet_pair",
}


def build_seed_concept_space() -> ConceptHubSpace:
    """Instantiate the 73 seed ConceptHubs cleanly."""
    space = ConceptHubSpace()
    for spec in SEED_CONCEPT_SPECS:
        mu, conf = obs_dict_to_vectors(spec["feats"], default_conf=1.0)
        rels = {(r[0], r[1]) for r in spec.get("relations", [])}
        hub = ConceptHub(
            concept_id=spec["id"],
            mu=mu,
            conf=conf,
            relations=rels,
            is_novel=False,
            display_label=spec["surfaces"][0][0],
        )
        space.add_hub(hub)
    return space


def build_seed_taxonomic_prototypes(space: ConceptHubSpace) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute taxonomic schema prototypes purely from the 73 seed hubs (never reading test GT)."""
    grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for spec in SEED_CONCEPT_SPECS:
        tax = _SUBGROUP_PROTOTYPE_MAP.get(spec["subgroup"])
        if tax is not None:
            h = space.get_hub(spec["id"])
            grouped.setdefault(tax, []).append((h.mu, h.conf))

    protos: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tax, members in grouped.items():
        if len(members) >= 2:
            res = space.emerge_common_schema(members, tau_w=0.45)
            # Keep soft mean across members so partial correlations remain informative under noise
            mus = np.stack([m[0] for m in members], axis=0)
            confs = np.stack([m[1] for m in members], axis=0)
            w_sum = confs.sum(axis=0)
            mean_mu = np.where(w_sum > 1e-6, (mus * confs).sum(axis=0) / np.maximum(1e-8, w_sum), 0.0)
            mean_conf = np.where(w_sum > 1e-6, confs.mean(axis=0), 0.0)
            # Boost unanimous core schema weights
            core = res.shared_conf > 0.2
            p_mu = np.where(core, res.shared_mu, mean_mu)
            p_conf = np.where(core, np.maximum(res.shared_conf, mean_conf), 0.5 * mean_conf)
            protos[tax] = (p_mu, p_conf)
    assert len(FEATURE_NAMES) == NUM_FEATURES
    return protos
