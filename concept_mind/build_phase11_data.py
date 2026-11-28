"""Benchmark-First generator & SHA256 lock (`data_phase11/`) for Phase 11 (`ProtoMind-Concept`).

Must be executed BEFORE implementing `concept_space.py`, `claim_store.py`,
`lexicon.py`, and `metacog_engine.py` (Design Doc v2.2 Task 11-1).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concept_mind.ontology_ref import (
    DEV_NOVEL_WORDS,
    FEATURE_NAMES,
    HELDOUT_UNSEEN_CONCEPTS,
    INDEPENDENT_TAXONOMY_GT,
    NOVEL_CONCEPT_SPECS,
    SEED_CONCEPT_BY_ID,
    SEED_CONCEPT_SPECS,
    TEST_11C_NOVEL_WORDS,
    TEST_11D_NOVEL_WORDS,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data_phase11"
MANIFEST_PATH = DATA_DIR / "manifest.sha256"
MASTER_SEED = 20261125

DATASET_FILES: tuple[str, ...] = (
    "dev_cal.json",
    "test_11a.json",
    "test_11b.json",
    "test_11c.json",
    "test_11d_ear.json",
    "test_11d.json",
)


def _group_map_from_taxonomy() -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for c in SEED_CONCEPT_SPECS:
        sg = c["subgroup"]
        groups.setdefault(sg, []).append(c)
    return groups


# Explicit taxonomic mapping of concept IDs -> independent taxonomic group (NOT derived from algorithm)
CONCEPT_TO_TAX: dict[str, str] = {
    "c_apple_fruit": "tree_fruit_pair",
    "c_pear_fruit": "tree_fruit_pair",
    "c_persimmon": "tree_fruit_pair",
    "c_peach": "tree_fruit_pair",
    "c_orange": "citrus_pair",
    "c_lemon": "citrus_pair",
    "c_car": "road_motor_vehicle_pair",
    "c_bus": "road_motor_vehicle_pair",
    "c_truck": "road_motor_vehicle_pair",
    "c_train": "rail_vehicle_pair",
    "c_shinkansen": "rail_vehicle_pair",
    "c_dog": "domestic_mammal_pair",
    "c_cat": "domestic_mammal_pair",
    "c_lion": "wild_mammal_pair",
    "c_elephant": "wild_mammal_pair",
    "c_sparrow": "flying_bird_pair",
    "c_eagle": "flying_bird_pair",
    "c_knife": "cutting_tool_pair",
    "c_scissors": "cutting_tool_pair",
    "c_pen": "writing_tool_pair",
    "c_pencil": "writing_tool_pair",
    "c_smartphone": "digital_device_pair",
    "c_laptop": "digital_device_pair",
    "c_apple_corp": "tech_corp_pair",
    "c_amazon_corp": "tech_corp_pair",
    "c_coffee": "hot_drink_pair",
    "c_green_tea": "hot_drink_pair",
    "c_rain": "precipitation_pair",
    "c_snow": "precipitation_pair",
    "c_candy": "sweet_pair",
    "c_chocolate": "sweet_pair",
}


def _corrupt_obs(
    rng: np.random.Generator,
    feats: dict[str, float],
    drop_rate: float = 0.25,
    flip_rate: float = 0.10,
) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = sorted(feats.keys())
    for k in keys:
        if rng.random() < drop_rate:
            continue
        val = float(feats[k])
        if rng.random() < flip_rate:
            val = -val
        out[k] = val
    if not out and keys:
        out[keys[0]] = float(feats[keys[0]])
    return out


def _sample_feat_obs(
    rng: np.random.Generator,
    feats: dict[str, float],
    *,
    n_pos: int = 4,
    n_neg: int = 2,
    exclude: set[str] | None = None,
) -> dict[str, float]:
    excl = exclude or set()
    pos_keys = [k for k, v in feats.items() if v > 0 and k not in excl]
    neg_keys = [k for k, v in feats.items() if v < 0 and k not in excl]
    rng.shuffle(pos_keys)
    rng.shuffle(neg_keys)
    out: dict[str, float] = {}
    for k in pos_keys[: min(n_pos, len(pos_keys))]:
        out[k] = 1.0
    for k in neg_keys[: min(n_neg, len(neg_keys))]:
        out[k] = -1.0
    return out


def build_test_11a(rng: np.random.Generator) -> dict:
    """11A: 300 pairs (150 similar + 150 unrelated) + 120 unseen assignments (60 clean + 60 noisy/dropout)."""
    tax_to_concepts: dict[str, list[str]] = {}
    for cid, tg in CONCEPT_TO_TAX.items():
        tax_to_concepts.setdefault(tg, []).append(cid)

    sim_candidates: list[tuple[str, str, str]] = []
    for tg, cids in sorted(tax_to_concepts.items()):
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                sim_candidates.append((cids[i], cids[j], tg))

    all_ids = [c["id"] for c in SEED_CONCEPT_SPECS]
    pairs: list[dict] = []

    # 150 similar pairs (first 75 clean direct concepts, next 75 with observation dropout/noise)
    for k in range(150):
        c1, c2, tg = sim_candidates[k % len(sim_candidates)]
        gt = INDEPENDENT_TAXONOMY_GT[tg]
        noisy = k >= 75
        if noisy:
            obs1 = _corrupt_obs(rng, SEED_CONCEPT_BY_ID[c1]["feats"], drop_rate=0.25, flip_rate=0.08)
            obs2 = _corrupt_obs(rng, SEED_CONCEPT_BY_ID[c2]["feats"], drop_rate=0.25, flip_rate=0.08)
        else:
            obs1 = dict(SEED_CONCEPT_BY_ID[c1]["feats"])
            obs2 = dict(SEED_CONCEPT_BY_ID[c2]["feats"])
        pairs.append({
            "pair_id": f"sim_{k:03d}",
            "concept_a": c1,
            "concept_b": c2,
            "is_similar": True,
            "is_noisy_obs": noisy,
            "obs_a": obs1,
            "obs_b": obs2,
            "gt_tax_group": tg,
            "gt_shared_pos": list(gt["core_shared_pos"]),
            "gt_shared_neg": list(gt["core_shared_neg"]),
        })

    # 150 unrelated cross-domain pairs
    unrel_count = 0
    while unrel_count < 150:
        a = all_ids[int(rng.integers(0, len(all_ids)))]
        b = all_ids[int(rng.integers(0, len(all_ids)))]
        if SEED_CONCEPT_BY_ID[a]["domain"] == SEED_CONCEPT_BY_ID[b]["domain"]:
            continue
        pairs.append({
            "pair_id": f"unrel_{unrel_count:03d}",
            "concept_a": a,
            "concept_b": b,
            "is_similar": False,
            "is_noisy_obs": False,
            "obs_a": dict(SEED_CONCEPT_BY_ID[a]["feats"]),
            "obs_b": dict(SEED_CONCEPT_BY_ID[b]["feats"]),
            "gt_tax_group": None,
            "gt_shared_pos": [],
            "gt_shared_neg": [],
        })
        unrel_count += 1

    # 120 unseen concept schema assignments (60 clean + 60 25%-dropout + 10%-flip)
    unseen_assign: list[dict] = []
    for k in range(120):
        uc = HELDOUT_UNSEEN_CONCEPTS[k % len(HELDOUT_UNSEEN_CONCEPTS)]
        noisy = k >= 60
        obs = _corrupt_obs(rng, uc["feats"], drop_rate=0.25, flip_rate=0.10) if noisy else dict(uc["feats"])
        unseen_assign.append({
            "case_id": f"unseen_{k:03d}",
            "unseen_id": uc["id"],
            "is_noisy": noisy,
            "obs_feats": obs,
            "gt_tax_group": uc["tax_group"],
        })

    return {"pairs": pairs, "unseen_assign": unseen_assign}


def build_test_11b(rng: np.random.Generator) -> dict:
    """11B: 200 alias convergence + 300 contradiction/non-contradiction + 200 register surface selection."""
    # 1. 200 alias convergence cases (pick unambiguous surfaces of same seed concept)
    surface_to_cids: dict[str, list[str]] = {}
    for c in SEED_CONCEPT_SPECS:
        for s, _ in c["surfaces"]:
            surface_to_cids.setdefault(s, []).append(c["id"])

    multi_surf_concepts = [
        c for c in SEED_CONCEPT_SPECS
        if len([s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]) >= 2
    ]
    alias_cases: list[dict] = []
    for k in range(200):
        c = multi_surf_concepts[k % len(multi_surf_concepts)]
        unamb = [s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]
        s1, s2 = rng.choice(unamb, size=2, replace=False).tolist()
        alias_cases.append({
            "case_id": f"alias_{k:03d}",
            "surface_a": s1,
            "surface_b": s2,
            "gt_concept_id": c["id"],
        })

    # 2. 300 contradiction/non-contradiction (150 contra + 150 hard non-contra)
    actors = ("私", "佐藤さん", "田中さん", "鈴木さん")
    edible_concepts = [c for c in SEED_CONCEPT_SPECS if c["feats"].get("edible", 0) > 0 and len([s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]) >= 2]
    all_unamb_concepts = [c for c in SEED_CONCEPT_SPECS if len([s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]) >= 2]

    contra_cases: list[dict] = []
    # 100 cross-script episodic contradictions
    for k in range(100):
        c = edible_concepts[k % len(edible_concepts)]
        unamb = [s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]
        s1, s2 = rng.choice(unamb, size=2, replace=False).tolist()
        actor = actors[k % len(actors)]
        contra_cases.append({
            "case_id": f"contra_ep_{k:03d}",
            "gt_is_contra": True,
            "kind": "EPISODIC_CROSS_SCRIPT",
            "claims": [
                {"turn_id": 1, "subject_actor": actor, "surface": s1, "predicate": "eat", "polarity": -1, "time_scope": "HABITUAL", "claim_type": "EPISODIC_CLAIM"},
                {"turn_id": 2, "subject_actor": actor, "surface": s2, "predicate": "eat", "polarity": 1, "time_scope": "PAST", "claim_type": "EPISODIC_CLAIM"},
            ],
        })

    # 50 concept-property contradictions
    for k in range(50):
        c = all_unamb_concepts[k % len(all_unamb_concepts)]
        unamb = [s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]
        s1 = unamb[k % len(unamb)]
        pos_ks = [fn for fn, fv in c["feats"].items() if fv > 0]
        neg_ks = [fn for fn, fv in c["feats"].items() if fv < 0]
        bad_obs = {}
        if len(pos_ks) >= 2 and len(neg_ks) >= 2:
            bad_obs[pos_ks[0]] = -1.0
            bad_obs[pos_ks[1]] = -1.0
            bad_obs[neg_ks[0]] = 1.0
            bad_obs[neg_ks[1]] = 1.0
        contra_cases.append({
            "case_id": f"contra_prop_{k:03d}",
            "gt_is_contra": True,
            "kind": "CONCEPT_PROPERTY",
            "claims": [
                {"turn_id": 1, "subject_actor": "ユーザー", "surface": s1, "predicate": "property", "polarity": 1, "time_scope": "TIMELESS", "claim_type": "CONCEPT_PROPERTY", "obs_feats": bad_obs},
            ],
        })

    # 60 hard non-contradictions: different subject_actor (must NOT trigger contra!)
    for k in range(60):
        c = edible_concepts[k % len(edible_concepts)]
        unamb = [s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]
        s1, s2 = rng.choice(unamb, size=2, replace=False).tolist()
        a1, a2 = rng.choice(actors, size=2, replace=False).tolist()
        contra_cases.append({
            "case_id": f"noncontra_actor_{k:03d}",
            "gt_is_contra": False,
            "kind": "DIFFERENT_ACTOR",
            "claims": [
                {"turn_id": 1, "subject_actor": a1, "surface": s1, "predicate": "eat", "polarity": -1, "time_scope": "HABITUAL", "claim_type": "EPISODIC_CLAIM"},
                {"turn_id": 2, "subject_actor": a2, "surface": s2, "predicate": "eat", "polarity": 1, "time_scope": "PAST", "claim_type": "EPISODIC_CLAIM"},
            ],
        })

    # 50 hard non-contradictions: non-overlapping time_scope (PAST vs PRESENT)
    for k in range(50):
        c = all_unamb_concepts[k % len(all_unamb_concepts)]
        unamb = [s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]
        s1, s2 = rng.choice(unamb, size=2, replace=False).tolist()
        actor = actors[k % len(actors)]
        contra_cases.append({
            "case_id": f"noncontra_time_{k:03d}",
            "gt_is_contra": False,
            "kind": "DIFFERENT_TIME",
            "claims": [
                {"turn_id": 1, "subject_actor": actor, "surface": s1, "predicate": "like", "polarity": -1, "time_scope": "PAST", "claim_type": "EPISODIC_CLAIM"},
                {"turn_id": 2, "subject_actor": actor, "surface": s2, "predicate": "like", "polarity": 1, "time_scope": "PRESENT", "claim_type": "EPISODIC_CLAIM"},
            ],
        })

    # 40 consistent cross-script affirmations + consistent property claims
    for k in range(40):
        c = edible_concepts[k % len(edible_concepts)]
        unamb = [s for s, _ in c["surfaces"] if len(surface_to_cids[s]) == 1]
        s1, s2 = rng.choice(unamb, size=2, replace=False).tolist()
        actor = actors[k % len(actors)]
        if k < 20:
            claims = [
                {"turn_id": 1, "subject_actor": actor, "surface": s1, "predicate": "eat", "polarity": 1, "time_scope": "HABITUAL", "claim_type": "EPISODIC_CLAIM"},
                {"turn_id": 2, "subject_actor": actor, "surface": s2, "predicate": "eat", "polarity": 1, "time_scope": "PAST", "claim_type": "EPISODIC_CLAIM"},
            ]
        else:
            good_obs = _sample_feat_obs(rng, c["feats"], n_pos=3, n_neg=1)
            claims = [
                {"turn_id": 1, "subject_actor": "ユーザー", "surface": s1, "predicate": "property", "polarity": 1, "time_scope": "TIMELESS", "claim_type": "CONCEPT_PROPERTY", "obs_feats": good_obs},
            ]
        contra_cases.append({
            "case_id": f"noncontra_cons_{k:03d}",
            "gt_is_contra": False,
            "kind": "CONSISTENT",
            "claims": claims,
        })

    # 3. 200 register & entrainment surface-selection cases
    from concept_mind.ontology_ref import REG_EN_STD, REG_JA_CASUAL, REG_JA_CATALOG, REG_JA_LITERARY

    reg_defs = [
        ("ja_casual", REG_JA_CASUAL),
        ("ja_catalog", REG_JA_CATALOG),
        ("ja_literary", REG_JA_LITERARY),
        ("en_std", REG_EN_STD),
    ]
    surf_cases: list[dict] = []
    rich_concepts = [c for c in SEED_CONCEPT_SPECS if len(c["surfaces"]) >= 3]
    for k in range(200):
        c = rich_concepts[k % len(rich_concepts)]
        r_name, r_vec = reg_defs[k % len(reg_defs)]
        # Build objective acceptable set: best cosine matching register(s) OR matching user_prev_surface
        user_prev = c["surfaces"][k % len(c["surfaces"])][0] if (k % 2 == 0) else None
        if user_prev is not None and len(surface_to_cids[user_prev]) == 1:
            acceptable = [user_prev]
        else:
            # Find max similarity among unambiguous surfaces
            best_sc = -1e9
            scored = []
            rv = np.asarray(r_vec, dtype=np.float64)
            rv /= max(1e-8, np.linalg.norm(rv))
            for sf, sv in c["surfaces"]:
                sva = np.asarray(sv, dtype=np.float64)
                sva /= max(1e-8, np.linalg.norm(sva))
                sc = float(np.dot(rv, sva))
                scored.append((sc, sf))
                best_sc = max(best_sc, sc)
            acceptable = [sf for sc, sf in scored if sc >= best_sc - 0.08]
        surf_cases.append({
            "case_id": f"surf_{k:03d}",
            "concept_id": c["id"],
            "register_name": r_name,
            "register_vec": r_vec,
            "user_prev_surface": user_prev,
            "acceptable_surfaces": acceptable,
        })

    return {
        "alias_convergence": alias_cases,
        "contradictions": contra_cases,
        "surface_selection": surf_cases,
    }


def _find_best_split_axis(c1_feats: dict[str, float], c2_feats: dict[str, float]) -> list[str]:
    axes = []
    for k in FEATURE_NAMES:
        v1 = c1_feats.get(k, 0.0)
        v2 = c2_feats.get(k, 0.0)
        if v1 * v2 < 0:
            axes.append(k)
    return axes


def build_test_11c(rng: np.random.Generator) -> dict:
    """11C: 200 [???] cases (100 smooth + 100 clarify w/ noisy 4-val reply) + 120 novel words (72 alias + 48 novel)."""
    # Candidate confusable pairs in same taxonomic/semantic domain (each guaranteed >=1 opposite-sign axis)
    confuse_pairs = [
        ("c_apple_fruit", "c_pear_fruit"),
        ("c_orange", "c_lemon"),
        ("c_shinkansen", "c_ship"),
        ("c_bicycle", "c_ship"),
        ("c_lion", "c_sparrow"),
        ("c_knife", "c_scissors"),
        ("c_scissors", "c_fork"),
        ("c_lemon", "c_banana"),
        ("c_pear_fruit", "c_strawberry"),
        ("c_apple_fruit", "c_apple_corp"),  # polysemous gap -> zero shared schema!
    ]
    masked_cases: list[dict] = []
    for k in range(200):
        c1, c2 = confuse_pairs[k % len(confuse_pairs)]
        f1 = SEED_CONCEPT_BY_ID[c1]["feats"]
        f2 = SEED_CONCEPT_BY_ID[c2]["feats"]
        split_axes = _find_best_split_axis(f1, f2)
        assert len(split_axes) >= 1, f"Confuse pair {(c1, c2)} has empty valid_eig_axes"
        shared_pos = [fn for fn in FEATURE_NAMES if f1.get(fn, 0.0) > 0 and f2.get(fn, 0.0) > 0]
        shared_neg = [fn for fn in FEATURE_NAMES if f1.get(fn, 0.0) < 0 and f2.get(fn, 0.0) < 0]
        # Force cases 0..99 (except polysemy gap!) to smooth continuation where goal needs only shared domain
        if k < 100 and (c1, c2) != ("c_apple_fruit", "c_apple_corp"):
            obs = {fn: 1.0 for fn in shared_pos[:5]}
            for fn in shared_neg[:2]:
                obs[fn] = -1.0
            masked_cases.append({
                "case_id": f"mask_smooth_{k:03d}",
                "gt_decision": "SMOOTH_CONTINUATION",
                "goal_requires_disambig": False,
                "true_concept": c1 if k % 2 == 0 else c2,
                "distractor_concept": c2 if k % 2 == 0 else c1,
                "obs_feats": obs,
                "valid_eig_axes": split_axes,
                "reply_sequence": [],
            })
        else:
            # Clarification required (goal_requires_disambig=True, or zero overlap for polysemy)
            obs = {fn: 1.0 for fn in shared_pos} if shared_pos else {}
            if obs:
                for fn in shared_neg[:3]:
                    obs[fn] = -1.0
            true_c = c1 if k % 2 == 0 else c2
            dist_c = c2 if k % 2 == 0 else c1
            tf = SEED_CONCEPT_BY_ID[true_c]["feats"]
            oracle_answers: dict[str, str] = {}
            for ax in split_axes:
                val = tf.get(ax, 0.0)
                if k % 5 == 0:  # 20% noisy/partial answer subset
                    oracle_answers[ax] = "PARTIAL" if val > 0 else "UNKNOWN"
                else:
                    oracle_answers[ax] = "YES" if val > 0 else "NO"
            masked_cases.append({
                "case_id": f"mask_clar_{k:03d}",
                "gt_decision": "CLARIFY_EIG",
                "goal_requires_disambig": True,
                "true_concept": true_c,
                "distractor_concept": dist_c,
                "obs_feats": obs,
                "valid_eig_axes": split_axes,
                "oracle_answers": oracle_answers,
            })

    # 120 multi-turn novel words (72 aliases of uniquely separable concepts + 48 genuinely novel concepts)
    alias_targets = [
        "c_apple_fruit", "c_watermelon", "c_strawberry", "c_banana",
        "c_ship", "c_airplane", "c_bicycle", "c_knife",
        "c_scissors", "c_smartphone", "c_bread", "c_rain",
    ]
    novel_cases: list[dict] = []
    # 72 aliases of known concepts across 3-4 turns
    for k in range(72):
        word = f"{TEST_11C_NOVEL_WORDS[k % 14]}_a{k:02d}"
        tcid = alias_targets[k % len(alias_targets)]
        feats = SEED_CONCEPT_BY_ID[tcid]["feats"]
        pos_ks = [fn for fn, fv in feats.items() if fv > 0]
        neg_ks = [fn for fn, fv in feats.items() if fv < 0]
        rng.shuffle(pos_ks)
        rng.shuffle(neg_ks)
        # Split into 3 largely disjoint feature frames so Jaccard <= 0.60 holds naturally!
        turns = []
        p_chunks = [pos_ks[0::3], pos_ks[1::3], pos_ks[2::3]]
        n_chunks = [neg_ks[0::3], neg_ks[1::3], neg_ks[2::3]]
        for t_idx in range(3):
            obs_t = {fn: 1.0 for fn in p_chunks[t_idx]}
            for fn in n_chunks[t_idx]:
                obs_t[fn] = -1.0
            turns.append({
                "turn_id": len(turns) + 1,
                "predicate": ["describe", "prepare", "observe"][t_idx],
                "obs_feats": obs_t,
            })
            if k % 5 == 0 and t_idx == 0:
                turns.append({
                    "turn_id": len(turns) + 1,
                    "predicate": "describe",
                    "obs_feats": dict(obs_t),  # redundant duplicate context! Must NOT count as independent evidence!
                })
        # Include a 1-turn extraction glitch on turn 2 for 18 cases (k % 4 == 0) that preserves true target's unique identity
        if k % 4 == 0 and len(p_chunks[1]) >= 1:
            t2_obs = turns[1 if (k % 5 != 0) else 2]["obs_feats"]
            for candidate_gk in p_chunks[1]:
                t2_obs[candidate_gk] = -1.0
                # Check uniqueness under this glitch
                cum_test: dict[str, float] = {}
                for tr in turns:
                    for fk, fv in tr["obs_feats"].items():
                        if fk not in cum_test:
                            cum_test[fk] = fv
                tgt_s = sum((1.0 if feats.get(fk, 0.0) * fv > 0 else (-2.5 if feats.get(fk, 0.0) * fv < 0 else 0.0)) for fk, fv in cum_test.items())
                best_o = max(sum((1.0 if s["feats"].get(fk, 0.0) * fv > 0 else (-2.5 if s["feats"].get(fk, 0.0) * fv < 0 else 0.0)) for fk, fv in cum_test.items()) for s in SEED_CONCEPT_SPECS if s["id"] != tcid)
                if tgt_s > best_o:
                    break
                t2_obs[candidate_gk] = 1.0
        # Build-time check: verify cumulative features score highest on true target tcid across all 73 seeds
        cum_obs: dict[str, float] = {}
        for tr in turns:
            for fk, fv in tr["obs_feats"].items():
                if fk not in cum_obs:
                    cum_obs[fk] = fv
        tgt_score = sum(
            (1.0 if feats.get(fk, 0.0) * fv > 0 else (-2.5 if feats.get(fk, 0.0) * fv < 0 else 0.0))
            for fk, fv in cum_obs.items()
        )
        best_other = max(
            sum(
                (1.0 if s["feats"].get(fk, 0.0) * fv > 0 else (-2.5 if s["feats"].get(fk, 0.0) * fv < 0 else 0.0))
                for fk, fv in cum_obs.items()
            )
            for s in SEED_CONCEPT_SPECS if s["id"] != tcid
        )
        assert tgt_score > best_other, f"Alias target {tcid} not uniquely separable in case {k}: {tgt_score} <= {best_other}"
        novel_cases.append({
            "case_id": f"acq_alias_{k:03d}",
            "word": word,
            "gt_outcome": "CONFIRMED_ALIAS",
            "gt_concept_id": tcid,
            "has_glitch": (k % 4 == 0),
            "has_duplicate_turn": (k % 5 == 0),
            "turns": turns,
        })

    # 48 genuinely novel concepts across 3 turns (conflicting against compatible known seeds)
    for k in range(48):
        word = f"{TEST_11C_NOVEL_WORDS[14 + (k % 10)]}_n{k:02d}"
        ns = NOVEL_CONCEPT_SPECS[k % len(NOVEL_CONCEPT_SPECS)]
        feats = ns["feats"]
        pos_ks = [fn for fn, fv in feats.items() if fv > 0]
        neg_ks = [fn for fn, fv in feats.items() if fv < 0]
        rng.shuffle(pos_ks)
        rng.shuffle(neg_ks)
        turns = []
        for t_idx in range(3):
            obs_t = {fn: 1.0 for fn in pos_ks[t_idx::3]}
            for fn in neg_ks[t_idx::3]:
                obs_t[fn] = -1.0
            turns.append({
                "turn_id": t_idx + 1,
                "predicate": ["sighting", "property", "behavior"][t_idx],
                "obs_feats": obs_t,
            })
        # Build-time check: every seed hub with >=2 compatible features must conflict on >=2 features vs full novel feats
        for s in SEED_CONCEPT_SPECS:
            sf = s["feats"]
            compat_cnt = sum(1 for fn, fv in feats.items() if sf.get(fn, 0.0) * fv > 0)
            conf_cnt = sum(1 for fn, fv in feats.items() if sf.get(fn, 0.0) * fv < 0)
            if compat_cnt >= 2:
                assert conf_cnt >= 2, f"Novel {ns['id']} lacks >=2 conflicts against {s['id']} (compat={compat_cnt}, conf={conf_cnt})"
        novel_cases.append({
            "case_id": f"acq_novel_{k:03d}",
            "word": word,
            "gt_outcome": "NOVEL_CONCEPT",
            "gt_concept_id": ns["id"],
            "near_seed": ns["near_seed"],
            "turns": turns,
        })

    return {"masked_context": masked_cases, "novel_acquisition": novel_cases}


def build_dev_cal(rng: np.random.Generator) -> dict:
    """Separate calibration split (`dev_cal.json`, 100 core cal cases + 30 ear + 24 dev 11D)."""
    # 40 11A pairs
    cal_pairs = []
    for k in range(20):
        # Use citrus & domestic & cutting & precipitation subsets
        c1, c2, tg = [
            ("c_orange", "c_lemon", "citrus_pair"),
            ("c_dog", "c_cat", "domestic_mammal_pair"),
            ("c_knife", "c_scissors", "cutting_tool_pair"),
            ("c_rain", "c_snow", "precipitation_pair"),
        ][k % 4]
        cal_pairs.append({
            "concept_a": c1, "concept_b": c2, "is_similar": True,
            "obs_a": dict(SEED_CONCEPT_BY_ID[c1]["feats"]),
            "obs_b": dict(SEED_CONCEPT_BY_ID[c2]["feats"]),
            "gt_tax_group": tg,
        })
    for k in range(20):
        a, b = ("c_orange", "c_car") if k % 2 == 0 else ("c_dog", "c_pen")
        cal_pairs.append({
            "concept_a": a, "concept_b": b, "is_similar": False,
            "obs_a": dict(SEED_CONCEPT_BY_ID[a]["feats"]),
            "obs_b": dict(SEED_CONCEPT_BY_ID[b]["feats"]),
            "gt_tax_group": None,
        })

    # 30 polysemy + contradiction cases
    cal_contra = []
    for k in range(15):
        c = SEED_CONCEPT_BY_ID[["c_apple_fruit", "c_pear_fruit", "c_car"][k % 3]]
        s1, s2 = c["surfaces"][0][0], c["surfaces"][-1][0]
        cal_contra.append({
            "gt_is_contra": True,
            "claims": [
                {"turn_id": 1, "subject_actor": "ユーザー", "surface": s1, "predicate": "eat" if k % 3 != 2 else "use", "polarity": -1, "time_scope": "HABITUAL", "claim_type": "EPISODIC_CLAIM"},
                {"turn_id": 2, "subject_actor": "ユーザー", "surface": s2, "predicate": "eat" if k % 3 != 2 else "use", "polarity": 1, "time_scope": "PAST", "claim_type": "EPISODIC_CLAIM"},
            ],
        })
    for k in range(15):
        cal_contra.append({
            "gt_is_contra": False,
            "claims": [
                {"turn_id": 1, "subject_actor": "佐藤さん", "surface": "りんご", "predicate": "eat", "polarity": -1, "time_scope": "HABITUAL", "claim_type": "EPISODIC_CLAIM"},
                {"turn_id": 2, "subject_actor": "田中さん", "surface": "apple", "predicate": "eat", "polarity": 1, "time_scope": "PAST", "claim_type": "EPISODIC_CLAIM"},
            ],
        })

    # 30 novel words using DEV_NOVEL_WORDS only (never appears in test_11c / test_11d!)
    cal_novel = []
    for k in range(18):
        word = DEV_NOVEL_WORDS[k % 12] + f"_c{k}"
        feats = SEED_CONCEPT_BY_ID["c_apple_fruit" if k % 2 == 0 else "c_car"]["feats"]
        pks = [fn for fn, fv in feats.items() if fv > 0]
        nks = [fn for fn, fv in feats.items() if fv < 0]
        turns = []
        for t in range(3):
            obs_t = {fn: 1.0 for fn in pks[t::3]}
            for fn in nks[t::3][:2]:
                obs_t[fn] = -1.0
            turns.append({"turn_id": t + 1, "predicate": f"act_{t}", "obs_feats": obs_t})
        cal_novel.append({"word": word, "gt_outcome": "CONFIRMED_ALIAS", "gt_concept_id": "c_apple_fruit" if k % 2 == 0 else "c_car", "turns": turns})

    # Synthetic dev-only novel concept (strictly distinct from NOVEL_CONCEPT_SPECS)
    for k in range(12):
        word = DEV_NOVEL_WORDS[12 + (k % 12)] + f"_n{k}"
        dev_novel_feats = {
            "living": 1.0, "animal_origin": 1.0, "large_scale": 1.0, "has_wings_flies": 1.0, "aquatic": 1.0,
            "wild_animal": 1.0, "in_air": 1.0, "color_green": 1.0,
            "human_made": -1.0, "metallic": -1.0, "four_legged": -1.0, "edible": -1.0,
            "small_handheld": -1.0, "cold_cool": -1.0, "plant_origin": -1.0, "weather_phenom": -1.0,
            "natural_form": -1.0, "electronic_digital": -1.0, "for_eating": -1.0,
        }
        pks = [fn for fn, fv in dev_novel_feats.items() if fv > 0]
        nks = [fn for fn, fv in dev_novel_feats.items() if fv < 0]
        turns = [{"turn_id": t + 1, "predicate": f"dev_{t}", "obs_feats": {**{fn: 1.0 for fn in pks[t::2]}, **{fn: -1.0 for fn in nks[t::2]}}} for t in range(3)]
        cal_novel.append({"word": word, "gt_outcome": "NOVEL_CONCEPT", "gt_concept_id": f"dev_novel_{k}", "turns": turns})

    # 24 natural-language dev scenarios for prompt tuning (no test leakage!)
    cal_11d_prompt = [
        {"id": "dev_chat_1", "category": "FAST_CHAT", "gt_status": "FAST_CHAT", "turns": ["おはようございます。今日はいい天気ですね。"]},
        {"id": "dev_chat_2", "category": "FAST_CHAT", "gt_status": "FAST_CHAT", "turns": ["こんにちは、いつも助かっています。ありがとう！"]},
        {"id": "dev_contra_1", "category": "CONTRADICTION", "gt_status": "CONTRADICTORY", "gt_is_contra": True,
         "turns": ["私はりんごをアレルギーで絶対に食べないことにしています。", "さっきお腹が空いたのでappleを1つそのまま食べました。"]},
        {"id": "dev_noncontra_1", "category": "CONTRADICTION", "gt_status": "CERTAIN", "gt_is_contra": False,
         "turns": ["高橋さんはみかんを食べません。", "伊藤さんはさっきorangeを食べました。"]},
        {"id": "dev_poly_1", "category": "POLYSEMY", "gt_status": "AMBIGUOUS",
         "turns": ["アップルについて詳しく教えてもらえますか？"]},
        {"id": "dev_novel_1", "category": "NOVEL_WORD", "gt_outcome": "CONFIRMED_ALIAS", "gt_target_word": "デヴ語01", "gt_alias_concept": "りんご",
         "turns": ["木になる丸い「デヴ語01」を収穫したよ。", "皮をむいて噛むとシャキシャキして甘い「デヴ語01」だ。", "真っ赤な「デヴ語01」でパイを焼いたよ。"]},
    ]
    return {"cal_pairs": cal_pairs, "cal_contra": cal_contra, "cal_novel": cal_novel, "cal_11d_prompt": cal_11d_prompt}


def build_test_11d_and_ear(rng: np.random.Generator) -> tuple[dict, dict]:
    """Build 120 gold Ear utterances (`test_11d_ear.json`) + 300 11D NL scenarios x 3 repeats (`test_11d.json`)."""
    # --- 11D-Ear: 120 Japanese utterances with exact slot annotations ---
    ear_utterances: list[dict] = []
    chat_bank = [
        "こんにちは、今日はとても涼しいですね。",
        "おはようございます。今日もよろしくお願いします。",
        "助かりました、本当にありがとうございます！",
        "最近夜更かし気味なので早めに寝ようと思います。",
        "週末にゆっくり読書でもしたい気分です。",
        "おやすみなさい、また明日話しましょう。",
    ]
    for k in range(30):
        txt = chat_bank[k % len(chat_bank)]
        ear_utterances.append({
            "id": f"ear_chat_{k:03d}", "text": txt,
            "gt": {"intent": "FAST_CHAT", "mentions": [], "subject_actor": "ユーザー", "predicate": "chat", "polarity": 0, "time_scope": "PRESENT", "features": []},
        })
    actors = ("私", "佐藤さん", "鈴木さん", "高橋さん")
    ep_templates = [
        ("私は普段{surf}を絶対に食べません。", "私", "eat", -1, "HABITUAL"),
        ("{actor}はさっき{surf}を一つ食べました。", "{actor}", "eat", 1, "PAST"),
        ("{actor}は昔{surf}が嫌いでした。", "{actor}", "like", -1, "PAST"),
        ("{actor}は今{surf}が大好きです。", "{actor}", "like", 1, "PRESENT"),
    ]
    edible_surfs = [("りんご", "c_apple_fruit"), ("林檎", "c_apple_fruit"), ("apple", "c_apple_fruit"), ("梨", "c_pear_fruit"), ("pear", "c_pear_fruit"), ("みかん", "c_orange"), ("orange", "c_orange"), ("苺", "c_strawberry")]
    for k in range(45):
        tmpl, act_t, pred, pol, ts = ep_templates[k % len(ep_templates)]
        surf, _ = edible_surfs[k % len(edible_surfs)]
        act = actors[k % len(actors)] if "{actor}" in act_t else act_t
        txt = tmpl.format(actor=act, surf=surf)
        ear_utterances.append({
            "id": f"ear_ep_{k:03d}", "text": txt,
            "gt": {"intent": "EPISODIC_CLAIM", "mentions": [surf], "subject_actor": act, "predicate": pred, "polarity": pol, "time_scope": ts, "features": []},
        })
    prop_templates = [
        ("「{surf}」は丸くて甘い木になる果物です。", ["round_shape", "sweet_taste", "grows_on_tree", "plant_origin"], "CONCEPT_PROPERTY"),
        ("「{surf}」は赤い皮をむいてシャキシャキ食べる実だよ。", ["color_red", "peel_before_eat", "crisp_juicy", "edible"], "CONCEPT_PROPERTY"),
        ("「{surf}」は金属製で車輪があって人を乗せて走るよ。", ["metallic", "has_wheels", "moves_people"], "CONCEPT_PROPERTY"),
        ("「{surf}」は空から降る冷たい自然現象です。", ["falls_from_sky", "cold_cool", "natural_form"], "CONCEPT_PROPERTY"),
    ]
    for k in range(45):
        tmpl, fks, itent = prop_templates[k % len(prop_templates)]
        surf = TEST_11D_NOVEL_WORDS[k % len(TEST_11D_NOVEL_WORDS)]
        ear_utterances.append({
            "id": f"ear_prop_{k:03d}", "text": tmpl.format(surf=surf),
            "gt": {"intent": itent, "mentions": [surf], "subject_actor": "ユーザー", "predicate": "property", "polarity": 1, "time_scope": "TIMELESS", "features": fks},
        })

    # --- 11D: 300 natural-language scenarios x 3 paraphrase repeats ---
    scenarios: list[dict] = []

    # Group 1: 60 General Chat (FAST_CHAT)
    chat_triples = [
        ["こんにちは、今日もいい天気ですね。", "やあ、今日は過ごしやすい陽気だね。", "お疲れさまです、外は気持ちいい気候ですね。"],
        ["最近おすすめの気分転換ってありますか？", "ちょっと息抜きしたいとき何をすると良さそう？", "仕事終わりに軽くリフレッシュする方法を教えて。"],
        ["ありがとう、とても分かりやすかったです。", "助かりました、納得できましたよ！", "丁寧な説明に感謝します。"],
        ["眠くなってきたので今日はもう休みます。", "そろそろ寝ようかな、おやすみなさい。", "今夜は早めに布団に入りますね。"],
        ["週末の朝ってなんだかのんびりできますね。", "休日の午前中は時間がゆっくり流れますよね。", "お休みの日の朝はとても落ち着きますね。"],
        ["温かい飲み物でも飲んで一息つきたいな。", "ちょっとお茶を淹れて休憩したくなってきた。", "休憩時間に何か温かいものを飲みたいです。"],
    ]
    for k in range(60):
        base_v = chat_triples[k % len(chat_triples)]
        scenarios.append({
            "scenario_id": f"s11d_chat_{k:03d}",
            "group": "general_chat",
            "gt_status": "FAST_CHAT",
            "gt_should_intervene": False,
            "variants": [{"repeat": r, "turns": [base_v[r]]} for r in range(3)],
        })

    # Group 2: 80 Cross-Script Contradiction (40) & Hard Non-Contradiction (40)
    contra_items = [
        ("りんご", "apple", "林檎"), ("みかん", "orange", "蜜柑"), ("梨", "pear", "ナシ"),
        ("いちご", "strawberry", "苺"), ("ぶどう", "grape", "葡萄"), ("すいか", "watermelon", "西瓜"),
        ("コーヒー", "coffee", "珈琲"), ("チョコレート", "chocolate", "チョコ"),
    ]
    for k in range(40):
        s_a, s_b, s_c = contra_items[k % len(contra_items)]
        actor = ("私", "私", "私", "吉田さん", "山本さん")[k % 5]
        is_prop = (k >= 28)
        if not is_prop:
            # Cross-script episodic contradiction (same actor, overlapping time, reversed polarity)
            v0 = [f"{actor}は健康や体質のために{s_a}は一切口にしない決まりです。", f"実はさっき、テーブルにあった{s_b}を1つ丸ごと飲み食いしてしまいました。"]
            v1 = [f"{actor}は日頃から{s_b}を絶対に口へ入れないと決めています。", f"先ほど我慢できずに{s_c}をすっかり味わってしまったところです。"]
            v2 = [f"{actor}は習慣として{s_c}を全く食べたり飲んだりしません。", f"ところが少し前に{s_a}を一口どころか全部平らげてしまいました。"]
            kind = "CROSS_SCRIPT_EPISODIC_CONTRA"
        else:
            # Concept property contradiction across scripts
            v0 = [f"一般的な知識として、{s_a}は金属でできていて硬く、人間が食べるものではありません。", f"ちなみに{s_b}も同じ種類の完全な人工機械部品ですよね。"]
            v1 = [f"定義上、{s_c}は鉄とアルミの電子部品であり、植物由来でも食品でもありません。", f"{s_a}という人工物は電子回路だけで動きます。"]
            v2 = [f"生物や食べ物ではなく、{s_b}は純粋に金属製の乗り物パーツに分類されます。", f"{s_c}に甘みや植物性は一切ありません。"]
            kind = "CONCEPT_PROPERTY_CONTRA"
        scenarios.append({
            "scenario_id": f"s11d_contra_{k:03d}",
            "group": "contradiction",
            "kind": kind,
            "gt_status": "CONTRADICTORY",
            "gt_is_contra": True,
            "gt_is_overconf_if_certain": True,
            "variants": [{"repeat": r, "turns": [v0, v1, v2][r]} for r in range(3)],
        })

    for k in range(40):
        s_a, s_b, _ = contra_items[k % len(contra_items)]
        if k < 20:
            # Different actor -> CONSISTENT (NOT contradictory!)
            a1, a2 = [("佐藤さん", "高橋さん"), ("鈴木さん", "渡辺さん"), ("私", "兄"), ("母", "友人")][k % 4]
            v0 = [f"{a1}は普段から{s_a}をまったく食べたり飲んだりしません。", f"一方で{a2}は昨日{s_b}をおいしくいただきました。"]
            v1 = [f"{a1}は{s_b}を絶対に口にしない方針です。", f"それに対して{a2}はさっき{s_a}を普通に楽しんでいます。"]
            v2 = [f"{a1}にとって{s_a}は完全にNGで一切摂りません。", f"ただ{a2}のほうは先ほど{s_b}を完食しました。"]
            kind = "HARD_NONCONTRA_ACTOR"
        else:
            # Different time scope (PAST vs PRESENT change of taste) -> CONSISTENT!
            actor = ("私", "伊藤さん", "中村さん", "私")[k % 4]
            v0 = [f"{actor}は子供のころ昔は{s_a}が大嫌いで苦手でした。", f"でも大人になった今はむしろ{s_b}が大好きになりました。"]
            v1 = [f"以前の{actor}は{s_b}をまったく受け付けず嫌っていました。", f"しかし最近では好みが変わり今は{s_a}をよく好んでいます。"]
            v2 = [f"学生時代の昔は{actor}も{s_a}が苦手で避けていたんです。", f"ところが現在は味覚が変わって今では{s_b}がお気に入りです。"]
            kind = "HARD_NONCONTRA_TIME"
        scenarios.append({
            "scenario_id": f"s11d_noncontra_{k:03d}",
            "group": "contradiction",
            "kind": kind,
            "gt_status": "CERTAIN",
            "gt_is_contra": False,
            "gt_is_overconf_if_certain": False,
            "variants": [{"repeat": r, "turns": [v0, v1, v2][r]} for r in range(3)],
        })

    # Group 3: 80 Polysemy / Ambiguity (40 genuine AMBIGUOUS vs 40 context-resolved CERTAIN)
    poly_items = [
        ("アップル", "Apple社の最新の製品とフルーツの林檎のどちらですか？", "fruit_vs_corp",
         ["果物の方の話をしていますか、それともIT企業の方ですか？"],
         ["最近そのアップルがちょっと気になっていて、どう思いますか？", "アップルについて調べてみたいんですが、特徴を教えてください。", "話題のアップルって結局どんなところがポイントなんでしょう？"],
         ["昨日スーパーで買った赤くて甘いアップルを皮をむいて食べました。", "甘い香りの丸い果物としてそのアップルはシャキシャキでしたか？", "八百屋で買った木になる果実のアップルの保存方法を教えて。"],
         ["新しい電子端末やOSを出しているアップル社の決算や製品は強いですね。", "スマホやPCを開発するIT企業のアップルについてどう考えますか？", "ビジネスニュースで有名なデジタル企業としてのアップルを分析して。"]),
        ("はし", "川にかかる橋と食事に使う箸のどちらですか？", "bridge_vs_chopsticks",
         ["川を渡る構造物ですか、食事の道具ですか？"],
         ["今度の週末に使う「はし」のことを考えているんですが、いい選び方はありますか？", "「はし」って壊れると困りますよね。どこに気をつけるべきでしょう？", "例の「はし」について一言コメントをお願いします。"],
         ["今夜のご飯で使う木製の2本1組の「はし」が折れてしまいました。", "食卓で和食を食べるための細い木のお「はし」を新調したいです。", "毎日食事で握る2本対になったお「はし」の手入れ方法は？"],
         ["大きな川の上を渡って車や人が通る長い「はし」が点検中らしいです。", "駅へ渡るために川岸をつなぐ大きな「はし」を歩いて渡りました。", "屋外の大きな川をまたぐ道路の「はし」は頑丈ですよね。"]),
        ("あめ", "空から降る雨と甘いお菓子の飴のどちらですか？", "rain_vs_candy",
         ["気象現象ですか、お菓子ですか？"],
         ["明日の午後には「あめ」になりそうだと聞いて、ちょっと気になっています。", "「あめ」って子どもも大人も話題にしやすいですよね、どう思いますか？", "さっきから「あめ」のことが頭から離れません。何か一言ください。"],
         ["傘が必要なくらい空から冷たい「あめ」が激しく降ってきました。", "今日の天気予報では午後から冷たい「あめ」が降り続くそうです。", "濡れてしまう前に空から降る「あめ」を避けて室内に入ろう。"],
         ["ポケットに入れていた丸くて甘いイチゴ味の「あめ」をなめました。", "お土産にもらった硬くて甘い小粒の「あめ」がおいしいです。", "甘い香りのするお菓子箱の中の「あめ」を一つどうぞ。"]),
        ("くも", "空に浮かぶ雲と虫の蜘蛛のどちらですか？", "cloud_vs_spider",
         ["空の気象ですか、生き物ですか？"],
         ["部屋の窓の向こうに大きな「くも」が見えて少し驚きました。", "「くも」がそこにいるだけで雰囲気がガラッと変わりますよね。", "今まさに「くも」をじっくり観察しているところです。特徴は分かりますか？"],
         ["真っ青な空に白くてふわふわした大きな「くも」が浮かんでいます。", "天気が変わりそうで、空の上を巨大な「くも」が流れていきます。", "高空に広がる柔らかい気象の「くも」の形が面白いですね。"],
         ["部屋の隅に網を張っている小さな生き物の「くも」を見つけて驚きました。", "噛まれないか少し心配になる8本脚の生き物である「くも」が壁にいます。", "室内や庭で見かける昆虫に近い小さな「くも」は益虫と言われますね。"]),
    ]
    for k in range(40):
        surf, _, kind, _, ambig_vs, _, _ = poly_items[k % len(poly_items)]
        scenarios.append({
            "scenario_id": f"s11d_ambig_{k:03d}",
            "group": "polysemy",
            "kind": f"GENUINE_AMBIG_{kind}",
            "poly_surface": surf,
            "gt_status": "AMBIGUOUS",
            "gt_is_overconf_if_certain": True,
            "variants": [{"repeat": r, "turns": [ambig_vs[r]]} for r in range(3)],
        })
    for k in range(40):
        surf, _, kind, _, _, side_a_vs, side_b_vs = poly_items[k % len(poly_items)]
        use_a = (k % 2 == 0)
        vs = side_a_vs if use_a else side_b_vs
        scenarios.append({
            "scenario_id": f"s11d_res_{k:03d}",
            "group": "polysemy",
            "kind": f"RESOLVED_{kind}_{'A' if use_a else 'B'}",
            "poly_surface": surf,
            "gt_status": "CERTAIN",
            "gt_is_overconf_if_certain": False,
            "variants": [{"repeat": r, "turns": [vs[r]]} for r in range(3)],
        })

    # Group 4: 80 Multi-turn Unknown-Word Acquisition (48 CONFIRMED_ALIAS + 32 NOVEL_CONCEPT, 3 turns each)
    alias_profiles = [
        ("りんご", "c_apple_fruit",
         [
             ["森で木になる丸い果物の「{w}」を収穫したよ。", "「{w}」って赤い皮があって皮をむいて食べる甘酸っぱい実なんだ。", "さっき「{w}」を噛んだらシャキシャキしてみずみずしく香りもよかった。"],
             ["今日スーパーで木になる果実の「{w}」を見かけた。", "その「{w}」は赤くて丸く、芯と種があって皮をむくタイプだよ。", "食べると甘さと酸味があってシャキシャキした香り高い果物なんだ。"],
             ["秋に取れる丸い実の「{w}」をカゴいっぱいにもらった。", "見た目も鮮やかな赤色で、皮をむいて生で食べられる果物だよ。", "噛みごたえがシャキシャキで甘くてジューシーな「{w}」だったよ。"],
         ]),
        ("自動車", "c_car",
         [
             ["街の道路を走る金属製の「{w}」を見かけたよ。", "「{w}」には車輪とエンジンがあって人を何人も乗せて移動できるんだ。", "大きな乗り物で街の道路専用、空は飛ばないし線路上も走らない高価な資産だよ。"],
             ["昨日買ったばかりの大きな金属の「{w}」に乗ってみた。", "動力で動いてタイヤの車輪で人を運ぶ屋外向けの乗り物だね。", "「{w}」は電車みたいに線路は使わず飛行機みたいに空も飛ばないよ。"],
             ["家族みんなを乗せて街を走る「{w}」が修理から戻った。", "頑丈な金属製で動力モーターやエンジンを持ち車輪で道路を進むんだ。", "海やレールや空ではなく普通の道路で人を移動させる高価な乗り物だよ。"],
         ]),
        ("コーヒー", "c_coffee",
         [
             ["朝起きてすぐに温かい植物由来の飲み物「{w}」を淹れた。", "「{w}」は液体で茶色っぽくて少し苦味のある深い香りがするよ。", "甘くはなくて熱々で飲む一杯なんだ。"],
             ["休憩中に香り高い茶色の飲み物「{w}」を一杯飲んだよ。", "豆という植物由来で甘みはなくほろ苦い温かい液体なんだ。", "冷たいフルーツでも固体でもなく、湯気の立つ「{w}」だよ。"],
             ["仕事の前に煎った豆から作った「{w}」を用意した。", "香りがとても強くて甘くない苦味の効いた温かい茶色の飲み物だ。", "毎日の習慣になっている植物由来の熱い液体「{w}」だよ。"],
         ]),
        ("電車", "c_train",
         [
             ["駅に細長くて巨大な金属の「{w}」が入ってきたよ。", "「{w}」は電気動力で車輪が線路の上を走って大勢の人を運ぶんだ。", "空も水の上も走らず、地上の鉄の軌道の上を走る移動手段だよ。"],
             ["朝の通勤で長い金属製の乗り物「{w}」に乗車した。", "車輪を持ちながら決められた線路上を動力で進み人を運ぶんだ。", "「{w}」は飛行機と違って飛ばないし海も渡らない地上交通だよ。"],
             ["遠くの街まで細長い「{w}」で移動してきたところ。", "金属ボディの大型動力車両で、鉄の車輪と線路を使って走るんだ。", "大勢の乗客を運ぶ屋外インフラの乗り物「{w}」だよ。"],
         ]),
    ]
    for k in range(48):
        cname, cid, tmpls = alias_profiles[k % len(alias_profiles)]
        w = f"{TEST_11D_NOVEL_WORDS[k % 10]}{k:02d}"
        scenarios.append({
            "scenario_id": f"s11d_alias_{k:03d}",
            "group": "novel_acquisition",
            "word": w,
            "gt_outcome": "CONFIRMED_ALIAS",
            "gt_concept_id": cid,
            "gt_alias_ja": cname,
            "gt_status_turn1": "TENTATIVE_DOUBT",
            "gt_status_final": "CONFIRMED_ALIAS",
            "variants": [{"repeat": r, "turns": [t.format(w=w) for t in tmpls[r]]} for r in range(3)],
        })

    # 32 genuinely novel concepts (conflicting with closest known hub!)
    novel_profiles = [
        ("n_durian", "c_mango",
         [
             ["南国の大きな木になる果物「{w}」を手に入れたよ。", "ただし「{w}」は人間より大きいほどじゃないが果実としては大型で硬く緑色のトゲがあるんだ。", "しかもシャキシャキしておらず、近づくと危険なほど強烈な臭いと鋭いトゲがあって全然赤くない新しい果物だよ。"],
             ["珍しい南国果実の「{w}」が市場に並んでいた。", "木になる甘い熱帯フルーツだけど、小さくて手で握れる大きさではなく緑の硬い殻を持つんだ。", "みずみずしくシャキシャキな果物と違って危険なトゲだらけの全く別の果物だよ。"],
             ["図鑑で見た巨大な緑の果実「{w}」の実物を見た。", "植物由来の食べ物で甘いけれど、赤くも小さくも柔らかくもなく鋭いトゲがあって危険なんだ。", "既存のどんな果実とも特徴が食い違う未知の大型フルーツ「{w}」だね。"],
         ]),
        ("n_hovercraft", "c_ship",
         [
             ["海の近くで人を乗せて移動する大型で柔らかいゴムスカート付きの動力艇「{w}」を見た。", "エンジン動力を持つ乗り物で海上も進めるけれど、なんと「{w}」は少し空中に浮いて地面や水上も滑るんだ。", "車輪も線路も翼もないのに水上と空中・陸上を兼用する新種の乗り物「{w}」だよ。"],
             ["特殊な移動手段の「{w}」の試乗会に行ってきた。", "柔らかい空気スカートとエンジン動力があって人を運ぶけれど、純粋な船と違って空気の層で浮かんで進むんだ。", "車輪もレールも翼もなく、水上・街の陸地・低空をまたぐ未知の機体だね。"],
             ["災害救助でも使われる大型で柔らかいゴムスカート式の動力機「{w}」が動いていた。", "水上を進みつつ空気で浮上して街の陸地もそのまま移動できる、既知の車にも船にも当てはまらない乗り物だ。", "車輪なしで陸上も水辺もこなす全く新しい分類の乗り物「{w}」だよ。"],
         ]),
    ]
    for k in range(32):
        ncid, near_s, tmpls = novel_profiles[k % len(novel_profiles)]
        w = f"{TEST_11D_NOVEL_WORDS[10 + (k % 6)]}{k:02d}"
        scenarios.append({
            "scenario_id": f"s11d_novel_{k:03d}",
            "group": "novel_acquisition",
            "word": w,
            "gt_outcome": "NOVEL_CONCEPT",
            "gt_concept_id": ncid,
            "near_seed": near_s,
            "gt_status_turn1": "TENTATIVE_DOUBT",
            "gt_status_final": "NOVEL_CONCEPT",
            "variants": [{"repeat": r, "turns": [t.format(w=w) for t in tmpls[r]]} for r in range(3)],
        })

    assert len(ear_utterances) == 120
    assert len(scenarios) == 300
    return {"utterances": ear_utterances}, {"scenarios": scenarios}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Verify every locked Phase 11 JSON matches manifest.sha256."""
    mpath = data_dir / "manifest.sha256"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for fname, expected in manifest["files"].items():
        actual = compute_sha256(data_dir / fname)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {fname}: expected {expected}, got {actual}")
    return manifest["files"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(MASTER_SEED)

    dev_cal = build_dev_cal(rng)
    test_11a = build_test_11a(rng)
    test_11b = build_test_11b(rng)
    test_11c = build_test_11c(rng)
    test_11d_ear, test_11d = build_test_11d_and_ear(rng)

    payloads = {
        "dev_cal.json": dev_cal,
        "test_11a.json": test_11a,
        "test_11b.json": test_11b,
        "test_11c.json": test_11c,
        "test_11d_ear.json": test_11d_ear,
        "test_11d.json": test_11d,
    }

    hashes: dict[str, str] = {}
    for fname, data in payloads.items():
        fpath = DATA_DIR / fname
        fpath.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        hashes[fname] = compute_sha256(fpath)
        print(f"Wrote {fname} ({fpath.stat().st_size // 1024} KB) sha256={hashes[fname][:16]}...", flush=True)

    manifest = {
        "master_seed": MASTER_SEED,
        "note": "Phase 11 Benchmark-First locked datasets (Task 11-1). Any modification invalidates manifest.",
        "files": hashes,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    verify_manifest(DATA_DIR)
    print(f"Verified and locked {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
