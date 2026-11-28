"""Unit tests for ConceptHubSpace, taxonomic prototypes, and isolated ClaimStore (Task 11-2)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concept_mind.claim_store import Claim, ClaimStore
from concept_mind.concept_space import obs_dict_to_vectors
from concept_mind.seed_concepts import build_seed_concept_space, build_seed_taxonomic_prototypes


def test_nonverbal_apple_pear_schema_emergence() -> None:
    space = build_seed_concept_space()
    apple = space.get_hub("c_apple_fruit")
    pear = space.get_hub("c_pear_fruit")
    car = space.get_hub("c_car")

    sc_fruit = space.emerge_common_schema([(apple.mu, apple.conf), (pear.mu, pear.conf)])
    sc_unrel = space.emerge_common_schema([(apple.mu, apple.conf), (car.mu, car.conf)])

    assert "round_shape" in sc_fruit.shared_pos
    assert "edible" in sc_fruit.shared_pos
    assert "grows_on_tree" in sc_fruit.shared_pos
    assert "color_red" in sc_fruit.diff_axes
    assert "color_yellow_warm" in sc_fruit.diff_axes
    assert sc_fruit.similarity_score > sc_unrel.similarity_score + 0.50


def test_claim_store_separates_actors_and_times_and_protects_hub() -> None:
    space = build_seed_concept_space()
    edible_before = float(space.get_hub("c_apple_fruit").mu[6])  # "edible"
    store = ClaimStore()

    # 1. User says "apple is inedible" -> no, user says "I don't eat apple" (HABITUAL)
    c1 = Claim(1, "user", "私", "c_apple_fruit", "apple", "eat", polarity=-1, time_scope="HABITUAL", claim_type="EPISODIC_CLAIM")
    assert store.check_and_add(c1, space) == []
    # ConceptHub must remain edible! Saying "I don't eat apples" must NOT make apples inedible!
    assert float(space.get_hub("c_apple_fruit").mu[6]) == edible_before

    # 2. Different actor (Sato) says "Sato ate 林檎" -> NOT a contradiction!
    c2 = Claim(2, "user", "佐藤さん", "c_apple_fruit", "林檎", "eat", polarity=1, time_scope="PAST", claim_type="EPISODIC_CLAIM")
    assert store.check_and_add(c2, space) == []

    # 3. Same actor ("私") says "私 ate 林檎 yesterday (PAST)" -> CROSS-SCRIPT CONTRADICTION with turn 1!
    c3 = Claim(3, "user", "私", "c_apple_fruit", "林檎", "eat", polarity=1, time_scope="PAST", claim_type="EPISODIC_CLAIM")
    conf = store.check_and_add(c3, space)
    assert len(conf) == 1
    assert conf[0].kind == "EPISODIC_CONTRADICTION"
    assert (conf[0].turn_a, conf[0].turn_b) == (1, 3)

    # 4. Different time scope: "私 disliked orange in PAST" vs "私 likes orange in PRESENT" -> NOT contradictory!
    store2 = ClaimStore()
    t1 = Claim(1, "user", "私", "c_orange", "orange", "like", polarity=-1, time_scope="PAST", claim_type="EPISODIC_CLAIM")
    t2 = Claim(2, "user", "私", "c_orange", "みかん", "like", polarity=1, time_scope="PRESENT", claim_type="EPISODIC_CLAIM")
    assert store2.check_and_add(t1, space) == []
    assert store2.check_and_add(t2, space) == []

    # 5. Concept property claim contradicting hub features -> caught by conflict_energy!
    p_bad = Claim(1, "user", "ユーザー", "c_apple_fruit", "林檎", "property", polarity=1, time_scope="TIMELESS",
                  claim_type="CONCEPT_PROPERTY", obs_feats={"metallic": 1.0, "edible": -1.0, "plant_origin": -1.0})
    conf_p = store2.check_and_add(p_bad, space, tau_contra=1.5)
    assert len(conf_p) == 1 and conf_p[0].kind == "PROPERTY_VS_HUB"


def test_unseen_taxonomic_classification() -> None:
    space = build_seed_concept_space()
    protos = build_seed_taxonomic_prototypes(space)
    omu, oconf = obs_dict_to_vectors({"plant_origin": 1.0, "edible": 1.0, "round_shape": 1.0, "grows_on_tree": 1.0, "peel_before_eat": 1.0, "metallic": -1.0})
    best, _ = space.score_against_prototypes(omu, oconf, protos)
    assert best in ("tree_fruit_pair", "citrus_pair")
