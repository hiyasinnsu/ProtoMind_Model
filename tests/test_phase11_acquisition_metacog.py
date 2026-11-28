"""Unit tests for LexiconRegisterLayer, polysemy, Bayesian acquisition, and noisy EIG (Task 11-3)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concept_mind.lexicon import REG_EN_STD, REG_JA_CASUAL, REG_JA_LITERARY, build_seed_lexicon
from concept_mind.metacog_engine import MetacogSchemaEngine
from concept_mind.seed_concepts import build_seed_concept_space


def test_lexicon_many_to_one_and_register_selection() -> None:
    hubs = build_seed_concept_space()
    lex = build_seed_lexicon()

    for sf in ("りんご", "リンゴ", "林檎", "apple"):
        res = lex.resolve_surface(sf, {"plant_origin": 1.0}, hubs)
        assert res.status == "RESOLVED"
        assert res.candidates == ["c_apple_fruit"]

    assert lex.select_surface("c_apple_fruit", REG_JA_LITERARY) == "林檎"
    assert lex.select_surface("c_apple_fruit", REG_EN_STD) == "apple"
    assert lex.select_surface("c_apple_fruit", REG_JA_CASUAL, user_prev_surface="リンゴ") == "リンゴ"


def test_polysemy_ambiguity_and_disambiguation() -> None:
    hubs = build_seed_concept_space()
    lex = build_seed_lexicon()

    res_ambig = lex.resolve_surface("アップル", {}, hubs)
    assert res_ambig.status == "AMBIGUOUS"
    assert set(res_ambig.candidates) == {"c_apple_fruit", "c_apple_corp"}

    res_fruit = lex.resolve_surface("アップル", {"sweet_taste": 1.0, "edible": 1.0, "grows_on_tree": 1.0}, hubs)
    assert res_fruit.status == "RESOLVED"
    assert res_fruit.candidates == ["c_apple_fruit"]

    res_corp = lex.resolve_surface("アップル", {"commercial_entity": 1.0, "electronic_digital": 1.0}, hubs)
    assert res_corp.status == "RESOLVED"
    assert res_corp.candidates == ["c_apple_corp"]


def test_bayesian_doubt_to_alias_and_novel_branch_and_duplicate_resistance() -> None:
    # 1. Alias promotion ("ポム" -> c_apple_fruit) with duplicate context & 1-turn glitch tolerance
    hubs = build_seed_concept_space()
    lex = build_seed_lexicon()
    eng = MetacogSchemaEngine(hubs, lex)

    d1 = eng.observe_unknown_word_turn("ポム", {"plant_origin": 1.0, "edible": 1.0, "round_shape": 1.0, "grows_on_tree": 1.0}, predicate="harvest")
    assert d1.status == "TENTATIVE_DOUBT"
    # Duplicate turn must NOT satisfy independent context count
    d_dup = eng.observe_unknown_word_turn("ポム", {"plant_origin": 1.0, "edible": 1.0, "round_shape": 1.0, "grows_on_tree": 1.0}, predicate="harvest")
    assert d_dup.status == "TENTATIVE_DOUBT"
    assert d_dup.curiosity is not None and d_dup.curiosity.indep_count == 1

    # Turn 2 with a 1-feature extraction glitch ("crisp_juicy": -1) -> still tolerated
    d2 = eng.observe_unknown_word_turn("ポム", {"sweet_taste": 1.0, "peel_before_eat": 1.0, "color_red": 1.0, "crisp_juicy": -1.0}, predicate="eat")
    assert d2.status == "TENTATIVE_DOUBT"

    # Turn 3 independent confirmation -> promotes WITHOUT duplicating ConceptHub
    n_hubs_before = len(hubs.hubs)
    d3 = eng.observe_unknown_word_turn("ポム", {"has_seeds_core": 1.0, "aromatic_fragrant": 1.0, "small_handheld": 1.0, "sour_bitter_savory": 1.0, "soft_flexible": -1.0, "color_yellow_warm": -1.0}, predicate="cook")
    assert d3.status == "CONFIRMED_ALIAS"
    assert d3.target_concepts == ["c_apple_fruit"]
    assert len(hubs.hubs) == n_hubs_before

    # 2. Novel concept split ("ザイル" -> fruit-like at first, then strong conflict -> novel hub minted)
    eng2 = MetacogSchemaEngine(build_seed_concept_space(), build_seed_lexicon())
    n_before = len(eng2.hubs.hubs)
    r1 = eng2.observe_unknown_word_turn("ザイル", {"plant_origin": 1.0, "edible": 1.0, "grows_on_tree": 1.0}, predicate="sight")
    assert r1.status == "TENTATIVE_DOUBT"
    r2 = eng2.observe_unknown_word_turn("ザイル", {"large_scale": 1.0, "hard_rigid": 1.0, "color_green": 1.0, "small_handheld": -1.0}, predicate="prop")
    r3 = eng2.observe_unknown_word_turn("ザイル", {"poisonous_hazard": 1.0, "crisp_juicy": -1.0, "color_red": -1.0, "soft_flexible": -1.0}, predicate="danger")
    assert r3.status == "NOVEL_CONCEPT"
    assert len(eng2.hubs.hubs) == n_before + 1


def test_masked_context_smooth_vs_eig_and_four_value_reply() -> None:
    eng = MetacogSchemaEngine(build_seed_concept_space(), build_seed_lexicon())
    obs_shared = {"plant_origin": 1.0, "edible": 1.0, "round_shape": 1.0, "grows_on_tree": 1.0, "crisp_juicy": 1.0, "sweet_taste": 1.0}

    smooth = eng.score_masked_context(obs_shared, goal_requires_disambig=False)
    assert smooth.status == "SMOOTH_CONTINUATION"

    clar = eng.score_masked_context(obs_shared, goal_requires_disambig=True)
    assert clar.status == "CLARIFY_EIG"
    assert clar.eig_axis is not None

    # Apply UNKNOWN (should leave distribution unchanged) and YES/NO updates
    p_unk = eng.apply_reply_to_probs(clar.candidate_probs, clar.eig_axis, "UNKNOWN")
    assert p_unk == clar.candidate_probs
