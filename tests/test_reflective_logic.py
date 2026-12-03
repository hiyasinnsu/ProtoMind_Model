"""Multilingual tests for MDL rule induction, Principle #6 provenance split, reification, and reflexive meta-verification."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    ACT_ASSERT,
    N_UNKNOWN_KINDS,
    REL_IS_A,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ProtoMindCore,
    Proposition,
)
from models.reflective_logic import MetaConstraint  # noqa: E402


def test_mdl_syllogism_transitivity_induction_and_counterexample_rejection_multilingual():
    assert N_UNKNOWN_KINDS == 4, "Must keep N_UNKNOWN_KINDS == 4 for checkpoint compatibility"

    for names_triples, test_pair, neg_pair in (
        (
            [("A", "B", "C"), ("X", "Y", "Z"), ("P", "Q", "R")],
            ("D", "E", "F"),
            ("U", "V", "W"),
        ),
        (
            [("alpha", "beta", "gamma"), ("oak", "tree", "plant"), ("robin", "bird", "animal")],
            ("sparrow", "finch_group", "winged"),
            ("bat", "flier", "reptile"),
        ),
    ):
        core = ProtoMindCore(enable_innate_inheritance=False)
        reg = core.registry
        rel_is = reg.get_or_create_element("is_link")

        # Concrete syllogism triples: A->B, B->C, and observed A->C
        for idx, (a, b, c) in enumerate(names_triples):
            ca = reg.get_or_create_concept(a)
            cb = reg.get_or_create_concept(b)
            cc = reg.get_or_create_concept(c)
            core.step(Proposition(ACT_ASSERT, ca, rel_is, polarity=1, target_entity_id=cb, turn_id=idx * 3 + 1))
            core.step(Proposition(ACT_ASSERT, cb, rel_is, polarity=1, target_entity_id=cc, turn_id=idx * 3 + 2))
            core.step(Proposition(ACT_ASSERT, ca, rel_is, polarity=1, target_entity_id=cc, turn_id=idx * 3 + 3))

        # Before induction: unseen chain D->E, E->F cannot derive D->F
        cd = reg.get_or_create_concept(test_pair[0])
        ce = reg.get_or_create_concept(test_pair[1])
        cf = reg.get_or_create_concept(test_pair[2])
        core.step(Proposition(ACT_ASSERT, cd, rel_is, polarity=1, target_entity_id=ce, turn_id=20))
        core.step(Proposition(ACT_ASSERT, ce, rel_is, polarity=1, target_entity_id=cf, turn_id=21))
        tb_before = core.step(Proposition(ACT_ASK_YN, cd, rel_is, polarity=0, target_entity_id=cf, turn_id=22))
        assert tb_before.epistemic_state == STATE_UNKNOWN

        # Induce transitivity rule by MDL compression
        rules = core.induce_rules()
        chain_rules = [r for r in rules if r.kind == "rel_chain" and r.rel1 == rel_is and r.head_rel == rel_is]
        assert chain_rules and chain_rules[0].counterexamples == 0 and chain_rules[0].mdl_gain > 0.0

        tb_after = core.step(Proposition(ACT_ASK_YN, cd, rel_is, polarity=0, target_entity_id=cf, turn_id=23))
        assert tb_after.epistemic_state == STATE_DERIVED and tb_after.polarity == 1
        assert tb_after.inference_provenance == "induced_rule"
        assert tb_after.rule_id == chain_rules[0].rule_id

        # Explicit counterexample U->V, V->W with NOT(U->W) blocks invalid rel_chain promotion on a fresh core
        core_cex = ProtoMindCore(enable_innate_inheritance=False)
        rc = core_cex.registry
        rel2 = rc.get_or_create_element("rel2")
        for idx, (a, b, c) in enumerate(names_triples[:2]):
            ca, cb, cc = rc.get_or_create_concept(a), rc.get_or_create_concept(b), rc.get_or_create_concept(c)
            core_cex.step(Proposition(ACT_ASSERT, ca, rel2, polarity=1, target_entity_id=cb))
            core_cex.step(Proposition(ACT_ASSERT, cb, rel2, polarity=1, target_entity_id=cc))
            core_cex.step(Proposition(ACT_ASSERT, ca, rel2, polarity=1, target_entity_id=cc))
        cu, cv, cw = rc.get_or_create_concept(neg_pair[0]), rc.get_or_create_concept(neg_pair[1]), rc.get_or_create_concept(neg_pair[2])
        core_cex.step(Proposition(ACT_ASSERT, cu, rel2, polarity=1, target_entity_id=cv))
        core_cex.step(Proposition(ACT_ASSERT, cv, rel2, polarity=1, target_entity_id=cw))
        core_cex.step(Proposition(ACT_ASSERT, cu, rel2, polarity=-1, target_entity_id=cw))
        promoted_cex = core_cex.induce_rules()
        assert not any(r.kind == "rel_chain" and r.rel1 == rel2 and r.head_rel == rel2 for r in promoted_cex)


def test_principle6_innate_vs_learned_provenance_ablation_multilingual():
    for pairs, query_ent, query_cat, prop_name in (
        (
            [("くじら", "ほにゅうるい"), ("ねずみ", "ほにゅうるい")],
            "イルカ",
            "ほにゅうるい",
            "あたたかい",
        ),
        (
            [("whale", "mammal"), ("mouse", "mammal")],
            "dolphin",
            "mammal",
            "warm",
        ),
    ):
        # 1. Ablated innate inheritance: starts UNKNOWN even though IS_A chain is stored
        core_ab = ProtoMindCore(enable_innate_inheritance=False)
        reg = core_ab.registry
        p_el = reg.get_or_create_element(prop_name)
        for ent_s, cat_s in pairs:
            ce = reg.get_or_create_concept(ent_s)
            cc = reg.get_or_create_concept(cat_s)
            core_ab.step(Proposition(ACT_ASSERT, ce, REL_IS_A, polarity=1, target_entity_id=cc))
            core_ab.step(Proposition(ACT_ASSERT, ce, p_el, polarity=1))
            core_ab.step(Proposition(ACT_ASSERT, cc, p_el, polarity=1))

        qd = reg.get_or_create_concept(query_ent)
        qc = reg.get_or_create_concept(query_cat)
        core_ab.step(Proposition(ACT_ASSERT, qd, REL_IS_A, polarity=1, target_entity_id=qc))
        tb_unk = core_ab.step(Proposition(ACT_ASK_YN, qd, p_el, polarity=0))
        assert tb_unk.epistemic_state == STATE_UNKNOWN

        # Induce prop_transfer rule from concrete examples -> now solves with "induced_rule" provenance
        promoted = core_ab.induce_rules()
        assert any(r.kind == "prop_transfer" and r.rel1 == REL_IS_A for r in promoted)
        tb_learned = core_ab.step(Proposition(ACT_ASK_YN, qd, p_el, polarity=0))
        assert tb_learned.epistemic_state == STATE_DERIVED and tb_learned.polarity == 1
        assert tb_learned.inference_provenance == "induced_rule"

        # 2. Default innate mode solves immediately BEFORE induce_rules() with "innate" provenance
        core_in = ProtoMindCore(enable_innate_inheritance=True)
        ri = core_in.registry
        pi = ri.get_or_create_element(prop_name)
        ci_ent = ri.get_or_create_concept(query_ent)
        ci_cat = ri.get_or_create_concept(query_cat)
        core_in.step(Proposition(ACT_ASSERT, ci_ent, REL_IS_A, polarity=1, target_entity_id=ci_cat))
        core_in.step(Proposition(ACT_ASSERT, ci_cat, pi, polarity=1))
        tb_in = core_in.step(Proposition(ACT_ASK_YN, ci_ent, pi, polarity=0))
        assert tb_in.epistemic_state == STATE_DERIVED and tb_in.inference_provenance == "innate"


def test_reification_and_reflexive_meta_verification_multilingual(tmp_path):
    for idx_lang, (ent_s, cat_s, prop_s, alias_cand, con_id) in enumerate((
        ("イルカ", "ほにゅうるい", "あまい", "ぶどう", "no_converse_ja"),
        ("dolphin", "mammal", "sweet", "grape", "no_converse_en"),
    )):
        core = ProtoMindCore()
        reg = core.registry
        e_id = reg.get_or_create_concept(ent_s)
        c_id = reg.get_or_create_concept(cat_s)
        p_id = reg.get_or_create_element(prop_s)
        alias_id = reg.get_or_create_concept(alias_cand)

        core.add_meta_constraint(MetaConstraint(constraint_id=con_id, kind="forbid_converse_leap"))
        core.add_meta_constraint(MetaConstraint(constraint_id="no_tentative", kind="forbid_unverified_identity_transfer"))
        core.add_meta_constraint(MetaConstraint(constraint_id="no_contra", kind="forbid_contradicted_premise"))

        prem = Proposition(ACT_ASSERT, e_id, REL_IS_A, polarity=1, target_entity_id=c_id, turn_id=1)
        core.step(prem)

        # Converse leap `dolphin is mammal -> mammal is dolphin` is reified on WorkingDesk and rejected
        bad_concl = Proposition(ACT_ASK_YN, c_id, REL_IS_A, polarity=0, target_entity_id=e_id, turn_id=2)
        tb_bad, tr_bad = core.verify_reasoning_step(
            [prem],
            bad_concl,
            rule_id="converse_leap",
            provenance="induced_rule",
            direction="converse",
            relation_id=REL_IS_A,
            turn_id=2,
        )
        assert tr_bad.status == "rejected_by_meta"
        assert con_id in tr_bad.violated_constraints
        assert tb_bad.epistemic_state == STATE_UNKNOWN
        assert tb_bad.unknown_kind == "invalid_inference"
        assert tb_bad.inference_provenance == "meta_rejected"

        # Inference traces sit side-by-side with external propositions on the same WorkingDesk table
        reified = core.desk.reified_items()
        assert any(it["kind"] == "proposition" for it in reified)
        assert any(it["kind"] == "inference_trace" and it["item"].trace_id == tr_bad.trace_id for it in reified)
        assert any(u.kind == "invalid_inference" for u in core.what_is_unknown())

        # Unverified tentative identity transfer blocked until resolved
        core.step(Proposition(ACT_ASSERT, e_id, p_id, polarity=1, turn_id=3))
        core.step(Proposition(ACT_ASSERT, alias_id, p_id, polarity=1, turn_id=4))
        assert core.ltm.tentative_identity_pairs.get((min(e_id, alias_id), max(e_id, alias_id))) == "TENTATIVE"
        tb_id, tr_id = core.verify_reasoning_step(
            [Proposition(ACT_ASSERT, e_id, p_id, polarity=1, turn_id=3)],
            Proposition(ACT_ASK_YN, alias_id, REL_IS_A, polarity=0, target_entity_id=c_id, turn_id=5),
            rule_id="tentative_transfer",
            provenance="induced_rule",
            direction="forward",
            turn_id=5,
        )
        assert tr_id.status == "rejected_by_meta" and "no_tentative" in tr_id.violated_constraints
        assert tb_id.epistemic_state == STATE_UNKNOWN and tb_id.unknown_kind == "invalid_inference"

        # Save/load round-trip preserves induced_rules & meta_constraints
        core.resolve_identity(ent_s, alias_cand, same=False)
        core.induce_rules()
        save_dir = tmp_path / f"core_{idx_lang}"
        core.save(save_dir)
        loaded = ProtoMindCore.load(save_dir)
        assert con_id in loaded.ltm.meta_constraints
        assert set(loaded.ltm.induced_rules.keys()) == set(core.ltm.induced_rules.keys())

        # Contradicted premise is rejected during query/verification when pending_conflict is active
        prop_neg = Proposition(ACT_ASSERT, e_id, p_id, polarity=-1, turn_id=6)
        tb_con = core.step(prop_neg)
        assert tb_con.epistemic_state == STATE_CONTRADICTORY
        tb_q, tr_q = core.verify_reasoning_step(
            [Proposition(ACT_ASSERT, e_id, p_id, polarity=1, turn_id=3)],
            Proposition(ACT_ASK_YN, e_id, p_id, polarity=0, turn_id=7),
            rule_id="direct_after_conflict",
            provenance="direct",
            direction="direct",
            turn_id=7,
        )
        assert tr_q.status == "rejected_by_meta" and "no_contra" in tr_q.violated_constraints
        assert tb_q.epistemic_state == STATE_UNKNOWN


def test_mdl_default_rule_with_exceptions_chicken_tweety_multilingual(tmp_path):
    for idx_lang, (cat_s, fly_s, positive_birds, exception_bird, unseen_bird) in enumerate((
        ("鳥", "飛べる", ("スズメ", "カラス", "ツバメ", "ワシ"), "ニワトリ", "ハト"),
        ("bird", "can_fly", ("sparrow", "crow", "swallow", "eagle"), "chicken", "pigeon"),
    )):
        core = ProtoMindCore(enable_innate_inheritance=False)
        reg = core.registry
        c_cat = reg.get_or_create_concept(cat_s)
        el_fly = reg.get_or_create_element(fly_s)
        core.step(Proposition(ACT_ASSERT, c_cat, el_fly, polarity=1))

        for pos_b in positive_birds:
            cb = reg.get_or_create_concept(pos_b)
            core.step(Proposition(ACT_ASSERT, cb, REL_IS_A, polarity=1, target_entity_id=c_cat))
            core.step(Proposition(ACT_ASSERT, cb, el_fly, polarity=1))

        # Single exception: chicken is a bird, chicken CANNOT fly!
        c_exc = reg.get_or_create_concept(exception_bird)
        core.step(Proposition(ACT_ASSERT, c_exc, REL_IS_A, polarity=1, target_entity_id=c_cat))
        core.step(Proposition(ACT_ASSERT, c_exc, el_fly, polarity=-1))

        # Unseen bird instance
        c_unseen = reg.get_or_create_concept(unseen_bird)
        core.step(Proposition(ACT_ASSERT, c_unseen, REL_IS_A, polarity=1, target_entity_id=c_cat))

        rules = core.induce_rules()
        pt_rules = [r for r in rules if r.kind == "prop_transfer" and r.rel1 == REL_IS_A]
        assert pt_rules, "Single exception must NOT block MDL default rule induction"
        r = pt_rules[0]
        assert r.strength == "default"
        assert r.support == 4 and r.counterexamples == 1 and r.mdl_gain > 0.0
        assert abs(r.confidence - 0.8) < 1e-6

        # Direct exception memory overrides default rule cleanly
        tb_exc = core.step(Proposition(ACT_ASK_YN, c_exc, el_fly, polarity=0))
        assert tb_exc.epistemic_state == STATE_KNOWN and tb_exc.polarity == -1
        assert tb_exc.inference_provenance == "direct"

        # Unseen member derives via default rule with explicit <1.0 confidence
        tb_unseen = core.step(Proposition(ACT_ASK_YN, c_unseen, el_fly, polarity=0))
        assert tb_unseen.epistemic_state == STATE_DERIVED and tb_unseen.polarity == 1
        assert tb_unseen.inference_provenance == "induced_rule"
        assert abs(tb_unseen.confidence - 0.8) < 1e-6

        # Unexplained exception recorded in what_is_unknown() & preserved across save/load
        unks = core.what_is_unknown()
        assert any(u.kind == "unexplained_exception" and u.concept_a == c_exc for u in unks)
        sdir = tmp_path / f"exc_{idx_lang}"
        core.save(sdir)
        reloaded = ProtoMindCore.load(sdir, enable_innate_inheritance=False)
        rl_rule = reloaded.ltm.induced_rules[r.rule_id]
        assert rl_rule.strength == "default" and len(rl_rule.exceptions) == 1

        # Strict-logic mode meta-constraint distinguishes defeasible default from strict deduction
        reloaded.add_meta_constraint(MetaConstraint("strict_only", "require_zero_counterexample_rule"))
        tb_strict_fail = reloaded.step(Proposition(ACT_ASK_YN, c_unseen, el_fly, polarity=0))
        assert tb_strict_fail.epistemic_state == STATE_UNKNOWN and tb_strict_fail.unknown_kind == "invalid_inference"
        # Direct known fact for exception still passes strict meta-constraint
        tb_strict_ok = reloaded.step(Proposition(ACT_ASK_YN, c_exc, el_fly, polarity=0))
        assert tb_strict_ok.epistemic_state == STATE_KNOWN and tb_strict_ok.polarity == -1
