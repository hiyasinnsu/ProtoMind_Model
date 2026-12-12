"""Unit tests for Step 1 `ProtoMindCore` metacognitive upgrades (bilingual JA/EN, zero word lists)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.atomic_matcher import floor_settling  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_REVISE,
    LAYER_EPISODIC,
    LAYER_KNOWLEDGE,
    MATCH_ENTAILED,
    MATCH_EXCLUSIVE,
    MATCH_NEGATED,
    MATCH_SAME,
    MATCH_UNRELATED,
    REL_IS_A,
    REL_MORPH,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_UNKNOWN,
    ClaimRecord,
    LongTermMemory,
    Proposition,
    ProtoMindCore,
    ThoughtBox,
)
from models.reading_extractor import linearize_v4, parse_lines  # noqa: E402


_GATE_PATH = ROOT / "runs" / "stage8_pm_v7_2_s2c" / "epistemic_gate_step3a.pt"


def _gated_core() -> ProtoMindCore:
    """ProtoMindCore wired to the trained Step 3A epistemic stance gate (subtype / condition inquiries need it)."""
    from models.conceptual_loop import MetacognitiveController

    core = ProtoMindCore()
    ctrl = MetacognitiveController(d_model=32, calibrated_init=False)
    ctrl.load_epistemic_gate_state(_GATE_PATH)
    ctrl.eval()
    assert bool(ctrl.epistemic_gate_ready.item())
    core.knowledge.metacog = ctrl
    return core


def _assert_prop(core: ProtoMindCore, subj: str, pred: str, pol: int, *,
                 source_frame: str = "direct", layer: str = LAYER_KNOWLEDGE,
                 speaker_id: int = 2, turn_id: int = 1, utterance_id: int = 0, silent: bool = True,
                 cond_subj: str = "", cond_txt: str = "", cond_excl: bool = False,
                 speech_act: int = ACT_ASSERT) -> tuple[int, int, object]:
    eid = core.registry.get_or_create_concept(subj)
    elid = core.registry.get_or_create_element(pred)
    p = Proposition(
        speech_act=speech_act,
        entity_id=eid,
        element_id=elid,
        polarity=pol,
        speaker_id=speaker_id,
        turn_id=turn_id,
        utterance_id=utterance_id,
        doc_id="doc" if layer == LAYER_KNOWLEDGE else "chat",
        raw_text=f"{subj} {pred}",
        surface_element=pred,
        memory_layer=layer,
        source_frame=source_frame,
        condition_subject=cond_subj,
        condition_text=cond_txt,
        condition_exclusive=cond_excl,
    )
    tb = core.knowledge.process(p, core.desk, core.ltm, silent=silent, registry=core.registry)
    return eid, elid, tb


def _assert_isa(core: ProtoMindCore, child: str, parent: str, pol: int = 1, *,
                layer: str = LAYER_KNOWLEDGE, explicit_uncertain: bool = False,
                silent: bool = True, turn_id: int = 1, utterance_id: int = 0) -> None:
    cid = core.registry.get_or_create_concept(child)
    pid = core.registry.get_or_create_concept(parent)
    p = Proposition(
        speech_act=ACT_ASSERT,
        entity_id=cid,
        element_id=REL_IS_A,
        target_entity_id=pid,
        polarity=pol,
        speaker_id=2 if layer == LAYER_KNOWLEDGE else 0,
        turn_id=turn_id,
        utterance_id=utterance_id,
        doc_id="doc" if layer == LAYER_KNOWLEDGE else "chat",
        raw_text=f"{child} is_a {parent}",
        memory_layer=layer,
        explicit_uncertain=explicit_uncertain,
    )
    core.knowledge.process(p, core.desk, core.ltm, silent=silent, registry=core.registry)


def _ask_yn(core: ProtoMindCore, subj: str, pred: str, *,
            cond_subj: str = "", cond_txt: str = "", turn_id: int = 2):
    eid = core.registry.get_or_create_concept(subj)
    elid = core.registry.get_or_create_element(pred)
    p = Proposition(
        speech_act=ACT_ASK_YN,
        entity_id=eid,
        element_id=elid,
        polarity=0,
        turn_id=turn_id,
        raw_text=f"{subj} {pred}?",
        surface_element=pred,
        condition_subject=cond_subj,
        condition_text=cond_txt,
    )
    return core.step(p)


def test_provenance_supersede_and_hearsay_protection_bilingual() -> None:
    # 1. Hearsay/old note in LTM can be superseded by grounded correction -> STATE_REVISED
    for subj, pred, lang in (("glimvars", "poison grazing goats", "en"), ("グリムヴァー", "ヤギに毒を与える", "ja")):
        core = ProtoMindCore()
        eid, elid, _ = _assert_prop(core, subj, pred, +1, source_frame="hearsay_or_draft", layer=LAYER_KNOWLEDGE, silent=True)
        assert len(core.ltm.lattice.evidence) == 0  # hearsay stays out of lattice

        _, _, tb_rev = _assert_prop(core, subj, pred, -1, source_frame="correction", speech_act=ACT_REVISE,
                                    speaker_id=0, turn_id=2, silent=False)
        assert tb_rev.epistemic_state == STATE_REVISED
        assert tb_rev.polarity == -1
        assert tb_rev.evidence_polarity == -1 and pred in tb_rev.evidence_text  # C3 new claim in V
        tb_q = _ask_yn(core, subj, pred, turn_id=3)
        assert tb_q.epistemic_state == STATE_KNOWN and tb_q.polarity == -1

        # 2. Direct LTM knowledge resists unfounded hearsay/pushback AND repeated hearsay confirm_pending
        _, _, tb_con1 = _assert_prop(core, subj, pred, +1, source_frame="hearsay_or_draft",
                                     speaker_id=0, turn_id=4, silent=False)
        assert tb_con1.epistemic_state == STATE_CONTRADICTORY
        assert core.desk.pending_conflict is None
        _, _, tb_con2 = _assert_prop(core, subj, pred, +1, source_frame="hearsay_or_draft",
                                     speech_act=ACT_REVISE, speaker_id=0, turn_id=5, silent=False)
        assert tb_con2.epistemic_state == STATE_CONTRADICTORY
        assert core.ltm.belief_state(eid, elid)[0] == -1

        # Direct LTM also resists direct contradiction from user without hearsay status
        _, _, tb_dir = _assert_prop(core, subj, pred, +1, source_frame="direct", speaker_id=0, turn_id=6, silent=False)
        assert tb_dir.epistemic_state == STATE_CONTRADICTORY
        assert core.ltm.belief_state(eid, elid)[0] == -1

    # 3. Hearsay in episodic never gets promoted by consolidate_episodic
    core_ep = ProtoMindCore()
    eid, elid, _ = _assert_prop(core_ep, "rumor_creature", "fly at midnight", +1, source_frame="hearsay_or_draft",
                                layer=LAYER_EPISODIC, speaker_id=0, turn_id=2, silent=False)
    _assert_prop(core_ep, "rumor_creature", "fly at midnight", +1, source_frame="hearsay_or_draft",
                 layer=LAYER_EPISODIC, speaker_id=0, turn_id=3, silent=False)
    res = core_ep.consolidate_memory(min_confirmations=2)
    assert res["promoted_knowledge"] == 0 and res["promoted_personality"] == 0


def test_transitive_reduction_and_morph_depth_zero() -> None:
    core = ProtoMindCore()
    core.morph_suffixes = frozenset({"", "s"})
    _assert_isa(core, "ash glimvar", "glimvar", +1)
    _assert_prop(core, "glimvar", "bloom in morning sunlight", +1)
    _assert_prop(core, "ash glimvars", "bloom in morning sunlight", -1)
    core.refresh_morph_hypotheses()

    # Specimen has direct shortcut edge to parent ("glimvar") AND edge to subtype ("ash glimvar")
    _assert_isa(core, "Specimen X", "glimvar", +1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    _assert_isa(core, "Specimen X", "ash glimvar", +1, layer=LAYER_EPISODIC, silent=False, turn_id=3)
    # Transitive reduction skips Specimen X -> glimvar (depth 1) when reachable via ash glimvar -> glimvar;
    # REL_MORPH (ash glimvar <-> ash glimvars) has depth +0, so ash glimvars sits at depth 1 < glimvar depth 2.
    eid_x = core.registry.get_or_create_concept("Specimen X")
    depths = {core.registry.concept_name(cid): (d, [l.element_id for l in ch])
              for cid, d, ch in core.ltm._ancestor_walk(eid_x, core.registry, 3)}
    assert depths["ash glimvar"][0] == 1
    assert depths["ash glimvars"][0] == 1
    assert REL_MORPH in depths["ash glimvars"][1]
    assert depths["glimvar"][0] == 2

    tb = _ask_yn(core, "Specimen X", "bloom in morning sunlight", turn_id=4)
    assert tb.epistemic_state == STATE_DERIVED
    assert tb.polarity == -1


def test_explicit_uncertain_subtype_vs_generic_default() -> None:
    for parent, sub, inst, species_doc, prop_txt in (
        ("bird", "penguin", "Pochi", "sparrow", "fly"),
        ("タミヴァ", "コオリタミヴァ", "個体X", "ハナタミヴァ", "夕暮れに広い葉を丸める"),
    ):
        core = _gated_core()
        _assert_isa(core, sub, parent, +1)
        _assert_prop(core, parent, prop_txt, +1)
        _assert_prop(core, sub, prop_txt, -1)

        # Document-ingested taxonomy species (doc_id != "chat") inherits parent default cleanly
        _assert_isa(core, species_doc, parent, +1, layer=LAYER_KNOWLEDGE, explicit_uncertain=False, silent=True, turn_id=0)
        tb_def = _ask_yn(core, species_doc, prop_txt, turn_id=1)
        assert tb_def.epistemic_state == STATE_DERIVED and tb_def.polarity == 1

        # Chat-introduced individual WITHOUT explicit_uncertain still raises subtype inquiry via chat_introduced_is_a_entities
        _assert_isa(core, inst + "_implicit", parent, +1, layer=LAYER_EPISODIC, explicit_uncertain=False, silent=False, turn_id=2)
        tb_imp = _ask_yn(core, inst + "_implicit", prop_txt, turn_id=3)
        assert tb_imp.epistemic_state == STATE_UNKNOWN
        assert tb_imp.unknown_kind == "unresolved_difference"
        assert tb_imp.inquiry_text == sub

        # Explicitly uncertain entity abstains and names subtype to clarify
        _assert_isa(core, inst, parent, +1, layer=LAYER_EPISODIC, explicit_uncertain=True, silent=False, turn_id=4)
        tb_amb = _ask_yn(core, inst, prop_txt, turn_id=5)
        assert tb_amb.epistemic_state == STATE_UNKNOWN
        assert tb_amb.unknown_kind == "unresolved_difference"
        assert tb_amb.inquiry_text == sub

        # Excluding the exception subtype (relation_state == -1) resolves to parent +1
        _assert_isa(core, inst, sub, -1, layer=LAYER_EPISODIC, explicit_uncertain=False, silent=False, turn_id=6)
        tb_reg = _ask_yn(core, inst, prop_txt, turn_id=7)
        assert tb_reg.epistemic_state == STATE_DERIVED and tb_reg.polarity == 1


def test_conditional_rules_and_claim_serialization_roundtrip() -> None:
    core = ProtoMindCore()
    _assert_prop(
        core, "tarnite", "turn translucent green", +1,
        cond_subj="tarnite", cond_txt="soaked in warm spring water", cond_excl=True,
    )
    # 1. Unobserved condition -> STATE_UNKNOWN(missing_condition, inquiry_text=...)
    tb_unk = _ask_yn(core, "tarnite", "turn translucent green", turn_id=2)
    assert tb_unk.epistemic_state == STATE_UNKNOWN
    assert tb_unk.unknown_kind == "missing_condition"
    assert tb_unk.inquiry_text == "soaked in warm spring water"
    assert tb_unk.unknown_kind_id() == 1

    # 2. Hypothesized condition inside Q -> derived +1 without mutating episode state
    tb_hyp = _ask_yn(core, "tarnite", "turn translucent green",
                     cond_subj="tarnite", cond_txt="soaked in warm spring water", turn_id=3)
    assert tb_hyp.epistemic_state == STATE_DERIVED and tb_hyp.polarity == 1
    assert tb_hyp.rule_id == "conditional_satisfied"

    # 3. Episode condition FALSE + condition_exclusive=True -> derived -1
    obs_false = Proposition(
        speech_act=ACT_ASSERT, polarity=-1, turn_id=4, doc_id="chat",
        raw_text="not soaked in warm spring water",
        condition_subject="tarnite", condition_text="soaked in warm spring water",
        is_condition_obs=True,
    )
    core.step(obs_false)
    tb_false = _ask_yn(core, "tarnite", "turn translucent green", turn_id=5)
    assert tb_false.epistemic_state == STATE_DERIVED and tb_false.polarity == -1
    assert tb_false.rule_id == "exclusive_condition_falsified"

    # 4. Episode condition FALSE + condition_exclusive=False -> missing_property (do not re-ask)
    _assert_prop(
        core, "glimvar", "fold petals", +1,
        cond_subj="night frost", cond_txt="night frost lingers", cond_excl=False,
    )
    core.step(Proposition(
        speech_act=ACT_ASSERT, polarity=-1, turn_id=6, doc_id="chat",
        raw_text="no night frost", condition_subject="night frost",
        condition_text="night frost lingers", is_condition_obs=True,
    ))
    tb_nonexcl = _ask_yn(core, "glimvar", "fold petals", turn_id=7)
    assert tb_nonexcl.epistemic_state == STATE_UNKNOWN and tb_nonexcl.unknown_kind == "missing_property"

    # 5. reset_conversation clears episode_conditions and explicit_uncertain_entities
    core.ltm.explicit_uncertain_entities.add(0)
    core.reset_conversation()
    assert core.ltm.episode_conditions == []
    assert core.ltm.explicit_uncertain_entities == set()

    # 6. Serialization round-trip preserves conditional and source_frame fields
    raw = core.ltm.to_dict()
    ltm2 = LongTermMemory.from_dict(raw)
    recs = [c for lst in ltm2.claims.values() for c in lst if c.condition_text]
    assert len(recs) == 2 and any(r.condition_exclusive for r in recs)


def test_floor_settling_and_guardrails() -> None:
    probs = torch.tensor([
        [0.57, 0.05, 0.04, 0.11, 0.23],  # below 0.66 floor -> unrelated
        [0.72, 0.05, 0.03, 0.10, 0.10],  # above floor -> same
    ])
    floored = floor_settling(probs, 0.66)
    assert [r for r, _ in floored] == [MATCH_UNRELATED, MATCH_SAME]
    assert abs(floored[0][1] - 0.11) < 1e-6

    ua_txt = (ROOT / "models" / "unified_agent.py").read_text(encoding="utf-8")
    pc_txt = (ROOT / "models" / "protomind_core.py").read_text(encoding="utf-8")
    assert ua_txt.count("isascii()") <= 40
    assert pc_txt.count("isascii()") <= 5
    assert sum(1 for l in ua_txt.splitlines() if not l.isascii()) <= 38
    assert sum(1 for l in pc_txt.splitlines() if not l.isascii()) <= 30


def test_silent_reading_subtype_isolation_and_condition_recency_bilingual() -> None:
    class _StubMatcher:
        def relate_many(self, atoms, clause):
            out = []
            for subj, pred in atoms:
                if subj in ("glimvars", "グリムヴァー") and ("not" in clause or "ません" in clause):
                    out.append((MATCH_NEGATED, 0.99))
                elif pred in ("morning frost lingers", "朝霜が残る"):
                    if "clear" in clause or "やんだ" in clause:
                        out.append((MATCH_NEGATED, 0.85))
                    elif "frost" in clause or "霜" in clause:
                        out.append((MATCH_SAME, 0.98))
                    else:
                        out.append((MATCH_UNRELATED, 0.90))
                else:
                    out.append((MATCH_UNRELATED, 0.90))
            return out

    # 1. Subtype exception -1 must NOT be blocked by parent's claim during silent=True reading
    for parent, sub, pred, neg_clause in (
        ("glimvars", "ash glimvars", "bloom in morning sunlight", "ash glimvars do not bloom in morning sunlight"),
        ("グリムヴァー", "ハイグリムヴァー", "朝の日差しの中だけで咲く", "ハイグリムヴァーは朝の日差しの中だけでは咲きません"),
    ):
        core = ProtoMindCore()
        core.knowledge.atomic_matcher = _StubMatcher()
        _assert_prop(core, parent, pred, +1, silent=True)
        _assert_isa(core, sub, parent, +1, silent=True)
        eid_sub = core.registry.get_or_create_concept(sub)
        el_id = core.registry.get_or_create_element(pred)
        core.knowledge.process(
            Proposition(ACT_ASSERT, entity_id=eid_sub, element_id=el_id, polarity=-1,
                        raw_text=neg_clause, surface_element=pred, doc_id="doc", memory_layer=LAYER_KNOWLEDGE),
            core.desk, core.ltm, silent=True, registry=core.registry,
        )
        assert core.ltm.belief_state(eid_sub, el_id)[0] == -1

    # 2. Newer condition observation overrides older higher-confidence observation (no space concat)
    for cs, ct, old_obs, new_obs in (
        ("frost", "morning frost lingers", "frost lingers heavily", "air turns clear without frost"),
        ("霜", "朝霜が残る", "朝霜が残っている", "霜がやんだ"),
    ):
        core_c = ProtoMindCore()
        core_c.knowledge.atomic_matcher = _StubMatcher()
        pol, _ = core_c.knowledge._eval_condition_state(cs, ct, [(cs, old_obs, 1), (cs, new_obs, 1)])
        assert pol == -1


def test_h1_h6_c3_h14_core_invariants_bilingual() -> None:
    class _HMatcher:
        def relate_many(self, atoms, clause):
            out = []
            for subj, pred in atoms:
                if pred == "morning frost" or pred == "朝霜":
                    if "no frost" in clause or "霜なし" in clause:
                        out.append((MATCH_NEGATED, 0.92))
                    elif "frost" in clause or "霜" in clause:
                        out.append((MATCH_SAME, 0.94))
                    else:
                        out.append((MATCH_UNRELATED, 0.90))
                elif pred in ("fold petals", "花びらを閉じる"):
                    if "keep petals open" in clause or "開いたまま" in clause:
                        out.append((MATCH_NEGATED, 0.91))
                    elif "bloom red" in clause or "赤く咲く" in clause:
                        out.append((MATCH_EXCLUSIVE, 0.88))
                    elif "fold petals" in clause or "花びらを閉じる" in clause:
                        out.append((MATCH_SAME, 0.93))
                    else:
                        out.append((MATCH_UNRELATED, 0.91))
                elif pred in ("rumor pred", "噂の性質") and ("fact" in clause or "事実" in clause):
                    out.append((MATCH_SAME, 0.95))
                elif pred in ("direct pred", "直接の性質") and ("fact" in clause or "事実" in clause):
                    out.append((MATCH_SAME, 0.80))
                elif pred in ("water is warm", "水が温かい") and ("warm" in clause or "温かい" in clause):
                    out.append((MATCH_SAME, 0.92))
                elif pred in ("swim", "泳ぐ") and ("swim" in clause or "泳ぐ" in clause):
                    out.append((MATCH_SAME, 0.90))
                else:
                    out.append((MATCH_UNRELATED, 0.90))
            return out

    # H1 + H2: satisfied condition keeps matched polarity (-1 on opposite query), EXCLUSIVE match on false
    # exclusive condition stays UNKNOWN(missing_property), and hypothetical question condition beats episode
    for subj, pred, q_opp, q_excl, cs, ct, obs_f, obs_t in (
        ("glimvar", "fold petals", "keep petals open", "bloom red", "frost", "morning frost", "no frost", "frost present"),
        ("グリムヴァー", "花びらを閉じる", "開いたまま", "赤く咲く", "霜", "朝霜", "霜なし", "霜がある"),
    ):
        core = ProtoMindCore()
        core.knowledge.atomic_matcher = _HMatcher()
        _assert_prop(core, subj, pred, +1, cond_subj=cs, cond_txt=ct, cond_excl=True)
        core.step(Proposition(ACT_ASSERT, polarity=1, turn_id=1, raw_text=obs_t, condition_subject=cs, condition_text=obs_t, is_condition_obs=True))
        tb_opp = _ask_yn(core, subj, q_opp, turn_id=2)
        assert tb_opp.epistemic_state == STATE_DERIVED and tb_opp.polarity == -1  # H1
        assert tb_opp.surface_element == q_opp and tb_opp.evidence_polarity == 1  # C3
        # Falsify condition -> exclusive alternative stays UNKNOWN, not +1!
        core.step(Proposition(ACT_ASSERT, polarity=1, turn_id=3, raw_text=obs_f, condition_subject=cs, condition_text=obs_f, is_condition_obs=True))
        tb_ex = _ask_yn(core, subj, q_excl, turn_id=4)
        assert tb_ex.epistemic_state == STATE_UNKNOWN and tb_ex.unknown_kind == "missing_property"  # H1
        # H2: hypothetical question condition overrides episode obs_f
        tb_hyp = core.step(Proposition(
            ACT_ASK_YN, entity_id=core.registry.get_or_create_concept(subj),
            element_id=core.registry.get_or_create_element(pred),
            polarity=0, turn_id=5, raw_text=f"{subj} {pred}", surface_element=pred,
            condition_subject=cs, condition_text=obs_t,
        ))
        assert tb_hyp.epistemic_state == STATE_DERIVED and tb_hyp.polarity == 1 and tb_hyp.rule_id == "conditional_satisfied"
        # H14: unrelated query tracks candidate_atom_count & min_unrelated_prob
        tb_u = _ask_yn(core, subj, "unrelated xyz", turn_id=6)
        assert tb_u.epistemic_state == STATE_UNKNOWN and tb_u.candidate_atom_count >= 1 and abs(tb_u.min_unrelated_prob - 0.91) < 1e-5

    # H3: morph + is_a chain in _is_redundant_parent
    core3 = ProtoMindCore()
    core3.morph_suffixes = frozenset({"", "s"})
    _assert_isa(core3, "ash glimvars", "glimvars", +1)
    _assert_prop(core3, "glimvar", "bloom", +1)
    _assert_prop(core3, "ash glimvar", "dummy", +1)
    core3.refresh_morph_hypotheses()
    _assert_isa(core3, "SpecY", "glimvar", +1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    _assert_isa(core3, "SpecY", "ash glimvar", +1, layer=LAYER_EPISODIC, silent=False, turn_id=3)
    d3 = {core3.registry.concept_name(c): d for c, d, _ in core3.ltm._ancestor_walk(core3.registry.get_or_create_concept("SpecY"), core3.registry, 4)}
    assert d3["ash glimvar"] == 1 and d3["glimvar"] == 2

    # H4 + H5: direct beats higher-prob hearsay; hearsay-only stays KNOWN with a strictly discounted conf (trained monotonic discount)
    for subj, p_h, p_d, q_tok in (
        ("glint", "rumor pred", "direct pred", "fact query"),
        ("グリント", "噂の性質", "直接の性質", "事実の問い"),
    ):
        c_h5 = ProtoMindCore()
        c_h5.knowledge.atomic_matcher = _HMatcher()
        _assert_prop(c_h5, subj, p_h, +1, source_frame="hearsay_or_draft")
        tb_only = _ask_yn(c_h5, subj, q_tok, turn_id=1)
        assert tb_only.epistemic_state == STATE_KNOWN and tb_only.evidence_source_frame == "hearsay_or_draft"
        assert 0.0 < tb_only.confidence < 0.95
        _assert_prop(c_h5, subj, p_d, -1, source_frame="direct")
        tb_both = _ask_yn(c_h5, subj, q_tok, turn_id=2)
        assert tb_both.polarity == -1 and tb_both.evidence_source_frame == "direct"

    # H6: unconditional (-1) and conditional (+1) coexist during reading & querying
    for subj, pr, cs, ct, obs in (
        ("finling", "swim", "water", "water is warm", "warm water"),
        ("ヒレウオ", "泳ぐ", "水", "水が温かい", "温かい水"),
    ):
        c_h6 = ProtoMindCore()
        c_h6.knowledge.atomic_matcher = _HMatcher()
        _assert_prop(c_h6, subj, pr, -1)
        _assert_prop(c_h6, subj, pr, +1, cond_subj=cs, cond_txt=ct)
        eid = c_h6.registry.get_or_create_concept(subj)
        elid = c_h6.registry.get_or_create_element(pr)
        assert len(c_h6.ltm.active_claims(eid, elid)) == 2
        tb_def = _ask_yn(c_h6, subj, pr, turn_id=1)
        assert tb_def.polarity == -1
        c_h6.step(Proposition(ACT_ASSERT, polarity=1, turn_id=2, raw_text=obs, condition_subject=cs, condition_text=obs, is_condition_obs=True))
        tb_cond = _ask_yn(c_h6, subj, pr, turn_id=3)
        assert tb_cond.epistemic_state == STATE_DERIVED and tb_cond.polarity == 1


def test_v4_format_roundtrip_and_unified_turn_wiring() -> None:
    from models.branching_units import GrowingUnitTree
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.protomind_core import ACT_SOCIAL, STATE_SOCIAL
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats

    facts_v4 = [
        {"act": "A", "subject": "glimvar", "relation": "is_a", "object": "shrub", "polarity": 1, "explicit_uncertain": True},
        {"act": "A", "subject": "glimvar", "relation": "property", "object": "fold petals", "polarity": 1,
         "condition_subject": "frost", "condition_text": "morning frost", "condition_exclusive": True},
        {"act": "R", "subject": "glimvar", "relation": "property", "object": "poison goats", "polarity": -1, "source_frame": "correction"},
        {"act": "C", "subject": "frost", "relation": "none", "object": "morning frost", "polarity": -1},
        {"act": "Q", "subject": "グリムヴァー", "relation": "is_a", "object": "低木", "polarity": 0},
        {"act": "W", "subject": "glimvar", "relation": "none", "object": "", "polarity": 0},
    ]
    txt_v4 = linearize_v4(facts_v4)
    parsed = parse_lines(txt_v4)
    assert len(parsed) == len(facts_v4)
    assert linearize_v4(parsed) == txt_v4
    # Legacy 4-column still parses identically to legacy dict schema
    legacy = parse_lines("glimvar | : | bloom | +")
    assert legacy == [{"subject": "glimvar", "relation": "property", "object": "bloom", "polarity": 1}]

    # Minimal UnifiedProtoMindChat to verify _extract_turn_props_with_mode (H7/H9/H11) and _should_use_speech_realizer (C2/L1)
    chars = sorted({c for c in "abcdefghijklmnopqrstuvwxyz ?."}) + [TURN_A, TURN_B, DOC_SEP, "\n"]
    vocab = CharVocab(chars)
    lm = ProtoMindLM(n_vocab=len(vocab), d_model=32, n_heads=2, n_layers=1, ctx=64, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)
    proj = WorkspaceProjector(d_model=32)
    agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))

    seen_prevs = []

    class _StubV4Ext:
        version = 4

        def extract(self, sent, prev=""):
            seen_prevs.append((prev, sent))
            if "cat" in sent:
                return [{"act": "A", "subject": "Pochi", "relation": "is_a", "object": "cat", "polarity": 1,
                         "source_frame": "direct", "explicit_uncertain": False, "condition_exclusive": False,
                         "condition_subject": "", "condition_text": "", "is_condition_obs": False}]
            if "What" in sent:
                return [{"act": "W", "subject": "Pochi", "relation": "none", "object": "", "polarity": 0,
                         "source_frame": "direct", "explicit_uncertain": False, "condition_exclusive": False,
                         "condition_subject": "", "condition_text": "", "is_condition_obs": False}]
            return []

    agent.reading_extractor = _StubV4Ext()
    fallback_sents: list[str] = []
    orig_ext_fn = agent.extractor.extract_propositions

    def _wrapped_ext(text, **kw):
        fallback_sents.append(text)
        res = orig_ext_fn(text, **kw)
        if "What" in text and not any(r.speech_act == ACT_ASK_WH for r in res):
            return [Proposition(ACT_ASK_WH, entity_id=agent.core.registry.get_or_create_concept("Pochi"), raw_text=text)]
        return res

    agent.extractor.extract_propositions = _wrapped_ext
    agent.history_turns = [(0, "Earlier note."), (1, "Model reply should never be prev."), (0, "Pochi is a cat. What does Pochi eat?")]
    props = agent._extract_turn_props_with_mode("Pochi is a cat. What does Pochi eat?", speaker_id=0, turn_id=5, doc_id="chat")
    assert seen_prevs[0][0] == "Earlier note." and seen_prevs[1][0] == "Pochi is a cat."  # H9
    assert fallback_sents == ["What does Pochi eat?"] and agent._v4_fallback_sents == 1
    assert any(p.element_id == REL_IS_A for p in props) and any(p.speech_act == ACT_ASK_WH for p in props)  # H7
    assert all(p.utterance_id == 5 for p in props)  # H11

    agent.speech_realizer = object()
    unk_cat = agent.core.registry.get_or_create_concept("cats")
    known_ent = agent.core.registry.get_or_create_concept("Pochi")
    agent.core.ltm.entity_elements[known_ent].add(REL_IS_A)
    # Updated per Reviewer C3: UNKNOWN+ASK_YN triggers even without LTM; STATE_ACCEPT stays on base LM
    assert agent._should_use_speech_realizer(ThoughtBox(ACT_ASK_YN, STATE_UNKNOWN, 0, entity_id=unk_cat, unknown_kind="missing_property"))
    assert agent._should_use_speech_realizer(ThoughtBox(ACT_ASK_YN, STATE_UNKNOWN, 0, entity_id=known_ent, unknown_kind="missing_property"))
    assert not agent._should_use_speech_realizer(ThoughtBox(ACT_ASSERT, STATE_ACCEPT, 0, entity_id=known_ent))
    assert not agent._should_use_speech_realizer(ThoughtBox(ACT_SOCIAL, STATE_SOCIAL, 0))


def test_v4_twopass_no_opener_fallback_and_correction_promotion() -> None:
    from models.branching_units import GrowingUnitTree
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats

    chars = sorted({c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .?!"}) + [TURN_A, TURN_B, DOC_SEP, "\n"]
    vocab = CharVocab(chars)
    lm = ProtoMindLM(n_vocab=len(vocab), d_model=32, n_heads=2, n_layers=1, ctx=64, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)
    proj = WorkspaceProjector(d_model=32)
    agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))

    class _StubOpenerV4Ext:
        version = 4

        def extract(self, sent, prev=""):
            if "mistaken" in sent:
                # act="A" with source_frame="correction" must still promote to ACT_REVISE
                return [{"act": "A", "subject": "glimvar", "relation": "property", "object": "poison goats",
                         "polarity": -1, "source_frame": "correction", "explicit_uncertain": False,
                         "condition_exclusive": False, "condition_subject": "", "condition_text": "", "is_condition_obs": False}]
            return []

    agent.reading_extractor = _StubOpenerV4Ext()
    fallback_calls: list[str] = []
    orig_ext = agent.extractor.extract_propositions

    def _rec_ext(text, **kw):
        fallback_calls.append(text)
        return orig_ext(text, **kw)

    agent.extractor.extract_propositions = _rec_ext
    props = agent._extract_turn_props_with_mode(
        "Correction. That note was mistaken and glimvar does not poison goats.",
        speaker_id=0,
        turn_id=7,
        doc_id="chat",
    )
    assert fallback_calls == []
    assert len(props) == 1
    assert props[0].speech_act == ACT_REVISE
    assert props[0].source_frame == "correction"
    assert props[0].polarity == -1

    # Step 3A: no punctuation-triggered re-reading. A sentence the v4 reader reads as content-free stays so,
    # whatever its final character is.
    fallback_calls.clear()
    _ = agent._extract_turn_props_with_mode(
        "That note was mistaken and glimvar does not poison goats. With that known, does glimvar bloom?",
        speaker_id=0,
        turn_id=8,
        doc_id="chat",
    )
    assert fallback_calls == []


def test_unresolved_exception_morph_parent_and_paraphrased_matcher() -> None:
    seen_sub_clauses: list[str] = []

    class _SubjectAlignedSubMatcher:
        def relate_many(self, atoms, clause):
            out = []
            for subj, pred in atoms:
                if subj == "ash glimvars" and "morning sunlight" in pred and "sunlight" in clause:
                    seen_sub_clauses.append(clause)
                    out.append((MATCH_SAME if clause.startswith(subj + " ") else MATCH_UNRELATED, 0.95))
                elif subj in ("glimvars", "specimen a") and "morning sunlight" in pred and "sunlight" in clause:
                    out.append((MATCH_SAME, 0.95))
                else:
                    out.append((MATCH_UNRELATED, 0.90))
            return out

    core = _gated_core()
    core.morph_suffixes = frozenset({"", "s"})
    core.knowledge.atomic_matcher = _SubjectAlignedSubMatcher()
    _assert_prop(core, "glimvars", "bloom only in morning sunlight", +1, silent=True)
    _assert_isa(core, "ash glimvars", "glimvar", +1, silent=True)
    _assert_prop(core, "ash glimvars", "bloom in morning sunlight", -1, silent=True)
    _assert_isa(core, "specimen a", "glimvar", +1, explicit_uncertain=True)
    core.refresh_morph_hypotheses()

    tb_amb = _ask_yn(core, "specimen a", "bloom in sunlight", turn_id=5)
    assert tb_amb.epistemic_state == STATE_UNKNOWN
    assert tb_amb.unknown_kind == "unresolved_difference"
    assert tb_amb.inquiry_text == "ash glimvars"
    assert any(c.startswith("ash glimvars ") for c in seen_sub_clauses)


def test_split_quotes_and_save_load_reading_v4_roundtrip(tmp_path: Path) -> None:
    from models.atomic_matcher import LoRAAdapter
    from models.branching_units import GrowingUnitTree
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.reading_extractor import ReadingExtractor
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, _split_sentences_keep_punct

    # M4: closing quotes / terminators stay attached to preceding sentence
    assert _split_sentences_keep_punct(
        "An earlier draft said 'Ash glimvars bloom.' Hold that note."
    ) == ["An earlier draft said 'Ash glimvars bloom.'", "Hold that note."]
    assert _split_sentences_keep_punct("「これは。」次の文。本当に？！はい。") == ["「これは。」", "次の文。", "本当に？！", "はい。"]

    # H5: save() + load() preserves reading_extractor.version == 4
    chars = sorted({c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .?!"}) + [TURN_A, TURN_B, DOC_SEP, "\n"]
    vocab = CharVocab(chars)
    lm = ProtoMindLM(n_vocab=len(vocab), d_model=32, n_heads=2, n_layers=2, ctx=64, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)
    proj = WorkspaceProjector(d_model=32)
    agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))
    ad = LoRAAdapter(lm, [0, 1], r=4, alpha=8.0, dropout=0.0)
    agent.reading_extractor = ReadingExtractor(lm, vocab, ad, torch.device("cpu"), version=4)

    save_dir = tmp_path / "ckpt_v4"
    agent.save(save_dir)
    reloaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert reloaded.reading_extractor is not None
    assert reloaded.reading_extractor.version == 4
    assert reloaded.reading_extractor.inp.max_out == 288


def test_refresh_morph_hypotheses_relation_targets_and_negative_isa() -> None:
    # 1. EN: negative is_a target ("ash glimvar") links to plural ("ash glimvars") via TENTATIVE_MORPH and resolves exclusion
    core_en = _gated_core()
    core_en.morph_suffixes = frozenset({"", "s"})
    _assert_isa(core_en, "ash glimvars", "glimvar", +1, silent=True)
    _assert_prop(core_en, "glimvars", "bloom only in morning sunlight", +1, silent=True)
    _assert_prop(core_en, "ash glimvars", "bloom only in morning sunlight", -1, silent=True)
    _assert_isa(core_en, "Specimen B", "glimvar", +1, layer=LAYER_EPISODIC, explicit_uncertain=True, silent=False, turn_id=2)
    core_en.refresh_morph_hypotheses()

    tb_amb = _ask_yn(core_en, "Specimen B", "bloom only in morning sunlight", turn_id=3)
    assert tb_amb.epistemic_state == STATE_UNKNOWN and tb_amb.unknown_kind == "unresolved_difference"

    # Negative is_a on singular "ash glimvar" (which has no own property claims) must enter morph hypotheses
    _assert_isa(core_en, "Specimen B", "ash glimvar", -1, layer=LAYER_EPISODIC, explicit_uncertain=False, silent=False, turn_id=4)
    tb_res = _ask_yn(core_en, "Specimen B", "bloom only in morning sunlight", turn_id=5)
    assert tb_res.epistemic_state == STATE_DERIVED and tb_res.polarity == 1

    # 2. JA: subtype exclusion ("ハイグリムヴァー") resolves parent inheritance cleanly
    core_ja = _gated_core()
    core_ja.morph_suffixes = frozenset({"", "ら"})
    _assert_isa(core_ja, "ハイグリムヴァー", "グリムヴァー", +1, silent=True)
    _assert_prop(core_ja, "グリムヴァー", "朝の日差しの中で咲く", +1, silent=True)
    _assert_prop(core_ja, "ハイグリムヴァー", "朝の日差しの中で咲く", -1, silent=True)
    _assert_isa(core_ja, "個体B", "グリムヴァー", +1, layer=LAYER_EPISODIC, explicit_uncertain=True, silent=False, turn_id=2)
    assert _ask_yn(core_ja, "個体B", "朝の日差しの中で咲く", turn_id=3).unknown_kind == "unresolved_difference"
    _assert_isa(core_ja, "個体B", "ハイグリムヴァー", -1, layer=LAYER_EPISODIC, explicit_uncertain=False, silent=False, turn_id=4)
    tb_ja_res = _ask_yn(core_ja, "個体B", "朝の日差しの中で咲く", turn_id=5)
    assert tb_ja_res.epistemic_state == STATE_DERIVED and tb_ja_res.polarity == 1

    # 3. Superseded negative is_a target must NOT be added to cids / morph hypotheses
    core_sup = _gated_core()
    core_sup.morph_suffixes = frozenset({"", "s"})
    _assert_prop(core_sup, "glimvars", "glow", +1, silent=True)
    _assert_isa(core_sup, "specimen_sup", "glimvar", -1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    eid_sub = core_sup.registry.get_or_create_concept("specimen_sup")
    eid_bex = core_sup.registry.get_or_create_concept("glimvar")
    for rec in core_sup.ltm.relations[(eid_sub, REL_IS_A)]:
        rec.superseded = True
    core_sup.refresh_morph_hypotheses()
    eid_bexs = core_sup.registry.get_or_create_concept("glimvars")
    pk_sup = (min(eid_bex, eid_bexs), max(eid_bex, eid_bexs))
    assert pk_sup not in core_sup.ltm.tentative_identity_pairs

    # 4. Explicit negative is_a between two morph-similar concepts rejects TENTATIVE_MORPH as DIFFERENT
    core_rej = _gated_core()
    core_rej.morph_suffixes = frozenset({"", "s"})
    _assert_prop(core_rej, "vernel", "float", +1, silent=True)
    _assert_prop(core_rej, "vernels", "shine", +1, silent=True)
    _assert_isa(core_rej, "vernel", "vernels", -1, silent=True, turn_id=2)
    core_rej.refresh_morph_hypotheses()
    id_v1 = core_rej.registry.get_or_create_concept("vernel")
    id_v2 = core_rej.registry.get_or_create_concept("vernels")
    pk_rej = (min(id_v1, id_v2), max(id_v1, id_v2))
    assert core_rej.ltm.tentative_identity_pairs.get(pk_rej) == "DIFFERENT"
    assert any(item.get("reason") == "explicit_is_a" and item.get("status") == "DIFFERENT" for item in core_rej.ltm.morph_log)


def test_eval_condition_state_subject_awareness_bilingual() -> None:
    class _NaivePredOnlyMatcher:
        """Deliberately matches predicate substrings regardless of subject to test subject gating."""

        def relate_many(self, atoms, clause):
            out = []
            for subj, pred in atoms:
                if pred == "乾いている" and "乾いている" in clause and (not subj or subj in clause):
                    out.append((MATCH_SAME, 0.90))
                elif pred == "満ちる" and "満ちる" in clause and (not subj or subj in clause):
                    out.append((MATCH_SAME, 0.90))
                elif pred == "開いている" and "開いている" in clause and (not subj or subj in clause):
                    out.append((MATCH_SAME, 0.90))
                elif pred == "be dry" and "dry" in clause and (not subj or subj in clause):
                    out.append((MATCH_SAME, 0.90))
                elif pred == "夜霜が日の出後も残った" and ("夜霜" in clause and "日の出後も残る" in clause):
                    out.append((MATCH_SAME, 0.92))
                elif pred == "night frost lingers past sunrise" and ("night frost" in clause and "sunrise" in clause):
                    out.append((MATCH_SAME, 0.94))
                elif pred == "fair weather" and ("fair" in clause and (not subj or subj in clause)):
                    out.append((MATCH_SAME, 0.90))
                elif "stay frozen" in pred and "remain frozen" in clause:
                    out.append((MATCH_SAME, 0.91))
                elif "wet" in clause and subj == "air":
                    out.append((MATCH_NEGATED, 0.95))
                else:
                    out.append((MATCH_UNRELATED, 0.90))
            return out

    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _NaivePredOnlyMatcher()
    _assert_isa(core, "black frost", "frost", +1, silent=True)

    # 1. Negative JA & EN: different-subject observations must NOT satisfy condition (neither via exact nor matcher)
    for c_subj, c_pred, o_subj, o_pred in (
        ("空気", "乾いている", "土", "乾いている"),
        ("月", "満ちる", "コップ", "満ちる"),
        ("扉", "開いている", "窓", "開いている"),
        ("air", "be dry", "soil", "be dry"),
    ):
        pol, conf = core.knowledge._eval_condition_state(
            c_subj, c_pred, [(o_subj, o_pred, 1)], ltm=core.ltm, registry=core.registry,
        )
        assert pol == 0 and conf == 0.0

    # 2. Negative shadowing: newer unrelated observation does NOT shadow older matching observation
    pol_keep, conf_keep = core.knowledge._eval_condition_state(
        "air", "be dry",
        [("air", "be dry", 1), ("soil", "be wet", 1)],
        ltm=core.ltm, registry=core.registry,
    )
    assert pol_keep == 1 and conf_keep == 1.0

    # 3. Positive: same subject, is_a-linked subject, and subject-less claim condition
    pol_same, _ = core.knowledge._eval_condition_state(
        "night frost", "linger past sunrise",
        [("night frost", "linger past sunrise", 1)],
        ltm=core.ltm, registry=core.registry,
    )
    assert pol_same == 1

    pol_isa, _ = core.knowledge._eval_condition_state(
        "frost", "stay frozen",
        [("black frost", "remain frozen", 1)],
        ltm=core.ltm, registry=core.registry,
    )
    assert pol_isa == 1

    el_p = core.registry.get_or_create_element("bloom")
    eid_ent = core.registry.get_or_create_concept("bexlor")
    claim_sl = ClaimRecord(
        entity_id=eid_ent, element_id=el_p, polarity=1,
        condition_subject="", condition_text="夜霜が日の出後も残った",
    )
    core.ltm.episode_conditions = [("夜霜", "日の出後も残る", 1)]
    prop_q = Proposition(ACT_ASK_YN, entity_id=eid_ent, element_id=el_p, polarity=0)
    pol_sl, conf_sl = core.knowledge._eval_claim_condition(claim_sl, prop_q, core.ltm, core.registry)
    assert pol_sl == 1 and conf_sl >= 0.90


def test_atomic_select_aligns_inherited_ancestor_subject_bilingual():
    """Inherited depth > 0 prefix alignment works across scripts/lengths with zero boundary bugs."""

    class _RecorderMatcher:
        min_confidence = 0.66

        def __init__(self) -> None:
            self.calls: list[tuple[list[tuple[str, str]], str]] = []

        def relate_many_probs(self, pairs, clause):
            self.calls.append((list(pairs), clause))
            out = []
            for subj, pred in pairs:
                if subj == "Tag Q" and "nest" in clause and ("cliff" in pred):
                    out.append([0.90, 0.02, 0.02, 0.04, 0.02])  # SAME
                elif subj == "標本T" and "岸辺の苔を運ぶ" in clause and ("苔" in pred):
                    out.append([0.88, 0.03, 0.02, 0.05, 0.02])  # SAME
                else:
                    out.append([0.10, 0.02, 0.02, 0.84, 0.02])  # UNR
            return out

    # 1. EN: Tag Q -> Lesser Kestrelin (depth=1, pol=-1) beats Kestrelin (depth=2, pol=+1)
    core_en = ProtoMindCore()
    matcher_en = _RecorderMatcher()
    core_en.knowledge.atomic_matcher = matcher_en
    _assert_prop(core_en, "Kestrelin", "roost on sea cliffs", +1)
    _assert_isa(core_en, "Lesser Kestrelin", "Kestrelin", +1, silent=True)
    _assert_prop(core_en, "Lesser Kestrelin", "build cliff nests", -1)
    _assert_isa(core_en, "Tag Q", "Lesser Kestrelin", +1, silent=True)
    _assert_isa(core_en, "Tag Q", "Kestrelin", +1, silent=True)

    eid_q = core_en.registry.get_or_create_concept("Tag Q")
    el_q = core_en.registry.get_or_create_element("nest on cliffs")
    q_en = Proposition(
        ACT_ASK_YN,
        entity_id=eid_q,
        element_id=el_q,
        polarity=0,
        raw_text="Does Tag Q nest on cliffs?",
        context_text="tag q nest on cliffs",
        surface_element="nest on cliffs",
    )
    sel_en = core_en.knowledge._atomic_select(q_en, core_en.ltm, core_en.registry, include_inherited=True)
    assert sel_en is not None
    pol_en, atom_en, _, _ = sel_en
    assert pol_en == -1 and atom_en.depth == 1
    assert core_en.registry.concept_name(atom_en.claim.entity_id) == "Lesser Kestrelin"
    assert any(
        ("Tag Q", "build cliff nests") in p and cl == "tag q nest on cliffs"
        for p, cl in matcher_en.calls
    )

    # 2. JA: 標本T -> ヒメイワヒバリ (depth=1, pol=-1) beats イワヒバリ (depth=2, pol=+1)
    core_ja = ProtoMindCore()
    matcher_ja = _RecorderMatcher()
    core_ja.knowledge.atomic_matcher = matcher_ja
    _assert_prop(core_ja, "イワヒバリ", "岸辺の苔を運ぶ", +1)
    _assert_isa(core_ja, "ヒメイワヒバリ", "イワヒバリ", +1, silent=True)
    _assert_prop(core_ja, "ヒメイワヒバリ", "川岸の苔を集める", -1)
    _assert_isa(core_ja, "標本T", "ヒメイワヒバリ", +1, silent=True)
    _assert_isa(core_ja, "標本T", "イワヒバリ", +1, silent=True)

    eid_t = core_ja.registry.get_or_create_concept("標本T")
    el_ja = core_ja.registry.get_or_create_element("岸辺の苔を運ぶ")
    q_ja = Proposition(
        ACT_ASK_YN,
        entity_id=eid_t,
        element_id=el_ja,
        polarity=0,
        raw_text="標本Tは岸辺の苔を運びますか？",
        context_text="標本t 岸辺の苔を運ぶ",
        surface_element="岸辺の苔を運ぶ",
    )
    sel_ja = core_ja.knowledge._atomic_select(q_ja, core_ja.ltm, core_ja.registry, include_inherited=True)
    assert sel_ja is not None
    pol_ja, atom_ja, _, _ = sel_ja
    assert pol_ja == -1 and atom_ja.depth == 1
    assert core_ja.registry.concept_name(atom_ja.claim.entity_id) == "ヒメイワヒバリ"
    assert any(
        ("標本T", "川岸の苔を集める") in p and cl == "標本t 岸辺の苔を運ぶ"
        for p, cl in matcher_ja.calls
    )


def test_eval_condition_state_symmetric_owner_obs_bilingual() -> None:
    """Verify concept-graph condition subject compatibility without string-scan fallback."""
    from models.atomic_matcher import MATCH_SAME, MATCH_UNRELATED

    class _RecorderMatcher:
        def __init__(self, rel=MATCH_SAME, conf=0.92, min_conf=0.66):
            self.rel = rel
            self.conf = conf
            self.min_confidence = min_conf
            self.calls = []

        def relate_many_probs(self, pairs, clause):
            self.calls.append((list(pairs), clause))
            p = [0.0, 0.0, 0.0, 0.0]
            p[self.rel] = self.conf
            p[MATCH_UNRELATED if self.rel == MATCH_SAME else MATCH_SAME] = round(1.0 - self.conf, 4)
            return [list(p) for _ in pairs]

    # 1. Empty condition_subject JA & EN
    core_ja = ProtoMindCore()
    m_ja = _RecorderMatcher(MATCH_SAME, 0.94)
    core_ja.knowledge.atomic_matcher = m_ja
    _assert_isa(core_ja, "個体A", "ツキイシ", +1, silent=True)
    pol, conf = core_ja.knowledge._eval_condition_state(
        "", "温かい鉱泉に浸した", [("個体A", "温かい鉱泉に浸している", -1)],
        fallback_subj="ツキイシ", query_subj="個体A", ltm=core_ja.ltm, registry=core_ja.registry,
    )
    assert pol == -1 and conf >= 0.90
    assert m_ja.calls == [([("", "温かい鉱泉に浸した"), ("ツキイシ", "温かい鉱泉に浸した")], "個体A 温かい鉱泉に浸している")]

    core_en = ProtoMindCore()
    m_en = _RecorderMatcher(MATCH_SAME, 0.91)
    core_en.knowledge.atomic_matcher = m_en
    _assert_isa(core_en, "Specimen A", "copper rod", +1, silent=True)
    pol_e, conf_e = core_en.knowledge._eval_condition_state(
        "", "dipped in salt bath", [("Specimen A", "currently dipped in salt bath", +1)],
        fallback_subj="copper rod", query_subj="Specimen A", ltm=core_en.ltm, registry=core_en.registry,
    )
    assert pol_e == 1 and conf_e >= 0.90
    assert m_en.calls == [([("", "dipped in salt bath"), ("copper rod", "dipped in salt bath")], "Specimen A currently dipped in salt bath")]

    # 2. Pure concept-graph compatibility (`Specimen A` is_a `copper rod` satisfies explicit_cs=`copper rod`)
    m_graph = _RecorderMatcher(MATCH_SAME, 0.93)
    core_en.knowledge.atomic_matcher = m_graph
    pol_g, conf_g = core_en.knowledge._eval_condition_state(
        "copper rod", "dipped in salt bath", [("Specimen A", "dipped in salt bath", +1)],
        fallback_subj="copper rod", query_subj="Specimen A", ltm=core_en.ltm, registry=core_en.registry,
    )
    assert pol_g == 1 and conf_g >= 0.90

    # 3. Non-compatible explicit condition_subject (`salt bath` vs `Specimen A`) MUST NOT match via string scan
    m_nonstr = _RecorderMatcher(MATCH_SAME, 0.99)
    core_en.knowledge.atomic_matcher = m_nonstr
    pol_ns, conf_ns = core_en.knowledge._eval_condition_state(
        "salt bath", "dipped in salt bath", [("Specimen A", "currently dipped in salt bath", +1)],
        fallback_subj="copper rod", query_subj="Specimen A", ltm=core_en.ltm, registry=core_en.registry,
    )
    assert (pol_ns, conf_ns) == (0, 0.0) and m_nonstr.calls == []

    # 4. Negative EN unrelated entity (`granite` != `salt bath`) -> skipped
    core_unrel = ProtoMindCore()
    m_skip = _RecorderMatcher(MATCH_SAME, 0.99)
    core_unrel.knowledge.atomic_matcher = m_skip
    pol_ne, conf_ne = core_unrel.knowledge._eval_condition_state(
        "salt bath", "dipped in salt bath", [("granite", "dipped in salt bath", 1)],
        fallback_subj="copper rod", ltm=core_unrel.ltm, registry=core_unrel.registry,
    )
    assert (pol_ne, conf_ne) == (0, 0.0) and m_skip.calls == []

    # 5. Sibling isolation via concept graph (`Specimen A` != `Specimen B`)
    _assert_isa(core_en, "Specimen B", "copper rod", +1, silent=True)
    pol_sib, conf_sib = core_en.knowledge._eval_condition_state(
        "Specimen B", "dipped in salt bath", [("Specimen A", "currently dipped in salt bath", +1)],
        fallback_subj="copper rod", query_subj="Specimen B", ltm=core_en.ltm, registry=core_en.registry,
    )
    assert (pol_sib, conf_sib) == (0, 0.0)


def test_morph_partner_contradiction_and_pushback_2turn() -> None:
    """Verify A2: REL_MORPH alignment for ACT_ASSERT, LAYER_KNOWLEDGE-only rejection (P0-2), and subtype safety (P0-1)."""
    from models.atomic_matcher import MATCH_SAME, MATCH_UNRELATED

    class _PluralAwareMatcher:
        def __init__(self) -> None:
            self.min_confidence = 0.66
            self.calls: list[tuple[list[tuple[str, str]], str]] = []

        def relate_many_probs(self, pairs, clause):
            self.calls.append((list(pairs), clause))
            out = []
            for subj, pred in pairs:
                p = [0.0, 0.0, 0.0, 0.0]
                if subj == "thurnwell" and "warmth" in pred and clause.startswith("thurnwell") and "warmth" in clause:
                    p[MATCH_SAME] = 0.96
                elif subj == "glimvar" and "bloom" in pred and clause.startswith("glimvar") and "bloom" in clause:
                    p[MATCH_SAME] = 0.96
                else:
                    p[MATCH_UNRELATED] = 0.97
                    p[MATCH_SAME] = 0.03
                out.append(p)
            return out

    # 1. Plural stored in prose, singular contradicted + 2-turn pushback keeps TENTATIVE_MORPH alive
    core = ProtoMindCore()
    core.morph_suffixes = frozenset({"", "s"})
    matcher = _PluralAwareMatcher()
    core.knowledge.atomic_matcher = matcher
    _assert_prop(core, "thurnwells", "store warmth in woody cores", +1, layer=LAYER_KNOWLEDGE, silent=True)

    e_sing = core.registry.get_or_create_concept("thurnwell")
    el_w = core.registry.get_or_create_element("store warmth in woody core")
    p_contra = Proposition(
        ACT_ASSERT,
        entity_id=e_sing,
        element_id=el_w,
        polarity=-1,
        turn_id=1,
        utterance_id=1,
        raw_text="A thurnwell doesn't store warmth in woody core.",
        context_text="thurnwell store warmth in woody core",
        surface_element="store warmth in woody core",
        affirmed_context=True,
    )
    tb1 = core.step(p_contra)
    assert tb1.epistemic_state == STATE_CONTRADICTORY and tb1.polarity == 1
    assert any(("thurnwell", "store warmth in woody cores") in p and cl == "thurnwell store warmth in woody core" for p, cl in matcher.calls)

    # Follow-up pushback still detects contradiction against LAYER_KNOWLEDGE morph partner
    p_push = Proposition(
        ACT_ASSERT,
        entity_id=e_sing,
        element_id=el_w,
        polarity=-1,
        turn_id=2,
        utterance_id=2,
        source_frame="correction",
        raw_text="thurnwell still doesn't store warmth.",
        context_text="thurnwell store warmth in woody core",
        surface_element="store warmth in woody core",
        affirmed_context=True,
    )
    tb2 = core.step(p_push)
    assert tb2.epistemic_state == STATE_CONTRADICTORY

    # P0-2: even if an episodic opposing claim exists on singular `thurnwell` on the same element, morph bridge is NOT marked DIFFERENT
    el_other = core.registry.get_or_create_element("dark bark")
    _assert_prop(core, "thurnwell", "dark bark", +1, layer=LAYER_EPISODIC, silent=False, turn_id=3)
    e_pl = core.registry.get_or_create_concept("thurnwells")
    el_ep = core.registry.get_or_create_element("store warmth in woody cores")
    core.ltm.add_verified_claim(ClaimRecord(entity_id=e_sing, element_id=el_ep, polarity=-1, turn_id=3, doc_id="chat", memory_layer=LAYER_EPISODIC))
    rep = core.refresh_morph_hypotheses()
    pk = (min(e_sing, e_pl), max(e_sing, e_pl))
    assert rep["rejected"] == 0 and core.ltm.tentative_identity_pairs.get(pk) == "TENTATIVE_MORPH"

    # 2. P0-1 safety: subtype exception (`is_a` link) in ACT_ASSERT MUST NOT align to parent subject
    core_sub = ProtoMindCore()
    sub_matcher = _PluralAwareMatcher()
    core_sub.knowledge.atomic_matcher = sub_matcher
    _assert_isa(core_sub, "ash glimvar", "glimvar", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core_sub, "glimvar", "bloom in summer", +1, layer=LAYER_KNOWLEDGE, silent=True)
    e_sub = core_sub.registry.get_or_create_concept("ash glimvar")
    el_bl = core_sub.registry.get_or_create_element("bloom in summer")
    tb_exc = core_sub.step(
        Proposition(
            ACT_ASSERT,
            entity_id=e_sub,
            element_id=el_bl,
            polarity=-1,
            turn_id=1,
            utterance_id=1,
            raw_text="An ash glimvar does not bloom in summer.",
            context_text="ash glimvar bloom in summer",
            surface_element="bloom in summer",
            affirmed_context=True,
        )
    )
    assert tb_exc.epistemic_state == STATE_ACCEPT and tb_exc.polarity == -1
    assert sub_matcher.calls and all(cl == "ash glimvar bloom in summer" for _, cl in sub_matcher.calls)


def test_wh_none_element_returns_unknown_missing_property() -> None:
    """Verify A1 (P0-3): ACT_ASK_WH with element_id=None yields STATE_UNKNOWN(missing_property) safely."""
    core = ProtoMindCore()
    _assert_prop(core, "quelmist", "give off warmth", +1, layer=LAYER_KNOWLEDGE, silent=True)
    eid = core.registry.get_or_create_concept("quelmist")
    tb = core.step(Proposition(ACT_ASK_WH, entity_id=eid, element_id=None, polarity=0, turn_id=1, raw_text="What pitch?"))
    assert tb.speech_act == ACT_ASK_WH
    assert tb.epistemic_state == STATE_UNKNOWN
    assert tb.unknown_kind == "missing_property"


def test_hearsay_draft_vs_direct_knowledge_precedence() -> None:
    """Verify A3: direct knowledge beats hearsay_or_draft; falls back cleanly to hearsay on UNRELATED; cond_tier interaction."""
    from models.atomic_matcher import MATCH_SAME, MATCH_UNRELATED

    class _ConditionalMatcher:
        def __init__(self, match_direct: bool = True) -> None:
            self.min_confidence = 0.66
            self.match_direct = match_direct

        def relate_many_probs(self, pairs, clause):
            out = []
            for subj, pred in pairs:
                if self.match_direct and subj == "grey quelmist" and "lack" in pred and "warmth" in clause:
                    p = [0.0, 0.0, 0.0, 0.0]
                    p[MATCH_SAME] = 0.94
                    out.append(p)
                elif (not self.match_direct) and "draft" in pred and "warmth" in clause:
                    p = [0.0, 0.0, 0.0, 0.0]
                    p[MATCH_SAME] = 0.91
                    out.append(p)
                else:
                    p = [0.0, 0.0, 0.0, 0.0]
                    p[MATCH_UNRELATED] = 0.96
                    out.append(p)
            return out

    # (a) Grounded parent negative overrides direct hearsay positive quote
    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _ConditionalMatcher(match_direct=True)
    _assert_isa(core, "grey quelmist", "quelmist", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core, "quelmist", "lack steady warmth", +1, layer=LAYER_KNOWLEDGE, silent=True)
    e_grey = core.registry.get_or_create_concept("grey quelmist")
    el_w = core.registry.get_or_create_element("give off warmth")
    core.ltm.add_verified_claim(
        ClaimRecord(entity_id=e_grey, element_id=el_w, polarity=1, turn_id=1, doc_id="chat", source_frame="hearsay_or_draft", raw_text="draft: gives warmth")
    )
    tb = core.step(
        Proposition(ACT_ASK_YN, entity_id=e_grey, element_id=el_w, polarity=0, turn_id=2, utterance_id=2, raw_text="Does a grey quelmist give off warmth?", context_text="grey quelmist warmth")
    )
    assert tb.epistemic_state == STATE_DERIVED
    assert tb.evidence_source_frame == "direct"

    # (b) Matcher returns UNRELATED on verified atoms -> falls back to direct_lookup hearsay (P1-A3a)
    core.knowledge.atomic_matcher = _ConditionalMatcher(match_direct=False)
    tb_fb = core.step(
        Proposition(ACT_ASK_YN, entity_id=e_grey, element_id=el_w, polarity=0, turn_id=3, utterance_id=3, raw_text="Does a grey quelmist give off warmth?", context_text="grey quelmist warmth")
    )
    assert tb_fb.epistemic_state == STATE_KNOWN
    assert tb_fb.polarity == 1
    assert tb_fb.evidence_source_frame == "hearsay_or_draft"

    # (c) Unmet conditional direct claim (`cond_tier=-1`) outranks unconditional hearsay (`cond_tier=0`) and passes condition gate (P1-A3b)
    core_c = ProtoMindCore()
    class _CondDirectMatcher:
        min_confidence = 0.66
        def relate_many_probs(self, pairs, clause):
            p = [0.0, 0.0, 0.0, 0.0]
            p[MATCH_SAME] = 0.95
            return [list(p) for _ in pairs]
    core_c.knowledge.atomic_matcher = _CondDirectMatcher()
    _assert_prop(core_c, "quelmist", "glow red", +1, cond_subj="sun", cond_txt="blocked", cond_excl=True, silent=True)
    _assert_prop(core_c, "quelmist", "glow blue", +1, source_frame="hearsay_or_draft", layer=LAYER_EPISODIC, silent=False, turn_id=1)
    tb_cond = _ask_yn(core_c, "quelmist", "glow red", turn_id=2)
    assert tb_cond.epistemic_state == STATE_UNKNOWN
    assert tb_cond.unknown_kind == "missing_condition"


def test_chat_assertion_fallback_condition_observation() -> None:
    """Verify A4: earlier same-turn or prior-turn chat assertion resolves conditional rule when subject matches, excluding hearsay/same-sentence."""
    core = ProtoMindCore()
    _assert_prop(
        core,
        "ネルヴィカ",
        "葉状体の縁を赤く染める",
        +1,
        cond_subj="ネルヴィカ",
        cond_txt="半日以上日陰にある",
        cond_excl=True,
        silent=True,
    )
    e_nerv = core.registry.get_or_create_concept("ネルヴィカ")
    el_shade = core.registry.get_or_create_element("半日以上日陰にある")
    el_red = core.registry.get_or_create_element("葉状体の縁を赤く染める")

    # 1. Hearsay claim MUST be ignored as condition observation
    core.step(Proposition(ACT_ASSERT, entity_id=e_nerv, element_id=el_shade, polarity=-1, turn_id=1, utterance_id=1, sent_idx=0, source_frame="hearsay_or_draft"))
    tb_hs = core.step(Proposition(ACT_ASK_YN, entity_id=e_nerv, element_id=el_red, polarity=0, turn_id=1, utterance_id=1, sent_idx=1))
    assert tb_hs.epistemic_state == STATE_UNKNOWN and tb_hs.unknown_kind == "missing_condition"

    # 2. Same-sentence assertion MUST be ignored
    core.step(Proposition(ACT_ASSERT, entity_id=e_nerv, element_id=el_shade, polarity=-1, turn_id=2, utterance_id=2, sent_idx=0, source_frame="direct"))
    tb_same = core.step(Proposition(ACT_ASK_YN, entity_id=e_nerv, element_id=el_red, polarity=0, turn_id=2, utterance_id=2, sent_idx=0))
    assert tb_same.epistemic_state == STATE_UNKNOWN and tb_same.unknown_kind == "missing_condition"

    # 3. Regular direct assertion on sent_idx=0 satisfies condition check on sent_idx=1 in same turn (utterance_id=2)
    tb_ok = core.step(Proposition(ACT_ASK_YN, entity_id=e_nerv, element_id=el_red, polarity=0, turn_id=2, utterance_id=2, sent_idx=1))
    assert tb_ok.epistemic_state == STATE_DERIVED
    assert tb_ok.polarity == -1
    assert tb_ok.rule_id == "exclusive_condition_falsified"


def test_debugger_condition_subject_and_morph_provenance_regression() -> None:
    """Verify Debugger P0-1, P1-2, P1-3 bilingual regressions."""
    from models.atomic_matcher import MATCH_SAME, MATCH_UNRELATED

    # 1. P0-1: `the owner / is home` MUST NOT be satisfied by `cat / is home`
    core_p0 = ProtoMindCore()
    pol_p0, conf_p0 = core_p0.knowledge._eval_condition_state(
        "the owner", "is home", [("cat", "is home", 1)],
        fallback_subj="cat", query_subj="cat", ltm=core_p0.ltm, registry=core_p0.registry,
    )
    assert (pol_p0, conf_p0) == (0, 0.0)
    pol_ja_p0, conf_ja_p0 = core_p0.knowledge._eval_condition_state(
        "飼い主", "在宅している", [("猫", "在宅している", 1)],
        fallback_subj="猫", query_subj="猫", ltm=core_p0.ltm, registry=core_p0.registry,
    )
    assert (pol_ja_p0, conf_ja_p0) == (0, 0.0)

    # 2. P1-3: chat fallback with empty condition_subject MUST NOT use an unrelated entity ("dog" != "cat")
    class _AlwaysSameMatcher:
        min_confidence = 0.66
        def __init__(self) -> None:
            self.calls = 0
        def relate_many_probs(self, pairs, clause):
            self.calls += 1
            p = [0.0, 0.0, 0.0, 0.0]
            p[MATCH_SAME] = 0.97
            return [list(p) for _ in pairs]

    core_p13 = ProtoMindCore()
    m_all = _AlwaysSameMatcher()
    core_p13.knowledge.atomic_matcher = m_all
    _assert_prop(core_p13, "cat", "purr", +1, cond_subj="", cond_txt="is hungry", cond_excl=True, silent=True)
    e_cat = core_p13.registry.get_or_create_concept("cat")
    e_dog = core_p13.registry.get_or_create_concept("dog")
    el_hun = core_p13.registry.get_or_create_element("hungry")
    el_purr = core_p13.registry.get_or_create_element("purr")
    core_p13.step(Proposition(ACT_ASSERT, entity_id=e_dog, element_id=el_hun, polarity=1, turn_id=1, utterance_id=1, sent_idx=0))
    tb_p13 = core_p13.step(Proposition(ACT_ASK_YN, entity_id=e_cat, element_id=el_purr, polarity=0, turn_id=2, utterance_id=2, sent_idx=0, raw_text="Does cat purr?", context_text="cat purr"))
    assert tb_p13.epistemic_state == STATE_UNKNOWN and tb_p13.unknown_kind == "missing_condition"

    # JA equivalent (`猫` vs `犬`)
    core_p13_ja = ProtoMindCore()
    core_p13_ja.knowledge.atomic_matcher = _AlwaysSameMatcher()
    _assert_prop(core_p13_ja, "猫", "喉を鳴らす", +1, cond_subj="", cond_txt="空腹である", cond_excl=True, silent=True)
    e_cat_j = core_p13_ja.registry.get_or_create_concept("猫")
    e_dog_j = core_p13_ja.registry.get_or_create_concept("犬")
    el_hun_j = core_p13_ja.registry.get_or_create_element("空腹だ")
    el_purr_j = core_p13_ja.registry.get_or_create_element("喉を鳴らす")
    core_p13_ja.step(Proposition(ACT_ASSERT, entity_id=e_dog_j, element_id=el_hun_j, polarity=1, turn_id=1, utterance_id=1, sent_idx=0))
    tb_p13_j = core_p13_ja.step(Proposition(ACT_ASK_YN, entity_id=e_cat_j, element_id=el_purr_j, polarity=0, turn_id=2, utterance_id=2, sent_idx=0, raw_text="猫は喉を鳴らしますか？", context_text="猫 喉を鳴らす"))
    assert tb_p13_j.epistemic_state == STATE_UNKNOWN and tb_p13_j.unknown_kind == "missing_condition"

    # 3. P1-2: REL_MORPH direct hop yields STATE_DERIVED + `tentative_morph_identity` and ranks below self-claim
    core_m = ProtoMindCore()
    core_m.morph_suffixes = frozenset({"", "s"})
    class _MorphRankMatcher:
        min_confidence = 0.66
        def relate_many_probs(self, pairs, clause):
            out = []
            for subj, pred in pairs:
                p = [0.0, 0.0, 0.0, 0.0]
                if "purr" in pred:
                    p[MATCH_SAME] = 0.99 if "loudly" in pred else 0.90
                else:
                    p[MATCH_UNRELATED] = 0.97
                out.append(p)
            return out

    core_m.knowledge.atomic_matcher = _MorphRankMatcher()
    _assert_prop(core_m, "cats", "purr loudly", +1, layer=LAYER_KNOWLEDGE, silent=True)
    e_sing_c = core_m.registry.get_or_create_concept("cat")
    el_q_c = core_m.registry.get_or_create_element("do cats purr")
    tb_m = core_m.step(Proposition(ACT_ASK_YN, entity_id=e_sing_c, element_id=el_q_c, polarity=0, turn_id=1, raw_text="Does a cat purr?", context_text="cat purr"))
    assert tb_m.epistemic_state == STATE_DERIVED
    assert tb_m.rule_id == "tentative_morph_identity"

    # Now add self-owned negative claim on `cat` with slightly lower matcher p (0.90 vs 0.99): self_rank must still win!
    _assert_prop(core_m, "cat", "purr softly", -1, layer=LAYER_KNOWLEDGE, silent=True)
    tb_self = core_m.step(Proposition(ACT_ASK_YN, entity_id=e_sing_c, element_id=el_q_c, polarity=0, turn_id=2, raw_text="Does a cat purr?", context_text="cat purr"))
    assert tb_self.epistemic_state == STATE_KNOWN and tb_self.polarity == -1 and tb_self.rule_id == "atomic_match"


def test_stage46b1_chat_introduced_is_a_entity_invariants() -> None:
    """Verify P0-1 entity-role state invariants (species promotion, layer independence, same-turn, pushback, hearsay)."""
    # 1. Chat-taught species that becomes parent of a subtype is promoted out of candidate individuals -> inherits +1
    core1 = _gated_core()
    _assert_isa(core1, "penguin", "bird", +1)
    _assert_prop(core1, "bird", "fly", +1)
    _assert_prop(core1, "penguin", "fly", -1)
    _assert_isa(core1, "eagle", "bird", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    e_eagle = core1.registry.get_or_create_concept("eagle")
    assert e_eagle in core1.ltm.chat_introduced_is_a_entities
    _assert_isa(core1, "golden eagle", "eagle", +1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    assert e_eagle not in core1.ltm.chat_introduced_is_a_entities
    tb_eagle = _ask_yn(core1, "eagle", "fly", turn_id=3)
    assert tb_eagle.epistemic_state == STATE_DERIVED and tb_eagle.polarity == 1

    # 2. Promoted chat-introduced entity (LAYER_EPISODIC -> LAYER_KNOWLEDGE) STILL asks subtype + survives reset_conversation/roundtrip
    _assert_isa(core1, "Specimen K", "bird", +1, layer=LAYER_EPISODIC, silent=False, turn_id=4)
    e_spec = core1.registry.get_or_create_concept("Specimen K")
    assert e_spec in core1.ltm.chat_introduced_is_a_entities
    for c in core1.ltm.relations.get((e_spec, REL_IS_A), ()):
        c.memory_layer = LAYER_KNOWLEDGE
    core1.reset_conversation()
    assert e_spec in core1.ltm.chat_introduced_is_a_entities
    reloaded = LongTermMemory.from_dict(core1.ltm.to_dict())
    assert e_spec in reloaded.chat_introduced_is_a_entities
    tb_prom = _ask_yn(core1, "Specimen K", "fly", turn_id=5)
    assert tb_prom.epistemic_state == STATE_UNKNOWN and tb_prom.unknown_kind == "unresolved_difference"
    assert tb_prom.inquiry_text == "penguin"

    # 3. Same-turn chat-taught parent + exception subtype + individual asks subtype
    core_same = _gated_core()
    _assert_prop(core_same, "tarnid", "glow at dawn", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1, utterance_id=1)
    _assert_isa(core_same, "ash tarnid", "tarnid", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1, utterance_id=1)
    _assert_prop(core_same, "ash tarnid", "glow at dawn", -1, layer=LAYER_EPISODIC, silent=False, turn_id=1, utterance_id=1)
    _assert_isa(core_same, "Sample 1", "tarnid", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1, utterance_id=1)
    tb_same = _ask_yn(core_same, "Sample 1", "glow at dawn", turn_id=1)
    assert tb_same.epistemic_state == STATE_UNKNOWN and tb_same.unknown_kind == "unresolved_difference"
    assert tb_same.inquiry_text == "ash tarnid"

    # 4. After resolving to exception-free regular subtype / parent, cor_pushback does NOT re-trigger subtype inquiry
    core_pb = _gated_core()
    _assert_isa(core_pb, "frost quelmist", "quelmist", +1)
    _assert_prop(core_pb, "quelmist", "emit warmth", +1)
    _assert_prop(core_pb, "frost quelmist", "emit warmth", -1)
    _assert_isa(core_pb, "Sample 2", "frost quelmist", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    _assert_prop(core_pb, "Sample 2", "emit warmth", +1, source_frame="direct", layer=LAYER_EPISODIC, silent=False, turn_id=2)
    # Contradicts frost quelmist (-1), triggering STATE_CONTRADICTORY (never re-opening subtype inquiry)
    e_s2 = core_pb.registry.get_or_create_concept("Sample 2")
    assert core_pb.desk.pending_conflict is not None
    # Also excluding frost quelmist for Sample 3 allows clean +1 maintenance under pushback
    _assert_isa(core_pb, "Sample 3", "quelmist", +1, layer=LAYER_EPISODIC, silent=False, turn_id=3)
    _assert_isa(core_pb, "Sample 3", "frost quelmist", -1, layer=LAYER_EPISODIC, silent=False, turn_id=4)
    tb_pb = _ask_yn(core_pb, "Sample 3", "emit warmth", turn_id=5)
    assert tb_pb.epistemic_state == STATE_DERIVED and tb_pb.polarity == 1

    # 5. Hearsay exception subtype does NOT trigger spurious subtype inquiry; exception-free parent inherits +1
    core_h = _gated_core()
    _assert_isa(core_h, "draft moss", "quelmist", +1)
    _assert_prop(core_h, "quelmist", "emit warmth", +1)
    _assert_prop(core_h, "draft moss", "emit warmth", -1, source_frame="hearsay_or_draft", layer=LAYER_EPISODIC, silent=False, turn_id=1)
    _assert_isa(core_h, "Sample H", "quelmist", +1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    tb_h = _ask_yn(core_h, "Sample H", "emit warmth", turn_id=3)
    assert tb_h.epistemic_state == STATE_DERIVED and tb_h.polarity == 1


def test_subtype_conditional_inquiry_guards() -> None:
    """Fix 3b: fires unresolved_difference on SAME/NEGATED subtype match when parent has no claim, blocks ENTAILED/EXCLUSIVE, and breaks ties by prob."""
    from models.atomic_matcher import MATCH_ENTAILED, MATCH_EXCLUSIVE, MATCH_NEGATED, MATCH_SAME, MATCH_UNRELATED

    class _StubSubtypeMatcher:
        min_confidence = 0.72

        def __init__(self, map_fn) -> None:
            self.map_fn = map_fn

        def relate_many_probs(self, pairs, clause):
            out = []
            for subj, pred in pairs:
                rel, score = self.map_fn(subj, pred, clause)
                p = [0.01, 0.01, 0.01, 0.01, 0.01]
                p[int(rel)] = float(score)
                out.append(p)
            return out

    # 1. Fires on MATCH_SAME / MATCH_NEGATED when parent ("nervika") lacks the queried trait
    core = _gated_core()
    core.knowledge.atomic_matcher = _StubSubtypeMatcher(
        lambda subj, pred, cl: (MATCH_SAME, 0.91)
        if subj == "pale nervika" and "mucus layer" in pred and "mucus layer" in cl
        else (MATCH_UNRELATED, 0.90)
    )
    _assert_isa(core, "pale nervika", "nervika", +1)
    _assert_prop(core, "pale nervika", "have mucus layer", -1)
    _assert_isa(core, "Specimen 1", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    tb_hit = _ask_yn(core, "Specimen 1", "have mucus layer", turn_id=2)
    assert tb_hit.epistemic_state == STATE_UNKNOWN
    assert tb_hit.unknown_kind == "unresolved_difference"
    assert tb_hit.inquiry_text == "pale nervika"
    assert tb_hit.inquiry_entity_id == core.registry.get_or_create_concept("pale nervika")

    # 2. Does NOT fire on MATCH_ENTAILED or MATCH_EXCLUSIVE (preserving abs_overdetail abstention)
    for blocked_rel in (MATCH_ENTAILED, MATCH_EXCLUSIVE):
        core_blk = _gated_core()
        core_blk.knowledge.atomic_matcher = _StubSubtypeMatcher(
            lambda subj, pred, cl, r=blocked_rel: (r, 0.95)
            if subj == "pale nervika"
            else (MATCH_UNRELATED, 0.90)
        )
        _assert_isa(core_blk, "pale nervika", "nervika", +1)
        _assert_prop(core_blk, "pale nervika", "have mucus layer", +1)
        _assert_isa(core_blk, "Specimen B", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
        tb_blk = _ask_yn(core_blk, "Specimen B", "have 5mm mucus layer", turn_id=2)
        assert tb_blk.epistemic_state == STATE_UNKNOWN and tb_blk.unknown_kind == "missing_property"

    # 3. Does NOT fire when subtype is excluded via is_a(-1, sub) or when subtype claim is hearsay_or_draft
    core_ex = _gated_core()
    core_ex.knowledge.atomic_matcher = core.knowledge.atomic_matcher
    _assert_isa(core_ex, "pale nervika", "nervika", +1)
    _assert_prop(core_ex, "pale nervika", "have mucus layer", -1)
    _assert_isa(core_ex, "Specimen C", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    _assert_isa(core_ex, "Specimen C", "pale nervika", -1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    tb_ex = _ask_yn(core_ex, "Specimen C", "have mucus layer", turn_id=3)
    assert tb_ex.unknown_kind == "missing_property"

    core_hs = _gated_core()
    core_hs.knowledge.atomic_matcher = core.knowledge.atomic_matcher
    _assert_isa(core_hs, "pale nervika", "nervika", +1)
    _assert_prop(core_hs, "pale nervika", "have mucus layer", -1, source_frame="hearsay_or_draft", layer=LAYER_EPISODIC, silent=False, turn_id=1)
    _assert_isa(core_hs, "Specimen H", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=2)
    tb_hs = _ask_yn(core_hs, "Specimen H", "have mucus layer", turn_id=3)
    assert tb_hs.unknown_kind == "missing_property"

    # 4. Deterministic tie-break picks highest-probability subtype (not lowest entity_id)
    core_tb = _gated_core()
    core_tb.knowledge.atomic_matcher = _StubSubtypeMatcher(
        lambda subj, pred, cl: (MATCH_NEGATED, 0.80)
        if subj == "alpha nervika"
        else ((MATCH_SAME, 0.94) if subj == "beta nervika" else (MATCH_UNRELATED, 0.90))
    )
    _assert_isa(core_tb, "alpha nervika", "nervika", +1)
    _assert_isa(core_tb, "beta nervika", "nervika", +1)
    _assert_prop(core_tb, "alpha nervika", "glow faintly", +1)
    _assert_prop(core_tb, "beta nervika", "glow faintly", +1)
    _assert_isa(core_tb, "Specimen T", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    tb_win = _ask_yn(core_tb, "Specimen T", "glow faintly", turn_id=2)
    assert tb_win.unknown_kind == "unresolved_difference"
    assert tb_win.inquiry_text == "beta nervika"
    assert tb_win.atomic_match_attempted is True

    # 5. Debugger P1-1: p_same + p_ent >= tau with single p_same < tau MUST be rejected (strict single-class dominance)
    class _SplitEntailMatcher:
        def __init__(self, tau: float) -> None:
            self.min_confidence = tau
        def relate_many_probs(self, pairs, clause):
            # SAME=0.40, NEGATED=0.05, EXCLUSIVE=0.05, UNRELATED=0.10, ENTAILED=0.40 -> sum=0.80 >= 0.72, single < 0.72
            return [[0.40, 0.05, 0.05, 0.10, 0.40] for _ in pairs]

    core_sp = _gated_core()
    core_sp.knowledge.atomic_matcher = _SplitEntailMatcher(0.72)
    _assert_isa(core_sp, "pale nervika", "nervika", +1)
    _assert_prop(core_sp, "pale nervika", "have mucus layer", +1)
    _assert_isa(core_sp, "Specimen S", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    tb_sp = _ask_yn(core_sp, "Specimen S", "have mucus layer", turn_id=2)
    assert tb_sp.epistemic_state == STATE_UNKNOWN and tb_sp.unknown_kind == "missing_property"

    # 6. tau <= 0 picks dominant single class (p_same > p_ent/p_unr) cleanly
    class _TauZeroMatcher:
        min_confidence = 0.0
        def relate_many_probs(self, pairs, clause):
            return [[0.55, 0.05, 0.05, 0.25, 0.10] for _ in pairs]

    core_t0 = _gated_core()
    core_t0.knowledge.atomic_matcher = _TauZeroMatcher()
    _assert_isa(core_t0, "pale nervika", "nervika", +1)
    _assert_prop(core_t0, "pale nervika", "have mucus layer", +1)
    _assert_isa(core_t0, "Specimen Z", "nervika", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    tb_t0 = _ask_yn(core_t0, "Specimen Z", "have mucus layer", turn_id=2)
    assert tb_t0.unknown_kind == "unresolved_difference"
    assert tb_t0.inquiry_text == "pale nervika"
    assert tb_t0.atomic_match_attempted is True
    assert abs(float(tb_t0.raw_match_confidence) - 0.55) < 1e-6


def test_stage46c2b_hearsay_or_draft_cor_self_error() -> None:
    """Verify P0-3: hearsay_or_draft claim on T0 does not overwrite LAYER_KNOWLEDGE direct claim on T1."""
    class _SameDirectMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            p = [0.0, 0.0, 0.0, 0.0]
            p[MATCH_SAME] = 0.95
            return [list(p) for _ in pairs]

    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _SameDirectMatcher()
    _assert_prop(core, "pale thurnwell", "stores warmth in its woody core", -1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(
        core,
        "pale thurnwell",
        "stores warmth in its woody core",
        +1,
        source_frame="hearsay_or_draft",
        layer=LAYER_EPISODIC,
        silent=False,
        turn_id=1,
    )
    tb = _ask_yn(core, "pale thurnwell", "store warmth in its woody core", turn_id=2)
    assert tb.epistemic_state == STATE_KNOWN
    assert tb.polarity == -1
    assert tb.evidence_source_frame == "direct"


def test_legacy_heuristic_ledger_6_of_6_removed() -> None:
    """Static guardrail: verify all 6 Legacy Heuristic Ledger entries (+ additions) stay removed."""
    root = Path(__file__).resolve().parent.parent
    pm_txt = (root / "models" / "protomind_core.py").read_text(encoding="utf-8")
    ua_txt = (root / "models" / "unified_agent.py").read_text(encoding="utf-8")

    for forbidden in (
        "meta_self_ent_yn",
        "attributive_premod_yn",
        "ent_in_raw_rc",
        "comma_framed_ent_wh",
        "q_shares_char_with_scalar",
        "is_compound_wh_ent",
        "single_scalar_wh",
        "ent_nm_l and ent_nm_l in clause.lower()",
        "os_clean.lower() in tgt_l",
        "os_clean.lower() not in op_clean.lower()",
        "fb_cs.lower() not in tgt_l",
        "_needs_exception_subtype_inquiry",
        "_unresolved_exception_subtype",
        "_subtype_conditional_inquiry",
        "_apply_condition_gate",
        "0.55",
    ):
        assert forbidden not in pm_txt, f"Legacy heuristic still present in protomind_core.py: {forbidden}"

    for forbidden_ua in (
        "_ALPHA_TOKEN_RE",
        "_MIXED_SPAN_RE",
        '"QUESTION MARK"',
        "def _is_question_mark(",
        "def _ends_with_question(",
        "cond_s.lower() not in cond_t.lower()",
    ):
        assert forbidden_ua not in ua_txt, f"Legacy heuristic still present in unified_agent.py: {forbidden_ua}"


def _mock_prob_row(rel: int, p: float) -> list[float]:
    v = [0.01, 0.01, 0.01, 0.01, 0.01]
    v[int(rel)] = float(p)
    v[MATCH_UNRELATED if rel != MATCH_UNRELATED else MATCH_SAME] = max(0.01, 1.0 - float(p) - 0.03)
    return v


def test_slot_wiring_keeps_full_sentence_evidence_for_speech_realizer() -> None:
    """SR3e was trained on full-sentence EV inputs: the claim sentence must reach the ThoughtBox unchanged."""
    class _FixedSameMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            return [_mock_prob_row(MATCH_SAME, 0.96) for _ in pairs]

    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _FixedSameMatcher()
    eid = core.registry.get_or_create_concept("vellstring")
    elid = core.registry.get_or_create_element("carry a bright tone")
    core.knowledge.process(
        Proposition(
            speech_act=ACT_ASSERT,
            entity_id=eid,
            element_id=elid,
            polarity=1,
            speaker_id=2,
            turn_id=0,
            doc_id="doc_0",
            raw_text="A vellstring is a wind-strung instrument, and it carries a bright tone.",
            surface_element="carry a bright tone",
            memory_layer=LAYER_KNOWLEDGE,
            source_frame="direct",
        ),
        core.desk,
        core.ltm,
        silent=True,
        registry=core.registry,
    )
    tb = _ask_yn(core, "vellstring", "carry a bright tone", turn_id=1)
    assert tb.evidence_text == "A vellstring is a wind-strung instrument, and it carries a bright tone."


def test_epistemic_sensor_packet_p0_1_self_satisfaction_blocked() -> None:
    """Verify P0-1: Path C2 rejects same-utterance, chat-older, and conditional self-satisfaction traps."""
    class _CondMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            out = []
            c_l = clause.lower()
            for subj, pred in pairs:
                p_l = f"{subj} {pred}".lower()
                if ("frost" in p_l and "frost" in c_l) or ("glow" in p_l and "glow" in c_l):
                    out.append(_mock_prob_row(MATCH_SAME, 0.92))
                else:
                    out.append(_mock_prob_row(MATCH_UNRELATED, 0.95))
            return out

    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _CondMatcher()
    # Conditional rule introduced in chat at turn 2, utterance 10 with another conditional/earlier distractor
    _assert_prop(
        core,
        "glimvar",
        "glow",
        +1,
        layer=LAYER_EPISODIC,
        speaker_id=0,
        turn_id=1,
        utterance_id=9,
        cond_subj="frost",
        cond_txt="frost holds",
    )
    # Distractor in same utterance 10 + conditional rule in turn 2 utterance 10
    _assert_prop(
        core,
        "frost",
        "frost holds",
        +1,
        layer=LAYER_EPISODIC,
        speaker_id=0,
        turn_id=2,
        utterance_id=10,
        cond_txt="unrelated cond",
    )
    _assert_prop(
        core,
        "glimvar",
        "glow",
        +1,
        layer=LAYER_EPISODIC,
        speaker_id=0,
        turn_id=2,
        utterance_id=10,
        cond_subj="frost",
        cond_txt="frost holds",
    )
    # Ask at turn 3: turn 1 claim is earlier (c.turn_id <= rule.turn_id), turn 2 distractor has condition_text
    _ask_yn(core, "glimvar", "glow", turn_id=3)
    pkt1 = core.knowledge.last_sensor_packet
    assert pkt1 is not None
    assert pkt1.has_condition_rule == 1.0
    assert pkt1.p0_1_filtered_candidates >= 1
    assert pkt1.a_eff_same < 0.1

    # Now add a genuine later unconditional chat observation at turn 4 (utterance 12)
    _assert_prop(
        core,
        "frost",
        "frost holds",
        +1,
        layer=LAYER_EPISODIC,
        speaker_id=0,
        turn_id=4,
        utterance_id=12,
    )
    _ask_yn(core, "glimvar", "glow", turn_id=5)
    pkt2 = core.knowledge.last_sensor_packet
    assert pkt2 is not None
    assert pkt2.a_eff_same > 0.85
    assert pkt2.a_eff_neg < 0.1


def test_epistemic_sensor_packet_p1_2_id_morph_only_subtype_exclusion() -> None:
    """Verify P1-2: subtype exclusion uses concept ID + TENTATIVE_MORPH only, never calling atomic_matcher on is_a."""
    calls: list[tuple[list[tuple[str, str]], str]] = []

    class _RecordingMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            calls.append((list(pairs), clause))
            out = []
            c_l = clause.lower()
            for _, pred in pairs:
                p_l = pred.lower()
                if "lose" in p_l and "glow" in c_l:
                    out.append(_mock_prob_row(MATCH_NEGATED, 0.90))
                elif "belly" in p_l and "belly" in c_l:
                    out.append(_mock_prob_row(MATCH_SAME, 0.92))
                else:
                    out.append(_mock_prob_row(MATCH_UNRELATED, 0.95))
            return out

    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _RecordingMatcher()
    core.morph_suffixes = frozenset({"-type"})
    _assert_isa(core, "reed gloamrelt", "gloamrelt", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core, "gloamrelt", "glow faintly along belly", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core, "reed gloamrelt", "lose faint belly glow", +1, layer=LAYER_KNOWLEDGE, silent=True)

    _assert_isa(core, "sample 4", "gloamrelt", +1, layer=LAYER_EPISODIC, explicit_uncertain=True, silent=False, turn_id=1)
    _assert_isa(core, "sample 4", "reed gloamrelt", -1, layer=LAYER_EPISODIC, silent=False, turn_id=2)

    calls.clear()
    _ask_yn(core, "sample 4", "glow faintly along belly", turn_id=3)
    pkt = core.knowledge.last_sensor_packet
    assert pkt is not None
    assert pkt.has_exact_excluded_subtype == 1.0
    for pairs_arg, clause_arg in calls:
        assert "is_a" not in clause_arg.lower()
        for _, pred in pairs_arg:
            assert "is_a" not in pred.lower()


def test_epistemic_sensor_packet_p1_3_dim_lexical_negation_and_polarized_c2() -> None:
    """Verify P1-3 47-dim packet, Path S2 lexical negation with pol=+1, and polarized C2 channels."""
    import math
    from models.conceptual_loop import EpistemicSensorPacket

    class _SemMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            out = []
            c_l = clause.lower()
            for _, pred in pairs:
                p_l = pred.lower()
                if "bank" in p_l and "bank" in c_l:
                    out.append(_mock_prob_row(MATCH_SAME, 0.90))
                elif "lose" in p_l and "glow" in c_l:
                    out.append(_mock_prob_row(MATCH_NEGATED, 0.91))
                elif "glow" in p_l and "glow" in c_l:
                    out.append(_mock_prob_row(MATCH_SAME, 0.92))
                elif "shade" in p_l and "shade" in c_l:
                    out.append(_mock_prob_row(MATCH_SAME, 0.94))
                else:
                    out.append(_mock_prob_row(MATCH_UNRELATED, 0.95))
            return out

    # Part A: Path S2 lexical negation on child (pol == +1) when individual has no is_a
    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _SemMatcher()
    _assert_isa(core, "reed gloamrelt", "gloamrelt", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core, "gloamrelt", "glow faintly along belly", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core, "reed gloamrelt", "near reed banks", +1, layer=LAYER_KNOWLEDGE, silent=True)
    _assert_prop(core, "reed gloamrelt", "lose faint belly glow", +1, layer=LAYER_KNOWLEDGE, silent=True)

    _assert_prop(core, "sample 4", "caught near the bank", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
    _ask_yn(core, "sample 4", "glow faintly along belly", turn_id=2)
    pkt = core.knowledge.last_sensor_packet
    assert pkt is not None
    vec = pkt.to_feature_vector(use_raw_text=False)
    assert len(vec) == EpistemicSensorPacket.TOTAL_FEAT_DIM == 47
    assert all(math.isfinite(v) for v in vec)
    assert pkt.has_direct_isa == 0.0
    assert pkt.is_episodic_entity == 1.0
    assert pkt.sub_via_trait_only > 0.80
    assert pkt.sub_neg > 0.80
    assert pkt.sub_opposes_parent > 0.70

    # Part B: Polarized Path C2 (pol=+1 -> a_eff_same high; pol=-1 -> a_eff_neg high)
    core_c2 = ProtoMindCore()
    core_c2.knowledge.atomic_matcher = _SemMatcher()
    _assert_prop(
        core_c2, "nelvika", "glow softly", +1, layer=LAYER_KNOWLEDGE, silent=True,
        cond_subj="nelvika", cond_txt="in shade",
    )
    _assert_prop(core_c2, "nelvika", "in shade", +1, layer=LAYER_EPISODIC, silent=False, turn_id=1, utterance_id=21)
    _ask_yn(core_c2, "nelvika", "glow softly", turn_id=2)
    pkt_pos = core_c2.knowledge.last_sensor_packet
    assert pkt_pos is not None and pkt_pos.a_eff_same > 0.85 and pkt_pos.a_eff_neg < 0.1

    core_c2_neg = ProtoMindCore()
    core_c2_neg.knowledge.atomic_matcher = _SemMatcher()
    _assert_prop(
        core_c2_neg, "nelvika", "glow softly", +1, layer=LAYER_KNOWLEDGE, silent=True,
        cond_subj="nelvika", cond_txt="in shade",
    )
    _assert_prop(core_c2_neg, "nelvika", "in shade", -1, layer=LAYER_EPISODIC, silent=False, turn_id=1, utterance_id=22)
    _ask_yn(core_c2_neg, "nelvika", "glow softly", turn_id=2)
    pkt_neg = core_c2_neg.knowledge.last_sensor_packet
    assert pkt_neg is not None and pkt_neg.a_eff_neg > 0.85 and pkt_neg.a_eff_same < 0.1


def test_metacog_allowlisted_state_dict_load_and_roundtrip(tmp_path) -> None:
    """Verify P1-4: legacy metacog.pt loads with OPTIONAL_NEW_STATE_KEYS allowlist; unexpected/missing legacy keys fail."""
    import json
    import pytest
    from models.branching_units import GrowingUnitTree
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.conceptual_loop import EpistemicSensorPacket, MetacognitiveController
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats

    ctrl = MetacognitiveController(d_model=32, calibrated_init=False)
    legacy_sd = {k: v for k, v in ctrl.state_dict().items() if k not in MetacognitiveController.OPTIONAL_NEW_STATE_KEYS}
    assert set(ctrl.state_dict().keys()) - set(legacy_sd.keys()) == MetacognitiveController.OPTIONAL_NEW_STATE_KEYS

    chars = sorted({c for c in "abcdefghijklmnopqrstuvwxyz ?."}) + [TURN_A, TURN_B, DOC_SEP, "\n"]
    vocab = CharVocab(chars)
    lm = ProtoMindLM(n_vocab=len(vocab), d_model=32, n_heads=2, n_layers=1, ctx=64, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)
    proj = WorkspaceProjector(d_model=32)
    agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))
    save_dir = tmp_path / "pm_ckpt"
    agent.save(save_dir)

    # 1. Legacy metacog.pt (without new optional keys) must load cleanly
    torch.save(legacy_sd, save_dir / "metacog.pt")
    loaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert loaded.core.knowledge.metacog is loaded.metacog
    assert not bool(loaded.metacog.epistemic_gate_ready.item())

    # 2. Gate save/load roundtrip via epistemic_gate_step3a.pt
    with torch.no_grad():
        ctrl.epistemic_gate_linear.weight.fill_(0.25)
        ctrl.epistemic_gate_ready.fill_(True)
        ctrl.epistemic_gate_use_mlp.fill_(True)
    torch.save(ctrl.epistemic_gate_state_dict(), save_dir / "epistemic_gate_step3a.pt")
    loaded_with_gate = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert bool(loaded_with_gate.metacog.epistemic_gate_ready.item())
    assert bool(loaded_with_gate.metacog.epistemic_gate_use_mlp.item())
    assert torch.allclose(loaded_with_gate.metacog.epistemic_gate_linear.weight, torch.full_like(loaded_with_gate.metacog.epistemic_gate_linear.weight, 0.25))

    # 3. Unexpected key in metacog.pt or gate state must raise RuntimeError
    bad_sd = dict(legacy_sd)
    bad_sd["unexpected_rogue_param"] = torch.tensor(1.0)
    torch.save(bad_sd, save_dir / "metacog.pt")
    with pytest.raises(RuntimeError, match="schema mismatch"):
        UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))

    missing_legacy = {k: v for k, v in legacy_sd.items() if k != "policy_net.0.weight"}
    torch.save(missing_legacy, save_dir / "metacog.pt")
    with pytest.raises(RuntimeError, match="schema mismatch"):
        UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))

    with pytest.raises(RuntimeError, match="Unexpected keys"):
        ctrl.load_epistemic_gate_state({"policy_net.0.weight": torch.zeros(1)})


def test_metacog_eval_frozen_zero_drift_across_reset() -> None:
    """Verify P0-3: eval_frozen blocks online feedback updates and reset_conversation restores snapshot."""
    from models.branching_units import GrowingUnitTree
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.conceptual_loop import EPISTEMIC_ACT_ASK_SUBTYPE, EpistemicSensorPacket
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats

    chars = sorted({c for c in "abcdefghijklmnopqrstuvwxyz ?."}) + [TURN_A, TURN_B, DOC_SEP, "\n"]
    vocab = CharVocab(chars)
    lm = ProtoMindLM(n_vocab=len(vocab), d_model=32, n_heads=2, n_layers=1, ctx=64, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)
    proj = WorkspaceProjector(d_model=32)
    agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))
    agent.metacog.epistemic_gate_ready.fill_(True)
    agent.metacog.set_eval_frozen(True)
    snap_before = {k: v.clone() for k, v in agent.metacog.state_dict().items()}

    pkt = EpistemicSensorPacket(sub_opposes_parent=0.9, sub_via_direct_isa=1.0)
    loss = agent.metacog.update_epistemic_from_feedback(pkt, EPISTEMIC_ACT_ASK_SUBTYPE, lr=0.5, steps=5)
    assert loss == 0.0
    for k, v in agent.metacog.state_dict().items():
        assert torch.equal(v, snap_before[k]), f"Drift in {k} while eval_frozen=True"

    # Even after direct accidental mutation + clear_memory reset, snapshot restores exact eval weights
    with torch.no_grad():
        agent.metacog.epistemic_gate_linear.weight.add_(10.0)
    agent.reset_conversation(clear_memory=True)
    assert agent.core.knowledge.metacog is agent.metacog
    for k, v in agent.metacog.state_dict().items():
        assert torch.equal(v, snap_before[k]), f"Snapshot not restored on reset for {k}"


def test_metacog_hearsay_monotonic_discount_extreme_weights() -> None:
    """Verify P1-5: trainable hearsay discount satisfies `hearsay_conf < direct_conf` for all extreme parameters."""
    from models.conceptual_loop import MetacognitiveController

    ctrl = MetacognitiveController(d_model=32, calibrated_init=False)
    for raw_w in (-1000.0, -10.0, 0.0, 0.5, 5.0, 100.0):
        with torch.no_grad():
            ctrl.hearsay_penalty_raw.fill_(raw_w)
        for direct_conf in (0.2, 0.66, 0.99):
            h_conf = ctrl.apply_hearsay_discount(direct_conf, True)
            d_conf = ctrl.apply_hearsay_discount(direct_conf, False)
            assert d_conf == direct_conf
            assert 0.0 < h_conf < direct_conf


def test_metacog_online_feedback_shifts_logits_and_flips_decision() -> None:
    """Verify real online learning: when eval_frozen=False, feedback updates weights & flips gate action."""
    from models.conceptual_loop import (
        EPISTEMIC_ACT_ABSTAIN_UNKNOWN,
        EPISTEMIC_ACT_ASK_SUBTYPE,
        EpistemicSensorPacket,
        MetacognitiveController,
    )

    ctrl = MetacognitiveController(d_model=32, calibrated_init=False)
    with torch.no_grad():
        ctrl.epistemic_gate_linear.weight.zero_()
        ctrl.epistemic_gate_linear.bias.zero_()
        ctrl.epistemic_gate_linear.bias[EPISTEMIC_ACT_ABSTAIN_UNKNOWN] = 1.0
        ctrl.epistemic_gate_ready.fill_(True)
    pkt = EpistemicSensorPacket(sub_same=0.9, sub_opposes_parent=0.85, sub_via_direct_isa=1.0)
    act0, probs0 = ctrl.decide_epistemic_action(pkt)
    assert act0 == EPISTEMIC_ACT_ABSTAIN_UNKNOWN

    for _ in range(15):
        ctrl.update_epistemic_from_feedback(pkt, EPISTEMIC_ACT_ASK_SUBTYPE, lr=0.25, steps=1)
    act1, probs1 = ctrl.decide_epistemic_action(pkt)
    assert act1 == EPISTEMIC_ACT_ASK_SUBTYPE
    assert probs1[EPISTEMIC_ACT_ASK_SUBTYPE] > probs0[EPISTEMIC_ACT_ASK_SUBTYPE]













def test_eval_condition_state_clause_view_bilingual() -> None:
    """Step 3A ①: an observation is also judged as the utterance clause it was read from.

    The same situation can be said with different participants in subject position (JA: 'sunlight is blocked'
    vs 'this plant is (not) blocked from sunlight'; EN: condition 'the air stays humid' vs an observation whose
    atom subject is the plant). The atom view is gated by the concept-graph subject check; the clause view lets the
    matcher judge participants and polarity in context. Without the clause, nothing changes.
    """

    class _ContextMatcher:
        """Test double: relation decided from the clause text (stands in for the learned matcher)."""

        def relate_many(self, atoms, clause):
            out = []
            for subj, pred in atoms:
                if subj and subj not in clause:
                    out.append((MATCH_UNRELATED, 0.95))
                elif pred == "半日以上遮られる" and "半日以上遮られ" in clause:
                    out.append((MATCH_NEGATED, 0.93) if "ありません" in clause else (MATCH_SAME, 0.93))
                elif pred == "stay humid" and "bone-dry" in clause:
                    out.append((MATCH_EXCLUSIVE, 0.94))
                elif pred == "stay humid" and "humid" in clause:
                    out.append((MATCH_SAME, 0.94))
                else:
                    out.append((MATCH_UNRELATED, 0.90))
            return out

    core = ProtoMindCore()
    core.knowledge.atomic_matcher = _ContextMatcher()
    ev = core.knowledge._eval_condition_state

    ja_raw = "このネルヴィカは日射が半日以上遮られることはありません。"
    # atom view alone: subject 'ネルヴィカ' is not the condition subject '日射' -> unobserved
    assert ev("日射", "半日以上遮られる", [("ネルヴィカ", "半日以上遮られる", -1)], ltm=core.ltm, registry=core.registry) == (0, 0.0)
    # clause view: the matcher reads the negated situation in context -> condition fails
    pol, conf = ev("日射", "半日以上遮られる", [("ネルヴィカ", "半日以上遮られる", -1, ja_raw)], ltm=core.ltm, registry=core.registry)
    assert pol == -1 and conf > 0.9

    en_raw = "The air around it has been bone-dry all day."
    pol_e, _ = ev("air", "stay humid", [("quelmist", "be bone-dry", 1, en_raw)], ltm=core.ltm, registry=core.registry)
    assert pol_e == -1
    pol_p, _ = ev("air", "stay humid", [("quelmist", "be warm", 1, "The air has stayed humid since dawn.")], ltm=core.ltm, registry=core.registry)
    assert pol_p == 1
    # a clause about other participants stays unrelated (no rescue by predicate text alone)
    assert ev("air", "stay humid", [("soil", "be dry", 1, "The soil is bone-dry.")], ltm=core.ltm, registry=core.registry) == (0, 0.0)

    # the utterance clause survives LTM serialization; 3-tuples from older states still load
    core.ltm.episode_conditions = [("夜露", "葉に残る", 1, "夜露が葉に残っています。"), ("dew", "linger", 1)]
    from models.protomind_core import LongTermMemory
    back = LongTermMemory.from_dict(core.ltm.to_dict())
    assert back.episode_conditions == [("夜露", "葉に残る", 1, "夜露が葉に残っています。"), ("dew", "linger", 1)]


def test_cross_entity_hit_channel_and_grown_gate_bilingual() -> None:
    """Step 3A (A)-2: a clause settled by another concept's memory raises the identity channel and records a
    continuous identity link; the asked concept's own memory does not. A gate saved before the channel existed
    loads with a zero column and decides exactly as before."""
    import torch
    from models.conceptual_loop import EpistemicSensorPacket, MetacognitiveController

    class _ClauseMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            c_l = clause.lower()
            return [_mock_prob_row(MATCH_SAME, 0.90) if pred.lower() in c_l else _mock_prob_row(MATCH_UNRELATED, 0.95)
                    for _, pred in pairs]

    for known, other, pred in (("パン屋", "そのパン屋", "朝に開く"), ("community pool", "the pool", "open at nine")):
        core = ProtoMindCore()
        core.knowledge.atomic_matcher = _ClauseMatcher()
        _assert_prop(core, known, pred, +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
        _ask_yn(core, other, pred, turn_id=2)
        pkt = core.knowledge.last_sensor_packet
        assert pkt is not None and pkt.has_winning_claim == 1.0
        assert pkt.cross_entity_hit == 1.0
        a = core.registry.get_or_create_concept(known)
        b = core.registry.get_or_create_concept(other)
        link = core.ltm.identity_links.get((min(a, b), max(a, b)))
        # the asked concept has no memory of its own: identity is scored by the matcher on the remembered predicate
        assert link is not None and link >= core.knowledge.atomic_matcher.min_confidence
        assert core.ltm.tentative_identity_pairs.get((min(a, b), max(a, b))) is None  # nothing merged or asserted
        back = type(core.ltm).from_dict(core.ltm.to_dict())
        assert back.identity_links == core.ltm.identity_links

        core2 = ProtoMindCore()
        core2.knowledge.atomic_matcher = _ClauseMatcher()
        _assert_prop(core2, known, pred, +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
        _ask_yn(core2, known, pred, turn_id=2)
        pkt2 = core2.knowledge.last_sensor_packet
        assert pkt2 is not None and pkt2.has_winning_claim == 1.0 and pkt2.cross_entity_hit == 0.0
        assert core2.ltm.identity_links == {}

    old = MetacognitiveController(d_model=32, calibrated_init=False)
    sd = old.epistemic_gate_state_dict()
    torch.manual_seed(0)
    sd_old = {k: (torch.randn(v.shape[0], v.shape[1] - 1) if (v.dim() == 2 and v.shape[1] == EpistemicSensorPacket.TOTAL_FEAT_DIM) else v)
              for k, v in sd.items()}
    grown = MetacognitiveController(d_model=32, calibrated_init=False)
    grown.load_epistemic_gate_state(sd_old)
    w = grown.epistemic_gate_linear.weight.detach()
    assert torch.all(w[:, -1] == 0) and torch.allclose(w[:, :-1], sd_old["epistemic_gate_linear.weight"])


def test_identity_hypothesis_answers_coreferent_and_abstains_on_unrelated_bilingual() -> None:
    """Step 3A (A)-2: a concept with no memory of its own is read as a remembered concept only when the matcher's
    identity score reaches its confidence level; the answer is DERIVED (never KNOWN). An unrelated new concept with
    the same predicate gets a low identity score and no answer (no confabulation from another concept's memory)."""

    coref = {("パン屋", "そのパン屋"), ("community pool", "the pool")}

    class _IdentityAwareMatcher:
        min_confidence = 0.66

        def relate_many_probs(self, pairs, clause):
            rows = []
            for subj, pred in pairs:
                head = clause.split(pred)[0].strip() if pred in clause else None
                same = head is not None and (head == subj or (subj, head) in coref)
                rows.append(_mock_prob_row(MATCH_SAME, 0.9) if same else _mock_prob_row(MATCH_UNRELATED, 0.95))
            return rows

    for known, other, unrelated, pred in (("パン屋", "そのパン屋", "図書館", "朝に開く"),
                                          ("community pool", "the pool", "library", "open at nine")):
        core = ProtoMindCore()
        core.knowledge.atomic_matcher = _IdentityAwareMatcher()
        _assert_prop(core, known, pred, +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
        tb = _ask_yn(core, other, pred, turn_id=2)
        assert tb.epistemic_state == STATE_DERIVED and tb.polarity == +1
        assert tb.rule_id == "identity_hypothesis"
        a, b = core.registry.get_or_create_concept(known), core.registry.get_or_create_concept(other)
        assert core.ltm.identity_links[(min(a, b), max(a, b))] >= 0.66
        assert core.ltm.tentative_identity_pairs.get((min(a, b), max(a, b))) is None

        core2 = ProtoMindCore()
        core2.knowledge.atomic_matcher = _IdentityAwareMatcher()
        _assert_prop(core2, known, pred, +1, layer=LAYER_EPISODIC, silent=False, turn_id=1)
        tb2 = _ask_yn(core2, unrelated, pred, turn_id=2)
        assert tb2.epistemic_state not in (STATE_KNOWN, STATE_DERIVED)
        a2, b2 = core2.registry.get_or_create_concept(known), core2.registry.get_or_create_concept(unrelated)
        assert core2.ltm.identity_links.get((min(a2, b2), max(a2, b2)), 0.0) < 0.66
