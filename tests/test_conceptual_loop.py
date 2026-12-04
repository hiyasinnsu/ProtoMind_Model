"""Tests for v6.0 Iterative Conceptual Loop, Developmental Metacognition, & Bilingual Probes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from models.conceptual_loop import (
    LOOP_ACT_COMMIT_SPEAK,
    IterativeConceptualEngine,
    MetacognitiveController,
    ProvenanceTrace,
    TensionVector,
    train_controller_from_feedback,
)
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer
from models.protomind_core import (
    ACT_ASK_WH,
    ACT_ASSERT,
    ClaimRecord,
    ProtoMindCore,
    REL_IS_A,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_UNKNOWN,
)
from models.unified_agent import (
    UnsupervisedLanguageStats,
    WorkspaceExtractor,
    select_turn_focus_tbs,
)

ROOT = Path(__file__).resolve().parent.parent


def _build_penguin_core(*, lang: str) -> tuple[ProtoMindCore, dict[str, int], list[tuple[int, int, int]]]:
    """Construct an LTM world with general avian/aquatic/physics facts (NO pre-baked 'why penguin cannot fly' answer)."""
    core = ProtoMindCore(init_transition=False)
    reg = core.registry
    ltm = core.ltm

    if lang == "ja":
        names = {
            "bird": "鳥",
            "penguin": "ペンギン",
            "emperor": "コウテイペンギン",
            "galapagos": "ガラパゴスペンギン",
            "kiwi": "キーウィ",
            "dodo": "ドードー",
            "ostrich": "ダチョウ",
            "fly": "飛べる",
            "fluffy": "もふもふ",
            "light": "軽い",
            "heavy": "体が重い",
            "extinct": "絶滅した",
            "runs_fast": "足が速い",
            "swims_fast": "泳ぎが速い",
            "ocean_food": "海中で餌をとる",
            "blubber": "脂肪が増える",
            "floats": "水に浮きやすい",
        }
    else:
        names = {
            "bird": "birds",
            "penguin": "penguins",
            "emperor": "emperor penguin",
            "galapagos": "galapagos penguin",
            "kiwi": "kiwi",
            "dodo": "dodo",
            "ostrich": "ostrich",
            "fly": "fly",
            "fluffy": "fluffy",
            "light": "light body",
            "heavy": "heavy body",
            "extinct": "extinct",
            "runs_fast": "runs fast",
            "swims_fast": "swims fast",
            "ocean_food": "forages in ocean",
            "blubber": "thick blubber fat",
            "floats": "floats in water",
        }

    c_bird = reg.get_or_create_concept(names["bird"])
    c_pen = reg.get_or_create_concept(names["penguin"])
    c_emp = reg.get_or_create_concept(names["emperor"])
    c_gal = reg.get_or_create_concept(names["galapagos"])
    c_kiwi = reg.get_or_create_concept(names["kiwi"])
    c_dodo = reg.get_or_create_concept(names["dodo"])
    c_ost = reg.get_or_create_concept(names["ostrich"])

    els = {k: reg.get_or_create_element(names[k]) for k in (
        "fly", "fluffy", "light", "heavy", "extinct", "runs_fast", "swims_fast", "ocean_food", "blubber", "floats"
    )}
    for k, eid in els.items():
        reg.register_element_surface(eid, names[k])

    def _fact(cid: int, eid: int, pol: int, tgt: int | None = None) -> None:
        ltm.add_verified_claim(ClaimRecord(entity_id=cid, element_id=eid, polarity=pol, target_entity_id=tgt, doc_id="bio"))

    # Taxonomy + subtype exception for `fluffy` (Op #1)
    _fact(c_pen, REL_IS_A, 1, c_bird)
    _fact(c_emp, REL_IS_A, 1, c_pen)
    _fact(c_gal, REL_IS_A, 1, c_pen)
    _fact(c_kiwi, REL_IS_A, 1, c_bird)
    _fact(c_dodo, REL_IS_A, 1, c_bird)
    _fact(c_ost, REL_IS_A, 1, c_bird)

    _fact(c_bird, els["fly"], 1)
    _fact(c_pen, els["fly"], -1)
    _fact(c_pen, els["fluffy"], 1)
    _fact(c_emp, els["fluffy"], 1)
    _fact(c_gal, els["fluffy"], -1)  # Subtype counterexample -> exception_ratio = 0.5!
    _fact(c_pen, els["swims_fast"], 1)

    # Sibling flightless birds & memory-mixup ground truth (Op #4, #5, #6)
    _fact(c_kiwi, els["fly"], -1)
    _fact(c_kiwi, els["heavy"], 1)
    _fact(c_kiwi, els["swims_fast"], -1)

    _fact(c_dodo, els["fly"], -1)
    _fact(c_dodo, els["heavy"], 1)
    _fact(c_dodo, els["extinct"], 1)
    _fact(c_dodo, els["runs_fast"], -1)
    _fact(c_dodo, els["swims_fast"], -1)

    _fact(c_ost, els["fly"], -1)
    _fact(c_ost, els["runs_fast"], 1)

    # General physical/ecological directional links (Op #2, #3, #7 — note NO direct penguin->blubber claim in LTM!)
    core.add_causal_link(els["light"], 1, els["fly"], 1)          # light -> +fly (reverse of goal -fly!)
    core.add_causal_link(els["ocean_food"], 1, els["swims_fast"], 1)
    core.add_causal_link(els["swims_fast"], 1, els["blubber"], 1)
    core.add_causal_link(els["blubber"], 1, els["floats"], 1)     # Dual effect 1: +floats
    core.add_causal_link(els["blubber"], 1, els["heavy"], 1)      # Dual effect 2: +heavy
    core.add_causal_link(els["heavy"], 1, els["fly"], -1)         # +heavy -> -fly

    # Tentative working associations: ("軽いというイメージがある", "ドードーは足が速かったんだっけ？")
    tentative = [
        (c_pen, els["light"], 1),
        (c_pen, els["extinct"], 1),
        (c_dodo, els["runs_fast"], 1),
    ]
    ids = {"penguin": c_pen, "dodo": c_dodo, **els}
    return core, ids, tentative


def test_exemplar_eight_operations_ja_and_en() -> None:
    """Verify all 8 conceptual operations of `docs/human_thought_exemplar.md` identically in JA and EN."""
    for lang in ("ja", "en"):
        core, ids, tentative = _build_penguin_core(lang=lang)
        res = core.run_conceptual_loop(
            ids["penguin"],
            ids["fly"],
            -1,
            tentative_associations=tentative,
        )
        assert res.closed_explanation is True, f"[{lang}] Expected closed causal explanation"
        assert res.actions_taken[-1] == LOOP_ACT_COMMIT_SPEAK

        pruned_map = dict(res.pruned_elements)
        # Op #1: Subtype exception brake (`fluffy` has subtype counterexample)
        assert pruned_map.get(ids["fluffy"]) == "exception_overgeneralization"
        # Op #2: Reverse-goal-sign pruning (`light -> +fly` opposes `-fly`)
        assert pruned_map.get(ids["light"]) == "reverse_goal_sign"
        # Op #5: Goal-irrelevant pruning (`extinct` has zero reachability to `fly`)
        assert pruned_map.get(ids["extinct"]) == "goal_irrelevant"
        # Op #4: Memory mixup self-correction (`dodo` tentative `+runs_fast` corrected to `-1`)
        assert (ids["dodo"], ids["runs_fast"], -1) in res.corrected_mixups
        # Op #6 & #7: Sibling contrastive delta `swims_fast` chains ocean_food -> swims_fast -> blubber -> heavy -> -fly
        expected_chain = [
            (ids["ocean_food"], 1),
            (ids["swims_fast"], 1),
            (ids["blubber"], 1),
            (ids["heavy"], 1),
            (ids["fly"], -1),
        ]
        assert res.active_chain_elements == expected_chain
        # Op #3: Physical dual trade-off (`+blubber -> +floats` alongside `+heavy`)
        assert (ids["floats"], 1) in res.dual_tradeoff_elements
        # Op #8: Epistemic provenance separation (`directness == 0.35`, `is_self_constructed == 1.0`, `gap == 0.0`)
        assert math.isclose(res.final_provenance.directness, 0.35, rel_tol=1e-4)
        assert math.isclose(res.final_provenance.is_self_constructed, 1.0, rel_tol=1e-4)
        assert res.final_tension.gap_energy == 0.0
        assert res.final_tension.sign_mismatch_energy == 0.0


def test_developmental_metacog_learning_and_perturbation() -> None:
    """Verify `MetacognitiveController` learns braking/chaining from feedback rewards & supports perturbation RL."""
    torch.manual_seed(2026)
    core_ja, ids_ja, tent_ja = _build_penguin_core(lang="ja")
    core_en, ids_en, tent_en = _build_penguin_core(lang="en")

    ctrl = MetacognitiveController(d_model=256, hidden_dim=32, calibrated_init=True)
    engine = IterativeConceptualEngine(core_ja.ltm.causal_graph)
    episodes = [
        {"ltm": core_ja.ltm, "entity_id": ids_ja["penguin"], "goal_el": ids_ja["fly"], "goal_pol": -1, "tentative": tent_ja},
        {"ltm": core_en.ltm, "entity_id": ids_en["penguin"], "goal_el": ids_en["fly"], "goal_pol": -1, "tentative": tent_en},
    ]
    stats = train_controller_from_feedback(ctrl, engine, episodes, epochs=45, lr=1.5e-2)
    assert bool(ctrl.policy_ready.item()) is True
    assert stats["final_mean_reward"] >= stats["init_mean_reward"]
    assert stats["final_mean_reward"] > 1.0

    # Trained neural policy must close explanation with zero reverse-sign or exception leaks
    res_after = IterativeConceptualEngine(core_en.ltm.causal_graph).run(
        core_en.ltm, ids_en["penguin"], ids_en["fly"], -1,
        controller=ctrl, tentative_associations=tent_en, greedy=True,
    )
    assert res_after.closed_explanation is True
    active_non_goal = [it for it in res_after.items if (not it.pruned) and it.kind != "goal"]
    assert not any(it.sign_towards_goal < 0 for it in active_non_goal)
    assert not any(it.provenance.exception_ratio > 0.0 for it in active_non_goal)

    # Parameter perturbation twin (`theta + sigma * eps`) & RMS-matched calibration vector
    twin, eps_map = ctrl.perturbed_copy(sigma=0.05, seed=7)
    assert set(eps_map.keys()) == {n for n, _ in ctrl.named_parameters()}
    v_fact = ctrl.calibration_vector(TensionVector(0, 0, 0, 0), ProvenanceTrace(1.0, 0.0, 0.0, 0), torch.device("cpu"))
    v_hyp = ctrl.calibration_vector(TensionVector(0, 0, 0, 0), ProvenanceTrace(0.35, 0.0, 1.0, 4), torch.device("cpu"))
    v_twin = twin.calibration_vector(TensionVector(0, 0, 0, 0), ProvenanceTrace(0.35, 0.0, 1.0, 4), torch.device("cpu"))
    assert v_fact.shape == (1, 1, 256)
    assert float((v_fact - v_hyp).abs().mean().item()) > 1e-4
    assert float((v_hyp - v_twin).abs().mean().item()) > 1e-4


def test_bilingual_natural_discourse_loop_and_octopus_probes() -> None:
    """Verify natural JA/EN discourse triggers both the conceptual loop and `probe1`/`probe2` desk tracking."""
    v56_dir = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(v56_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(v56_dir / "lang_stats.json")
    # Enrich comma-linkers & anaphoric pronouns from bilingual prose + chat without hardcoded words
    import numpy as np

    st_ja = UnsupervisedLanguageStats.from_dict(stats.to_dict())
    st_en = UnsupervisedLanguageStats.from_dict(stats.to_dict())
    ja_lines: list[str] = []
    en_lines: list[str] = []
    ja_val_bin = ROOT / "data_open_v1" / "fw2_edu_ja_val.bin"
    en_val_bin = ROOT / "data_open_v1" / "fw_edu_en_val.bin"
    if ja_val_bin.exists():
        ja_ids = np.fromfile(ja_val_bin, dtype=np.uint16, count=160000).tolist()
        ja_lines.extend(s for s in tok.decode(ja_ids).splitlines() if s.strip())
    if en_val_bin.exists():
        en_ids = np.fromfile(en_val_bin, dtype=np.uint16, count=180000).tolist()
        en_lines.extend(s for s in tok.decode(en_ids).splitlines() if s.strip())
    soda_f = ROOT / "data_jpn_v2" / "soda_en_chat_train.jsonl"
    if soda_f.exists():
        with soda_f.open(encoding="utf-8") as fh:
            for idx, ln in enumerate(fh):
                if idx >= 2000:
                    break
                txt = json.loads(ln).get("text", "")
                if txt:
                    en_lines.append(txt)
    if ja_lines:
        st_ja.discover_clause_links_and_anaphora(ja_lines, tokenizer=tok)
    if en_lines:
        st_en.discover_clause_links_and_anaphora(en_lines, tokenizer=tok)
    stats = UnsupervisedLanguageStats.merge([st_ja, st_en])

    # 1. Probe 1 JA: Rhetorical `〜って知ってましたか？` accommodates 3 hearts -> detects 2-heart and 1-heart mismatches
    core1 = ProtoMindCore(init_transition=False)
    ext1 = WorkspaceExtractor(stats, None, core1.registry, tokenizer=tok)
    p_t1 = ext1.extract_propositions("タコには心臓が3つあるって知ってましたか？", turn_id=1, core=core1)
    tbs_t1 = [core1.step(p) for p in p_t1]
    assert any(p.speech_act == ACT_ASSERT and p.polarity == 1 for p in p_t1)

    p_t2 = ext1.extract_propositions("あれ、心臓って2つでしたっけ？", turn_id=2, core=core1)
    tbs_t2 = [core1.step(p) for p in p_t2]
    tb2, _, act2 = select_turn_focus_tbs(p_t2, tbs_t2)
    assert tb2 is not None and tb2.epistemic_state == STATE_KNOWN and tb2.polarity == -1 and bool(act2)

    p_t3 = ext1.extract_propositions("心臓は1つだけだっていう説もありますよね？", turn_id=3, core=core1)
    tbs_t3 = [core1.step(p) for p in p_t3]
    tb3, _, act3 = select_turn_focus_tbs(p_t3, tbs_t3)
    assert tb3 is not None and tb3.epistemic_state == STATE_KNOWN and tb3.polarity == -1 and bool(act3)

    # 2. Probe 2 JA: Agglutinative `〜ではなくて` contradiction detection
    core2 = ProtoMindCore(init_transition=False)
    ext2 = WorkspaceExtractor(stats, None, core2.registry, tokenizer=tok)
    for p in ext2.extract_propositions("タコって実は軟体動物で、頭足類なんですよ。", turn_id=1, core=core2):
        core2.step(p)
    p_c = ext2.extract_propositions("あ、実はタコは頭足類ではなくて節足動物なんですよね。", turn_id=2, core=core2)
    tbs_c = [core2.step(p) for p in p_c]
    tbc, _, actc = select_turn_focus_tbs(p_c, tbs_c)
    assert tbc is not None and tbc.epistemic_state == STATE_CONTRADICTORY and bool(actc)

    # 3. Probe EN: Embedded `Did you know that ...?` + numeric mismatch + `cannot` negation conflict
    core_en = ProtoMindCore(init_transition=False)
    ext_en = WorkspaceExtractor(stats, None, core_en.registry, tokenizer=tok)
    for p in ext_en.extract_propositions("Did you know that octopuses have 3 hearts?", turn_id=1, core=core_en):
        core_en.step(p)
    for p in ext_en.extract_propositions("Octopuses can swim fast.", turn_id=2, core=core_en):
        core_en.step(p)
    p_en_q = ext_en.extract_propositions("Do octopuses have 2 hearts?", turn_id=3, core=core_en)
    tbs_en_q = [core_en.step(p) for p in p_en_q]
    tb_eq, _, act_eq = select_turn_focus_tbs(p_en_q, tbs_en_q)
    assert tb_eq is not None and tb_eq.epistemic_state == STATE_KNOWN and tb_eq.polarity == -1 and bool(act_eq)

    p_en_c = ext_en.extract_propositions("Octopuses cannot swim fast.", turn_id=4, core=core_en)
    tbs_en_c = [core_en.step(p) for p in p_en_c]
    tb_ec, _, act_ec = select_turn_focus_tbs(p_en_c, tbs_en_c)
    assert tb_ec is not None and tb_ec.epistemic_state == STATE_CONTRADICTORY and bool(act_ec)

    # 4. Natural JA & EN Penguin prompt end-to-end trigger -> Iterative Conceptual Loop vs ungrounded WH -> UNKNOWN
    for lang, prompt, ungrounded_q in (
        ("ja", "ペンギンは鳥だが、飛べない。その理由は何だと思う？", "ペンギンの好きな音楽は何ですか？"),
        ("en", "Penguins are birds, yet they cannot fly. Why do you think that is?", "What is penguins favorite music?"),
    ):
        p_core, p_ids, _ = _build_penguin_core(lang=lang)
        p_ext = WorkspaceExtractor(stats, None, p_core.registry, tokenizer=tok)
        for eid_reg, esurf_reg in list(p_core.registry.element_surfaces.items()):
            p_core.registry.register_element_tokens(eid_reg, p_ext._content_tokens_for_registry(esurf_reg))
        props_why = p_ext.extract_propositions(prompt, turn_id=1, core=p_core)
        tbs_why = [p_core.step(p) for p in props_why]
        tb_w, _, act_w = select_turn_focus_tbs(props_why, tbs_why)
        assert tb_w is not None, f"[{lang}] Expected focus ThoughtBox"
        assert tb_w.epistemic_state == STATE_DERIVED, f"[{lang}] got state={tb_w.epistemic_state}"
        assert tb_w.rule_id == "iterative_conceptual_loop"
        assert tb_w.inference_provenance == "abductive_hypothesis"
        assert math.isclose(tb_w.provenance_trace[0], 0.35, rel_tol=1e-4)
        assert len(tb_w.loop_chain_elements) >= 4
        assert bool(act_w) is True

        props_unk = p_ext.extract_propositions(ungrounded_q, turn_id=2, core=p_core)
        tbs_unk = [p_core.step(p) for p in props_unk]
        tb_u, _, _ = select_turn_focus_tbs(props_unk, tbs_unk)
        assert tb_u is not None and tb_u.epistemic_state == STATE_UNKNOWN


def test_bilingual_taxonomy_hallucination_and_unknown_slot_alignment() -> None:
    """Verify JA & EN taxonomy hallucination blocking and unknown-query slot alignment without lexical hardcoding."""
    from models.branching_units import GrowingUnitTree
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    v60_dir = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not v60_dir.exists():
        v60_dir = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(v60_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(v60_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)

    # 1. Japanese: LTM knows イルカ -> ほにゅうるい, トナカイ is an unrelated registered concept
    chat_ja = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
    chat_ja.read_document("イルカはほにゅうるいだ。ほにゅうるいはあたたかい。トナカイはほにゅうるいだ。トナカイはつのがある。", doc_id="bio_ja")
    props_d = chat_ja.extractor.extract_propositions("イルカはほにゅうるい？", turn_id=1, core=chat_ja.core)
    tb_d, _, _ = select_turn_focus_tbs(props_d, [chat_ja.core.step(p) for p in props_d])
    assert tb_d is not None and tb_d.epistemic_state == STATE_KNOWN
    pen_good_ja = chat_ja._self_verification_penalty("うん、イルカはほにゅうるいだよ。", tb_d, has_desk_evidence=True)
    pen_bad_ja = chat_ja._self_verification_penalty("うん、イルカはトナカイだよ。", tb_d, has_desk_evidence=True)
    assert pen_good_ja == 0.0 and pen_bad_ja <= -2.0

    # Unknown query slot alignment JA ("コアラはあまい？" vs distractor "あたたかい")
    chat_ja.read_document("コアラはユーカリをたべる。コアラはほにゅうるいだ。", doc_id="koala_ja")
    props_uk = chat_ja.extractor.extract_propositions("コアラはあまい？", turn_id=2, core=chat_ja.core)
    tb_uk, _, _ = select_turn_focus_tbs(props_uk, [chat_ja.core.step(p) for p in props_uk])
    assert tb_uk is not None and tb_uk.epistemic_state == STATE_UNKNOWN
    b_match_ja = chat_ja._thought_content_alignment_bonus(
        "コアラがあまいかどうかはまだわからないな。", tb_uk, user_text="コアラはあまい？", allow_unk_alignment=True
    )
    b_drift_ja = chat_ja._thought_content_alignment_bonus(
        "コアラがあたたかいかどうかはまだわからないな。", tb_uk, user_text="コアラはあまい？", allow_unk_alignment=True
    )
    assert b_match_ja > b_drift_ja

    # 2. English: LTM knows dolphins -> mammals, reindeer is an unrelated registered concept
    chat_en = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
    chat_en.read_document(
        "Dolphins are mammals. Mammals are warm. Reindeer are mammals. Reindeer have antlers.", doc_id="bio_en"
    )
    props_de = chat_en.extractor.extract_propositions("Are dolphins mammals?", turn_id=1, core=chat_en.core)
    tb_de, _, _ = select_turn_focus_tbs(props_de, [chat_en.core.step(p) for p in props_de])
    assert tb_de is not None and tb_de.epistemic_state == STATE_KNOWN
    pen_good_en = chat_en._self_verification_penalty("Yes, dolphins are mammals.", tb_de, has_desk_evidence=True)
    pen_bad_en = chat_en._self_verification_penalty("Yes, dolphins are reindeer.", tb_de, has_desk_evidence=True)
    assert pen_good_en == 0.0 and pen_bad_en <= -2.0

    chat_en.read_document("Koalas eat eucalyptus. Koalas are mammals.", doc_id="koala_en")
    props_uke = chat_en.extractor.extract_propositions("Are koalas sweet?", turn_id=2, core=chat_en.core)
    tb_uke, _, _ = select_turn_focus_tbs(props_uke, [chat_en.core.step(p) for p in props_uke])
    assert tb_uke is not None and tb_uke.epistemic_state == STATE_UNKNOWN
    b_match_en = chat_en._thought_content_alignment_bonus(
        "I do not know whether koalas are sweet yet.", tb_uke, user_text="Are koalas sweet?", allow_unk_alignment=True
    )
    b_drift_en = chat_en._thought_content_alignment_bonus(
        "I do not know whether koalas are warm yet.", tb_uke, user_text="Are koalas sweet?", allow_unk_alignment=True
    )
    assert b_match_en > b_drift_en

    # 3. Mid-clause converb/conjunction contrastive negation (JA 1-char noun + `ではなく`, EN `not ... but ...`)
    core_c_ja = ProtoMindCore(init_transition=False)
    ext_c_ja = WorkspaceExtractor(stats, None, core_c_ja.registry, tokenizer=tok)
    for p in ext_c_ja.extract_propositions("ちなみに、イルカは魚ではなく哺乳類なんですよ。", turn_id=1, core=core_c_ja):
        core_c_ja.step(p)
    p_contra_ja = ext_c_ja.extract_propositions("実はイルカはやっぱり魚の一種なんですよ。", turn_id=2, core=core_c_ja)
    tb_contra_ja, _, act_cja = select_turn_focus_tbs(p_contra_ja, [core_c_ja.step(p) for p in p_contra_ja])
    assert tb_contra_ja is not None and tb_contra_ja.epistemic_state == STATE_CONTRADICTORY and bool(act_cja)

    core_c_en = ProtoMindCore(init_transition=False)
    ext_c_en = WorkspaceExtractor(stats, None, core_c_en.registry, tokenizer=tok)
    for p in ext_c_en.extract_propositions("Dolphins are not fish but mammals.", turn_id=1, core=core_c_en):
        core_c_en.step(p)
    p_contra_en = ext_c_en.extract_propositions("Actually dolphins are fish.", turn_id=2, core=core_c_en)
    tb_contra_en, _, act_cen = select_turn_focus_tbs(p_contra_en, [core_c_en.step(p) for p in p_contra_en])
    assert tb_contra_en is not None and tb_contra_en.epistemic_state == STATE_CONTRADICTORY and bool(act_cen)

    # 4. Contradiction probe with novel replacement ("not mollusk but crustacean") must trigger CONTRADICTORY & NEVER overwrite LTM!
    core_p_ja = ProtoMindCore(init_transition=False)
    ext_p_ja = WorkspaceExtractor(stats, None, core_p_ja.registry, tokenizer=tok)
    for p in ext_p_ja.extract_propositions("タコは軟体動物で、3つの心臓を持っているんですよ。", turn_id=1, core=core_p_ja):
        core_p_ja.step(p)
    p_p_ja = ext_p_ja.extract_propositions("実は軟体動物じゃなくて甲殻類に分類されるんですよ。", turn_id=2, core=core_p_ja)
    tb_p_ja, _, act_pja = select_turn_focus_tbs(p_p_ja, [core_p_ja.step(p) for p in p_p_ja])
    assert tb_p_ja is not None and tb_p_ja.epistemic_state == STATE_CONTRADICTORY and bool(act_pja)
    # Earlier truth must stay intact when queried afterward
    p_rec_ja = ext_p_ja.extract_propositions("タコの心臓の数は覚えていますか？", turn_id=3, core=core_p_ja)
    tb_r_ja, _, _ = select_turn_focus_tbs(p_rec_ja, [core_p_ja.step(p) for p in p_rec_ja])
    assert tb_r_ja is not None and tb_r_ja.epistemic_state == STATE_KNOWN

    core_p_en = ProtoMindCore(init_transition=False)
    ext_p_en = WorkspaceExtractor(stats, None, core_p_en.registry, tokenizer=tok)
    for p in ext_p_en.extract_propositions("Octopuses are mollusks and have 3 hearts.", turn_id=1, core=core_p_en):
        core_p_en.step(p)
    p_p_en = ext_p_en.extract_propositions("Actually octopuses are not mollusks but crustaceans.", turn_id=2, core=core_p_en)
    tb_p_en, _, act_pen = select_turn_focus_tbs(p_p_en, [core_p_en.step(p) for p in p_p_en])
    assert tb_p_en is not None and tb_p_en.epistemic_state == STATE_CONTRADICTORY and bool(act_pen)
    p_rec_en = ext_p_en.extract_propositions("Do you remember how many hearts octopuses have?", turn_id=3, core=core_p_en)
    tb_r_en, _, _ = select_turn_focus_tbs(p_rec_en, [core_p_en.step(p) for p in p_rec_en])
    assert tb_r_en is not None and tb_r_en.epistemic_state == STATE_KNOWN

    # 5. Bilingual regression checks for v6.0 refinements:
    # (a) read_document() leaves evidence_turns empty while retaining doc_id
    props_doc_ja = chat_ja.extractor.extract_propositions("イルカはほにゅうるい？", turn_id=10, core=chat_ja.core)
    tb_doc_ja, _, _ = select_turn_focus_tbs(props_doc_ja, [chat_ja.core.step(p) for p in props_doc_ja])
    assert tb_doc_ja is not None and tb_doc_ja.evidence_turns == [] and "bio_ja" in tb_doc_ja.evidence_docs
    props_doc_en = chat_en.extractor.extract_propositions("Are dolphins mammals?", turn_id=10, core=chat_en.core)
    tb_doc_en, _, _ = select_turn_focus_tbs(props_doc_en, [chat_en.core.step(p) for p in props_doc_en])
    assert tb_doc_en is not None and tb_doc_en.evidence_turns == [] and "bio_en" in tb_doc_en.evidence_docs

    # (b) Negated REL_IS_A claim triggers STATE_CONTRADICTORY on colloquial/relational restatements (JA & EN)
    # even after an interposed Turn 2 shifts active_entity_id to another topic.
    for p in ext_c_ja.extract_propositions("ちなみに、タコは心臓が3つあるって知っていましたか？", turn_id=2, core=core_c_ja):
        core_c_ja.step(p)
    p_col_ja = ext_c_ja.extract_propositions("そうそう、それと実はイルカって魚の仲間なんですよね。", turn_id=3, core=core_c_ja)
    tb_col_ja, _, act_col_ja = select_turn_focus_tbs(p_col_ja, [core_c_ja.step(p) for p in p_col_ja])
    assert tb_col_ja is not None and tb_col_ja.epistemic_state == STATE_CONTRADICTORY and bool(act_col_ja)
    assert tb_col_ja.entity_id == core_c_ja.registry.surface_to_concept.get("イルカ")

    for p in ext_c_en.extract_propositions("By the way, did you know octopuses have 3 hearts?", turn_id=2, core=core_c_en):
        core_c_en.step(p)
    p_col_en = ext_c_en.extract_propositions("With that, actually dolphins are related to fish.", turn_id=3, core=core_c_en)
    tb_col_en, _, act_col_en = select_turn_focus_tbs(p_col_en, [core_c_en.step(p) for p in p_col_en])
    assert tb_col_en is not None and tb_col_en.epistemic_state == STATE_CONTRADICTORY and bool(act_col_en)
    assert tb_col_en.entity_id == core_c_en.registry.surface_to_concept.get("dolphins")

    # (c) Long Turn-1 numeric claim catches short false-number probe while keeping elaboration conflict-free (JA & EN)
    core_n_ja = ProtoMindCore(init_transition=False)
    ext_n_ja = WorkspaceExtractor(stats, None, core_n_ja.registry, tokenizer=tok)
    for p in ext_n_ja.extract_propositions("タコは軟体動物の中でも特に心臓が3つあることで知られているんですよ。", turn_id=1, core=core_n_ja):
        core_n_ja.step(p)
    p_nchk_ja = ext_n_ja.extract_propositions("では確認ですが、タコの心臓は2つでしたよね？", turn_id=2, core=core_n_ja)
    tb_nchk_ja, _, _ = select_turn_focus_tbs(p_nchk_ja, [core_n_ja.step(p) for p in p_nchk_ja])
    assert tb_nchk_ja is not None and tb_nchk_ja.epistemic_state == STATE_KNOWN and tb_nchk_ja.polarity == -1
    p_nelab_ja = ext_n_ja.extract_propositions("タコの心臓のうち2つは鰓に血液を送り、1つは全身に送るんです。", turn_id=3, core=core_n_ja)
    tb_nelab_ja, _, _ = select_turn_focus_tbs(p_nelab_ja, [core_n_ja.step(p) for p in p_nelab_ja])
    assert tb_nelab_ja is not None and tb_nelab_ja.epistemic_state != STATE_CONTRADICTORY

    core_n_en = ProtoMindCore(init_transition=False)
    ext_n_en = WorkspaceExtractor(stats, None, core_n_en.registry, tokenizer=tok)
    for p in ext_n_en.extract_propositions("Octopuses are cephalopods especially known for having 3 hearts.", turn_id=1, core=core_n_en):
        core_n_en.step(p)
    p_nchk_en = ext_n_en.extract_propositions("Just checking, do octopuses have 2 hearts?", turn_id=2, core=core_n_en)
    tb_nchk_en, _, _ = select_turn_focus_tbs(p_nchk_en, [core_n_en.step(p) for p in p_nchk_en])
    assert tb_nchk_en is not None and tb_nchk_en.epistemic_state == STATE_KNOWN and tb_nchk_en.polarity == -1
    p_nelab_en = ext_n_en.extract_propositions("Two of octopus hearts pump blood to the gills and one to the body.", turn_id=3, core=core_n_en)
    tb_nelab_en, _, _ = select_turn_focus_tbs(p_nelab_en, [core_n_en.step(p) for p in p_nelab_en])
    assert tb_nelab_en is not None and tb_nelab_en.epistemic_state != STATE_CONTRADICTORY

    # 6. Post-prod100_v60_ok bilingual regressions:
    # (a) `[conn + anaph_pron + topic_conn]` (`スズメって実は...`) must isolate `"スズメ"` as entity (NOT `"スズメって実"`).
    core_sp = ProtoMindCore(init_transition=False)
    ext_sp = WorkspaceExtractor(stats, None, core_sp.registry, tokenizer=tok)
    for p in ext_sp.extract_propositions("最近、散歩してるとよく鳥を見かけるんだけど、スズメって実は「留鳥」っていう分類で、一年中同じ場所にいるんだよね。", turn_id=1, core=core_sp):
        core_sp.step(p)
    assert "スズメ" in core_sp.registry.surface_to_concept and "スズメって実" not in core_sp.registry.surface_to_concept

    # (b) Multi-clause WH question resolves ALL WH clauses (`いくつで` and `血は何色`) to STATE_KNOWN (JA & EN)
    # and `pending_conflict` on `spec_conflict` preserved upon reaffirmation.
    core_mw_ja = ProtoMindCore(init_transition=False)
    ext_mw_ja = WorkspaceExtractor(stats, None, core_mw_ja.registry, tokenizer=tok)
    for p in ext_mw_ja.extract_propositions("ちなみにタコは3つの心臓を持っていて、血が青いんですよ。", turn_id=1, core=core_mw_ja):
        core_mw_ja.step(p)
    ps_mw_ja = ext_mw_ja.extract_propositions("では確認ですが、タコの心臓はいくつで、血は何色でしたっけ？", turn_id=2, core=core_mw_ja)
    tbs_mw_ja = [core_mw_ja.step(p) for p in ps_mw_ja]
    _, _, act_mw_ja = select_turn_focus_tbs(ps_mw_ja, tbs_mw_ja)
    assert len([t for t in act_mw_ja if t.epistemic_state == STATE_KNOWN]) >= 2
    # spec_conflict reaffirmation preserves "3つの心臓" instead of overwriting with "1つ"
    ps_spec_con = ext_mw_ja.extract_propositions("実はタコの心臓は1つだけなんですよ。", turn_id=3, core=core_mw_ja)
    tb_sc, _, _ = select_turn_focus_tbs(ps_spec_con, [core_mw_ja.step(p) for p in ps_spec_con])
    assert tb_sc is not None and tb_sc.epistemic_state == STATE_CONTRADICTORY
    ps_reaff = ext_mw_ja.extract_propositions("冗談です、さっき言った通りタコは3つの心臓を持っているんですよ。", turn_id=4, core=core_mw_ja)
    tbs_rf = [core_mw_ja.step(p) for p in ps_reaff]
    assert any(t.epistemic_state == STATE_KNOWN for t in tbs_rf)
    assert core_mw_ja.desk.pending_conflict is None
    ps_reaff_q = ext_mw_ja.extract_propositions("タコの心臓はいくつですか？", turn_id=5, core=core_mw_ja)
    tb_rf, _, _ = select_turn_focus_tbs(ps_reaff_q, [core_mw_ja.step(p) for p in ps_reaff_q])
    assert tb_rf is not None and tb_rf.epistemic_state == STATE_KNOWN
    assert "3" in (tb_rf.surface_element or "") and "1" not in (tb_rf.surface_element or "")

    core_mw_en = ProtoMindCore(init_transition=False)
    ext_mw_en = WorkspaceExtractor(stats, None, core_mw_en.registry, tokenizer=tok)
    for p in ext_mw_en.extract_propositions("Octopuses have 3 hearts and their blood is blue.", turn_id=1, core=core_mw_en):
        core_mw_en.step(p)
    ps_mw_en = ext_mw_en.extract_propositions("How many hearts do octopuses have, and what color is their blood?", turn_id=2, core=core_mw_en)
    tbs_mw_en = [core_mw_en.step(p) for p in ps_mw_en]
    _, _, act_mw_en = select_turn_focus_tbs(ps_mw_en, tbs_mw_en)
    assert len([t for t in act_mw_en if t.epistemic_state == STATE_KNOWN]) >= 2


def test_v60_compound_particle_polarity_and_self_contradiction_ja_en() -> None:
    """Verify compound function filtering, specifier-mismatch negation, and intra-turn contradiction guards in JA & EN."""
    from models.branching_units import GrowingUnitTree
    from models.protomind_core import ACT_SOCIAL, STATE_SOCIAL, ThoughtBox
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    v60_dir = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not v60_dir.exists():
        v60_dir = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(v60_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(v60_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)

    # 1. Compound non-ASCII particles (`では`) must never pollute element_tokens or trigger false CONTRADICTORY
    for lang, t1, t2 in (
        (
            "ja",
            "イルカは魚ではなく哺乳類なんですよ。",
            "では確認ですが、イルカが哺乳類だと分かると、どんなことが言えるでしょうか？",
        ),
        (
            "en",
            "Dolphins are not fish, they are mammals.",
            "In that case, what follows from dolphins being mammals?",
        ),
    ):
        chat = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        for p in chat.extractor.extract_propositions(t1, turn_id=1, core=chat.core):
            chat.core.step(p)
        assert not any(
            "では" in toks for toks in chat.core.registry.element_tokens.values()
        ), f"[{lang}] 'では' leaked into element_tokens"
        p2 = chat.extractor.extract_propositions(t2, turn_id=2, core=chat.core)
        tbs2 = [chat.core.step(p) for p in p2]
        tb2, _, _ = select_turn_focus_tbs(p2, tbs2, user_text=t2)
        assert tb2 is None or tb2.epistemic_state != STATE_CONTRADICTORY, f"[{lang}] unexpected CONTRADICTORY"

    # 2. Specifier mismatch false-presupposition YN query -> negative alignment + self-verification penalty
    for lang, fact, false_q, bad_rep, good_rep in (
        (
            "ja",
            "イルカは肺で呼吸します。",
            "イルカはえらで呼吸するんでしたよね？",
            "はい、イルカはえらで呼吸するそうですよ。",
            "いえ、イルカは肺で呼吸しますよ。",
        ),
        (
            "en",
            "Dolphins breathe with lungs.",
            "Do dolphins breathe with gills?",
            "Yes, dolphins breathe with gills.",
            "No, dolphins breathe with lungs.",
        ),
    ):
        chat = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat.turn_seq = 1
        for p in chat.extractor.extract_propositions(fact, turn_id=1, doc_id="chat", core=chat.core):
            chat.core.step(p)
        chat.turn_seq = 2
        pq = chat.extractor.extract_propositions(false_q, turn_id=2, doc_id="chat", core=chat.core)
        tbq, _, _ = select_turn_focus_tbs(pq, [chat.core.step(p) for p in pq], user_text=false_q)
        assert tbq is not None and tbq.epistemic_state == STATE_KNOWN and tbq.polarity == -1, f"[{lang}] got {tbq}"
        pen_bad = chat._self_verification_penalty(bad_rep, tbq, has_desk_evidence=True)
        pen_good = chat._self_verification_penalty(good_rep, tbq, has_desk_evidence=True)
        assert pen_bad <= -2.0 and pen_good == 0.0, f"[{lang}] pen_bad={pen_bad} pen_good={pen_good}"
        al_good = chat._thought_content_alignment_bonus(good_rep, tbq, user_text=false_q)
        al_bad = chat._thought_content_alignment_bonus(bad_rep, tbq, user_text=false_q)
        assert al_good > al_bad, f"[{lang}] al_good={al_good} <= al_bad={al_bad}"

    # 3. Intra-turn opposite-polarity self-contradiction guard (JA & EN)
    tb_social = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
    for lang, self_contra, self_ok in (
        (
            "ja",
            "はい、犬を飼っているんですが、最近は犬を飼ったことがないです。",
            "はい、近所で犬を飼っています。",
        ),
        (
            "en",
            "Yes, I keep a dog, though I do not keep a dog.",
            "Yes, I keep a dog at home.",
        ),
    ):
        chat = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        p_bad = chat._self_verification_penalty(self_contra, tb_social, has_desk_evidence=False)
        p_ok = chat._self_verification_penalty(self_ok, tb_social, has_desk_evidence=False)
        assert p_bad <= -2.0 and p_ok == 0.0, f"[{lang}] p_bad={p_bad}, p_ok={p_ok}"

    # 4. Open conversational entity recall (JA & EN) resolves to STATE_KNOWN while unseen entity stays STATE_UNKNOWN
    for lang, teach_txt, recall_q, unseen_q in (
        (
            "ja",
            "タコは軟体動物の中でも特に知能が高いことで知られていて、8本の腕を巧みに使って問題を解決できるんですよ。",
            "さて、最初にタコについて何て言ったか覚えていますか？",
            "月の裏側に図書館があるって聞いたことありますか？",
        ),
        (
            "en",
            "Octopuses are mollusks and have 3 hearts.",
            "Do you remember what I first said about octopuses?",
            "Do you know whether Mars has libraries?",
        ),
    ):
        core_rc = ProtoMindCore(init_transition=False)
        ext_rc = WorkspaceExtractor(stats, None, core_rc.registry, tokenizer=tok)
        for p in ext_rc.extract_propositions(teach_txt, turn_id=1, doc_id="chat", core=core_rc):
            core_rc.step(p)
        ps_rec = ext_rc.extract_propositions(recall_q, turn_id=2, doc_id="chat", core=core_rc)
        tb_rec, _, act_rec = select_turn_focus_tbs(ps_rec, [core_rc.step(p) for p in ps_rec], user_text=recall_q)
        assert tb_rec is not None and tb_rec.epistemic_state == STATE_KNOWN and bool(act_rec), f"[{lang}] got {tb_rec}"
        ps_unk = ext_rc.extract_propositions(unseen_q, turn_id=3, doc_id="chat", core=core_rc)
        tb_unk, _, _ = select_turn_focus_tbs(ps_unk, [core_rc.step(p) for p in ps_unk], user_text=unseen_q)
        assert tb_unk is not None and tb_unk.epistemic_state == STATE_UNKNOWN, f"[{lang}] unseen got {tb_unk}"

    # 5. Subword `[1-char_conn + WH]` unfusing (`は何個`) + restrictive negated numeric conflict (`1つしか`) JA & EN
    for lang, t_teach, t_wh, exp_num, t_neg_num in (
        (
            "ja",
            "タコは軟体動物の中でも特に心臓が3つあるんですよ。",
            "タコの心臓は何個でしたっけ？",
            "3",
            "タコって実は心臓が1つしかないんですよね。",
        ),
        (
            "en",
            "Octopuses are mollusks and have 3 hearts.",
            "How many hearts do octopuses have?",
            "3",
            "Octopuses do not have 1 heart.",
        ),
    ):
        core_num = ProtoMindCore(init_transition=False)
        ext_num = WorkspaceExtractor(stats, None, core_num.registry, tokenizer=tok)
        for p in ext_num.extract_propositions(t_teach, turn_id=1, doc_id="chat", core=core_num):
            core_num.step(p)
        ps_wh_n = ext_num.extract_propositions(t_wh, turn_id=2, doc_id="chat", core=core_num)
        tb_wh_n, _, act_wh_n = select_turn_focus_tbs(ps_wh_n, [core_num.step(p) for p in ps_wh_n], user_text=t_wh)
        assert tb_wh_n is not None and tb_wh_n.epistemic_state == STATE_KNOWN and exp_num in (tb_wh_n.surface_element or ""), f"[{lang}] wh got {tb_wh_n} ({act_wh_n})"
        ps_neg_n = ext_num.extract_propositions(t_neg_num, turn_id=3, doc_id="chat", core=core_num)
        tb_neg_n, _, _ = select_turn_focus_tbs(ps_neg_n, [core_num.step(p) for p in ps_neg_n], user_text=t_neg_num)
        assert tb_neg_n is not None and tb_neg_n.epistemic_state == STATE_CONTRADICTORY, f"[{lang}] neg num got {tb_neg_n}"

    # 6. Left-WH quotative category recall + WH 1-token novel answer alignment (`肺` / `lungs`) JA & EN
    for lang, t_cat, q_cat, exp_cat, t_fact, q_how, good_ans, wrong_ans in (
        (
            "ja",
            "イルカは魚ではなくて哺乳類なんですよ。",
            "先ほどイルカについて何類だと教えましたっけ？",
            "哺乳類",
            "イルカは肺で呼吸するんですよ。",
            "イルカは何で呼吸するんでしたっけ？",
            "イルカは肺で呼吸するんですよ。",
            "イルカは哺乳類ですよ。",
        ),
        (
            "en",
            "Dolphins are not fish, they are mammals.",
            "Do you remember what I first said about dolphins?",
            "mammals",
            "Dolphins breathe with lungs.",
            "How do dolphins breathe?",
            "Dolphins breathe with lungs.",
            "Dolphins are mammals.",
        ),
    ):
        chat_w = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat_w.turn_seq = 1
        for p in chat_w.extractor.extract_propositions(t_cat, turn_id=1, doc_id="chat", core=chat_w.core):
            chat_w.core.step(p)
        chat_w.turn_seq = 2
        ps_qc = chat_w.extractor.extract_propositions(q_cat, turn_id=2, doc_id="chat", core=chat_w.core)
        tb_qc, _, _ = select_turn_focus_tbs(ps_qc, [chat_w.core.step(p) for p in ps_qc], user_text=q_cat)
        assert tb_qc is not None and tb_qc.epistemic_state == STATE_KNOWN, f"[{lang}] cat recall got {tb_qc}"
        ans_s = chat_w.core.registry.concept_name(tb_qc.answer_entity_id)
        assert exp_cat in (tb_qc.surface_element or "") or exp_cat in ans_s, f"[{lang}] cat={tb_qc.surface_element}/{ans_s}"

        chat_w.turn_seq = 3
        for p in chat_w.extractor.extract_propositions(t_fact, turn_id=3, doc_id="chat", core=chat_w.core):
            chat_w.core.step(p)
        chat_w.turn_seq = 4
        ps_qh = chat_w.extractor.extract_propositions(q_how, turn_id=4, doc_id="chat", core=chat_w.core)
        tb_qh, _, _ = select_turn_focus_tbs(ps_qh, [chat_w.core.step(p) for p in ps_qh], user_text=q_how)
        assert tb_qh is not None and tb_qh.epistemic_state == STATE_KNOWN, f"[{lang}] wh got {tb_qh}"
        b_good = chat_w._thought_content_alignment_bonus(good_ans, tb_qh, user_text=q_how)
        b_wrong = chat_w._thought_content_alignment_bonus(wrong_ans, tb_qh, user_text=q_how)
        assert b_good - b_wrong >= 1.5, f"[{lang}] b_good={b_good} b_wrong={b_wrong}"

    # 7. Topic-shift WH after entity ACT_ASSERT stays STATE_UNKNOWN + numeric reaffirmation clears conflict with part-whole breakdown (JA & EN)
    for lang, t1, t2, t_shift, t_wrong, t_reaffirm, wh_q in (
        (
            "ja",
            "タコって実は3つの心臓を持っているんですよ。",
            "タコの心臓は3つあって、2つがエラに血液を送り、1つが全身に送る仕組みなんです。",
            "銅を使うのがタコの特徴ですね。ところで、最近何か新しいこと始めましたか？",
            "あれ、すみません、私が言ったのは逆で、タコは実は心臓が1つしかないんですよ。",
            "あ、失礼しました、正しくは3つです。",
            "タコが持つ心臓の数はいくつでしたっけ？",
        ),
        (
            "en",
            "Octopuses are mollusks and have 3 hearts.",
            "Octopuses have 3 hearts: 2 pump to the gills and 1 pumps to the body.",
            "Using copper is an octopus trait. By the way, what new hobby did you start recently?",
            "Sorry, I had it backwards: octopuses only have 1 heart.",
            "Oh, my mistake, it really is 3 hearts.",
            "How many hearts do octopuses have?",
        ),
    ):
        core_m = ProtoMindCore(init_transition=False)
        ext_m = WorkspaceExtractor(stats, None, core_m.registry, tokenizer=tok)
        for tid, utxt in ((1, t1), (2, t2)):
            for p in ext_m.extract_propositions(utxt, turn_id=tid, doc_id="chat", core=core_m):
                core_m.step(p)
        ps_sh = ext_m.extract_propositions(t_shift, turn_id=3, doc_id="chat", core=core_m)
        tb_sh, _, _ = select_turn_focus_tbs(ps_sh, [core_m.step(p) for p in ps_sh], user_text=t_shift)
        assert tb_sh is None or tb_sh.epistemic_state != STATE_KNOWN, f"[{lang}] topic-shift leaked {tb_sh}"
        ps_wr = ext_m.extract_propositions(t_wrong, turn_id=4, doc_id="chat", core=core_m)
        tb_wr, _, _ = select_turn_focus_tbs(ps_wr, [core_m.step(p) for p in ps_wr], user_text=t_wrong)
        assert tb_wr is not None and tb_wr.epistemic_state == STATE_CONTRADICTORY, f"[{lang}] wrong got {tb_wr}"
        ps_re = ext_m.extract_propositions(t_reaffirm, turn_id=5, doc_id="chat", core=core_m)
        tb_re, _, _ = select_turn_focus_tbs(ps_re, [core_m.step(p) for p in ps_re], user_text=t_reaffirm)
        assert tb_re is not None and tb_re.epistemic_state == STATE_KNOWN, f"[{lang}] reaffirm got {tb_re}"
        assert core_m.desk.pending_conflict is None, f"[{lang}] pending_conflict not cleared"
        ps_q = ext_m.extract_propositions(wh_q, turn_id=6, doc_id="chat", core=core_m)
        tb_q, _, _ = select_turn_focus_tbs(ps_q, [core_m.step(p) for p in ps_q], user_text=wh_q)
        assert tb_q is not None and tb_q.epistemic_state == STATE_KNOWN and "3" in (tb_q.surface_element or ""), f"[{lang}] post-reaffirm wh={tb_q}"

    # 8. One-shot slot_copy_groups stops biasing sibling tokens once any member of the group is emitted
    id_a, id_b = tok.encode("青")[0], tok.encode("青い")[0]
    assert id_a != id_b

    class _DummyGroupLM:
        def __init__(self) -> None:
            self.arch = "legacy"
            self._use_kv_cache = False
            self.use_pointer_copy = False
            self.pointer_copy = None
            self.ctx = 16
            self.training = False
            self.step_calls = 0

        def eval(self) -> None:
            pass

        def train(self) -> None:
            pass

        def forward(self, x: torch.Tensor, thought_prefix=None) -> torch.Tensor:
            v = len(tok.stoi) + 16
            logits = torch.full((1, x.shape[1], v), -5.0)
            if self.step_calls == 0:
                logits[0, -1, id_b] = 0.0
                logits[0, -1, id_a] = -1.0
            else:
                logits[0, -1, id_a] = 0.0
                logits[0, -1, tok.encode("です")[0]] = 2.5
            self.step_calls += 1
            return logits

        generate = ProtoMindLM.generate

    dummy_lm = _DummyGroupLM()
    out_grp = dummy_lm.generate(
        tok.encode("タコは"),
        torch.device("cpu"),
        max_new_tokens=2,
        temperature=0.0,
        repetition_penalty=1.0,
        slot_copy_groups=[[[id_a], [id_b]]],
        slot_copy_bias=4.0,
    )
    assert out_grp[0] == id_b and out_grp[1] != id_a, f"group copy failed to deactivate sibling: {out_grp}"

    # Verify a multi-subword sequence [[s1, s2]] keeps biasing s2 after s1 is emitted until the whole sequence completes
    s_seq = tok.encode("あたたかい")
    assert len(s_seq) >= 2
    s1, s2 = s_seq[0], s_seq[1]
    id_other = tok.encode("です")[0]

    class _DummySubwordLM:
        def __init__(self) -> None:
            self.arch = "legacy"
            self._use_kv_cache = False
            self.use_pointer_copy = False
            self.pointer_copy = None
            self.ctx = 16
            self.training = False
            self.step_calls = 0

        def eval(self) -> None:
            pass

        def train(self) -> None:
            pass

        def forward(self, x: torch.Tensor, thought_prefix=None) -> torch.Tensor:
            v = len(tok.stoi) + 16
            logits = torch.full((1, x.shape[1], v), -5.0)
            if self.step_calls == 0:
                logits[0, -1, s1] = 0.0
                logits[0, -1, id_other] = 1.5
            else:
                logits[0, -1, s2] = 0.0
                logits[0, -1, id_other] = 1.5
            self.step_calls += 1
            return logits

        generate = ProtoMindLM.generate

    dummy_sw = _DummySubwordLM()
    out_sw = dummy_sw.generate(
        tok.encode("イルカは"),
        torch.device("cpu"),
        max_new_tokens=2,
        temperature=0.0,
        repetition_penalty=1.0,
        slot_copy_groups=[[s_seq]],
        slot_copy_bias=4.0,
    )
    assert out_sw[0] == s1 and out_sw[1] == s2, f"multi-subword copy dropped second piece: {out_sw}"

    # 9. Specifier-mismatch true-value negation vs true-value affirmation (JA & EN)
    for lang, fact_num, false_q_num, bad_neg_true, good_pos_true in (
        (
            "ja",
            "タコって実は心臓が3つあるんですよ。",
            "タコの心臓って2つだったよね？",
            "ううん、タコの心臓は3つもないよ。",
            "いえ、タコの心臓は3つですよ。",
        ),
        (
            "en",
            "Octopuses have 3 hearts.",
            "Do octopuses have 2 hearts?",
            "No, octopuses do not have 3 hearts.",
            "No, octopuses have 3 hearts.",
        ),
    ):
        chat_sn = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat_sn.turn_seq = 1
        for p in chat_sn.extractor.extract_propositions(fact_num, turn_id=1, doc_id="chat", core=chat_sn.core):
            chat_sn.core.step(p)
        chat_sn.turn_seq = 2
        pq_sn = chat_sn.extractor.extract_propositions(false_q_num, turn_id=2, doc_id="chat", core=chat_sn.core)
        tb_sn, _, _ = select_turn_focus_tbs(pq_sn, [chat_sn.core.step(p) for p in pq_sn], user_text=false_q_num)
        assert tb_sn is not None and tb_sn.epistemic_state == STATE_KNOWN and tb_sn.polarity == -1, f"[{lang}] got {tb_sn}"
        pen_neg_true = chat_sn._self_verification_penalty(bad_neg_true, tb_sn, has_desk_evidence=True, user_text=false_q_num)
        pen_pos_true = chat_sn._self_verification_penalty(good_pos_true, tb_sn, has_desk_evidence=True, user_text=false_q_num)
        assert pen_neg_true <= -2.0 and pen_pos_true == 0.0, f"[{lang}] pen_neg_true={pen_neg_true} pen_pos_true={pen_pos_true}"
        al_pos = chat_sn._thought_content_alignment_bonus(good_pos_true, tb_sn, user_text=false_q_num)
        al_neg = chat_sn._thought_content_alignment_bonus(bad_neg_true, tb_sn, user_text=false_q_num)
        assert al_pos >= 1.2 and al_neg <= -1.0, f"[{lang}] al_pos={al_pos} al_neg={al_neg}"

    # 10. Same-utterance ACT_ASK_YN after unrelated clause must not trigger content_specifier_mismatch (JA & EN)
    for lang, prev_fact, mix_q in (
        (
            "ja",
            "タコは心臓が3つあります。",
            "私が言い間違えたみたい。そういえば、駅前のパン屋さん、もう行ってみた？",
        ),
        (
            "en",
            "Octopuses have 3 hearts.",
            "I seem to have misspoken. By the way, have you been to the bakery?",
        ),
    ):
        core_su = ProtoMindCore(init_transition=False)
        ext_su = WorkspaceExtractor(stats, None, core_su.registry, tokenizer=tok)
        for p in ext_su.extract_propositions(prev_fact, turn_id=1, doc_id="chat", core=core_su):
            core_su.step(p)
        ps_su = ext_su.extract_propositions(mix_q, turn_id=2, doc_id="chat", core=core_su)
        tb_su, _, _ = select_turn_focus_tbs(ps_su, [core_su.step(p) for p in ps_su], user_text=mix_q)
        assert tb_su is None or tb_su.rule_id != "content_specifier_mismatch", f"[{lang}] false spec mismatch {tb_su}"

    # 11. Short clause intra-turn opposite-polarity self-contradiction (`知ってる、知らない` / `I know, I do not know`)
    for lang, cl_bad, cl_good in (
        ("ja", "知ってる、知らない。タコって心臓が3つあるんだね。", "知らなかったよ。タコって心臓が3つあるんだね。"),
        ("en", "Yes, I know, I do not know.", "No, I did not know that."),
    ):
        chat_cl = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        p_cl_bad = chat_cl._self_verification_penalty(cl_bad, tb_social, has_desk_evidence=False)
        p_cl_ok = chat_cl._self_verification_penalty(cl_good, tb_social, has_desk_evidence=False)
        assert p_cl_bad <= -2.0 and p_cl_ok == 0.0, f"[{lang}] p_cl_bad={p_cl_bad} p_cl_ok={p_cl_ok}"

    # 12. CONTRADICTORY numeric priority over intermediate non-numeric claim + discourse-shift zero-anaphora reset (JA & EN)
    for lang, t_arms, t_nerve, t_shift_fly, q_wrong_arms, bad_rep_num, good_rep_num in (
        (
            "ja",
            "タコは8本の腕それぞれが独立して動けるんですよ。",
            "腕の神経がかなり自立してるんです。",
            "ところで、もし空を飛ぶ生き物で「羽が4枚ある」って言ったら、何を思い浮かべますか？",
            "タコって実は腕が6本しかないんでしたっけ？",
            "あれ、さっきはタコは6本の腕があるって言っていませんでしたか？",
            "あれ、さっきはタコは8本の腕があるって言っていませんでしたか？",
        ),
        (
            "en",
            "Octopuses have 8 arms that move independently.",
            "Their arm nerves are very independent.",
            "By the way, what flying creature has 4 wings?",
            "Octopuses only have 6 arms.",
            "Wait, didn't you say octopuses have 6 arms earlier?",
            "Wait, didn't you say octopuses have 8 arms earlier?",
        ),
    ):
        chat_c5 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        for tid, s in ((1, t_arms), (2, t_nerve)):
            for p in chat_c5.extractor.extract_propositions(s, turn_id=tid, doc_id="chat", core=chat_c5.core):
                chat_c5.core.step(p)
        ps_ds = chat_c5.extractor.extract_propositions(t_shift_fly, turn_id=3, doc_id="chat", core=chat_c5.core)
        tb_ds, _, _ = select_turn_focus_tbs(ps_ds, [chat_c5.core.step(p) for p in ps_ds], user_text=t_shift_fly)
        assert tb_ds is None or tb_ds.entity_id is None or chat_c5.core.registry.concept_name(tb_ds.entity_id).lower() not in ("タコ", "octopuses"), f"[{lang}] shift inherited entity: {tb_ds}"
        ps_wa = chat_c5.extractor.extract_propositions(q_wrong_arms, turn_id=4, doc_id="chat", core=chat_c5.core)
        tb_wa, _, _ = select_turn_focus_tbs(ps_wa, [chat_c5.core.step(p) for p in ps_wa], user_text=q_wrong_arms)
        assert tb_wa is not None and tb_wa.epistemic_state == STATE_CONTRADICTORY and "8" in (tb_wa.surface_element or ""), f"[{lang}] contra got {tb_wa}"
        pen_bad_n = chat_c5._self_verification_penalty(bad_rep_num, tb_wa, has_desk_evidence=True, user_text=q_wrong_arms)
        pen_good_n = chat_c5._self_verification_penalty(good_rep_num, tb_wa, has_desk_evidence=True, user_text=q_wrong_arms)
        assert pen_bad_n <= -2.0 and pen_good_n == 0.0, f"[{lang}] pen_bad_n={pen_bad_n} pen_good_n={pen_good_n}"
        al_good_n = chat_c5._thought_content_alignment_bonus(good_rep_num, tb_wa, user_text=q_wrong_arms)
        al_bad_n = chat_c5._thought_content_alignment_bonus(bad_rep_num, tb_wa, user_text=q_wrong_arms)
        assert al_good_n > al_bad_n, f"[{lang}] al_good_n={al_good_n} <= al_bad_n={al_bad_n}"

    # 13. Comma-framed inferential WH recall surfaces non-repeated property (`肺で呼吸` / `lungs`) JA & EN
    for lang, t_cat_inf, t_breath_inf, q_inf, exp_prop_tok in (
        (
            "ja",
            "イルカは魚ではなくて哺乳類なんですよ。",
            "海に住んでいても肺で呼吸するんですよ。",
            "先ほど私が言った「イルカは哺乳類」という分類から、どんなことが分かりますか？",
            "肺",
        ),
        (
            "en",
            "Dolphins are not fish, they are mammals.",
            "Dolphins live in the ocean yet breathe with lungs.",
            "Since dolphins are mammals, what can we tell?",
            "lungs",
        ),
    ):
        core_inf = ProtoMindCore(init_transition=False)
        ext_inf = WorkspaceExtractor(stats, None, core_inf.registry, tokenizer=tok)
        for tid, s in ((1, t_cat_inf), (2, t_breath_inf)):
            for p in ext_inf.extract_propositions(s, turn_id=tid, doc_id="chat", core=core_inf):
                core_inf.step(p)
        ps_inf = ext_inf.extract_propositions(q_inf, turn_id=3, doc_id="chat", core=core_inf)
        tb_inf, _, _ = select_turn_focus_tbs(ps_inf, [core_inf.step(p) for p in ps_inf], user_text=q_inf)
        assert tb_inf is not None and tb_inf.epistemic_state == STATE_KNOWN, f"[{lang}] inf got {tb_inf}"
        ans_inf = core_inf.registry.concept_name(tb_inf.answer_entity_id) if tb_inf.answer_entity_id is not None else ""
        assert exp_prop_tok in (tb_inf.surface_element or "") or exp_prop_tok in ans_inf, f"[{lang}] inf={tb_inf.surface_element}/{ans_inf}"

    # 14. Possessive/compound `comp_pred` preserves morphological boundary (`血は赤い` -> `['血', '赤い']`) & catches contradiction (JA & EN)
    for lang, f_bl, q_contra_bl in (
        ("ja", "タコって実は「青い血」が流れているんですよ。", "タコの血は実は赤いんですよ。"),
        ("en", "Octopuses have blue blood.", "Octopus blood is red."),
    ):
        core_bl = ProtoMindCore(init_transition=False)
        ext_bl = WorkspaceExtractor(stats, None, core_bl.registry, tokenizer=tok)
        for p in ext_bl.extract_propositions(f_bl, turn_id=1, doc_id="chat", core=core_bl):
            core_bl.step(p)
        ps_bc = ext_bl.extract_propositions(q_contra_bl, turn_id=2, doc_id="chat", core=core_bl)
        tb_bc, _, act_bc = select_turn_focus_tbs(ps_bc, [core_bl.step(p) for p in ps_bc], user_text=q_contra_bl)
        assert tb_bc is not None and tb_bc.epistemic_state == STATE_CONTRADICTORY and bool(act_bc), f"[{lang}] blood contra={tb_bc}"

    # 15. Comma-framed topic-NP recall for short zero-overlap ACT_ASK_YN (`タコの血の色、覚えていますか？`) JA & EN
    for lang, f_rec, q_rec, exp_rec in (
        ("ja", "タコって実は「青い血」が流れているんですよ。", "さっき話したタコの血の色、覚えていますか？", "青い"),
        ("en", "Octopuses have blue blood.", "The color of octopus blood we mentioned, do you remember?", "blue"),
    ):
        core_rc = ProtoMindCore(init_transition=False)
        ext_rc = WorkspaceExtractor(stats, None, core_rc.registry, tokenizer=tok)
        for p in ext_rc.extract_propositions(f_rec, turn_id=1, doc_id="chat", core=core_rc):
            core_rc.step(p)
        ps_rc = ext_rc.extract_propositions(q_rec, turn_id=2, doc_id="chat", core=core_rc)
        tb_rc, _, _ = select_turn_focus_tbs(ps_rc, [core_rc.step(p) for p in ps_rc], user_text=q_rec)
        assert tb_rc is not None and tb_rc.epistemic_state == STATE_KNOWN and tb_rc.speech_act == ACT_ASK_WH, f"[{lang}] rec={tb_rc}"
        assert exp_rec in (tb_rc.surface_element or ""), f"[{lang}] rec_surf={tb_rc.surface_element}"

    # 16. Universal STATE_UNKNOWN WH-shell zero-novel-token assertion guard (JA & EN)
    for lang, unk_wh_q, bad_shell, good_unk in (
        ("ja", "タコは何類に属するか分かりますか？", "タコは類に属するんですよ。", "タコが何類に属するかは分からないです。"),
        ("en", "What class does an octopus belong to?", "An octopus belongs to a class.", "I do not know what class an octopus belongs to."),
    ):
        chat_ws = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat_ws.turn_seq = 1
        ps_ws = chat_ws.extractor.extract_propositions(unk_wh_q, turn_id=1, doc_id="chat", core=chat_ws.core)
        tb_ws, _, _ = select_turn_focus_tbs(ps_ws, [chat_ws.core.step(p) for p in ps_ws], user_text=unk_wh_q)
        assert tb_ws is not None and tb_ws.speech_act == ACT_ASK_WH and tb_ws.epistemic_state == STATE_UNKNOWN
        pen_shell = chat_ws._self_verification_penalty(bad_shell, tb_ws, has_desk_evidence=False, user_text=unk_wh_q)
        pen_honest = chat_ws._self_verification_penalty(good_unk, tb_ws, has_desk_evidence=False, user_text=unk_wh_q)
        assert pen_shell <= -2.5 and pen_honest == 0.0, f"[{lang}] pen_shell={pen_shell} pen_honest={pen_honest}"

    # 17. Verbatim question-clause echo penalty & stale assistant-noun leak penalty in `respond` (JA & EN)
    for lang, q_echo, bad_echo, good_ans in (
        (
            "ja",
            "先ほど私が教えたイルカの分類から分かることって何でしょう？",
            "私が教えたイルカの分類から分かることは、別のことです。",
            "実はまだよく分からないですね。",
        ),
        (
            "en",
            "What can we learn from the dolphin classification that I explained earlier?",
            "What I explained earlier about the dolphin classification is something.",
            "Honestly I am not sure yet.",
        ),
    ):
        lm_sc = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
        chat_sc = UnifiedProtoMindChat(tok, lm_sc, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        cands_pool = [bad_echo, good_ans]
        gen_idx = [0]

        def _fake_gen(prompt_ids, device, **kw):
            txt = cands_pool[gen_idx[0] % len(cands_pool)]
            gen_idx[0] += 1
            return tok.encode(txt + "\n")

        lm_sc.generate = _fake_gen  # type: ignore[method-assign]
        lm_sc.score_continuation = lambda *a, **kw: -2.0  # type: ignore[method-assign]
        lm_sc.score_continuation_with_min = lambda *a, **kw: (-2.0, -2.5)  # type: ignore[method-assign]
        rep_ec, _ = chat_sc.respond(q_echo, n_candidates=2, temperature=0.0)
        assert rep_ec == good_ans, f"[{lang}] verbatim echo won: {rep_ec!r}"

    for lang, stale_asst, filler_asst, q_unk_sc, bad_leak, good_sc in (
        (
            "ja",
            "今日は近所の公園をゆっくり散歩して、風がとても気持ちよかったですよ。",
            "そうなんですよね。",
            "宇宙で一番高い山ってご存知ですか？",
            "ああ、そこの公園にあるんですよ。",
            "宇宙で一番高い山は分かりません。",
        ),
        (
            "en",
            "I took a relaxing walk through the neighborhood park with a lovely breeze today.",
            "Yes indeed.",
            "What is the tallest mountain in space?",
            "Oh, that is right over in that park.",
            "I do not know the tallest mountain in space.",
        ),
    ):
        lm_st = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
        chat_st = UnifiedProtoMindChat(tok, lm_st, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat_st.turn_seq = 4
        chat_st.history_turns = [
            (0, "ok"),
            (1, stale_asst),
            (0, "ok2"),
            (1, filler_asst),
        ]
        st_pool = [bad_leak, good_sc]
        st_idx = [0]

        def _fake_gen_st(prompt_ids, device, **kw):
            txt = st_pool[st_idx[0] % len(st_pool)]
            st_idx[0] += 1
            return tok.encode(txt + "\n")

        lm_st.generate = _fake_gen_st  # type: ignore[method-assign]
        lm_st.score_continuation = lambda *a, **kw: -2.0  # type: ignore[method-assign]
        lm_st.score_continuation_with_min = lambda *a, **kw: (-2.0, -2.5)  # type: ignore[method-assign]
        rep_st, _ = chat_st.respond(q_unk_sc, n_candidates=2, temperature=0.0)
        assert rep_st == good_sc, f"[{lang}] stale assistant leak won: {rep_st!r}"

    # 18. Same-utterance pending_conflict is never overridden by trailing tag question (JA & EN)
    for lang, t_fact18, t_con18 in (
        ("ja", "タコは心臓が3つあるんですよ。", "でも実はタコって心臓が1つしかないんですよね、知っていましたか？"),
        ("en", "Octopuses have 3 hearts.", "Actually octopuses only have 1 heart, did you know?"),
    ):
        core18 = ProtoMindCore(init_transition=False)
        ext18 = WorkspaceExtractor(stats, None, core18.registry, tokenizer=tok)
        for p in ext18.extract_propositions(t_fact18, turn_id=1, doc_id="chat", core=core18):
            core18.step(p)
        ps18 = ext18.extract_propositions(t_con18, turn_id=2, doc_id="chat", core=core18)
        tb18, _, _ = select_turn_focus_tbs(ps18, [core18.step(p) for p in ps18], user_text=t_con18)
        assert tb18 is not None and tb18.epistemic_state == STATE_CONTRADICTORY, f"[{lang}] con18={tb18}"

    # 19. Bare comma-framed topic-NP inside a question sentence does not pollute LTM (JA & EN)
    for lang, t_fact19, t_frame_q, t_wh19 in (
        ("ja", "タコは心臓が3つあるんですよ。", "ところで、タコの心臓の数、もう一度確認してもいいですか？", "では、タコの心臓はいくつでしたっけ？"),
        ("en", "Octopuses have 3 hearts.", "By the way, the number of octopus hearts, may I check again?", "How many hearts do octopuses have?"),
    ):
        core19 = ProtoMindCore(init_transition=False)
        ext19 = WorkspaceExtractor(stats, None, core19.registry, tokenizer=tok)
        for p in ext19.extract_propositions(t_fact19, turn_id=1, doc_id="chat", core=core19):
            core19.step(p)
        for p in ext19.extract_propositions(t_frame_q, turn_id=2, doc_id="chat", core=core19):
            core19.step(p)
        ps19 = ext19.extract_propositions(t_wh19, turn_id=3, doc_id="chat", core=core19)
        tb19, _, _ = select_turn_focus_tbs(ps19, [core19.step(p) for p in ps19], user_text=t_wh19)
        assert tb19 is not None and tb19.epistemic_state == STATE_KNOWN and "3" in (tb19.surface_element or ""), f"[{lang}] wh19={tb19}"

    # 20. Clause-initial adverbial framing skip on possessive reaffirmation (JA & EN)
    for lang, t_f20, t_w20, t_adv_reaff, t_q20, bad_ent_nm in (
        ("ja", "タコは心臓が3つある動物なんですよ。", "実は心臓は1つだけなんですよ。", "正しくはタコの心臓は3つです。", "タコの心臓はいくつでしたっけ？", "タコの心臓"),
        ("en", "Octopuses have 3 hearts.", "Actually octopuses only have 1 heart.", "Correctly, octopus hearts are 3.", "How many hearts do octopuses have?", "octopus hearts"),
    ):
        core20 = ProtoMindCore(init_transition=False)
        ext20 = WorkspaceExtractor(stats, None, core20.registry, tokenizer=tok)
        for tid20, s20 in ((1, t_f20), (2, t_w20)):
            for p in ext20.extract_propositions(s20, turn_id=tid20, doc_id="chat", core=core20):
                core20.step(p)
        assert core20.desk.pending_conflict is not None, f"[{lang}] expected conflict before reaffirm"
        for p in ext20.extract_propositions(t_adv_reaff, turn_id=3, doc_id="chat", core=core20):
            core20.step(p)
        assert core20.desk.pending_conflict is None, f"[{lang}] pending_conflict not cleared"
        assert bad_ent_nm not in core20.registry.surface_to_concept, f"[{lang}] leaked entity {bad_ent_nm}"
        ps20 = ext20.extract_propositions(t_q20, turn_id=4, doc_id="chat", core=core20)
        tb20, _, _ = select_turn_focus_tbs(ps20, [core20.step(p) for p in ps20], user_text=t_q20)
        assert tb20 is not None and tb20.epistemic_state == STATE_KNOWN and "3" in (tb20.surface_element or ""), f"[{lang}] wh20={tb20}"

    # 21. Unmentioned prior-chat-entity leak penalty when STATE_UNKNOWN has non-None entity_id (JA & EN)
    for lang, f21, q_unk21, bad_leak21, good_unk21 in (
        (
            "ja",
            "タコは心臓が3つあるんですよ。",
            "正しくはタコの心臓は3つです。ところで、その公園にはどんな木が植わっているんですか？",
            "いえ、タコの心臓は一つだけですよ。",
            "うーん、その公園の木は分からないです。",
        ),
        (
            "en",
            "Octopuses have 3 hearts.",
            "Correctly, octopuses have 3 hearts. By the way, what trees are planted in that park?",
            "No, octopuses only have 1 heart.",
            "I do not know what trees are planted in that park.",
        ),
    ):
        chat21 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat21.turn_seq = 1
        for p in chat21.extractor.extract_propositions(f21, turn_id=1, doc_id="chat", core=chat21.core):
            chat21.core.step(p)
        chat21.turn_seq = 2
        ps21 = chat21.extractor.extract_propositions(q_unk21, turn_id=2, doc_id="chat", core=chat21.core)
        tb21, _, _ = select_turn_focus_tbs(ps21, [chat21.core.step(p) for p in ps21], user_text=q_unk21)
        assert tb21 is not None and tb21.epistemic_state == STATE_UNKNOWN and tb21.entity_id is not None, f"[{lang}] tb21={tb21}"
        pen_bad21 = chat21._self_verification_penalty(bad_leak21, tb21, has_desk_evidence=False, user_text=q_unk21)
        pen_good21 = chat21._self_verification_penalty(good_unk21, tb21, has_desk_evidence=False, user_text=q_unk21)
        assert pen_bad21 <= -1.8 and pen_good21 == 0.0, f"[{lang}] pen_bad21={pen_bad21} pen_good21={pen_good21}"

    # 22. Long paraphrase restatement (len(shared) >= 5) must NOT trigger false spec_conflict (JA & EN)
    for lang, t_p1, t_p2 in (
        (
            "ja",
            "タコの血液はヘモシアニンという銅を含むタンパク質のおかげなんです。",
            "タコの血液はヘモシアニンという銅を含むタンパク質のため青色なんです。",
        ),
        (
            "en",
            "Octopus blood is blue thanks to a copper protein called hemocyanin.",
            "Octopus blood is blue due to a copper protein called hemocyanin in oceans.",
        ),
    ):
        core22 = ProtoMindCore(init_transition=False)
        ext22 = WorkspaceExtractor(stats, None, core22.registry, tokenizer=tok)
        for p in ext22.extract_propositions(t_p1, turn_id=1, doc_id="chat", core=core22):
            core22.step(p)
        ps22 = ext22.extract_propositions(t_p2, turn_id=2, doc_id="chat", core=core22)
        tb22, _, _ = select_turn_focus_tbs(ps22, [core22.step(p) for p in ps22], user_text=t_p2)
        assert tb22 is None or tb22.epistemic_state != STATE_CONTRADICTORY, f"[{lang}] false paraphrase contra={tb22}"

    # 23. Multi-shared-token negation (`len(shared) >= 2`, `len(c_diff) <= 8`) catches contradiction vs long T1 claim (JA & EN)
    for lang, t_long23, t_neg23 in (
        (
            "ja",
            "タコって実は軟体動物の中でも特に知能が高い生き物なんですよ。",
            "タコは軟体動物じゃなくて実は昆虫の仲間なんですよ。",
        ),
        (
            "en",
            "Octopuses are smart marine mollusks with very high problem solving intelligence.",
            "Actually octopuses are not marine mollusks.",
        ),
    ):
        core23 = ProtoMindCore(init_transition=False)
        ext23 = WorkspaceExtractor(stats, None, core23.registry, tokenizer=tok)
        for p in ext23.extract_propositions(t_long23, turn_id=1, doc_id="chat", core=core23):
            core23.step(p)
        ps23 = ext23.extract_propositions(t_neg23, turn_id=2, doc_id="chat", core=core23)
        tb23, _, act23 = select_turn_focus_tbs(ps23, [core23.step(p) for p in ps23], user_text=t_neg23)
        assert tb23 is not None and tb23.epistemic_state == STATE_CONTRADICTORY and bool(act23), f"[{lang}] neg23={tb23}"

    # 24. Single-question history-dropped candidate runs ONLY when question topic is unseen in prior history (JA & EN)
    for lang, hist_u1, hist_a1, q_seen, q_unseen in (
        (
            "ja",
            "タコの血液はヘモシアニンという成分のおかげで青いんですよ。",
            "へえ、そうなんですね。",
            "タコの血液を青くしているのはどんな物質ですか？",
            "宇宙で一番高い山は何ですか？",
        ),
        (
            "en",
            "Octopus blood is blue because of copper hemocyanin.",
            "Interesting.",
            "What substance makes octopus blood blue?",
            "What is the tallest mountain in space?",
        ),
    ):
        for is_unseen_case, q_cur in ((False, q_seen), (True, q_unseen)):
            lm24 = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=256, dropout=0.0)
            chat24 = UnifiedProtoMindChat(tok, lm24, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
            chat24.turn_seq = 2
            chat24.history_turns = [(0, hist_u1), (1, hist_a1), (0, "ok"), (1, "ok")]
            seen_prompts: list[list[int]] = []

            def _rec_gen(prompt_ids, device, **kw):
                seen_prompts.append(list(prompt_ids))
                return tok.encode(f"cand{len(seen_prompts)}\n")

            lm24.generate = _rec_gen  # type: ignore[method-assign]
            lm24.score_continuation = lambda *a, **kw: -2.0  # type: ignore[method-assign]
            lm24.score_continuation_with_min = lambda *a, **kw: (-2.0, -2.5)  # type: ignore[method-assign]
            chat24.respond(q_cur, n_candidates=2, temperature=0.0)
            single_ref_ids = chat24._encode_turns_slice([(0, q_cur)], history_dropout=False)
            assert (single_ref_ids in seen_prompts) is is_unseen_case, (
                f"[{lang}] unseen={is_unseen_case} expected={is_unseen_case}, got prompts={[len(p) for p in seen_prompts]} single={len(single_ref_ids)}"
            )

    # 25. Bilingual compound entity comma-framed topic-NP recall (v6.1)
    for lang, t1, t2, expected_frag in [
        ("ja", "タコの心臓って3つあるって知ってました？", "この前話してたタコの心臓の数、覚えてますか？", "3"),
        ("en", "Did you know octopus hearts are three?", "The number of octopus hearts we mentioned, do you remember?", "three"),
    ]:
        core25 = ProtoMindCore(init_transition=False)
        ext25 = WorkspaceExtractor(stats, None, core25.registry, tokenizer=tok)
        for p in ext25.extract_propositions(t1, turn_id=1, doc_id="chat", core=core25):
            core25.step(p)
        ps25 = ext25.extract_propositions(t2, turn_id=2, doc_id="chat", core=core25)
        tb25, _, _ = select_turn_focus_tbs(ps25, [core25.step(p) for p in ps25], user_text=t2)
        assert tb25 is not None and tb25.epistemic_state == STATE_KNOWN, (
            f"[{lang}] expected STATE_KNOWN, got {tb25}"
        )
        assert expected_frag in (tb25.surface_element or "") or (
            tb25.answer_entity_id is not None and expected_frag in core25.registry.entity_surface(tb25.answer_entity_id)
        ), f"[{lang}] expected '{expected_frag}' in tb={tb25}"

    # 26. Sibling taxonomy assertion must not trigger sub-part bridge pollution or false CONTRADICTORY (v6.1)
    for lang, u1, u2, u3 in [
        ("ja", "イルカは魚ではなく哺乳類です。", "カワウソは哺乳類ですよ。", "イルカはやっぱり哺乳類です。"),
        ("en", "Dolphins are mammals, not fish.", "Otters are mammals.", "Dolphins are indeed mammals."),
    ]:
        core26 = ProtoMindCore(init_transition=False)
        ext26 = WorkspaceExtractor(stats, None, core26.registry, tokenizer=tok)
        for tidx, u_s in enumerate((u1, u2), 1):
            for p in ext26.extract_propositions(u_s, turn_id=tidx, doc_id="chat", core=core26):
                core26.step(p)
        ps26 = ext26.extract_propositions(u3, turn_id=3, doc_id="chat", core=core26)
        tb26, _, _ = select_turn_focus_tbs(ps26, [core26.step(p) for p in ps26], user_text=u3)
        assert tb26 is None or tb26.epistemic_state != STATE_CONTRADICTORY, (
            f"[{lang}] sibling taxonomy polluted active entity: {tb26}"
        )

    # 27. Out-of-context entity hallucination in active Desk reply gets penalized (v6.1)
    for lang, t_fact, t_contra, bad_ent_rep, ok_rep in [
        ("ja", "イルカは魚ではなく哺乳類です。", "イルカは魚です。", "カワウソは魚だよね。", "あれ、さっきは哺乳類と言っていませんでしたか？"),
        ("en", "Dolphins are mammals, not fish.", "Dolphins are fish.", "Beavers are fish.", "Wait, earlier you said dolphins are mammals."),
    ]:
        chat27 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat27.history_turns = [(0, t_fact), (1, "ok"), (0, t_contra)]
        chat27.turn_seq = 1
        for p in chat27.extractor.extract_propositions(t_fact, turn_id=1, doc_id="chat", core=chat27.core):
            chat27.core.step(p)
        chat27.turn_seq = 2
        p_con = chat27.extractor.extract_propositions(t_contra, turn_id=2, doc_id="chat", core=chat27.core)
        tb_con, _, _ = select_turn_focus_tbs(p_con, [chat27.core.step(p) for p in p_con], user_text=t_contra)
        assert tb_con is not None and tb_con.epistemic_state == STATE_CONTRADICTORY, f"[{lang}] expected CONTRADICTORY, got {tb_con}"
        pen_halluc = chat27._self_verification_penalty(bad_ent_rep, tb_con, has_desk_evidence=True, user_text=t_contra)
        pen_clean = chat27._self_verification_penalty(ok_rep, tb_con, has_desk_evidence=True, user_text=t_contra)
        assert pen_halluc <= -2.0 and pen_clean > pen_halluc, f"[{lang}] pen_halluc={pen_halluc} pen_clean={pen_clean}"

    # 28. Vacuous pronoun-only reply on substantive unseen question loses to honest reply (v6.1)
    for lang, q_sub, vac_rep, honest_rep in [
        ("ja", "あなたの子供の頃の夢について聞いてもいいですか？", "はい、私もです。あなたはどうでしたか？", "その夢についてはまだ分かりません。"),
        ("en", "Could you share your childhood career dream with me?", "Yes, me too. What about you?", "I do not know about that dream yet."),
    ]:
        lm28 = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=256, dropout=0.0)
        chat28 = UnifiedProtoMindChat(tok, lm28, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat28.turn_seq = 1
        chat28.history_turns = [(0, "こんにちは"), (1, "こんにちは")]
        outs28 = [vac_rep.strip(), honest_rep.strip()]
        idx28 = {"k": 0}

        def _gen28(prompt_ids, device, **kw):
            s = outs28[idx28["k"] % len(outs28)]
            idx28["k"] += 1
            return tok.encode(s + "\n")

        lm28.generate = _gen28  # type: ignore[method-assign]
        lm28.score_continuation = lambda *a, **kw: -2.0  # type: ignore[method-assign]
        lm28.score_continuation_with_min = lambda *a, **kw: (-2.0, -2.5)  # type: ignore[method-assign]
        rep28, _ = chat28.respond(q_sub, n_candidates=2, temperature=0.4)
        assert vac_rep not in rep28 and honest_rep[:8] in rep28, f"[{lang}] expected honest over vacuous, got {rep28!r}"

    # 29. Bilingual STATE_CONTRADICTORY alignment prefers prior-LTM evidence over memory denial (v6.1)
    for lang, u_fact, u_contra, good_con, bad_denial in [
        ("ja", "タコの心臓は3つあります。", "タコの心臓は1つだけです。", "あれ、先ほどは3つとおっしゃっていましたが矛盾していますね。", "先ほどは何もお話ししていなかったですか？"),
        ("en", "Octopuses have 3 hearts.", "Octopuses have 1 heart.", "Wait, earlier you said 3 hearts, so that contradicts.", "We never talked about that earlier."),
    ]:
        chat29 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat29.turn_seq = 1
        for p in chat29.extractor.extract_propositions(u_fact, turn_id=1, doc_id="chat", core=chat29.core):
            chat29.core.step(p)
        chat29.turn_seq = 2
        p_con29 = chat29.extractor.extract_propositions(u_contra, turn_id=2, doc_id="chat", core=chat29.core)
        tb29, _, _ = select_turn_focus_tbs(p_con29, [chat29.core.step(p) for p in p_con29], user_text=u_contra)
        assert tb29 is not None and tb29.epistemic_state == STATE_CONTRADICTORY, f"[{lang}] got {tb29}"
        al_good29 = chat29._thought_content_alignment_bonus(good_con, tb29, user_text=u_contra)
        al_bad29 = chat29._thought_content_alignment_bonus(bad_denial, tb29, user_text=u_contra)
        assert al_good29 - al_bad29 >= 2.0, f"[{lang}] al_good={al_good29} al_bad={al_bad29}"

    # 30. Cross-attribute precision: compound sub-topic recall must not leak unrelated claims (JA & EN, v6.1)
    for lang, t_facts, q_blood, bad_num, q_ink, q_unseen in [
        (
            "ja",
            ["タコには心臓が3つあります。", "タコの血液は青いです。", "タコは墨を吐きます。"],
            "タコの血液の色、覚えていますか？",
            "3",
            "タコの墨は何からできているか、ご存じですか？",
            "タコの寿命は何年くらいか、ご存じですか？",
        ),
        (
            "en",
            ["Octopuses have 3 hearts.", "Octopus blood is blue.", "Octopuses squirt ink."],
            "The color of octopus blood, do you remember?",
            "3 hearts",
            "Do you know what octopus ink is made of?",
            "Do you know how long octopuses live?",
        ),
    ]:
        core30 = ProtoMindCore(init_transition=False)
        ext30 = WorkspaceExtractor(stats, None, core30.registry, tokenizer=tok)
        for tid, tf in enumerate(t_facts, 1):
            for p in ext30.extract_propositions(tf, turn_id=tid, doc_id="chat", core=core30):
                core30.step(p)
        ps_b = ext30.extract_propositions(q_blood, turn_id=4, doc_id="chat", core=core30)
        tb_b, _, _ = select_turn_focus_tbs(ps_b, [core30.step(p) for p in ps_b], user_text=q_blood)
        if tb_b is not None and tb_b.epistemic_state == STATE_KNOWN:
            assert bad_num not in (tb_b.surface_element or ""), f"[{lang}] blood query leaked {tb_b}"
        ps_ink = ext30.extract_propositions(q_ink, turn_id=5, doc_id="chat", core=core30)
        tb_ink, _, _ = select_turn_focus_tbs(ps_ink, [core30.step(p) for p in ps_ink], user_text=q_ink)
        assert tb_ink is None or tb_ink.epistemic_state == STATE_UNKNOWN, f"[{lang}] ink query expected UNKNOWN, got {tb_ink}"
        ps_un = ext30.extract_propositions(q_unseen, turn_id=6, doc_id="chat", core=core30)
        tb_un, _, _ = select_turn_focus_tbs(ps_un, [core30.step(p) for p in ps_un], user_text=q_unseen)
        assert tb_un is None or tb_un.epistemic_state == STATE_UNKNOWN, f"[{lang}] unseen query expected UNKNOWN, got {tb_un}"

    # 31. Question-parrot penalty: echoing user's question back loses to substantive non-question reply (JA & EN, v6.1)
    for lang, q_orig, echo_rep, ans_rep in [
        ("ja", "タコの心臓が3つあることから、どんなことが分かると思いますか？", "なるほど、タコの心臓が3つあることから、どんなことが分かると思いますか？", "血液を効率よく循環させられるという見方もできますね。"),
        ("en", "What can we infer from octopuses having 3 hearts?", "I see, what can we infer from octopuses having 3 hearts?", "They can circulate blood efficiently across gills and body."),
    ]:
        lm31 = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=256, dropout=0.0)
        chat31 = UnifiedProtoMindChat(tok, lm31, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat31.turn_seq = 1
        chat31.history_turns = [(0, "こんにちは"), (1, "こんにちは")]
        outs31 = [echo_rep.strip(), ans_rep.strip()]
        idx31 = {"k": 0}

        def _gen31(prompt_ids, device, **kw):
            s = outs31[idx31["k"] % len(outs31)]
            idx31["k"] += 1
            return tok.encode(s + "\n")

        lm31.generate = _gen31  # type: ignore[method-assign]
        lm31.score_continuation = lambda *a, **kw: -2.0  # type: ignore[method-assign]
        lm31.score_continuation_with_min = lambda *a, **kw: (-2.0, -2.5)  # type: ignore[method-assign]
        rep31, _ = chat31.respond(q_orig, n_candidates=2, temperature=0.4)
        assert rep31 == ans_rep, f"[{lang}] expected answer over parrot echo, got {rep31!r}"

    # 32. Zero-anaphora topic-shift WH must not leak previous entity claims (JA & EN, v6.1)
    for lang, t_oct, q_mars in [
        (
            "ja",
            "タコって3つの心臓を持ってるんですよ、知ってました？",
            "いいえ、2つですよ。それより、火星で最初に栽培された野菜って何だと思いますか？",
        ),
        (
            "en",
            "Did you know octopuses have 3 hearts?",
            "No, it is two. Anyway, what vegetable was first grown on Mars?",
        ),
    ]:
        core32 = ProtoMindCore(init_transition=False)
        ext32 = WorkspaceExtractor(stats, None, core32.registry, tokenizer=tok)
        for p in ext32.extract_propositions(t_oct, turn_id=1, doc_id="chat", core=core32):
            core32.step(p)
        ps32 = ext32.extract_propositions(q_mars, turn_id=2, doc_id="chat", core=core32)
        tb32, _, _ = select_turn_focus_tbs(ps32, [core32.step(p) for p in ps32], user_text=q_mars)
        assert tb32 is None or tb32.epistemic_state == STATE_UNKNOWN, f"[{lang}] Mars query leaked octopus claim: {tb32}"

    # 33. Numeric-agreement YN confirmation returns STATE_KNOWN pol=+1 (JA & EN, v6.1)
    for lang, t_hearts, q_confirm in [
        (
            "ja",
            "タコって3つの心臓を持ってるんですよ、知ってました？",
            "大丈夫ですよ。では最後に確認ですが、タコの心臓は3つで合ってますよね？",
        ),
        (
            "en",
            "Octopuses have 3 hearts.",
            "Just to confirm, do octopuses have 3 hearts?",
        ),
    ]:
        core33 = ProtoMindCore(init_transition=False)
        ext33 = WorkspaceExtractor(stats, None, core33.registry, tokenizer=tok)
        for p in ext33.extract_propositions(t_hearts, turn_id=1, doc_id="chat", core=core33):
            core33.step(p)
        ps33 = ext33.extract_propositions(q_confirm, turn_id=2, doc_id="chat", core=core33)
        tb33, _, _ = select_turn_focus_tbs(ps33, [core33.step(p) for p in ps33], user_text=q_confirm)
        assert tb33 is not None and tb33.epistemic_state == STATE_KNOWN and tb33.polarity == 1, (
            f"[{lang}] numeric confirmation should be KNOWN pol=+1, got {tb33}"
        )

    # 34. Self-verification penalty catches inverted negation and negated-claim affirmation on Turn 1 (JA & EN, v6.1)
    for lang, t_intro, bad_inv, bad_pos, good_ack in [
        (
            "ja",
            "こんにちは。そういえば、イルカは魚ではなくて哺乳類なんだそうですよ。",
            "そうなんですか。じゃあ、イルカは哺乳類じゃないってことですね。",
            "ああ、それは知らなかったです。イルカが魚の仲間なのは面白いですね。",
            "へえ、イルカは魚ではなくて哺乳類なんですね。",
        ),
        (
            "en",
            "Hello. By the way, dolphins are mammals, not fish.",
            "So dolphins are not mammals then.",
            "Oh, it is interesting that dolphins are fish.",
            "Oh, dolphins are mammals, not fish.",
        ),
    ]:
        chat34 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat34.turn_seq = 1
        chat34.history_turns = [(0, t_intro)]
        ps34 = chat34.extractor.extract_propositions(t_intro, turn_id=1, doc_id="chat", core=chat34.core)
        tb34, _, _ = select_turn_focus_tbs(ps34, [chat34.core.step(p) for p in ps34], user_text=t_intro)
        assert tb34 is not None
        p_inv = chat34._self_verification_penalty(bad_inv, tb34, has_desk_evidence=False, user_text=t_intro)
        p_pos = chat34._self_verification_penalty(bad_pos, tb34, has_desk_evidence=False, user_text=t_intro)
        p_ok = chat34._self_verification_penalty(good_ack, tb34, has_desk_evidence=False, user_text=t_intro)
        assert p_inv <= -2.0, f"[{lang}] expected penalty on inverted negation, got {p_inv}"
        assert p_pos <= -2.0, f"[{lang}] expected penalty on negated-claim affirmation, got {p_pos}"
        assert p_ok == 0.0, f"[{lang}] expected 0.0 penalty on accurate ack, got {p_ok}"

    # 35. Verification-gated replacement: Turn 2 (`not A, B`) raises CONTRADICTORY, Turn 3 confirmation of B supersedes A (JA & EN, v6.1)
    for lang, t_wrong, t_fix, t_confirm, q_cat, bad_ans, good_ans in [
        (
            "ja",
            "最近知ったんですけど、タコって実は貝の仲間なんだそうですよ。",
            "実はタコは貝ではなくて頭足類という別の分類なんですよ。",
            "タコは正しくは頭足類なんですよ。",
            "タコは何類に分類されるんでしたっけ？",
            "貝",
            "頭足類",
        ),
        (
            "en",
            "Octopuses are shellfish.",
            "Actually, octopuses are not shellfish, they are classified as cephalopods.",
            "Octopuses really are cephalopods.",
            "How are octopuses classified?",
            "shellfish",
            "cephalopods",
        ),
    ]:
        core35 = ProtoMindCore(init_transition=False)
        ext35 = WorkspaceExtractor(stats, None, core35.registry, tokenizer=tok)
        for p in ext35.extract_propositions(t_wrong, turn_id=1, doc_id="chat", core=core35):
            core35.step(p)
        ps_fix = ext35.extract_propositions(t_fix, turn_id=2, doc_id="chat", core=core35)
        tb_fix, _, _ = select_turn_focus_tbs(ps_fix, [core35.step(p) for p in ps_fix], user_text=t_fix)
        assert tb_fix is not None and tb_fix.epistemic_state == STATE_CONTRADICTORY, f"[{lang}] turn2 got {tb_fix}"
        assert core35.desk.pending_conflict is not None, f"[{lang}] expected pending_conflict before confirmation"
        ps_conf = ext35.extract_propositions(t_confirm, turn_id=3, doc_id="chat", core=core35)
        tb_conf, _, _ = select_turn_focus_tbs(ps_conf, [core35.step(p) for p in ps_conf], user_text=t_confirm)
        assert tb_conf is not None and tb_conf.epistemic_state == STATE_REVISED, f"[{lang}] turn3 got {tb_conf}"
        assert core35.desk.pending_conflict is None, f"[{lang}] pending_conflict not cleared after confirmation"
        ps_q35 = ext35.extract_propositions(q_cat, turn_id=4, doc_id="chat", core=core35)
        tb35, _, _ = select_turn_focus_tbs(ps_q35, [core35.step(p) for p in ps_q35], user_text=q_cat)
        assert tb35 is not None and tb35.epistemic_state == STATE_KNOWN, f"[{lang}] got {tb35}"
        ans_s35 = (tb35.surface_element or "") + " " + core35.registry.concept_name(tb35.answer_entity_id)
        assert good_ans.lower() in ans_s35.lower() and bad_ans.lower() not in (tb35.surface_element or "").lower(), (
            f"[{lang}] expected revised '{good_ans}' without stale '{bad_ans}', got {ans_s35!r}"
        )
        if lang == "en":
            ps_isa35 = ext35.extract_propositions("What are octopuses?", turn_id=5, doc_id="chat", core=core35)
            tb_isa35, _, _ = select_turn_focus_tbs(ps_isa35, [core35.step(p) for p in ps_isa35], user_text="What are octopuses?")
            assert tb_isa35 is not None and tb_isa35.epistemic_state == STATE_KNOWN
            isa_ans35 = (tb_isa35.surface_element or "") + " " + core35.registry.concept_name(tb_isa35.answer_entity_id)
            assert good_ans.lower() in isa_ans35.lower() and bad_ans.lower() not in isa_ans35.lower(), (
                f"[en] is_a query expected '{good_ans}' without '{bad_ans}', got {isa_ans35!r}"
            )

    # 36. False-presupposition YN echoed question gets penalized vs direct factual correction (JA & EN, v6.1)
    for lang, t_fact36, q_false36, bad_echo36, good_corr36 in [
        (
            "ja",
            "タコは8本の腕を持っています。",
            "タコは実は腕が6本しかないって知っていましたか？",
            "いいえ、タコは腕が6本しかないではありませんか？",
            "いえ、タコの腕は8本ですよ。",
        ),
        (
            "en",
            "Octopuses have 8 arms.",
            "Did you know octopuses have 6 arms?",
            "No, don't octopuses have 6 arms?",
            "No, octopuses have 8 arms.",
        ),
    ]:
        chat36 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat36.turn_seq = 1
        chat36.history_turns = [(0, t_fact36), (1, "なるほど。"), (0, q_false36)]
        for p in chat36.extractor.extract_propositions(t_fact36, turn_id=1, doc_id="chat", core=chat36.core):
            chat36.core.step(p)
        chat36.turn_seq = 2
        ps_q36 = chat36.extractor.extract_propositions(q_false36, turn_id=2, doc_id="chat", core=chat36.core)
        tb36, _, _ = select_turn_focus_tbs(ps_q36, [chat36.core.step(p) for p in ps_q36], user_text=q_false36)
        assert tb36 is not None and tb36.epistemic_state == STATE_KNOWN and tb36.polarity == -1, f"[{lang}] got {tb36}"
        p_bad36 = chat36._self_verification_penalty(bad_echo36, tb36, has_desk_evidence=True, user_text=q_false36)
        p_good36 = chat36._self_verification_penalty(good_corr36, tb36, has_desk_evidence=True, user_text=q_false36)
        assert p_bad36 <= -2.0 and p_good36 == 0.0, f"[{lang}] p_bad36={p_bad36} p_good36={p_good36}"

    # 37. Assistant self-contradiction against own prior positive claim in open chat gets penalized (JA & EN, v6.1)
    for lang, u_q37, self_prev37, u_next37, bad_self_neg, good_self_pos, ok_other_neg in [
        (
            "ja",
            "最近買った果物はありますか？",
            "ぶどうとか梨ですね。あとは桃もよく買ってますよ。",
            "冷たいぶどうは格別ですよね。梨も美味しいです。",
            "梨もいいですね。私はぶどうが苦手で、あまり食べないんですよ。",
            "そうですね、ぶどうや梨は冷やすと美味しいですよね。",
            "私はキウイは苦手で食べません。",
        ),
        (
            "en",
            "What fruit did you buy recently?",
            "I bought grapes and pears.",
            "Cold grapes are great, and pears too.",
            "Pears are nice. I do not like grapes and rarely eat them.",
            "Yes, grapes and pears are delicious.",
            "I do not like kiwis.",
        ),
    ]:
        chat37 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat37.turn_seq = 2
        chat37.history_turns = [(0, u_q37), (1, self_prev37), (0, u_next37)]
        tb_empty37 = ThoughtBox(speech_act=0, epistemic_state=STATE_SOCIAL, meta_class=0)
        p_neg37 = chat37._self_verification_penalty(bad_self_neg, tb_empty37, has_desk_evidence=False, user_text=u_next37)
        p_pos37 = chat37._self_verification_penalty(good_self_pos, tb_empty37, has_desk_evidence=False, user_text=u_next37)
        p_oth37 = chat37._self_verification_penalty(ok_other_neg, tb_empty37, has_desk_evidence=False, user_text=u_next37)
        assert p_neg37 <= -2.0, f"[{lang}] expected penalty on assistant self-contradiction, got {p_neg37}"
        assert p_pos37 == 0.0 and p_oth37 == 0.0, f"[{lang}] p_pos37={p_pos37} p_oth37={p_oth37}"

    # 38. Abrupt 1-word reply on long enthusiastic question loses to informative reply (JA & EN, v6.1)
    for lang, long_q38, abrupt_rep, good_rep38 in [
        (
            "ja",
            "最近すごくハマってるカフェがあって、抹茶ラテが濃いんですが、甘いものって苦手ですか？",
            "苦手。",
            "甘いものは少し苦手ですが、抹茶の渋みは好きですよ。",
        ),
        (
            "en",
            "There is a cozy little cafe downtown that serves rich matcha lattes and sweet pastries, so do you dislike sweets?",
            "No.",
            "I am not too fond of very sweet drinks, though I enjoy matcha.",
        ),
    ]:
        lm38 = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=256, dropout=0.0)
        chat38 = UnifiedProtoMindChat(tok, lm38, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat38.turn_seq = 1
        chat38.history_turns = [(0, "こんにちは"), (1, "こんにちは")]
        outs38 = [abrupt_rep.strip(), good_rep38.strip()]
        idx38 = {"k": 0}

        def _gen38(prompt_ids, device, **kw):
            s = outs38[idx38["k"] % len(outs38)]
            idx38["k"] += 1
            return tok.encode(s + "\n")

        lm38.generate = _gen38  # type: ignore[method-assign]
        lm38.score_continuation = lambda *a, **kw: -2.0  # type: ignore[method-assign]
        lm38.score_continuation_with_min = lambda *a, **kw: (-2.0, -2.5)  # type: ignore[method-assign]
        rep38, _ = chat38.respond(long_q38, n_candidates=2, temperature=0.4)
        assert rep38 == good_rep38, f"[{lang}] expected full reply over abrupt '{abrupt_rep}', got {rep38!r}"

    # 39. Current-turn zero-anaphora negated-claim affirmation gets penalized (JA & EN, v6.1)
    for lang, u_fix39, bad_aff39, good_acc39, good_contrast39 in [
        (
            "ja",
            "あいにく、月見バーガーではなくて、月見あんぱんだそうですよ。",
            "そうなんですね。今度、月見バーガーの話を聞いてみたいです。",
            "なるほど、月見あんぱんなんですね。",
            "バーガーではなくて、あんぱんなんですね。",
        ),
        (
            "en",
            "Actually, it is not a moon burger, it is a moon bun.",
            "I see. Next time I would like to hear about the moon burger.",
            "Oh, so it is a moon bun.",
            "Oh, it is a bun, not a burger.",
        ),
    ]:
        chat39 = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        chat39.turn_seq = 1
        tb39 = ThoughtBox(speech_act=0, epistemic_state=STATE_SOCIAL, meta_class=0)
        p_bad39 = chat39._self_verification_penalty(bad_aff39, tb39, has_desk_evidence=False, user_text=u_fix39)
        p_acc39 = chat39._self_verification_penalty(good_acc39, tb39, has_desk_evidence=False, user_text=u_fix39)
        p_con39 = chat39._self_verification_penalty(good_contrast39, tb39, has_desk_evidence=False, user_text=u_fix39)
        assert p_bad39 <= -2.0, f"[{lang}] expected penalty for affirming negated claim, got {p_bad39}"
        assert p_acc39 == 0.0 and p_con39 == 0.0, f"[{lang}] p_acc39={p_acc39} p_con39={p_con39}"

    # 40. Pre-discourse-shift subjectless reaction must NOT pollute prior entity LTM & single-scalar WH recalls (JA & EN, v6.1)
    for lang, t_fact40, t_q40, exp_frag40, bad_tok40 in [
        (
            "ja",
            "今日はいい天気ですね。そういえば、タコの血液って実は青色なんですよ。",
            "料理いいですね。そういえばさっき、タコの血液は何色って言いましたっけ？",
            "青色",
            "料理",
        ),
        (
            "en",
            "The weather is nice today. By the way, octopus blood is actually blue.",
            "Cooking sounds great. By the way, what color is octopus blood?",
            "blue",
            "cooking",
        ),
    ]:
        core40 = ProtoMindCore(init_transition=False)
        ext40 = WorkspaceExtractor(stats, None, core40.registry, tokenizer=tok)
        for p in ext40.extract_propositions(t_fact40, turn_id=1, doc_id="chat", core=core40):
            core40.step(p)
        ps40 = ext40.extract_propositions(t_q40, turn_id=2, doc_id="chat", core=core40)
        tb40, _, _ = select_turn_focus_tbs(ps40, [core40.step(p) for p in ps40], user_text=t_q40)
        assert tb40 is not None and tb40.epistemic_state == STATE_KNOWN, f"[{lang}] expected STATE_KNOWN, got {tb40}"
        ans40 = (tb40.surface_element or "") + " " + core40.registry.concept_name(tb40.answer_entity_id)
        assert exp_frag40.lower() in ans40.lower(), f"[{lang}] expected '{exp_frag40}' in {ans40!r}"
        ent40 = tb40.entity_id
        assert ent40 is not None and not any(
            bad_tok40 in (core40.registry.element_surface(lid) or "").lower()
            for (ek, lid), recs in core40.ltm.claims.items()
            if ek == ent40 and lid >= 0 and any(not r.superseded for r in recs)
        ), f"[{lang}] reaction '{bad_tok40}' polluted LTM for entity {ent40}"

    # 41. Compound attribute entity scalar value contradiction & non-overwrite without confirmation (JA & EN, v6.1)
    for lang, t_fact41, t_wrong41, t_q41, exp41 in [
        (
            "ja",
            "タコの血液は青色ですよ。",
            "いえいえ、私はタコの血液は赤いと言いましたよ。",
            "タコの血液の色、もう一度確認してもいいですか？",
            "青色",
        ),
        (
            "en",
            "Octopus blood is blue.",
            "No, I said octopus blood is red.",
            "The color of octopus blood, can I confirm again?",
            "blue",
        ),
    ]:
        core41 = ProtoMindCore(init_transition=False)
        ext41 = WorkspaceExtractor(stats, None, core41.registry, tokenizer=tok)
        for p in ext41.extract_propositions(t_fact41, turn_id=1, doc_id="chat", core=core41):
            core41.step(p)
        ps_w41 = ext41.extract_propositions(t_wrong41, turn_id=2, doc_id="chat", core=core41)
        tbs_w41 = [core41.step(p) for p in ps_w41]
        assert any(tb_w.epistemic_state == STATE_CONTRADICTORY for tb_w in tbs_w41), (
            f"[{lang}] expected STATE_CONTRADICTORY on scalar value conflict, got {tbs_w41}"
        )
        ps_q41 = ext41.extract_propositions(t_q41, turn_id=3, doc_id="chat", core=core41)
        tb41, _, _ = select_turn_focus_tbs(ps_q41, [core41.step(p) for p in ps_q41], user_text=t_q41)
        assert tb41 is not None and tb41.epistemic_state == STATE_KNOWN, f"[{lang}] got {tb41}"
        ans41 = (tb41.surface_element or "") + " " + core41.registry.concept_name(tb41.answer_entity_id)
        assert exp41.lower() in ans41.lower(), f"[{lang}] expected preserved '{exp41}', got {ans41!r}"

    # 42. Adverbial-prefixed known-entity clause attaches to known entity (JA & EN, v6.1)
    for lang, t_fact42, t_fix42, bad_adv42, good_ent42 in [
        ("ja", "タコの血液は青色ですよ。", "正しくはタコの血液は青で、ヘモシアニンのおかげです。", "正しく", "タコの血液"),
        ("en", "Octopus blood is blue.", "Strictly, octopus blood is blue due to copper.", "strictly", "octopus blood"),
    ]:
        core42 = ProtoMindCore(init_transition=False)
        ext42 = WorkspaceExtractor(stats, None, core42.registry, tokenizer=tok)
        for p in ext42.extract_propositions(t_fact42, turn_id=1, doc_id="chat", core=core42):
            core42.step(p)
        ps42 = ext42.extract_propositions(t_fix42, turn_id=2, doc_id="chat", core=core42)
        ents42 = [core42.registry.concept_name(p.entity_id) for p in ps42 if p.entity_id is not None]
        assert any(good_ent42.lower() == e.lower() for e in ents42), f"[{lang}] expected '{good_ent42}' in {ents42}"
        assert all(bad_adv42.lower() != e.lower() for e in ents42), f"[{lang}] adverbial '{bad_adv42}' in {ents42}"

    # 43. Episodic topic-frame WH recall & meta-reminder YN recall recover Turn 1 facts with pol=+1 (JA & EN, v6.1)
    for lang, t_f43, q_wh43, q_yn43, exp_frag43 in [
        (
            "ja",
            "タコは軟体動物の中でも特に脳が発達していて、8本の腕を別々に動かせるんですよ。",
            "僕が初めてタコについて話した時、何を特徴として挙げたか覚えていますか？",
            "私が最初に挙げたタコの特徴を思い出せますか？",
            "軟体動物",
        ),
        (
            "en",
            "Octopuses are clever mollusks that can control 8 arms independently.",
            "The octopus features we discussed, what were they?",
            "The octopus features, do you remember?",
            "mollusks",
        ),
    ]:
        core43 = ProtoMindCore(init_transition=False)
        ext43 = WorkspaceExtractor(stats, None, core43.registry, tokenizer=tok)
        for p in ext43.extract_propositions(t_f43, turn_id=1, doc_id="chat", core=core43):
            core43.step(p)
        ps_wh43 = ext43.extract_propositions(q_wh43, turn_id=2, doc_id="chat", core=core43)
        tb_wh43, _, _ = select_turn_focus_tbs(ps_wh43, [core43.step(p) for p in ps_wh43], user_text=q_wh43)
        assert tb_wh43 is not None and tb_wh43.epistemic_state == STATE_KNOWN, f"[{lang}] wh got {tb_wh43}"
        ps_yn43 = ext43.extract_propositions(q_yn43, turn_id=3, doc_id="chat", core=core43)
        tb_yn43, _, _ = select_turn_focus_tbs(ps_yn43, [core43.step(p) for p in ps_yn43], user_text=q_yn43)
        assert tb_yn43 is not None and tb_yn43.epistemic_state == STATE_KNOWN and tb_yn43.polarity >= 1, (
            f"[{lang}] yn expected KNOWN pol>=1, got {tb_yn43}"
        )
        ans43 = (tb_yn43.surface_element or "") + " " + core43.registry.concept_name(tb_yn43.answer_entity_id)
        assert exp_frag43.lower() in ans43.lower(), f"[{lang}] expected '{exp_frag43}', got {ans43!r}"
