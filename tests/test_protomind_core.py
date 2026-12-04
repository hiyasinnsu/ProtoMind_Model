"""Comprehensive unit tests for Stage 3 Unified ProtoMind Core (models/protomind_core.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_INVITE,
    ACT_REVISE,
    ACT_SOCIAL,
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_SOLVABLE,
    REL_IS_A,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    Proposition,
    ProtoMindCore,
)


def test_assert_query_and_alias_binding():
    core = ProtoMindCore()
    reg = core.registry
    ringo = reg.get_or_create_concept("りんご")
    reg.bind_alias("リンゴ", ringo)
    reg.bind_alias("apple", ringo)
    akai = reg.get_or_create_element("あかい")

    tb1 = core.step(Proposition(ACT_ASSERT, ringo, akai, polarity=1, raw_text="りんごはあかいよ"))
    assert tb1.epistemic_state == STATE_ACCEPT
    assert tb1.meta_class == META_SOLVABLE

    tb2 = core.step(Proposition(ACT_ASK_YN, reg.get_or_create_concept("apple"), akai, raw_text="is apple red?"))
    assert tb2.epistemic_state == STATE_KNOWN
    assert tb2.polarity == 1
    assert "〈考え〉" in tb2.render_debug(reg, core.desk.turn_texts)


def test_inheritance_derivation_and_ask_wh():
    core = ProtoMindCore()
    reg = core.registry
    kujira = reg.get_or_create_concept("くじら")
    kororo = reg.get_or_create_concept("ころろ")
    tori = reg.get_or_create_concept("とり")
    piyo = reg.get_or_create_concept("ぴよ")
    hane = reg.get_or_create_concept("はね")

    umi = reg.get_or_create_element("うみにいる")
    tsukau = reg.get_or_create_element("つかう")

    core.step(Proposition(ACT_ASSERT, kujira, umi, polarity=1, raw_text="くじらはうみにいるよ"))
    core.step(Proposition(ACT_ASSERT, kororo, REL_IS_A, polarity=1, target_entity_id=kujira, raw_text="ころろはくじらだよ"))

    tb = core.step(Proposition(ACT_ASK_YN, kororo, umi, raw_text="ころろはうみにいる？"))
    assert tb.epistemic_state == STATE_DERIVED
    assert tb.polarity == 1
    assert len(tb.evidence_turns) == 2

    core.step(Proposition(ACT_ASSERT, tori, tsukau, polarity=1, target_entity_id=hane, raw_text="とりははねをつかってとぶ"))
    core.step(Proposition(ACT_ASSERT, piyo, REL_IS_A, polarity=1, target_entity_id=tori))
    tb_wh = core.step(Proposition(ACT_ASK_WH, piyo, tsukau, raw_text="ぴよはなにをつかってとぶ？"))
    assert tb_wh.epistemic_state == STATE_DERIVED
    assert tb_wh.answer_entity_id == hane


def test_unknown_and_eig_inquiry_selection():
    core = ProtoMindCore()
    reg = core.registry
    ringo = reg.get_or_create_concept("りんご")
    lemon = reg.get_or_create_concept("れもん")
    punyo = reg.get_or_create_concept("ぷにょ")
    amai = reg.get_or_create_element("あまい")
    akai = reg.get_or_create_element("あかい")

    # amai cleanly separates ringo (+1) from lemon (-1)
    core.step(Proposition(ACT_ASSERT, ringo, amai, polarity=1))
    core.step(Proposition(ACT_ASSERT, lemon, amai, polarity=-1))

    tb = core.step(Proposition(ACT_ASK_YN, punyo, akai))
    assert tb.epistemic_state == STATE_UNKNOWN
    assert tb.meta_class == META_AMBIGUOUS
    assert tb.inquiry_element_id == amai


def test_contradiction_hold_and_verification_gated_revision():
    core = ProtoMindCore()
    reg = core.registry
    piyo = reg.get_or_create_concept("ぴよぴ")
    tobu = reg.get_or_create_element("とぶ")

    core.step(Proposition(ACT_ASSERT, piyo, tobu, polarity=1, raw_text="ぴよぴはとぶよ"))
    tb_c = core.step(Proposition(ACT_ASSERT, piyo, tobu, polarity=-1, raw_text="ぴよぴはとばないよ"))
    assert tb_c.epistemic_state == STATE_CONTRADICTORY
    assert tb_c.meta_class == META_CONTRADICTORY
    assert core.ltm.belief_state(piyo, tobu)[0] == 1   # blocked poison overwrite!

    # Confirm revision -> memory updates cleanly
    tb_r = core.step(Proposition(ACT_REVISE, piyo, tobu, polarity=-1, raw_text="うん、ぴよぴはとばないよ"))
    assert tb_r.epistemic_state == STATE_REVISED
    assert core.ltm.belief_state(piyo, tobu)[0] == -1

    # Confirming opposite again holds & if user reaffirms stored value -> keeps stored belief
    tb_c2 = core.step(Proposition(ACT_ASSERT, piyo, tobu, polarity=1, raw_text="ぴよぴはとぶよ"))
    assert tb_c2.epistemic_state == STATE_CONTRADICTORY
    tb_k = core.step(Proposition(ACT_REVISE, piyo, tobu, polarity=-1, raw_text="やっぱりとばない"))
    assert tb_k.epistemic_state == STATE_KNOWN
    assert core.ltm.belief_state(piyo, tobu)[0] == -1


def test_zero_anaphora_social_and_partition_lattice_subdivision():
    core = ProtoMindCore()
    reg = core.registry
    ringo = reg.get_or_create_concept("りんご")
    nashi = reg.get_or_create_concept("なし")
    kaki = reg.get_or_create_concept("しぶがき")
    marui = reg.get_or_create_element("まるい")
    amai = reg.get_or_create_element("あまい")

    core.step(Proposition(ACT_ASSERT, ringo, marui, polarity=1))
    # Omitted subject resolves to ringo!
    core.step(Proposition(ACT_ASSERT, None, amai, polarity=1))
    assert core.ltm.belief_state(ringo, amai)[0] == 1

    # Social & invite don't touch factual memory
    tb_s = core.step(Proposition(ACT_SOCIAL, raw_text="こんにちは"))
    tb_i = core.step(Proposition(ACT_INVITE, raw_text="あそぼう"))
    assert tb_s.epistemic_state == STATE_SOCIAL and tb_i.epistemic_state == STATE_SOCIAL

    # PartitionLattice subdivides unified {marui, amai} block upon contrast (shibugaki is marui(+1) & amai(-1))
    core.step(Proposition(ACT_ASSERT, nashi, marui, polarity=1))
    core.step(Proposition(ACT_ASSERT, nashi, amai, polarity=1))
    assert core.ltm.lattice.num_blocks() == 1
    core.step(Proposition(ACT_ASSERT, kaki, marui, polarity=1))
    core.step(Proposition(ACT_ASSERT, kaki, amai, polarity=-1))
    assert core.ltm.lattice.num_blocks() == 2


def test_read_document_persistence_and_transition_engine(tmp_path: Path):
    core = ProtoMindCore()
    reg = core.registry
    kujira = reg.get_or_create_concept("クジラ")
    honyu = reg.get_or_create_element("哺乳類")
    umi = reg.get_or_create_element("海に住む")

    res = core.read_document(
        [
            Proposition(ACT_ASSERT, kujira, honyu, polarity=1),
            Proposition(ACT_ASSERT, None, umi, polarity=1),       # zero-anaphora inside article!
            Proposition(ACT_ASSERT, kujira, honyu, polarity=-1),  # contradictory line held off
        ],
        doc_id="jawiki:クジラ",
    )
    assert res == {"doc_id": "jawiki:クジラ", "memory_layer": "knowledge", "accepted": 2, "contradictions_held": 1}

    core.reset_conversation()
    assert len(core.desk.propositions) == 0 and core.desk.active_entity_id is None
    assert core.ltm.belief_state(kujira, umi)[0] == 1

    core.save(tmp_path)
    reloaded = ProtoMindCore.load(tmp_path)
    assert reloaded.ltm.belief_state(kujira, honyu)[0] == 1
    assert reloaded.ltm.belief_state(kujira, umi)[0] == 1

    # Real ProtoMindV2 TransitionEngine: 1) <= 8x4 exact board, 2) dynamic 12x6 workspace projection
    out_small = reloaded.transition.induce_transition(
        torch.randint(0, 4, (2, 3, 6, 4)),
        torch.randint(0, 4, (2, 3, 6, 4)),
        torch.zeros(2, 3, 6, 6, dtype=torch.long),
        torch.ones(2, 3, 6, dtype=torch.bool),
        torch.randint(0, 4, (2, 6, 4)),
        torch.zeros(2, 6, 6, dtype=torch.long),
        torch.ones(2, 6, dtype=torch.bool),
    )
    assert out_small["meta_logits"].shape == (2, 3)
    assert torch.isfinite(out_small["meta_logits"]).all()

    out_large = reloaded.transition.induce_transition(
        torch.randint(0, 4, (2, 3, 12, 6)),
        torch.randint(0, 4, (2, 3, 12, 6)),
        torch.zeros(2, 3, 12, 12, dtype=torch.long),
        torch.ones(2, 3, 12, dtype=torch.bool),
        torch.randint(0, 4, (2, 12, 6)),
        torch.zeros(2, 12, 12, dtype=torch.long),
        torch.ones(2, 12, dtype=torch.bool),
    )
    assert out_large["meta_logits"].shape == (2, 3)
    assert torch.isfinite(out_large["query_logits"]).all()


def test_unknown_awareness_alias_latent_diff_and_concrete_grounding(tmp_path: Path):
    core = ProtoMindCore()
    reg = core.registry
    ringo_h = reg.get_or_create_concept("りんご")
    ringo_k = reg.get_or_create_concept("リンゴ")
    budo = reg.get_or_create_concept("ぶどう")
    melon = reg.get_or_create_concept("メロン")
    akai = reg.get_or_create_element("あかい")
    amai = reg.get_or_create_element("あまい")
    fusa = reg.get_or_create_element("房になる")

    # 1. Alias hypothesis -> confirmed same -> shared concept ID & parameters
    core.step(Proposition(ACT_ASSERT, ringo_h, akai, polarity=1))
    tb_alias = core.step(Proposition(ACT_ASSERT, ringo_k, akai, polarity=1))
    assert tb_alias.unknown_kind == "unverified_identity" and tb_alias.candidate_concept_id == ringo_h
    assert any(u.kind == "unverified_identity" for u in core.what_is_unknown())

    core.resolve_identity("りんご", "リンゴ", same=True)
    assert reg.surface_to_concept["リンゴ"] == reg.surface_to_concept["りんご"]
    assert not any(u.kind == "unverified_identity" for u in core.what_is_unknown())

    # 2. Same known feature as りんご -> TENTATIVE -> told DIFFERENT -> new latent variable allocated!
    tb_budo = core.step(Proposition(ACT_ASSERT, budo, akai, polarity=1))
    assert tb_budo.unknown_kind == "unverified_identity"
    tb_diff = core.resolve_identity("りんご", "ぶどう", same=False)
    assert tb_diff.unknown_kind == "unresolved_difference"
    v_ringo = core.ltm.lattice.concept_block_vector("c0")
    v_budo = core.ltm.lattice.concept_block_vector(f"c{budo}")
    assert v_ringo != v_budo and len(core.ltm.lattice.latent_blocks) == 1
    assert any(u.kind == "unresolved_difference" for u in core.what_is_unknown())

    # Save/load preserves latent variable & unknown awareness cleanly
    core.save(tmp_path)
    reloaded = ProtoMindCore.load(tmp_path)
    assert len(reloaded.ltm.lattice.latent_blocks) == 1

    # 3. Teaching concrete distinguishing feature automatically grounds & resolves latent variable
    reloaded.step(Proposition(ACT_ASSERT, budo, fusa, polarity=1))
    reloaded.step(Proposition(ACT_ASSERT, ringo_h, fusa, polarity=-1))
    assert len(reloaded.ltm.lattice.latent_blocks) == 0
    assert not any(u.kind == "unresolved_difference" for u in reloaded.what_is_unknown())

    # 4. Unknown property awareness clears once answered
    reloaded.step(Proposition(ACT_ASK_YN, melon, amai, polarity=0))
    assert any(u.kind == "missing_property" and u.concept_a == melon for u in reloaded.what_is_unknown())
    reloaded.step(Proposition(ACT_ASSERT, melon, amai, polarity=1))
    assert not any(u.kind == "missing_property" and u.concept_a == melon for u in reloaded.what_is_unknown())
