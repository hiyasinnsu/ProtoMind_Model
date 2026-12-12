"""1 対 1 の原子命題照合（2026-12-04 改定の原則 4・7）の構造テスト（日英）。

照合器そのものの賢さではなく、ProtoMind 側の決まり（極性の組み合わせ・継承の列挙・例外の優先・
主語の取り違えに左右されないこと・読んでいる最中の例外を矛盾扱いしないこと）を、表で答える
スタブ照合器で確かめる。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.atomic_matcher import AtomicMatcherHead, NeuralAtomicMatcher
from models.protomind_core import (
    ACT_ASK_YN,
    ACT_ASSERT,
    MATCH_EXCLUSIVE,
    MATCH_NEGATED,
    MATCH_SAME,
    MATCH_UNRELATED,
    REL_IS_A,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    ClaimRecord,
    ProtoMindCore,
    Proposition,
    atomic_verdict_polarity,
)


class TableMatcher:
    """(subject, predicate, clause) -> relation. Anything not listed is UNRELATED."""

    def __init__(self, table: dict[tuple[str, str, str], int]) -> None:
        self.table = table
        self.calls: list[tuple[list[tuple[str, str]], str]] = []

    def relate_many(self, atoms, clause):
        self.calls.append((list(atoms), clause))
        return [(self.table.get((s, p, clause), MATCH_UNRELATED), 0.9) for s, p in atoms]


def _core_with(facts, isa=()):
    core = ProtoMindCore(init_transition=False)
    reg = core.registry
    ids: dict[str, int] = {}
    for subj, pred, pol in facts:
        c = ids.setdefault(subj, reg.get_or_create_concept(subj))
        el = reg.get_or_create_element(pred)
        reg.register_element_surface(el, pred)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c, element_id=el, polarity=pol, doc_id="d", raw_text=f"{subj} {pred}"))
    for child, parent in isa:
        c = ids.setdefault(child, reg.get_or_create_concept(child))
        p = ids.setdefault(parent, reg.get_or_create_concept(parent))
        core.ltm.add_verified_claim(ClaimRecord(entity_id=c, element_id=REL_IS_A, polarity=1, target_entity_id=p, doc_id="d"))
    return core, ids


def test_verdict_polarity_table() -> None:
    assert atomic_verdict_polarity(MATCH_SAME, 1) == 1
    assert atomic_verdict_polarity(MATCH_SAME, -1) == -1
    assert atomic_verdict_polarity(MATCH_NEGATED, 1) == -1
    assert atomic_verdict_polarity(MATCH_NEGATED, -1) == 1
    assert atomic_verdict_polarity(MATCH_EXCLUSIVE, 1) == -1
    assert atomic_verdict_polarity(MATCH_EXCLUSIVE, -1) == 0
    assert atomic_verdict_polarity(MATCH_UNRELATED, 1) == 0


def test_yes_no_question_is_settled_even_when_subject_slot_is_wrong_ja_en() -> None:
    for subj, pred, q, wrong in (
        ("ミズハリ", "青いひれを持つ", "ミズハリのひれは青いですか？", "ミズハリのひれ"),
        ("velbrins", "have blue fins", "Are the fins of velbrins blue?", "fins"),
    ):
        core, ids = _core_with([(subj, pred, 1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, pred, q): MATCH_SAME})
        bad_ent = core.registry.get_or_create_concept(wrong)
        bad_el = core.registry.get_or_create_element("x")
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=bad_ent, element_id=bad_el, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_KNOWN and tb.polarity == 1 and tb.entity_id == ids[subj], tb
        # 主語も述語も埋まらなかった問いでも、節そのものを照合する
        tb2 = core.step(Proposition(ACT_ASK_YN, entity_id=None, element_id=None, polarity=0, raw_text=q))
        assert tb2.epistemic_state == STATE_KNOWN and tb2.polarity == 1, tb2


def test_unrelated_everywhere_does_not_invent_an_answer_ja_en() -> None:
    for subj, pred, q in (
        ("ミズハリ", "青いひれを持つ", "ミズハリは冬に卵を産みますか？"),
        ("velbrins", "have blue fins", "Do velbrins lay eggs in winter?"),
    ):
        core, ids = _core_with([(subj, pred, 1)])
        core.knowledge.atomic_matcher = TableMatcher({})
        el = core.registry.get_or_create_element("q")
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[subj], element_id=el, polarity=0, raw_text=q))
        assert tb.polarity == 0 and tb.epistemic_state not in (STATE_KNOWN, STATE_DERIVED), tb


def test_inheritance_is_enumerated_by_protomind_with_child_subject_ja_en() -> None:
    for child, parent, pred, q in (
        ("ユキホタリ", "ホタリ鳥", "夜に光る", "ユキホタリは夜にぼんやり光りますか？"),
        ("snowfins", "glowbirds", "glow at night", "Do snowfins give off light after dark?"),
    ):
        core, ids = _core_with([(parent, pred, 1)], isa=[(child, parent)])
        # 照合器には「子の主語＋親の述語」の形で渡る。親の主語のままでは無関係と答える
        m = TableMatcher({(child, pred, q): MATCH_SAME})
        core.knowledge.atomic_matcher = m
        el = core.registry.get_or_create_element("q")
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[child], element_id=el, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1 and tb.entity_id == ids[child], tb
        assert any((child, pred) in atoms for atoms, _ in m.calls)


def test_direct_exception_beats_inherited_content_ja_en() -> None:
    for child, parent, p_pred, c_pred, q in (
        ("スナトカゲ", "イワトカゲ", "卵を産む", "子どもを産む", "スナトカゲは卵を産みますか？"),
        ("dune skinks", "reef skinks", "lay eggs", "give live birth", "Do dune skinks lay eggs?"),
    ):
        core, ids = _core_with([(parent, p_pred, 1), (child, c_pred, 1)], isa=[(child, parent)])
        core.knowledge.atomic_matcher = TableMatcher({
            (child, p_pred, q): MATCH_SAME,       # 継承された親の性質
            (child, c_pred, q): MATCH_EXCLUSIVE,  # 子の直接の性質は排他な別の値
        })
        el = core.registry.get_or_create_element("q")
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[child], element_id=el, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_KNOWN and tb.polarity == -1, tb


def test_assertion_conflict_reads_the_clause_not_the_extracted_polarity_ja_en() -> None:
    for subj, pred, said in (
        ("ミズハリ", "青いひれを持つ", "ミズハリのひれは青くありません。"),
        ("velbrins", "have blue fins", "Velbrins don't have blue fins."),
    ):
        core, ids = _core_with([(subj, pred, 1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, pred, said): MATCH_NEGATED})
        el_id = core.registry.get_or_create_element(pred)  # 記憶と同じ要素（完全一致の照合では食い違いが見えない）
        # 抽出器が否定を読み落として +1 にした場合でも、節を読む照合器が矛盾を見つける
        tb = core.step(Proposition(ACT_ASSERT, entity_id=ids[subj], element_id=el_id, polarity=1, raw_text=said))
        assert tb.epistemic_state == STATE_CONTRADICTORY, tb


def test_paraphrased_restatement_is_known_not_new_and_new_fact_is_accepted_ja_en() -> None:
    for subj, pred, para, new in (
        ("コランセキ", "電気を通す", "コランセキには電気がよく流れます。", "コランセキは水に浮きます。"),
        ("corran stones", "conduct electricity", "Electricity passes through corran stones easily.", "Corran stones float on water."),
    ):
        core, ids = _core_with([(subj, pred, 1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, pred, para): MATCH_SAME})
        el1 = core.registry.get_or_create_element(para)
        tb = core.step(Proposition(ACT_ASSERT, entity_id=ids[subj], element_id=el1, polarity=1, raw_text=para, turn_id=2, utterance_id=2))
        assert tb.epistemic_state == STATE_KNOWN, tb
        el2 = core.registry.get_or_create_element(new)
        tb2 = core.step(Proposition(ACT_ASSERT, entity_id=ids[subj], element_id=el2, polarity=1, raw_text=new, turn_id=3, utterance_id=3))
        assert tb2.epistemic_state == STATE_ACCEPT, tb2


def test_silent_reading_stores_subtype_exception_instead_of_flagging_it_ja_en() -> None:
    for child, parent, pred, said in (
        ("クロホタリ", "ホタリ鳥", "夜に光る", "クロホタリは夜に光らない。"),
        ("inkfins", "glowbirds", "glow at night", "Inkfins do not glow at night."),
    ):
        core, ids = _core_with([(parent, pred, 1)], isa=[(child, parent)])
        core.knowledge.atomic_matcher = TableMatcher({(child, pred, said): MATCH_NEGATED})
        el = core.registry.get_or_create_element(pred)
        out = core.knowledge.read_document(
            [Proposition(ACT_ASSERT, entity_id=ids[child], element_id=el, polarity=-1, raw_text=said)],
            core.desk, core.ltm, "doc",
        )
        assert out["contradictions_held"] == 0 and out["accepted"] == 1, out
        # 会話で同じことを言われたら、継承と食い違う主張として気づく
        core2, ids2 = _core_with([(parent, pred, 1)], isa=[(child, parent)])
        core2.knowledge.atomic_matcher = TableMatcher({(child, pred, said): MATCH_NEGATED})
        el2 = core2.registry.get_or_create_element(pred)
        tb = core2.step(Proposition(ACT_ASSERT, entity_id=ids2[child], element_id=el2, polarity=-1, raw_text=said))
        assert tb.epistemic_state == STATE_CONTRADICTORY, tb


class _TinyLM(nn.Module):
    def __init__(self, d: int = 16, v: int = 64) -> None:
        super().__init__()
        self.d_model = d
        self.ctx = 32
        self.emb = nn.Embedding(v, d)

    def encode_hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)


class _ByteVocab:
    def encode(self, s: str) -> list[int]:
        return [b % 64 for b in s.encode("utf-8")]


def test_neural_matcher_runs_on_frozen_lm_states_ja_en() -> None:
    torch.manual_seed(0)
    head = AtomicMatcherHead(d_model=16, d_hid=8, n_heads=2, dropout=0.0)
    m = NeuralAtomicMatcher(head, _TinyLM(), _ByteVocab(), torch.device("cpu"), batch_size=2)
    atoms = [("ミズハリ", "青いひれを持つ"), ("velbrins", "have blue fins"), ("", "")]
    out = m.relate_many(atoms, "Are the fins of velbrins blue?")
    assert len(out) == 3
    assert all(0 <= r < 4 and 0.0 <= p <= 1.0 for r, p in out)
    # 同じ文の状態は 1 回だけ計算される
    assert "Are the fins of velbrins blue?" in m.cache._cache


def test_matcher_only_sees_one_atom_at_a_time_and_never_the_is_a_graph_ja_en() -> None:
    """照合器に渡るのは (主語, 述語) と節の 1 対 1 の組だけで、上位関係の辺そのものは渡らない（項目 4）。"""
    for child, mid, top, pred, q in (
        ("コユキホタリ", "ユキホタリ", "ホタリ鳥", "夜に光る", "コユキホタリは夜に光りますか？"),
        ("tiny snowfins", "snowfins", "glowbirds", "glow at night", "Do tiny snowfins glow at night?"),
    ):
        core, ids = _core_with([(top, pred, 1)], isa=[(child, mid), (mid, top)])
        m = TableMatcher({(child, pred, q): MATCH_SAME})
        core.knowledge.atomic_matcher = m
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[child], element_id=None, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1, tb
        for atoms, clause in m.calls:
            assert clause == q
            assert all(isinstance(a, tuple) and len(a) == 2 for a in atoms)
            # 上位関係（is_a）の主張は原子命題として渡さない
            assert all(p not in (mid, top) for _, p in atoms), atoms
        # 2 段の継承は ProtoMind が列挙し、根拠の連鎖（来歴）に上位関係の辺が 2 本入る
        atoms_all = core.ltm.memory_atoms(include_inherited=True)
        inh = [a for a in atoms_all if a.subject_id == ids[child] and a.depth == 2]
        assert len(inh) == 1 and len(inh[0].chain) == 2, inh
        assert tb.inference_provenance == "innate"


def test_matcher_cannot_create_inheritance_without_is_a_edges_ja_en() -> None:
    """上位関係の辺がなければ、照合器が「同じ」と言いたくても子の主語の原子命題は作られず、継承は起きない。"""
    for child, top, pred, q in (
        ("コユキホタリ", "ホタリ鳥", "夜に光る", "コユキホタリは夜に光りますか？"),
        ("tiny snowfins", "glowbirds", "glow at night", "Do tiny snowfins glow at night?"),
    ):
        core, ids = _core_with([(top, pred, 1)])
        ids[child] = core.registry.get_or_create_concept(child)
        m = TableMatcher({(child, pred, q): MATCH_SAME})
        core.knowledge.atomic_matcher = m
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[child], element_id=None, polarity=0, raw_text=q))
        assert tb.polarity == 0 and tb.epistemic_state not in (STATE_KNOWN, STATE_DERIVED), tb
        assert all((child, pred) not in atoms for atoms, _ in m.calls)


def test_matcher_sees_the_same_ancestors_as_derive_inherited_including_alias_bridge_ja_en() -> None:
    """照合器に渡す継承の原子命題は、既存の継承（`derive_inherited`）と同じ明示的 `is_a` 連鎖だけで作る（名前文字列だけの別名橋渡しは撤去済み）。"""
    for child, cat, parent, pred, q in (
        ("ハマシオ石", "岩塩の鉱物", "岩塩", "水に溶ける", "ハマシオ石は水に溶けますか？"),
        ("brine crystals", "salt mineral", "salt", "dissolve in water", "Do brine crystals dissolve in water?"),
    ):
        core_no_link, ids_no = _core_with([(parent, pred, 1)], isa=[(child, cat)])
        el_no = core_no_link.registry.get_or_create_element(pred)
        pol_no, _ = core_no_link.ltm.derive_inherited(ids_no[child], el_no, registry=core_no_link.registry)
        assert pol_no == 0  # Ledger #3 撤去: 名前包含だけでは継承しない

        core, ids = _core_with([(parent, pred, 1)], isa=[(child, cat), (cat, parent)])
        el = core.registry.get_or_create_element(pred)
        pol, _ = core.ltm.derive_inherited(ids[child], el, registry=core.registry)
        assert pol == 1
        atoms = core.ltm.memory_atoms(include_inherited=True, registry=core.registry)
        assert any(a.subject_id == ids[child] and a.claim.entity_id == ids[parent] for a in atoms), atoms
        core.knowledge.atomic_matcher = TableMatcher({(child, pred, q): MATCH_SAME})
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[child], element_id=None, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1, tb


def _tiny_modern_lm():
    from models.thought_lm import ProtoMindLM

    torch.manual_seed(0)
    cfg = {"arch": "modern", "d_model": 32, "n_layers": 3, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "ctx": 64, "dropout": 0.0}
    return ProtoMindLM.from_config(64, cfg).eval()


def test_cross_encoder_lora_is_detachable_base_lm_is_bit_identical_outside_ja_en() -> None:
    from models.atomic_matcher import CrossEncoderAtomicMatcher, CrossEncoderHeads, LoRAAdapter

    lm = _tiny_modern_lm()
    for p in lm.parameters():
        p.requires_grad_(False)
    x = torch.tensor([[1, 5, 9, 12, 3]])
    with torch.no_grad():
        h_before = lm.encode_hidden(x).clone()
        logits_before = lm(x).clone()
    adapter = LoRAAdapter(lm, layers=[1, 2], r=4, alpha=8, dropout=0.0)
    for d in adapter.deltas.values():
        torch.nn.init.normal_(d.B, std=0.5)  # make the delta visible
    with torch.no_grad(), adapter.active(lm):
        h_inside = lm.encode_hidden(x)
    assert not torch.equal(h_inside, h_before)  # the adapter really acts while active
    m = CrossEncoderAtomicMatcher(lm, _ByteVocab(), adapter, CrossEncoderHeads(d_model=32, d_hid=16), torch.device("cpu"))
    out = m.relate_many([("ミズハリ", "青いひれを持つ"), ("velbrins", "have blue fins")], "Are the fins of velbrins blue?")
    assert len(out) == 2 and all(0 <= r < 4 for r, _ in out)
    with torch.no_grad():
        assert torch.equal(lm.encode_hidden(x), h_before)  # bit-identical after the matcher ran
        assert torch.equal(lm(x), logits_before)
    assert all("forward" not in mod.__dict__ for blk in lm.blocks for mod in blk.modules())


def test_cross_encoder_trains_only_lora_and_heads() -> None:
    from models.atomic_matcher import CrossEncoderHeads, LoRAAdapter, run_cross_encoder

    lm = _tiny_modern_lm()
    for p in lm.parameters():
        p.requires_grad_(False)
    adapter = LoRAAdapter(lm, layers=[2], r=4, alpha=8, dropout=0.0)
    heads = CrossEncoderHeads(d_model=32, d_hid=16)
    atom_logits, nli_logits = run_cross_encoder(lm, adapter, heads, [[1, 2, 3], [4, 5]], torch.device("cpu"), amp=False)
    (atom_logits.sum() + nli_logits.sum()).backward()
    assert all(p.grad is None for p in lm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in heads.parameters())
    assert any(d.B.grad is not None for d in adapter.deltas.values())


def test_min_confidence_floor_reads_weak_settling_relations_as_unrelated() -> None:
    from models.atomic_matcher import floor_settling

    probs = torch.tensor([
        [0.45, 0.20, 0.10, 0.25],  # weak "same" -> unrelated under a 0.5 floor
        [0.70, 0.10, 0.10, 0.10],  # confident "same" stays
        [0.10, 0.10, 0.48, 0.32],  # weak "exclusive" -> unrelated
        [0.20, 0.10, 0.10, 0.60],  # unrelated stays unrelated
        [0.30, 0.10, 0.10, 0.50],  # unrelated argmax is never floored
    ])
    plain = floor_settling(probs, 0.0)
    assert [r for r, _ in plain] == [MATCH_SAME, MATCH_SAME, MATCH_EXCLUSIVE, MATCH_UNRELATED, MATCH_UNRELATED]
    floored = floor_settling(probs, 0.5)
    assert [r for r, _ in floored] == [MATCH_UNRELATED, MATCH_SAME, MATCH_UNRELATED, MATCH_UNRELATED, MATCH_UNRELATED]
    assert abs(floored[0][1] - 0.25) < 1e-6 and abs(floored[1][1] - 0.70) < 1e-6  # unrelated prob / own prob


def test_min_confidence_is_stored_in_checkpoint_and_overridable_ja_en(tmp_path) -> None:
    from models.atomic_matcher import CrossEncoderHeads, LoRAAdapter, load_atomic_matcher, save_cross_encoder

    lm = _tiny_modern_lm()
    for p in lm.parameters():
        p.requires_grad_(False)
    adapter = LoRAAdapter(lm, layers=[2], r=4, alpha=8, dropout=0.0)
    heads = CrossEncoderHeads(d_model=32, d_hid=16)
    path = tmp_path / "m.pt"
    save_cross_encoder(path, adapter, heads, extra={"min_confidence": 0.5})
    dev = torch.device("cpu")
    stored = load_atomic_matcher(path, lm, _ByteVocab(), dev)
    assert stored.min_confidence == 0.5
    assert load_atomic_matcher(path, lm, _ByteVocab(), dev, min_confidence=0.0).min_confidence == 0.0
    atoms = [("ミズハリ", "青いひれを持つ"), ("velbrins", "have blue fins")]
    clause = "Are the fins of velbrins blue?"
    # An untrained 4-way head is near-uniform (max prob < 0.5): a 0.5 floor must leave nothing settled,
    # and the floor never changes WHICH rows are unrelated under the plain argmax.
    plain = load_atomic_matcher(path, lm, _ByteVocab(), dev, min_confidence=0.0).relate_many(atoms, clause)
    floored = stored.relate_many(atoms, clause)
    assert all(p < 0.5 for _, p in plain)
    assert all(r == MATCH_UNRELATED for r, _ in floored)
    save_cross_encoder(tmp_path / "plain.pt", adapter, heads)
    assert load_atomic_matcher(tmp_path / "plain.pt", lm, _ByteVocab(), dev).min_confidence == 0.0


def test_floored_matcher_leaves_unsettled_question_unknown_ja_en() -> None:
    """A weak 'same' under the floor must not settle a yes/no question (no answer is invented)."""
    from models.atomic_matcher import floor_settling

    class WeakMatcher:
        def __init__(self, prob: float, floor: float) -> None:
            self.prob, self.floor = prob, floor

        def relate_many(self, atoms, clause):
            rows = torch.tensor([[self.prob, 0.0, 0.0, 1.0 - self.prob] for _ in atoms])
            return floor_settling(rows, self.floor)

    for subj, pred, q in (("ミズハリ", "青いひれを持つ", "ミズハリのひれは青いですか？"),
                          ("velbrin", "has blue fins", "Are the fins of a velbrin blue?")):
        core, ids = _core_with([(subj, pred, 1)])
        core.knowledge.atomic_matcher = WeakMatcher(0.45, 0.5)
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[subj], element_id=None, polarity=0, raw_text=q))
        assert tb.polarity == 0, tb
        core, ids = _core_with([(subj, pred, 1)])
        core.knowledge.atomic_matcher = WeakMatcher(0.8, 0.5)
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[subj], element_id=None, polarity=0, raw_text=q))
        assert tb.polarity == 1, tb


# ---------------------------------------------------------------------------------------------------------------
# cross_matcher_v4 (2026-12-06): asymmetric ENTAILED, 4-way / 5-way checkpoints, co-attached LoRAs, families
# ---------------------------------------------------------------------------------------------------------------


def test_entailed_verdict_polarity_is_the_dual_of_exclusive() -> None:
    from models.protomind_core import MATCH_ENTAILED, N_MATCH, SETTLING_MATCHES

    assert MATCH_ENTAILED == 4 and N_MATCH == 5 and (MATCH_SAME, MATCH_NEGATED, MATCH_EXCLUSIVE, MATCH_UNRELATED) == (0, 1, 2, 3)
    assert atomic_verdict_polarity(MATCH_ENTAILED, 1) == 1   # specific +1 memory makes the coarser clause true
    assert atomic_verdict_polarity(MATCH_ENTAILED, -1) == 0  # denying the specific content settles nothing
    assert atomic_verdict_polarity(MATCH_ENTAILED, 0) == 0
    for mem in (1, -1):  # exact dual: EXCLUSIVE settles only against +1 (to -1), ENTAILED only with +1 (to +1)
        assert atomic_verdict_polarity(MATCH_ENTAILED, mem) == -atomic_verdict_polarity(MATCH_EXCLUSIVE, mem)
    assert MATCH_UNRELATED not in SETTLING_MATCHES and MATCH_ENTAILED in SETTLING_MATCHES


def test_entailed_answers_yes_for_positive_specific_memory_and_unknown_for_negative_ja_en() -> None:
    from models.protomind_core import MATCH_ENTAILED

    for subj, detailed, q in (
        ("ミズハリ", "夜にゆっくり泳ぐ", "ミズハリは夜に泳ぎますか？"),
        ("velbrins", "swim slowly at night", "Do velbrins swim at night?"),
    ):
        core, ids = _core_with([(subj, detailed, 1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, detailed, q): MATCH_ENTAILED})
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[subj], element_id=None, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_KNOWN and tb.polarity == 1, tb
        # "does not swim slowly at night" says nothing about swimming at night: unknown, never "no"
        core, ids = _core_with([(subj, detailed, -1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, detailed, q): MATCH_ENTAILED})
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[subj], element_id=None, polarity=0, raw_text=q))
        assert tb.polarity == 0 and tb.epistemic_state not in (STATE_KNOWN, STATE_DERIVED), tb


def test_entailed_assertions_known_conflict_and_negative_memory_ja_en() -> None:
    """Statements: a coarser restatement of a +1 specific memory is known; against a -1 specific memory it is neither
    known nor a contradiction (accepted as new); denying the coarse content of a +1 specific memory is a contradiction
    (that clause is EXCLUSIVE to the specific memory, not NEGATED)."""
    from models.protomind_core import MATCH_ENTAILED

    for subj, detailed, coarse_s, deny_s in (
        ("ミズハリ", "夜にゆっくり泳ぐ", "ミズハリは夜に泳ぐ。", "ミズハリは夜に泳がない。"),
        ("velbrins", "swim slowly at night", "Velbrins swim at night.", "Velbrins do not swim at night."),
    ):
        core, ids = _core_with([(subj, detailed, 1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, detailed, coarse_s): MATCH_ENTAILED, (subj, detailed, deny_s): MATCH_EXCLUSIVE})
        el = core.registry.get_or_create_element(coarse_s)
        tb = core.step(Proposition(ACT_ASSERT, entity_id=ids[subj], element_id=el, polarity=1, raw_text=coarse_s, turn_id=2, utterance_id=2))
        assert tb.epistemic_state == STATE_KNOWN, tb
        el2 = core.registry.get_or_create_element(deny_s)
        tb2 = core.step(Proposition(ACT_ASSERT, entity_id=ids[subj], element_id=el2, polarity=-1, raw_text=deny_s, turn_id=3, utterance_id=3))
        assert tb2.epistemic_state == STATE_CONTRADICTORY, tb2
        core, ids = _core_with([(subj, detailed, -1)])
        core.knowledge.atomic_matcher = TableMatcher({(subj, detailed, coarse_s): MATCH_ENTAILED})
        el = core.registry.get_or_create_element(coarse_s)
        tb3 = core.step(Proposition(ACT_ASSERT, entity_id=ids[subj], element_id=el, polarity=1, raw_text=coarse_s, turn_id=2, utterance_id=2))
        assert tb3.epistemic_state == STATE_ACCEPT, tb3


def test_floor_settling_treats_entailed_as_settling_on_5_way_rows() -> None:
    from models.atomic_matcher import floor_settling
    from models.protomind_core import MATCH_ENTAILED

    probs = torch.tensor([
        [0.10, 0.05, 0.05, 0.35, 0.45],  # weak entailed -> unrelated under a 0.5 floor
        [0.10, 0.05, 0.05, 0.10, 0.70],  # confident entailed stays
        [0.05, 0.05, 0.05, 0.60, 0.25],  # unrelated stays
    ])
    assert [r for r, _ in floor_settling(probs, 0.0)] == [MATCH_ENTAILED, MATCH_ENTAILED, MATCH_UNRELATED]
    floored = floor_settling(probs, 0.5)
    assert [r for r, _ in floored] == [MATCH_UNRELATED, MATCH_ENTAILED, MATCH_UNRELATED]
    assert abs(floored[0][1] - 0.35) < 1e-6


def test_4_way_checkpoints_stay_4_way_and_5_way_round_trip_ja_en(tmp_path) -> None:
    from models.atomic_matcher import CrossEncoderHeads, LoRAAdapter, load_atomic_matcher, save_atomic_matcher, save_cross_encoder

    lm = _tiny_modern_lm()
    for p in lm.parameters():
        p.requires_grad_(False)
    dev = torch.device("cpu")
    atoms = [("ミズハリ", "青いひれを持つ"), ("velbrins", "have blue fins")]
    clause = "Are the fins of velbrins blue?"
    adapter = LoRAAdapter(lm, layers=[2], r=4, alpha=8, dropout=0.0)
    # a checkpoint written before `n_match` existed (cross_matcher_v1..v3): no key in the config, 4 rows
    save_cross_encoder(tmp_path / "v3.pt", adapter, CrossEncoderHeads(d_model=32, d_hid=16))
    blob = torch.load(tmp_path / "v3.pt", weights_only=True)
    blob["heads_config"].pop("n_match")
    torch.save(blob, tmp_path / "v3_legacy.pt")
    old = load_atomic_matcher(tmp_path / "v3_legacy.pt", lm, _ByteVocab(), dev)
    assert old.heads.n_match == 4 and all(0 <= r < 4 for r, _ in old.relate_many(atoms, clause))
    new_heads = CrossEncoderHeads(d_model=32, d_hid=16, n_match=5)
    with torch.no_grad():
        new_heads.atomic.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 50.0]))  # force ENTAILED
    save_cross_encoder(tmp_path / "v4.pt", adapter, new_heads)
    new = load_atomic_matcher(tmp_path / "v4.pt", lm, _ByteVocab(), dev)
    assert new.heads.n_match == 5 and all(r == 4 for r, _ in new.relate_many(atoms, clause))
    # the head-only matcher: same rule (legacy config -> 4-way from the weights)
    h4 = AtomicMatcherHead(d_model=16, d_hid=8, n_heads=2, dropout=0.0)
    save_atomic_matcher(tmp_path / "h4.pt", h4)
    b4 = torch.load(tmp_path / "h4.pt", weights_only=True)
    b4["config"].pop("n_match")
    torch.save(b4, tmp_path / "h4_legacy.pt")
    m4 = load_atomic_matcher(tmp_path / "h4_legacy.pt", _TinyLM(), _ByteVocab(), dev)
    assert m4.head.n_match == 4 and all(0 <= r < 4 for r, _ in m4.relate_many(atoms, clause))
    save_atomic_matcher(tmp_path / "h5.pt", AtomicMatcherHead(d_model=16, d_hid=8, n_heads=2, dropout=0.0, n_match=5))
    assert load_atomic_matcher(tmp_path / "h5.pt", _TinyLM(), _ByteVocab(), dev).head.n_match == 5


def test_init_from_expands_a_4_way_head_to_5_way_and_refuses_mismatches(tmp_path) -> None:
    import pytest

    from models.atomic_matcher import CrossEncoderHeads, LoRAAdapter, init_cross_encoder_from, save_cross_encoder

    lm = _tiny_modern_lm()
    torch.manual_seed(1)
    a4 = LoRAAdapter(lm, layers=[1, 2], r=4, alpha=8, dropout=0.0)
    for d in a4.deltas.values():
        torch.nn.init.normal_(d.B, std=0.3)
    h4 = CrossEncoderHeads(d_model=32, d_hid=16)
    save_cross_encoder(tmp_path / "v3.pt", a4, h4)
    blob = torch.load(tmp_path / "v3.pt", weights_only=True)
    a5 = LoRAAdapter(lm, layers=[1, 2], r=4, alpha=8, dropout=0.0)
    h5 = CrossEncoderHeads(d_model=32, d_hid=16, n_match=5)
    fresh_row = (h5.atomic.weight[4].detach().clone(), h5.atomic.bias[4].detach().clone())
    info = init_cross_encoder_from(blob, a5, h5)
    assert info == {"n_match_from": 4, "n_match_to": 5, "expanded": True}
    assert torch.equal(h5.atomic.weight[:4], h4.atomic.weight) and torch.equal(h5.atomic.bias[:4], h4.atomic.bias)
    assert torch.equal(h5.atomic.weight[4], fresh_row[0]) and torch.equal(h5.atomic.bias[4], fresh_row[1])
    assert torch.equal(h5.trunk[0].weight, h4.trunk[0].weight) and torch.equal(h5.nli.weight, h4.nli.weight)
    assert all(torch.equal(a5.state_dict()[k], v) for k, v in a4.state_dict().items())
    # same width: plain load
    assert init_cross_encoder_from(blob, a5, CrossEncoderHeads(d_model=32, d_hid=16))["expanded"] is False
    with pytest.raises(ValueError, match="layers"):
        init_cross_encoder_from(blob, LoRAAdapter(lm, layers=[2], r=4, alpha=8, dropout=0.0), h5)
    with pytest.raises(ValueError, match="r="):
        init_cross_encoder_from(blob, LoRAAdapter(lm, layers=[1, 2], r=8, alpha=8, dropout=0.0), h5)
    save_cross_encoder(tmp_path / "v4.pt", a5, h5)
    with pytest.raises(ValueError, match="narrower"):
        init_cross_encoder_from(torch.load(tmp_path / "v4.pt", weights_only=True), a5, CrossEncoderHeads(d_model=32, d_hid=16))


class _ReadVocab:
    """Byte vocabulary with the 4 special units first (as in tests/test_reading_extractor.py)."""

    def __init__(self) -> None:
        from models.char_lm import DOC_SEP, TURN_A, TURN_B

        self.special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

    def encode(self, s: str) -> list[int]:
        return [4 + (b % 60) for b in s.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return bytes((i - 4) for i in ids if i >= 4).decode("utf-8", errors="ignore")


def test_matcher_lora_stays_detachable_with_the_reading_extractor_co_attached_ja_en() -> None:
    """Both detachable LoRAs on overlapping layers of one LM (matcher [1, 2], reading extractor [0, 1, 2]): used in
    turn and nested, the base LM stays bit-identical, neither adapter's output depends on the other, and a nested
    context restores the outer adapter's patch when it ends."""
    from models.atomic_matcher import CrossEncoderAtomicMatcher, CrossEncoderHeads, LoRAAdapter
    from models.reading_extractor import ReadingExtractor

    from models.thought_lm import ProtoMindLM

    torch.manual_seed(0)
    lm = ProtoMindLM.from_config(64, {"arch": "modern", "d_model": 32, "n_layers": 3, "n_heads": 4, "n_kv_heads": 2,
                                      "d_ff": 64, "ctx": 128, "dropout": 0.0}).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    vocab = _ReadVocab()
    x = torch.tensor([[5, 9, 12, 3, 7, 22]])
    with torch.no_grad():
        h0, l0 = lm.encode_hidden(x).clone(), lm(x).clone()
    m_ad = LoRAAdapter(lm, layers=[1, 2], r=4, alpha=8, dropout=0.0)
    r_ad = LoRAAdapter(lm, layers=[0, 1, 2], r=4, alpha=8, dropout=0.0)
    for ad, std in ((m_ad, 0.5), (r_ad, 0.4)):
        for d in ad.deltas.values():
            torch.nn.init.normal_(d.B, std=std)
    dev = torch.device("cpu")
    matcher = CrossEncoderAtomicMatcher(lm, vocab, m_ad, CrossEncoderHeads(d_model=32, d_hid=16, n_match=5), dev)
    atoms = [("ミズハリ", "夜にゆっくり泳ぐ"), ("velbrins", "swim slowly at night")]
    clause = "Do velbrins swim at night?"
    out_alone = matcher.relate_many(atoms, clause)
    rex = ReadingExtractor(lm, vocab, r_ad, dev, max_new=8)
    facts_alone = rex.extract("Velbrins swim slowly at night.")
    with torch.no_grad():
        with r_ad.active(lm):
            h_ext = lm.encode_hidden(x).clone()
        with m_ad.active(lm):
            h_m = lm.encode_hidden(x).clone()
    assert not torch.equal(h_ext, h0) and not torch.equal(h_m, h0) and not torch.equal(h_ext, h_m)
    for _ in range(2):  # alternate
        assert matcher.relate_many(atoms, clause) == out_alone
        rex._cache.clear()
        assert rex.extract("Velbrins swim slowly at night.") == facts_alone
        rex._cache.clear()
        rex.extract("ミズハリは夜にゆっくり泳ぐ。")
    with torch.no_grad(), r_ad.active(lm):
        with m_ad.active(lm):
            h_both = lm.encode_hidden(x)
            assert not torch.equal(h_both, h_ext) and not torch.equal(h_both, h_m)
        matcher.relate_many(atoms, clause)
        assert torch.equal(lm.encode_hidden(x), h_ext)
    with torch.no_grad():
        assert torch.equal(lm.encode_hidden(x), h0) and torch.equal(lm(x), l0)
    assert all("forward" not in mod.__dict__ for blk in lm.blocks for mod in blk.modules())


def _family_items():
    return [
        {"item_id": "a1", "lang": "en", "subject": "glowbirds", "predicate": "sing at dusk", "fact": "Glowbirds sing at dusk."},
        {"item_id": "a2", "lang": "en", "subject": "Glowbirds", "predicate": "nest in reeds", "fact": "Glowbirds nest in reeds."},
        {"item_id": "b1", "lang": "en", "subject": "stonefins", "predicate": "eat algae", "fact": "Stonefins eat algae."},
        {"item_id": "c1", "lang": "en", "subject": "reedcats", "predicate": "climb walls", "fact": "Reedcats climb walls."},
        {"item_id": "d1", "lang": "en", "subject": "ashmoths", "predicate": "fly in rain", "fact": "Ashmoths fly in rain."},
    ]


def test_item_families_reproduce_the_v3_split_and_subject_families_stay_together() -> None:
    from scripts.train_atomic_matcher import _is_dev, assign_families, family_of, is_dev_item

    items = _family_items()
    assign_families(items, "item")
    assert all(family_of(it) == it["item_id"] and is_dev_item(it, 3) == _is_dev(it["item_id"], 3) for it in items)
    items = _family_items()
    assign_families(items, "subject")
    fam = {it["item_id"]: family_of(it) for it in items}
    assert fam["a1"] == fam["a2"] and len(set(fam.values())) == 4
    for mod in (2, 3, 5, 7):
        assert is_dev_item(items[0], mod) == is_dev_item(items[1], mod)  # one subject never straddles train / dev


def test_hard_negatives_and_contrastive_negatives_never_come_from_the_own_family() -> None:
    import random

    from scripts.train_atomic_matcher import assign_families, contrastive_negatives, family_of
    from scripts.train_cross_matcher import build_ovm_pools, hard_negative_pool, ovm_pool_for

    items = _family_items()
    assign_families(items, "subject")
    forms = {it["item_id"]: [(it["subject"], it["predicate"])] for it in items}
    fam_of = {it["item_id"]: family_of(it) for it in items}
    by_lang = {"en": items}
    p = {"item_id": "a1", "family_id": fam_of["a1"], "lang": "en", "subject": "glowbirds", "predicate": "sing at dusk",
         "clause": "Do glowbirds sing in the evening?", "label": MATCH_SAME}
    rng = random.Random(0)
    for _ in range(200):
        swapped, rand = contrastive_negatives(p, by_lang, forms, rng, 2)
        for s_, q_ in swapped + rand:
            assert q_ != "nest in reeds"  # the other fact of the same subject is never an "unrelated" negative
            assert s_.casefold() != "glowbirds"
    pools = build_ovm_pools(items, forms, random.Random(1))
    pool = [(e[0], e[1], e[2]) for e in pools["en"]]
    cands = hard_negative_pool(pool, p, fam_of)
    assert all(c[0] not in ("a1", "a2") for c in cands)
    # recombined atoms never put a same-family subject on the own predicate (that would be the own fact again)
    assert not any(e[0] == "" and e[1].casefold() == "glowbirds" and e[2] in ("sing at dusk", "nest in reeds") for e in pools["en"])
    judged = ovm_pool_for(p, pools["en"], fam_of)
    assert all(e[0] != "a2" for e in judged) and any(e[0] == "a1" for e in judged) and any(e[0] == "b1" for e in judged)
    # Item-level splitting still protects the subject asked about by the clause.
    items_v3 = _family_items()
    assign_families(items_v3, "item")
    fam_v3 = {it["item_id"]: family_of(it) for it in items_v3}
    p3 = dict(p, family_id="a1")
    assert {c[0] for c in hard_negative_pool(pool, p3, fam_v3)} == {"b1", "c1", "d1"}


def test_v4_family_rows_carry_gold_per_atom_and_the_1_to_many_reads_it() -> None:
    from scripts.train_cross_matcher import ovm_score
    from scripts.train_atomic_matcher import v4_items_and_pairs
    from scripts.build_cross_v4_data import GOLD
    from models.protomind_core import MATCH_ENTAILED

    row = {"item_id": "cv4g0000_0", "family_id": "cv4g0000_0", "lang": "en", "name_kind": "invented", "fact": "Tarnlings sing loudly at dusk.",
           "atoms": {"main": ["tarnlings", "sing loudly at dusk"], "coarse": ["tarnlings", "sing at dusk"],
                     "variant": ["tarnling", "sing loudly at dusk"], "related": ["marsh tarnlings", "sing loudly at dusk"]},
           "clauses": [{"text": "Do tarnlings sing at dusk?", "field": "entailed_q", "lang": "en", "gold": GOLD["entailed_q"]},
                       {"text": "Do tarnlings sing loudly in the evening?", "field": "same_q", "lang": "en", "gold": GOLD["same_q"]}]}
    items, pairs, forms = v4_items_and_pairs([row])
    assert len(pairs) == 8 and {p["family_id"] for p in pairs} == {"cv4g0000_0"}
    lab = {p["field"]: p["label"] for p in pairs}
    assert lab["entailed_q@main"] == MATCH_ENTAILED and lab["entailed_q@coarse"] == MATCH_SAME
    assert lab["same_q@coarse"] == MATCH_UNRELATED and lab["same_q@related"] == MATCH_UNRELATED and lab["same_q@variant"] == MATCH_SAME
    assert sorted(forms["cv4g0000_0"]) == sorted(tuple(v) for v in row["atoms"].values())
    # 1-to-many with gold per atom: the coarse atom winning a detailed question is an error ("other"), not "own"
    p = next(q for q in pairs if q["field"] == "same_q@main")
    pool = [("cv4g0000_0", "tarnlings", "sing at dusk", "coarse"), ("cv4g0000_0", "tarnlings", "sing loudly at dusk", "main")]
    res = ovm_score([p], [pool], [[[0.9, 0.0, 0.0, 0.1, 0.0], [0.6, 0.0, 0.0, 0.4, 0.0]]])
    assert res["gold_same"] == {"other": 1} and res["own_family_unrelated_atom_wins"] == 1
    res = ovm_score([p], [pool], [[[0.1, 0.0, 0.0, 0.9, 0.0], [0.8, 0.0, 0.0, 0.2, 0.0]]])
    assert res["gold_same"] == {"own": 1}


def test_frozen_dev_round_trip_and_tamper_detection(tmp_path) -> None:
    import pytest

    from scripts.train_atomic_matcher import assign_families
    from scripts.train_cross_matcher import export_frozen_dev, frozen_ovm, load_frozen_dev

    items = _family_items()
    assign_families(items, "item")
    forms = {it["item_id"]: [(it["subject"], it["predicate"])] for it in items}
    dev_orig = [{"item_id": it["item_id"], "family_id": it["item_id"], "lang": "en", "name_kind": "invented", "subject": it["subject"],
                 "predicate": it["predicate"], "clause": it["fact"], "label": MATCH_SAME, "field": "fact", "form": "clean"} for it in items]
    path = tmp_path / "frozen.json"
    sha = export_frozen_dev(path, dev_orig, dev_orig, items, forms, 7, (3,), {"note": "test"})
    doc = load_frozen_dev(path)
    assert doc["sha256"] == sha and doc["dev_orig"][0]["label"] == MATCH_SAME and len(doc["dev_with_contrast"]) == 5
    pools, cands, fam_of = frozen_ovm(doc, 3)
    assert len(cands) == 3 and len(pools["en"]) == 5 + 2 * 5 and fam_of["a1"] == "a1"
    assert export_frozen_dev(tmp_path / "again.json", dev_orig, dev_orig, items, forms, 7, (3,), {"note": "test"}) == sha
    path.write_bytes(path.read_bytes().replace(b"Glowbirds", b"Glowbirdz"))
    with pytest.raises(SystemExit, match="sha256"):
        load_frozen_dev(path)


def _v4_row(iid: str, lang: str, main: str, variant: str, related: str, det: str, coa: str, fields=None) -> dict:
    from scripts.build_cross_v4_data import GEN_FIELDS

    clauses = []
    for f, (n, lg, gold) in GEN_FIELDS.items():
        if fields is not None and f not in fields:
            continue
        for k in range(n):
            clauses.append({"text": f"{f} {k} {main} {det}", "field": f, "lang": lang if lg == "own" else ("ja" if lang == "en" else "en"),
                            "gold": dict(gold)})
    return {"item_id": iid, "lang": lang, "name_kind": "invented", "fact": f"{main} {det}",
            "atoms": {"main": [main, det], "coarse": [main, coa], "variant": [variant, det], "related": [related, det]},
            "clauses": clauses}


def test_v4_families_join_earlier_facts_through_any_annotated_subject_surface_ja_en() -> None:
    import random

    from scripts.train_atomic_matcher import (assign_families, contrastive_negatives, family_of, is_dev_item,
                                              sync_pair_families, v4_items_and_pairs)

    rows = [
        _v4_row("cv4g0001_0", "en", "glowbirds", "glowbird", "marsh glowbirds", "sing loudly at dusk", "sing at dusk", ["same_q"]),
        _v4_row("cv4g0001_1", "en", "Glowbird", "glowbirdes", "glowbird chicks", "build round nests in reeds", "build nests in reeds", ["same_q"]),
        _v4_row("cv4g0002_0", "ja", "ヒカリドリ", "ひかりどり", "ヌマヒカリドリ", "夕方に大きな声で鳴く", "夕方に鳴く", ["same_q"]),
    ]
    earlier = _family_items() + [
        {"item_id": "j1", "lang": "ja", "subject": "ひかりどり", "predicate": "葦に巣を作る", "fact": "ひかりどりは葦に巣を作る。"},
        {"item_id": "j2", "lang": "ja", "subject": "イシヒレ", "predicate": "藻を食べる", "fact": "イシヒレは藻を食べる。"},
        {"item_id": "j3", "lang": "ja", "subject": "アシネコ", "predicate": "壁を登る", "fact": "アシネコは壁を登る。"},
    ]
    v4_items, v4_pairs, _ = v4_items_and_pairs(rows)
    assert v4_items[0]["subject_forms"] == ["glowbird"] and v4_items[2]["subject_forms"] == ["ひかりどり"]
    # item families (default): every item / v4 row is its own family, as in v3
    its = [dict(x) for x in earlier] + [dict(x) for x in v4_items]
    assign_families(its, "item")
    assert all(family_of(it) == it["item_id"] for it in its)
    # subject families: one family space over earlier facts and v4 rows, joined through main AND variant surfaces
    assign_families(earlier + v4_items, "subject")
    sync_pair_families(v4_pairs, v4_items)
    fam = {it["item_id"]: family_of(it) for it in earlier + v4_items}
    glow = {"a1", "a2", "cv4g0001_0", "cv4g0001_1"}
    assert len({fam[i] for i in glow}) == 1 and fam["j1"] == fam["cv4g0002_0"] != fam["j2"]
    assert len({fam["b1"], fam["c1"], fam["d1"], fam["a1"], fam["j1"], fam["j2"], fam["j3"]}) == 7
    assert all(p["family_id"] == fam[p["item_id"]] for p in v4_pairs)
    for mod in (2, 3, 5, 7, 10):  # one subject never straddles train / dev
        assert len({is_dev_item(it, mod) for it in earlier + v4_items if it["item_id"] in glow}) == 1
    before = dict(fam)
    assign_families(earlier + v4_items, "subject")  # idempotent
    assert {it["item_id"]: family_of(it) for it in earlier + v4_items} == before
    # a v4 clause never gets a same-subject (any surface) atom from "another" family as an unrelated negative
    items = earlier + v4_items
    forms = {it["item_id"]: [(it["subject"], it["predicate"])] + [(s_, it["predicate"]) for s_ in it.get("subject_forms", [])] for it in items}
    by_lang = {"en": [it for it in items if it["lang"] == "en"], "ja": [it for it in items if it["lang"] == "ja"]}
    surfaces = {"glowbirds", "glowbird", "glowbirdes", "ヒカリドリ".casefold(), "ひかりどり"}
    rng = random.Random(0)
    for p in [q for q in v4_pairs if q["role"] == "main"]:
        for _ in range(100):
            swapped, rand = contrastive_negatives(p, by_lang, forms, rng, 2)
            assert swapped[0][0].casefold() not in surfaces  # never (same subject, own predicate) labelled unrelated
            assert all(s_.casefold() not in surfaces for s_, _ in rand)


def test_adapt_score_terms_select_pairs_whose_gold_is_the_term_relation_ja_en() -> None:
    from scripts.build_cross_v4_data import GEN_FIELDS
    from scripts.train_atomic_matcher import v4_items_and_pairs
    from scripts.train_cross_matcher import ADAPT_SCORE_TERMS, MATCH_IDS, UNREL, adapt_report

    rows = [_v4_row("cv4g0003_0", "en", "tarnlings", "tarnling", "marsh tarnlings", "sing loudly at dusk", "sing at dusk"),
            _v4_row("cv4g0003_1", "ja", "タルンリング", "たるんりんぐ", "ヌマタルンリング", "夕方に大きな声で鳴く", "夕方に鳴く")]
    _, pairs, _ = v4_items_and_pairs(rows)
    assert {p["field"].split("@")[0] for p in pairs} == set(GEN_FIELDS)
    for name, sel, kind, rel in ADAPT_SCORE_TERMS:
        chosen = [p for p in pairs if sel(p["field"].split("@")[0], p["role"])]
        assert chosen, name  # every term is measured on the generated families (n > 0)
        assert {p["lang"] for p in chosen} >= {"en", "ja"} or name == "variant_same", name
        want = MATCH_IDS[rel] if kind == "recall" else UNREL
        assert all(p["label"] == want for p in chosen), (name, sorted({(p["field"], p["label"]) for p in chosen if p["label"] != want}))
    n_cls = len(MATCH_IDS)
    gold = [[1.0 if k == p["label"] else 0.0 for k in range(n_cls)] for p in pairs]
    rep = adapt_report(pairs, gold)
    assert all(v["value"] == 1.0 and v["n"] > 0 for v in rep.values()), rep
    unrel = [[1.0 if k == UNREL else 0.0 for k in range(n_cls)] for _ in pairs]
    rep = adapt_report(pairs, unrel)
    assert rep["entailed_recall"]["value"] == 0.0 and rep["variant_same"]["value"] == 0.0
    assert rep["overdetail_unrelated"]["value"] == 1.0 and rep["related_unrelated"]["value"] == 1.0

@pytest.mark.parametrize("parent,child,sibling,pred,denial,question", [
    ("ヨルツバサ", "クロヨルツバサ", "シロヨルツバサ", "夜に長距離を飛ぶ",
     "クロヨルツバサは夜に長距離を飛ばない。", "クロヨルツバサは夜に飛びますか？"),
    ("nightwings", "black nightwings", "white nightwings", "fly long distances at night",
     "Black nightwings do not fly long distances at night.", "Do black nightwings fly at night?"),
])
def test_read_negated_detail_shadows_inheritance_before_entailed_ja_en(parent, child, sibling, pred, denial, question):
    from models.protomind_core import MATCH_ENTAILED, STATE_UNKNOWN

    core, ids = _core_with([(parent, pred, 1)], isa=[(child, parent), (sibling, parent)])
    matcher = TableMatcher({(child, pred, question): MATCH_ENTAILED})
    core.knowledge.atomic_matcher = matcher
    prop = Proposition(ACT_ASK_YN, entity_id=ids[child], raw_text=question)
    inherited = core.step(prop)
    assert inherited.epistemic_state == STATE_DERIVED and inherited.polarity == 1

    el = core.registry.get_or_create_element(pred)
    result = core.knowledge.read_document(
        [Proposition(ACT_ASSERT, entity_id=ids[child], element_id=el, polarity=-1, raw_text=denial)],
        core.desk, core.ltm, "negative_exception",
    )
    assert result["accepted"] == 1 and result["contradictions_held"] == 0
    atoms = core.ltm.memory_atoms(include_inherited=True, registry=core.registry)
    assert [(a.depth, a.claim.polarity) for a in atoms if a.subject_id == ids[child]] == [(0, -1)]
    assert any(a.subject_id == ids[sibling] and a.depth == 1 and a.claim.polarity == 1 for a in atoms)

    tb = core.step(prop)
    assert matcher.calls[-1][0].count((child, pred)) == 1
    assert tb.epistemic_state == STATE_UNKNOWN and tb.polarity == 0


def test_related_clause_protects_answers_in_all_negative_paths():
    import random

    from scripts.train_atomic_matcher import (assign_families, contrastive_negatives, family_of,
                                              protect_known_answers, v4_items_and_pairs)
    from scripts.train_cross_matcher import hard_negative_pool

    v4, pairs, forms = v4_items_and_pairs([
        _v4_row("lesson", "en", "tarnlings", "tarnling", "marsh tarnlings",
                "sing loudly", "sing", ["related_same_q"]),
    ])
    other = [
        {"item_id": "related_copy", "subject": "Marsh Tarnlings", "lang": "en", "predicate": "sing loudly"},
        {"item_id": "other", "subject": "shore bluebirds", "lang": "en", "predicate": "sing softly"},
        {"item_id": "unrelated", "subject": "reefskates", "lang": "en", "predicate": "have silver fins"},
    ]
    forms.update({it["item_id"]: [(it["subject"], it["predicate"])] for it in other})
    items = v4 + other
    assign_families(items)
    p = next(q for q in pairs if q["role"] == "main")
    pairs.append(dict(p, item_id="other", family_id="other",
                      subject=other[1]["subject"], predicate=other[1]["predicate"],
                      clause_subjects=[], label=MATCH_SAME, gold_atoms=None))
    protect_known_answers(pairs, items, forms)

    swapped, random_atoms = contrastive_negatives(p, {"en": items}, forms, random.Random(0), 8)
    assert random_atoms == [("reefskates", "have silver fins")]
    assert swapped and all(s != "Marsh Tarnlings" for s, _ in swapped)
    pool = [
        ("related_copy", "Marsh Tarnlings", "sing loudly"),
        ("unrelated", "Marsh Tarnlings", "sing loudly", "other"),
        ("unrelated", "reefskates", "sing loudly", "lesson"),
        ("unrelated", "shore bluebirds", "sing softly"),
        ("unrelated", "reefskates", "sing loudly", "other"),
    ]
    fam_of = {it["item_id"]: family_of(it) for it in items}
    assert hard_negative_pool(pool, p, fam_of) == pool[-1:]
    assert contrastive_negatives(p, {"en": [v4[0]]}, forms, random.Random(0), 4) == ([], [])
    swaps, rand = contrastive_negatives(p, {"en": [v4[0], other[-1]]}, forms, random.Random(0), 4)
    assert swaps == [("reefskates", "sing loudly")] and rand == random_atoms


def test_frozen_legacy_clause_sources_follow_current_families_and_do_not_cross_split():
    from scripts.train_atomic_matcher import assign_families, build_pairs, clause_sources, family_of
    from scripts.train_cross_matcher import frozen_families

    items = _family_items()
    assign_families(items, "subject")
    frozen = {"dev_orig": [{"item_id": "a1", "family_id": "a1", "field": "sampled_other_fact",
                           "clause": items[2]["fact"]}], "dev_with_contrast": [], "ovm": {}, "family_of": {}}
    families = frozen_families(frozen, items, clause_sources(items))
    assert {it["item_id"] for it in items if family_of(it) in families} == {"a1", "a2", "b1"}
    partition = lambda p: family_of(p) in families
    by_id = {it["item_id"]: it for it in items}
    sampled = [p for p in build_pairs(items, {}, 5, partition=partition) if p["field"] == "sampled_other_fact"]
    assert sampled and all(partition(p) == partition(by_id[p["clause_item_id"]]) for p in sampled)
    assert all(p["clause_family_id"] == family_of(by_id[p["clause_item_id"]]) for p in sampled)


def test_related_ovm_evaluates_once_and_scores_the_winning_atoms_polarity(monkeypatch):
    import random

    import scripts.train_atomic_matcher as atomic
    from scripts.train_cross_matcher import one_vs_many_ce, ovm_score

    row = _v4_row("item", "en", "tarnlings", "tarnling", "marsh tarnlings", "sing loudly", "sing",
                  ["related_same_q"])
    row["atom_polarities"] = {"related": -1}
    items, pairs, forms = atomic.v4_items_and_pairs([row])
    assert len(atomic.ovm_clauses(pairs, random.Random(1), 10)) == 1
    clause = next(p for p in pairs if p["role"] == "main")
    pool = atomic.build_ovm_pools(items, forms, random.Random(0))["en"]
    probs = [[0.9, 0.0, 0.0, 0.1, 0.0] if e[3] == "related" else [0.1, 0.0, 0.0, 0.9, 0.0] for e in pool]
    rep = ovm_score([clause], [pool], [probs])
    assert rep["gold_same"] == {"own": 1} and rep["false_settle_rate_on_unrelated_clauses"] == 0
    for i, e in enumerate(pool):
        if e[3] == "related":
            probs[i] = [0.0, 0.95, 0.0, 0.05, 0.0]
    assert ovm_score([clause], [pool], [probs])["wrong_polarity_rate_on_settling_clauses"] == 1.0

    class Head:
        def eval(self):
            pass

    class Input:
        def atomic(self, c, s, p):
            return s

    def logits(subjects):
        return torch.tensor([[7.0, 0, 0, -7, 0] if s == "marsh tarnlings" else [-7, 0, 0, 7, 0] for s in subjects])

    monkeypatch.setattr(atomic, "batch_logits", lambda h, b, *args: logits([p["subject"] for p in b]))
    monkeypatch.setattr("scripts.train_cross_matcher.predict", lambda lm, a, h, seqs, *args: logits(seqs).softmax(-1).tolist())
    for report in (atomic.one_vs_many(Head(), items, pairs, {}, torch.device("cpu"), forms),
                   one_vs_many_ce(None, None, None, Input(), items, pairs, forms, torch.device("cpu"), 5, 0)):
        assert report["n_clauses"] == 1 and report["runtime_correct_rate"] == 1.0


def test_four_way_report_on_five_way_gold_uses_checkpoint_floor_and_empty_adapt_is_unscored():
    from models.protomind_core import MATCH_ENTAILED
    from scripts.train_cross_matcher import adapt_report, atomic_report

    pairs = [{"label": MATCH_ENTAILED, "lang": "en"}, {"label": MATCH_UNRELATED, "lang": "ja"}]
    probs = [[0.7, 0.1, 0.1, 0.1], [0.4, 0.2, 0.2, 0.2]]
    rep = atomic_report(pairs, probs, 4, tau=0.51)
    assert rep["confusion"]["entailed"] == {"same": 1, "negated": 0, "exclusive": 0, "unrelated": 0}
    assert rep["recall"]["entailed"] == 0.0 and rep["recall"]["unrelated"] == 1.0
    rep = atomic_report(pairs[1:], [[0.1, 0.1, 0.1, 0.1, 0.6]], 5)
    assert "entailed" not in rep["confusion"] and rep["confusion"]["unrelated"]["entailed"] == 1
    assert all(v == {"n": 0, "value": None} for v in adapt_report([], []).values())


def test_conversation_memory_reset_keeps_the_attached_matcher():
    from types import SimpleNamespace

    from models.unified_agent import UnifiedProtoMindChat

    core, _ = _core_with([("tarnlings", "sing loudly", 1)])
    matcher = core.knowledge.atomic_matcher = TableMatcher({})
    agent = SimpleNamespace(core=core, history_turns=[], turn_seq=19, extractor=SimpleNamespace(registry=core.registry))
    UnifiedProtoMindChat.reset_conversation(agent, clear_memory=True)
    assert agent.core is not core and not agent.core.ltm.claims
    assert agent.core.knowledge.atomic_matcher is matcher and agent.extractor.registry is agent.core.registry


@pytest.mark.parametrize("width", [4, 5])
def test_atomic_matcher_training_step_covers_all_columns(width):
    from models.atomic_matcher import CrossEncoderHeads, LoRAAdapter, run_cross_encoder
    from scripts.train_atomic_matcher import atomic_contrast_loss, require_atomic_classes

    lm = _tiny_modern_lm().eval()
    adapter = LoRAAdapter(lm, layers=[2], r=4, alpha=8, dropout=0.0)
    head = CrossEncoderHeads(d_model=32, d_hid=16, n_match=width)
    params = list(adapter.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=0.1)
    require_atomic_classes([{"label": i} for i in range(width)], width)
    if width == 5:
        with pytest.raises(SystemExit, match="missing classes: entailed"):
            require_atomic_classes([{"label": i} for i in range(4)], width)
    logits, _ = run_cross_encoder(lm, adapter, head, [[2, 5 + i, 3] for i in range(width + 1)], torch.device("cpu"))
    cols = torch.tensor([i for i in range(width) if i != MATCH_UNRELATED])
    pos = torch.full((width,), -1, dtype=torch.long)
    pos[cols] = torch.arange(len(cols))
    y = torch.tensor([*range(1, width), MATCH_SAME, MATCH_UNRELATED])
    before = head.atomic.weight.detach().clone()
    loss = atomic_contrast_loss(logits, y, torch.arange(width), [(width - 1, 2)], torch.ones(width), cols, pos)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and not torch.equal(head.atomic.weight, before)


@pytest.mark.parametrize("width", [2, 3, 4.5, 6])
def test_atomic_head_width_rejects_unsupported_sizes(width):
    from models.atomic_matcher import CrossEncoderHeads

    for make_head in (AtomicMatcherHead, CrossEncoderHeads):
        with pytest.raises(ValueError, match="n_match"):
            make_head(d_model=32, n_match=width)

def _generated_family(n):
    from scripts.build_cross_v4_data import GEN_FIELDS

    return {"n": n, "subject": f"tarnlings {n}", "subject_variant": f"tarnling {n}",
            "related_subject": f"marsh tarnlings {n}", "detailed_predicate": "sing loudly", "coarse_predicate": "sing",
            "fact": f"Tarnlings {n} sing loudly.",
            **{field: [f"clause {n} {field} {i}" for i in range(count)] for field, (count, _, _) in GEN_FIELDS.items()}}


def test_v4_builder_rejects_invalid_indexes_counts_and_conflicting_rows():
    from scripts.build_cross_v4_data import assert_consistent_gold, plan_generate, validate_response

    [plan] = plan_generate(1, 2, 0, 0)
    first, second = _generated_family(1), _generated_family(2)
    complete = validate_response([second, first], plan)
    assert [r["item_id"] for r in complete] == ["cv4g0000_0", "cv4g0000_1"]
    missing_n = {k: v for k, v in first.items() if k != "n"}
    for bad in (
        [first], [first, second, second], [first, first], [dict(first, n=0), second],
        [dict(first, n=True), second], [missing_n, second], [dict(first, same_q=["a", "b", "c"]), second],
        [dict(first, related_subject=first["subject_variant"].upper()), second],
        [dict(first, detail_negated_s=[first["same_q"][0].upper()]), second],
    ):
        with pytest.raises(ValueError):
            validate_response(bad, plan)
    row = complete[0]
    clause = row["clauses"][0]
    other = dict(row, clauses=[dict(clause, gold={**clause["gold"], "main": "negated"})])
    with pytest.raises(ValueError, match="conflicting relations"):
        assert_consistent_gold([row, other])


def test_v4_builder_resumes_partial_calls_and_reserves_before_dispatch(tmp_path, monkeypatch):
    import json

    import scripts.build_cross_v4_data as builder

    monkeypatch.setattr(builder, "OUT_V4", tmp_path / "rows.jsonl")
    monkeypatch.setattr(builder, "USAGE_GENERATE", tmp_path / "usage.json")
    monkeypatch.setenv("OPENCODE_API_KEY", "test-placeholder")
    plans = builder.plan_generate(2, 2, 0, 0)
    initial = builder.validate_response([_generated_family(1), _generated_family(2)], plans[0])
    builder.OUT_V4.write_text(json.dumps(initial[0]) + "\n", encoding="utf-8")
    calls = []

    def fake_call(prompt, usage, lock, cap, max_tokens, **kwargs):
        saved = json.loads(builder.USAGE_GENERATE.read_bytes())
        assert saved["reserved_usd"] > 0
        assert saved["reserved_usd"] + saved["list_cost_usd"] <= cap
        assert kwargs["max_attempts"] == 1
        calls.append(prompt)
        usage.update(calls=1, list_cost_usd=cap)
        return [_generated_family(1), _generated_family(2)]

    monkeypatch.setattr(builder, "_call", fake_call)
    reserve = (len((builder.SYSTEM_PROMPT + "first").encode()) + 100) * 0.001
    cap = reserve * 1.5
    with pytest.raises(SystemExit, match="leak check failed"):
        builder.generate(plans, [builder.FORBIDDEN_SUBSTRINGS[0], "second"], cap, 100, 2, 0.001)
    assert calls == []
    with pytest.raises(SystemExit, match="1 calls incomplete"):
        builder.generate(plans, ["first", "second"], cap, 100, 2, 0.001)
    assert calls == ["first"]
    rows = [json.loads(line) for line in builder.OUT_V4.read_bytes().splitlines()]
    assert builder.call_complete(rows, plans[0]) and len(rows) == 2


def test_eval_only_v3_checkpoint_applies_floor_to_v4_dev(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from models.atomic_matcher import CrossEncoderHeads, LoRAAdapter, save_cross_encoder
    from models.unified_agent import UnifiedProtoMindChat
    import scripts.train_cross_matcher as cross

    lm = _tiny_modern_lm()
    adapter = LoRAAdapter(lm, layers=[2], r=4, alpha=8, dropout=0.0)
    heads = CrossEncoderHeads(d_model=32, d_hid=16)
    checkpoint = tmp_path / "v3.pt"
    save_cross_encoder(checkpoint, adapter, heads, extra={"min_confidence": 0.51})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(UnifiedProtoMindChat, "load", lambda *a, **kw: SimpleNamespace(lm=lm, vocab=_ByteVocab()))
    monkeypatch.setattr(cross, "extractor_forms", lambda *a: {})
    monkeypatch.setattr(cross, "load_nli", lambda *a: ([], []))
    raw = tmp_path / "original.jsonl"
    raw.touch()
    monkeypatch.setattr(cross, "RAW", raw)
    monkeypatch.setattr(cross, "CONTRAST", raw)
    extra = tmp_path / "v4.jsonl"
    iid = next(str(i) for i in range(100) if cross._is_dev(str(i), 10))
    extra.write_text(json.dumps(_v4_row(iid, "en", "tarnlings", "tarnling", "marsh tarnlings",
                                        "sing loudly", "sing", ["entailed_q", "related_same_q"])) + "\n", encoding="utf-8")
    monkeypatch.setattr(cross, "predict", lambda lm, ad, hd, seqs, *a: [[0.4, 0.2, 0.2, 0.2] for _ in seqs])
    monkeypatch.setattr(sys, "argv", ["train_cross_matcher.py", "--eval-only", str(checkpoint),
                                     "--extra-raw", str(extra), "--out-dir", str(tmp_path), "--ovm-clauses", "3"])
    cross.main()
    report = json.loads((tmp_path / "eval_selected.json").read_bytes())
    assert report["min_confidence"] == 0.51 and report["n_match"] == 4
    assert report["atomic_adapt"]["confusion"]["entailed"]["unrelated"] > 0
    assert report["one_vs_many_adapt"]["n_clauses"] == 3
    assert report["one_vs_many_adapt"]["gold_same"] == {"none": 1}


def test_cma_ltm_requires_predicate_and_modifiers_on_the_same_claim():
    import json
    from types import SimpleNamespace

    from analysis.eval_cma_v75 import DATASET, ltm_registration, metrics

    for d in json.loads(DATASET.read_bytes())["domains"]:
        subject = d["forms"]["subject"][0]
        groups = d["ltm_checks"]["ent"]["required"]
        full = " ".join(group[0] for group in groups)
        modifiers = " ".join(group[0] for group in groups[1:])
        core, _ = _core_with([(subject, modifiers, 1), (subject, groups[0][0], 1)])
        assert not ltm_registration(SimpleNamespace(core=core), d, "d")["ent"]
        core, _ = _core_with([(subject, full, 1)])
        assert ltm_registration(SimpleNamespace(core=core), d, "d")["ent"]
    empty = metrics([], {})
    assert empty["balanced"] is None and empty["para_answerable_lang_gap"] is None


def test_v4_builder_short_other_profile_and_subject_exclusion(tmp_path):
    from scripts.build_cross_v4_data import (
        PROFILES,
        call_complete,
        load_excluded_subjects,
        plan_generate,
        validate_response,
    )

    spec = PROFILES["short_other"]
    [plan] = plan_generate(1, 2, 0, 0)

    def fam(n, subj="tarnlings", oth="sleep in burrows"):
        return {
            "n": n,
            "subject": f"{subj} {n}",
            "subject_variant": f"young {subj} {n}",
            "related_subject": f"marsh {subj} {n}",
            "detailed_predicate": "sing loudly",
            "coarse_predicate": "sing",
            "other_predicate": f"{oth} {n}",
            "fact": f"{subj} {n} sing loudly.",
            **{field: [f"clause {n} {field} {i}" for i in range(count)] for field, (count, _, _) in spec["fields"].items()},
        }

    existing = tmp_path / "existing.jsonl"
    existing.write_text('{"atoms": {"main": ["blorp 1", "fly fast"], "variant": ["blorps 1", "fly fast"]}}\n', encoding="utf-8")
    excluded = load_excluded_subjects(str(existing))
    assert "blorp 1" in excluded and "blorps 1" in excluded
    rows = validate_response([fam(1), fam(2)], plan, profile="short_other", id_prefix="cv4h", excluded_subjects=excluded)
    assert [r["item_id"] for r in rows] == ["cv4h0000_0", "cv4h0000_1"]
    assert set(rows[0]["atoms"]) == {"main", "coarse", "variant", "related", "other_prop"}
    assert call_complete(rows, plan, profile="short_other", id_prefix="cv4h")
    assert not call_complete(rows[:1], plan, profile="short_other", id_prefix="cv4h")
    with pytest.raises(ValueError):
        validate_response([fam(1, subj="blorp"), fam(2)], plan, profile="short_other", id_prefix="cv4h", excluded_subjects=excluded)


def test_cross_matcher_selection_gate_and_other_prop_adapt():
    from models.atomic_matcher import MATCH_IDS
    from scripts.train_cross_matcher import adapt_report, selection_key

    b1 = {
        "atomic_orig": {"macro_f1": 0.8076, "recall": {"same": 0.7912, "exclusive": 0.7574}},
        "atomic_with_contrast": {"macro_f1": 0.7936, "recall": {"same": 0.8121, "exclusive": 0.652}},
        "one_vs_many_orig": {"other_wins_rate_on_settling_clauses": 0.0612, "false_settle_rate_on_unrelated_clauses": 0.1935, "wrong_polarity_rate_on_settling_clauses": 0.102},
        "one_vs_many_adapt": {"other_wins_rate_on_settling_clauses": 0.0833, "false_settle_rate_on_unrelated_clauses": 0.25, "wrong_polarity_rate_on_settling_clauses": 0.0556},
        "adapt": {
            "entailed_recall": {"value": 0.7188, "n": 96},
            "overdetail_unrelated": {"value": 0.7222, "n": 36},
            "related_unrelated": {"value": 0.8016, "n": 252},
            "variant_same": {"value": 0.6389, "n": 36},
        },
    }
    b2 = {
        "atomic_orig": {"macro_f1": 0.8059, "recall": {"same": 0.7647, "exclusive": 0.8309}},
        "atomic_with_contrast": {"macro_f1": 0.7964, "recall": {"same": 0.7696, "exclusive": 0.7377}},
        "one_vs_many_orig": {"other_wins_rate_on_settling_clauses": 0.0408, "false_settle_rate_on_unrelated_clauses": 0.1935, "wrong_polarity_rate_on_settling_clauses": 0.1429},
        "one_vs_many_adapt": {"other_wins_rate_on_settling_clauses": 0.0417, "false_settle_rate_on_unrelated_clauses": 0.25, "wrong_polarity_rate_on_settling_clauses": 0.0278},
        "adapt": {
            "entailed_recall": {"value": 0.6146, "n": 96},
            "overdetail_unrelated": {"value": 0.7778, "n": 36},
            "related_unrelated": {"value": 0.8532, "n": 252},
            "variant_same": {"value": 0.7222, "n": 36},
        },
    }
    assert selection_key(b1)[0] is True and selection_key(b2)[0] is False
    assert selection_key(b1) > selection_key(b2)

    pairs = [
        {"field": "same_q@other_prop", "role": "other_prop", "label": MATCH_IDS["unrelated"]},
        {"field": "other_prop_q@other_prop", "role": "other_prop", "label": MATCH_IDS["same"]},
    ]
    probs = [[0.1, 0.1, 0.1, 0.6, 0.1], [0.8, 0.05, 0.05, 0.05, 0.05]]
    rep = adapt_report(pairs, probs)
    assert rep["other_prop_unrelated"] == {"value": 1.0, "n": 1}


def test_verdict_from_probs_marginalization_and_asymmetry():
    from models.atomic_matcher import verdict_from_probs
    from models.protomind_core import MATCH_ENTAILED, MATCH_EXCLUSIVE, MATCH_NEGATED, MATCH_SAME, MATCH_UNRELATED

    # +1 memory: SAME (0.43) + ENTAILED (0.53) = 0.96 >= 0.66 -> settles ENTAILED
    rel_p, conf_p = verdict_from_probs([0.43, 0.02, 0.02, 0.00, 0.53], claim_polarity=1, min_confidence=0.66)
    assert rel_p == MATCH_ENTAILED and abs(conf_p - 0.96) < 1e-6

    # +1 memory: NEGATED (0.40) + EXCLUSIVE (0.45) = 0.85 >= 0.66 -> settles EXCLUSIVE
    rel_n, conf_n = verdict_from_probs([0.02, 0.40, 0.45, 0.10, 0.03], claim_polarity=1, min_confidence=0.66)
    assert rel_n == MATCH_EXCLUSIVE and abs(conf_n - 0.85) < 1e-6

    # -1 memory: SAME (0.43) + ENTAILED (0.53) MUST NOT marginalize (ENTAILED folds into unsettled)
    rel_m, _ = verdict_from_probs([0.43, 0.02, 0.02, 0.00, 0.53], claim_polarity=-1, min_confidence=0.66)
    assert rel_m == MATCH_UNRELATED

    # -1 memory: EXCLUSIVE (0.80) MUST NOT settle (folds into unsettled)
    rel_me, _ = verdict_from_probs([0.05, 0.05, 0.80, 0.05, 0.05], claim_polarity=-1, min_confidence=0.66)
    assert rel_me == MATCH_UNRELATED

    # 4-way backward compat: NEGATED (0.70) settles on both +1 and -1
    rel_4, conf_4 = verdict_from_probs([0.10, 0.70, 0.10, 0.10], claim_polarity=-1, min_confidence=0.66)
    assert rel_4 == MATCH_NEGATED and abs(conf_4 - 0.70) < 1e-6


def test_v4_builder_para_overdetail_profile_roundtrip(tmp_path):
    from scripts.build_cross_v4_data import PROFILES, call_complete, plan_generate, validate_response
    from scripts.train_atomic_matcher import v4_items_and_pairs

    spec = PROFILES["para_overdetail"]
    [plan] = plan_generate(1, 2, 0, 0)

    def fam(n):
        return {
            "n": n,
            "subject": f"glimmerreed {n}",
            "subject_variant": f"young glimmerreed {n}",
            "related_subject": f"marsh glimmerreed {n}",
            "detailed_predicate": "grow slowly in mud",
            "coarse_predicate": "grow in mud",
            "other_predicate": f"taste bitter {n}",
            "fact": f"glimmerreed {n} grow slowly in mud.",
            **{field: [f"clause {n} {field} {i}" for i in range(count)] for field, (count, _, _) in spec["fields"].items()},
        }

    rows = validate_response([fam(1), fam(2)], plan, profile="para_overdetail", id_prefix="cv4c_t_")
    assert call_complete(rows, plan, profile="para_overdetail", id_prefix="cv4c_t_")
    items, pairs, _ = v4_items_and_pairs(rows)
    assert len(items) == 2
    assert len(pairs) == 2 * 22 * 5  # 22 clauses x 5 atom roles each


def test_v4_builder_lex_paraphrase_and_bidir_verify() -> None:
    from scripts.build_cross_v4_data import (
        PROFILES,
        assert_consistent_gold,
        call_complete,
        load_excluded_subjects,
        validate_response,
    )
    from scripts.train_atomic_matcher import v4_items_and_pairs
    from scripts.verify_cross_v4d_bidir import apply_bidir_judgments

    plan = {"call_id": 1, "lang": "en", "name_kind": "invented", "category": "tools", "k": 1}
    spec = PROFILES["lex_paraphrase"]

    fam = {
        "n": 1,
        "subject": "brimwheel",
        "subject_variant": "brimwheels",
        "related_subject": "mini brimwheel",
        "detailed_predicate": "spin quietly at dawn",
        "coarse_predicate": "spin",
        "other_predicate": "have brass rims",
        "fact": "Brimwheels spin quietly at dawn.",
        **{field: [f"clause {field} {i}" for i in range(count)] for field, (count, _, _) in spec["fields"].items()},
    }

    rows = validate_response([fam], plan, profile="lex_paraphrase", id_prefix="cv4d_t_")
    assert call_complete(rows, plan, profile="lex_paraphrase", id_prefix="cv4d_t_")
    items, pairs, _ = v4_items_and_pairs(rows)
    assert len(items) == 1
    assert len(pairs) == 23 * 5  # detail_negated_s=2 -> 23 clauses x 5 atom roles

    # small_world_val2 domains must be excluded by default in load_excluded_subjects
    excluded = load_excluded_subjects("")
    assert len(excluded) > 0

    row = rows[0]
    judgments = {
        "clause same_q 0": {"fwd": True, "bwd": True},
        "clause same_q 1": {"fwd": True, "bwd": False},
        "clause same_q 2": {"fwd": False, "bwd": True},
        "clause entailed_q 0": {"fwd": True, "bwd": True},
        "clause entailed_q 1": {"fwd": True, "bwd": False},
        "clause entailed_s 0": {"fwd": True, "bwd": True},
        "clause extra_detail_q 0": {"entailed_by_fact": False},
        "clause extra_detail_q 1": {"entailed_by_fact": True},
        "clause coarse_negated_s 0": {"fwd": True, "bwd": True},
        "clause coarse_negated_s 1": {"fwd": True, "bwd": False},
        "clause detail_negated_s 0": {"fwd": False, "bwd": True},
        "clause detail_negated_s 1": {"fwd": True, "bwd": True},
        "clause cross_same_q 0": {"fwd": True, "bwd": False},
    }
    updated, stats = apply_bidir_judgments(row, judgments)
    assert updated is not None
    assert stats["same_q_kept"] == 1
    assert stats["same_q_rerouted_entailed_q"] == 1
    assert stats["same_q_dropped"] == 1
    assert stats["entailed_q_dropped"] == 1
    assert stats["extra_detail_q_entailed_dropped"] == 1
    assert stats["coarse_negated_s_dropped"] == 1
    assert stats["detail_negated_s_dropped"] == 1
    assert stats["cross_same_q_rerouted_cross_entailed_q"] == 1
    assert_consistent_gold([updated])

    rerouted = [c for c in updated["clauses"] if c["text"] == "clause same_q 1"][0]
    assert rerouted["field"] == "entailed_q"
    assert rerouted["gold"] == {"main": "entailed", "coarse": "same", "variant": "entailed", "related": "unrelated", "other_prop": "unrelated"}
    cross_rerouted = [c for c in updated["clauses"] if c["text"] == "clause cross_same_q 0"][0]
    assert cross_rerouted["field"] == "cross_entailed_q"
    assert all(c["text"] != "clause extra_detail_q 1" for c in updated["clauses"])

    # Index-keyed judgments (production verify_rows path) + dropped family stats reset
    idx_bad_j = {str(idx): ({"fwd": False, "bwd": False} if c["field"] == "same_q" else judgments[c["text"]])
                 for idx, c in enumerate(row["clauses"]) if c["text"] in judgments}
    dropped, dstats = apply_bidir_judgments(row, idx_bad_j)
    assert dropped is None
    assert dstats["family_dropped_insufficient"] == 1
    assert "coarse_negated_s_kept" not in dstats


def test_partition_adapt_dev_isolates_new_prefix() -> None:
    from scripts.train_cross_matcher import partition_adapt_dev

    dev_adapt_all = [
        {"item_id": "cv4g_0_1", "clause": "q1"},
        {"item_id": "cv4c_2_0", "clause": "q2"},
        {"item_id": "cv4d_5_0", "clause": "q3"},
    ]
    adapt_items_all = [
        {"item_id": "am_1", "v4": False},
        {"item_id": "cv4g_0_1", "v4": True},
        {"item_id": "cv4c_2_0", "v4": True},
        {"item_id": "cv4d_5_0", "v4": True},
    ]
    dev_adapt, adapt_items, dev_adapt_new = partition_adapt_dev(dev_adapt_all, adapt_items_all, ["cv4g", "cv4h", "cv4c"])
    assert [p["item_id"] for p in dev_adapt] == ["cv4g_0_1", "cv4c_2_0"]
    assert [p["item_id"] for p in dev_adapt_new] == ["cv4d_5_0"]
    assert [it["item_id"] for it in adapt_items] == ["am_1", "cv4g_0_1", "cv4c_2_0"]


def test_stage46c4b_verdict_from_probs_neg_same_boundary():
    """Verify strict semantic asymmetry: -1 memory SAME requires p_same >= min_confidence (no ENTAILED combination)."""
    from models.atomic_matcher import verdict_from_probs
    from models.protomind_core import MATCH_NEGATED, MATCH_SAME, MATCH_UNRELATED

    # Split probability below threshold remains UNRELATED without Python rescue
    rel_s, _ = verdict_from_probs([0.6648, 0.0531, 0.0309, 0.1311, 0.1200], claim_polarity=-1, min_confidence=0.72)
    assert rel_s == MATCH_UNRELATED

    rel_hi, conf_hi = verdict_from_probs([0.75, 0.05, 0.05, 0.10, 0.05], claim_polarity=-1, min_confidence=0.72)
    assert rel_hi == MATCH_SAME and abs(conf_hi - 0.75) < 1e-6

    # One-way entailment (p_same < p_ent -> p_same < p_unset) -> UNRELATED
    rel_ent, _ = verdict_from_probs([0.43, 0.02, 0.02, 0.00, 0.53], claim_polarity=-1, min_confidence=0.72)
    assert rel_ent == MATCH_UNRELATED

    # MATCH_NEGATED on -1 memory remains strict
    rel_n, _ = verdict_from_probs([0.05, 0.65, 0.15, 0.10, 0.05], claim_polarity=-1, min_confidence=0.72)
    assert rel_n == MATCH_UNRELATED
    rel_n_hi, conf_nhi = verdict_from_probs([0.05, 0.75, 0.05, 0.10, 0.05], claim_polarity=-1, min_confidence=0.72)
    assert rel_n_hi == MATCH_NEGATED and abs(conf_nhi - 0.75) < 1e-6


