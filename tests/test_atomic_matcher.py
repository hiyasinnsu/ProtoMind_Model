"""1 対 1 の原子命題照合（2026-12-04 改定の原則 4・7）の構造テスト（日英）。

照合器そのものの賢さではなく、ProtoMind 側の決まり（極性の組み合わせ・継承の列挙・例外の優先・
主語の取り違えに左右されないこと・読んでいる最中の例外を矛盾扱いしないこと）を、表で答える
スタブ照合器で確かめる。
"""

from __future__ import annotations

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
    """照合器に渡す継承の原子命題は、既存の継承（`derive_inherited`）と同じたどり方（別名の橋渡しを含む）で作る。"""
    for child, cat, parent, pred, q in (
        ("ハマシオ石", "岩塩の鉱物", "岩塩", "水に溶ける", "ハマシオ石は水に溶けますか？"),
        ("brine crystals", "salt mineral", "salt", "dissolve in water", "Do brine crystals dissolve in water?"),
    ):
        core, ids = _core_with([(parent, pred, 1)], isa=[(child, cat)])
        el = core.registry.get_or_create_element(pred)
        pol, _ = core.ltm.derive_inherited(ids[child], el, registry=core.registry)
        assert pol == 1  # 既存の継承は「分類名（性質なし）→ 同名の分類（性質あり）」の橋渡しで届く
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
