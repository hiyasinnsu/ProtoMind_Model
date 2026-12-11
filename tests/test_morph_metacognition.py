"""Morphological meta-cognition (2026-12-05): TENTATIVE_MORPH hypotheses from the unsupervised paradigm table.

Two remembered concepts whose names differ only by productive endings are probably one word in two inflected forms:
ProtoMind raises a TENTATIVE_MORPH hypothesis (never a silent merge), lets inheritance step through it with the step
visible in the provenance, and rejects it (DIFFERENT) when memory contradicts it (an explicit is_a between the two,
or the same property with opposite polarity). Non-inflectional look-alikes (a subtype named by a prefix) never pair.
The ending tables below are test data standing in for the learned table.
"""

from __future__ import annotations

from models.protomind_core import (
    ACT_ASK_YN,
    MATCH_SAME,
    MATCH_UNRELATED,
    REL_IS_A,
    REL_MORPH,
    STATE_DERIVED,
    ClaimRecord,
    LongTermMemory,
    ProtoMindCore,
    Proposition,
)

EN_ENDINGS = frozenset({"s", "es", "ies", "ed", "ing", "er"})
JA_ENDINGS = frozenset({"たち", "ている", "た"})


class TableMatcher:
    def __init__(self, table):
        self.table = table

    def relate_many(self, atoms, clause):
        return [(self.table.get((s, p, clause), MATCH_UNRELATED), 0.9) for s, p in atoms]


def _core(facts=(), isa=(), endings=EN_ENDINGS):
    core = ProtoMindCore(init_transition=False)
    core.morph_suffixes = frozenset(endings)
    reg = core.registry
    ids: dict[str, int] = {}

    def cid(n):
        if n not in ids:
            ids[n] = reg.get_or_create_concept(n)
        return ids[n]

    for subj, pred, pol in facts:
        el = reg.get_or_create_element(pred)
        reg.register_element_surface(el, pred)
        core.ltm.add_verified_claim(ClaimRecord(entity_id=cid(subj), element_id=el, polarity=pol, doc_id="d", raw_text=f"{subj} {pred}"))
    for child, parent in isa:
        core.ltm.add_verified_claim(ClaimRecord(entity_id=cid(child), element_id=REL_IS_A, polarity=1, target_entity_id=cid(parent), doc_id="d"))
    core.refresh_morph_hypotheses()
    return core, ids


def _status(core, ids, a, b):
    return core.ltm.tentative_identity_pairs.get((min(ids[a], ids[b]), max(ids[a], ids[b])))


def test_decomposition_uses_only_the_ending_table_ja_en_wug() -> None:
    d = LongTermMemory.morph_decomposition
    assert d("alloy", "alloys", EN_ENDINGS) == ("alloy", "", "s")
    assert d("Brindlemoks", "brindlemok", EN_ENDINGS) == ("brindlemok", "s", "")
    assert d("wugging", "wugged", EN_ENDINGS) == ("wugg", "ing", "ed")
    assert d("wug", "wugs", EN_ENDINGS) == ("wug", "", "s")
    assert d("トルベイン", "トルベインたち", JA_ENDINGS) == ("トルベイン", "", "たち")
    # not inflection: prefix subtypes, modified categories, endings outside the table, too-short stems
    assert d("カワトルビン草", "トルビン草", JA_ENDINGS) is None
    assert d("snow brindlemok", "brindlemok", EN_ENDINGS) is None
    assert d("freshwater fish", "fish", EN_ENDINGS) is None
    assert d("alloy", "alloyx", EN_ENDINGS) is None
    assert d("a", "as", EN_ENDINGS) is None
    assert d("alloy", "alloys", frozenset()) is None


def test_inheritance_connects_through_a_productive_inflection_with_visible_provenance_ja_en_wug() -> None:
    for child, cat, cat_inflected, pred, q, endings in (
        ("kestrine", "alloy", "alloys", "be harder than pure metals", "Is kestrine harder than pure metals?", EN_ENDINGS),
        ("dax", "wug", "wugs", "glorp at night", "Does a dax glorp at night?", EN_ENDINGS),
        ("ケストライン", "ゴウキン", "ゴウキンたち", "純粋な金属より硬い", "ケストラインは純粋な金属より硬いですか？", JA_ENDINGS),
    ):
        core, ids = _core(facts=[(cat_inflected, pred, 1)], isa=[(child, cat)], endings=endings)
        assert _status(core, ids, cat, cat_inflected) == "TENTATIVE_MORPH"
        atoms = [a for a in core.ltm.memory_atoms(include_inherited=True, registry=core.registry) if a.subject_id == ids[child]]
        assert any(a.claim.entity_id == ids[cat_inflected] and any(link.element_id == REL_MORPH for link in a.chain) for a in atoms), atoms
        core.knowledge.atomic_matcher = TableMatcher({(child, pred, q): MATCH_SAME})
        el = core.registry.get_or_create_element("q")
        tb = core.step(Proposition(ACT_ASK_YN, entity_id=ids[child], element_id=el, polarity=0, raw_text=q))
        assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1, tb
        assert "tentative_morph" in tb.rule_id, tb.rule_id


def test_without_the_ending_table_nothing_is_connected() -> None:
    core, ids = _core(facts=[("alloys", "be harder than pure metals", 1)], isa=[("kestrine", "alloy")], endings=frozenset())
    assert _status(core, ids, "alloy", "alloys") is None
    atoms = [a for a in core.ltm.memory_atoms(include_inherited=True, registry=core.registry) if a.subject_id == ids["kestrine"]]
    assert not any(a.claim.entity_id == ids["alloys"] for a in atoms)


def test_explicit_is_a_rejects_the_hypothesis_ja_en_wug() -> None:
    for a, b, endings in (("tolvane", "tolvanes", EN_ENDINGS), ("wug", "wugs", EN_ENDINGS), ("トルベイン", "トルベインたち", JA_ENDINGS)):
        core, ids = _core(facts=[(b, "swim in schools", 1)], isa=[(a, b)], endings=endings)
        assert _status(core, ids, a, b) == "DIFFERENT"
        assert any(e["status"] == "DIFFERENT" and e["reason"] == "explicit_is_a" for e in core.ltm.morph_log)


def test_contradictory_property_rejects_the_hypothesis_and_separates_the_concepts_ja_en_wug() -> None:
    for a, b, pred, endings in (("dax", "daxes", "fly at night", EN_ENDINGS), ("wug", "wugs", "glorp", EN_ENDINGS),
                                ("トルベイン", "トルベインたち", "空気を吸う", JA_ENDINGS)):
        core, ids = _core(facts=[(a, pred, 1), (b, pred, -1)], isa=[("child", a)], endings=endings)
        assert _status(core, ids, a, b) == "DIFFERENT"
        atoms = [x for x in core.ltm.memory_atoms(include_inherited=True, registry=core.registry) if x.subject_id == ids["child"]]
        assert not any(x.claim.entity_id == ids[b] for x in atoms)  # no inheritance through a rejected hypothesis


def test_hypothesis_raised_first_is_rejected_when_contradiction_arrives_later() -> None:
    core, ids = _core(facts=[("wug", "glorp", 1)], isa=[("dax", "wugs")])
    assert _status(core, ids, "wug", "wugs") == "TENTATIVE_MORPH"
    el = core.registry.get_or_create_element("glorp")
    core.ltm.add_verified_claim(ClaimRecord(entity_id=ids["wugs"], element_id=el, polarity=-1, doc_id="d2"))
    core.refresh_morph_hypotheses()
    assert _status(core, ids, "wug", "wugs") == "DIFFERENT"


def test_prefix_subtypes_and_lexical_modifiers_never_pair_ja_en() -> None:
    core, ids = _core(facts=[("トルビン草", "触れると葉を閉じる", 1), ("カワトルビン草", "触れると葉を閉じる", -1),
                             ("snow brindlemoks", "eat seeds", -1), ("brindlemoks", "eat seeds", 1),
                             ("freshwater fish", "lay eggs", 1)],
                      isa=[("カワトルビン草", "トルビン草"), ("tolvane", "fish")],
                      endings=EN_ENDINGS | JA_ENDINGS)
    for a, b in (("カワトルビン草", "トルビン草"), ("snow brindlemoks", "brindlemoks"), ("freshwater fish", "fish")):
        assert _status(core, ids, a, b) is None, (a, b)
    assert not any(st == "TENTATIVE_MORPH" for st in core.ltm.tentative_identity_pairs.values())
