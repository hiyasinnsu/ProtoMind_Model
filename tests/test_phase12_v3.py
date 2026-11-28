"""Phase 12 v3 component tests (2026-11-26)."""

from __future__ import annotations

import json
from pathlib import Path

from baby_mind.char_alternation import AlternationLearner
from baby_mind.dialogue_v3 import DialogueMind
from baby_mind.segmentation_bayes import BayesSegmenter
from baby_mind.text_concepts import TextConceptMind

V3 = Path(__file__).resolve().parent.parent / "data_phase12_v3"


def test_bayes_segmenter_keeps_text_and_is_deterministic() -> None:
    sents = ["りんごはあかいよ", "ばななはきいろいよ", "りんごはまるいね", "いぬははしるよ"] * 5
    a, b = BayesSegmenter(), BayesSegmenter()
    for s in sents:
        a.observe_utterance(s)
        b.observe_utterance(s)
    for s in sents[:4]:
        assert "".join(a.segment(s)) == s
        assert a.segment(s) == b.segment(s)
    assert a.stats()["sentences"] == len(sents)


def test_alternation_learner_learns_negation_from_text_only() -> None:
    morph = json.loads((V3 / "morph.json").read_text(encoding="utf-8"))
    L = AlternationLearner()
    for u in morph["train"]:
        L.observe(u["text"])
    assert L.negative_marker() == "な"
    assert L.relation("よ", "ね") == "variant"
    assert L.contradicts("なしはあまいよ", "なしはあまくないよ")          # unseen subject
    assert L.contradicts("こどもはうたうよ", "こどもはうたわないよ")      # verb never heard negated
    assert not L.contradicts("なしはあまいよ", "なしはあまいね")          # ending variant
    assert not L.contradicts("いぬはおおきいよ", "りんごはおおきくないよ")  # different things


def test_text_concepts_and_dialogue_from_text_only() -> None:
    m = TextConceptMind()
    base = ["{}はあかいよ", "{}はまるいね", "{}ってくだものだよ", "{}はあまいんだよ"]
    for w in ("りんご", "いちご", "とまと", "さくらんぼ", "すいか"):
        for t in base:
            m.hear(t.format(w))
    for t in ("ぷにょはあかいよ", "ぷにょってくだものだよ", "ぷにょはまるいね"):
        m.hear(t)
    m.consolidate()
    assert "ぷにょ" in m.concepts()
    assert m.judge("ぷにょはあかいよ")["verdict"] == "consistent"
    dm = DialogueMind(m)
    assert dm.respond("もけらはなに？").intent == "ask_back"      # unknown word -> ask back
    r = dm.respond("ぷにょはあかい？")
    assert r.intent == "answer" and r.answer == "yes"
    assert dm.own  # the mind keeps its own utterances apart from what it heard
