"""Regression tests for the 2026-11-26 independent review (Codex, gpt-6.2-sol) of Phase 12 v3."""

from __future__ import annotations

import json
from pathlib import Path

from baby_mind import childes_caregiver as C
from baby_mind.char_alternation import AlternationLearner, _poisson_cdf
from baby_mind.dialogue_v3 import DialogueMind
from baby_mind.segmentation_bayes import BayesSegmenter
from baby_mind.text_concepts import TextConceptMind

V3 = Path(__file__).resolve().parent.parent / "data_phase12_v3"


def test_poisson_cdf_is_stable_for_large_means() -> None:
    assert abs(_poisson_cdf(800, 800) - 0.5094) < 0.01  # exp(-800) used to underflow to 0.0
    assert _poisson_cdf(0, 0.0) == 1.0


def test_rehear_rate_never_zero_and_disjoint_pair_is_testable() -> None:
    L = AlternationLearner()
    for i in range(100):  # X and Y share the same host 100 times each, never on the same frame
        L.observe(f"a{i:03d}bXc")
        L.observe(f"a{i + 500:03d}bYc")
    assert L.rehear_rate() > 0.0
    assert L.expected("X", "Y") > 0.0


def test_two_negations_are_not_a_paraphrase() -> None:
    morph = json.loads((V3 / "morph.json").read_text(encoding="utf-8"))
    L = AlternationLearner()
    for u in morph["train"]:
        L.observe(u["text"])
    v = L.compare("りんごはあかいよ、いぬははしるよ", "りんごはあかくないよ、いぬははしらないよ")["verdict"]
    assert v != "paraphrase"


def test_concept_judgement_is_not_frozen_by_old_cache() -> None:
    m = TextConceptMind()
    for t in ("ぷにょはあかいよ", "ぷにょってくだものだよ", "りんごはあかいよ", "りんごってくだものだよ"):
        m.hear(t)
    m.consolidate()
    before = m.judge("ぷにょはまるいよ")["verdict"]
    for t in ("ぷにょはまるいよ", "りんごはまるいよ", "ぷにょはまるいね"):
        m.hear(t)
    m.consolidate()
    after = m.judge("ぷにょはまるいよ")["verdict"]
    assert after == "consistent"
    assert before in ("unknown", "consistent", "contradiction")


def test_segmenter_result_does_not_depend_on_peeking() -> None:
    sents = ["あかいよ", "あおいよ", "あかいね", "しろいよ", "あかいよ", "くろいね", "あおいね"]
    a, b = BayesSegmenter(), BayesSegmenter()
    for s in sents:
        a.observe_utterance(s)
        b.segment(s)  # only looking must not change what is learned
        b.observe_utterance(s)
    assert [a.segment(s) for s in sents] == [b.segment(s) for s in sents]


def test_childes_loader_handles_third_voice_and_zero_limit() -> None:
    rec = {"roles": {"<V0>": "caregiver", "<V2>": "child"},
           "tokens": ["<BOS>", "<V0>", "ア", "ノ", "ネ", "<FALL>", "<TURN>", "<V2>", "イ", "ヤ", "ダ", "<FALL>"]}
    assert C.caregiver_utterances(rec) == ["アノネ"]
    assert C.load("train", limit=0) == []


def test_dialogue_can_learn_from_a_blank_mind() -> None:
    dm = DialogueMind(TextConceptMind())
    for t in ("ぷにょはあかいよ", "ぷにょってくだものだよ", "もけらはあかいよ", "もけらってくだものだよ"):
        dm.respond(t, learn=True)
    assert dm.mind.n_heard > 0


def test_save_load_round_trip(tmp_path) -> None:
    m = TextConceptMind()
    for t in ("ぷにょはあかいよ", "ぷにょってくだものだよ", "りんごはあかいよ", "りんごってくだものだよ"):
        m.hear(t)
    m.consolidate()
    p = m.save(tmp_path / "mind.pkl.gz")
    back = TextConceptMind.load(p)
    assert back.concepts() == m.concepts()
    assert back.judge("ぷにょはあかいよ") == m.judge("ぷにょはあかいよ")


def test_correction_is_remembered_without_labels() -> None:
    morph = json.loads((V3 / "morph.json").read_text(encoding="utf-8"))
    m = TextConceptMind()
    for u in morph["train"]:
        m.hear(u["text"])
    m.consolidate()
    dm = DialogueMind(m)
    dm.respond("りんごはまるいよ")
    dm.last.content, dm.last.judge = "りんごはおもいよ", {"word": "りんご", "confidence": 0.5}
    res = dm.learn_from_reply("ちがうよ。りんごはおもくないよ。")
    assert res["corrected"]
    assert m.judge("りんごはおもいよ")["verdict"] == "contradiction"
