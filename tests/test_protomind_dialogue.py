"""Tests for ProtoMind's conversation (models/protomind_dialogue.py)."""

import random

from models.protomind_dialogue import (DIFF, OPP, SAME, ProtoMindChat, ProtoMindDialogue, RegionModel, SpeakerPolicy,
                                       align_regions, split_utterances)


def test_align_and_split():
    assert align_regions("ぷにょはあかい", "ぷにょはあかい") == []
    regs = align_regions("ぷにょはあかい", "もこたはあかいよ")
    assert [(r[0], r[1]) for r in regs] == [("ぷにょ", "もこた"), ("", "よ")]
    assert split_utterances("ぷにょはあかいよ。もこたは？") == [("ぷにょはあかいよ", False), ("もこたは", True)]


def test_pair_probs_parity():
    rm = RegionModel()
    regs = align_regions("ぷにょはあかい", "もこたはあかいよ")
    for _ in range(30):
        rm.learn(regs[:1], {DIFF})
    p = rm.pair_probs(regs)
    assert abs(float(p.sum()) - 1.0) < 1e-5
    assert float(p[DIFF]) > 0.5
    assert float(rm.pair_probs([])[SAME]) == 1.0


def test_learning_flips_answers():
    """After learning that the name part changes the content, a question about an unheard name gets
    'unknown' instead of an echo of a statement about another name."""
    mind = ProtoMindDialogue(RegionModel())
    chat = ProtoMindChat(mind, SpeakerPolicy(["うん、"]))
    chat.listen_only("もこたはあかい。")
    d = mind.think("ぷにょはあかい", True)
    assert d.intent == "ANSWER"
    for _ in range(20):
        mind.learn(d, "知ったかぶり")
    d2 = mind.think("ぷにょはあかい", True)
    assert d2.intent == "UNKNOWN"


def test_chain_derivation():
    rm = RegionModel()
    mind = ProtoMindDialogue(rm)
    for s in ["ぽてらはあかいよ", "ぷにょはぽてらだよ"]:
        mind.hear(s)
    # teach that name parts and property parts are 'different content'
    for a, b in [("ぷにょはあかい", "ぽてらはあかいよ"), ("ぷにょはあかい", "ぷにょはぽてらだよ")]:
        for _ in range(30):
            rm.learn([r for r in align_regions(a, b) if r[0] and r[1]], {DIFF})
            rm.learn([("", "よ", False, True)], {SAME})   # an added ending keeps the claim
    d = mind.think("ぷにょはあかい", True)
    assert d.intent in ("ANSWER_INFER", "UNKNOWN")
    ch = mind._chain("ぷにょはあかい", mind._relations("ぷにょはあかい"))
    assert ch is not None and ch[0].startswith("ぷにょはあかい")


def test_speaker_choice_deterministic():
    sp = SpeakerPolicy(["うん、", "そうなんだ。"], seed=1)
    o1 = sp.choose("ANSWER", explore=True)
    sp.learn("ANSWER", o1, 1.0)
    assert sp.choose("ANSWER", explore=False) == o1
    random.seed(0)
