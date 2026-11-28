"""Text-only negation (opposition) learner tests (2026-11-26).

Nobody marks sentences as negative: the conflict-signal format was discarded.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from baby_mind.developmental_mind import BabyMind
from baby_mind.opposition_learner import OppositionLearner, single_span_diff

DATA = Path(__file__).resolve().parent.parent / "data_phase12_negation"


def test_hear_has_no_negation_signal_argument() -> None:
    params = inspect.signature(BabyMind.hear).parameters
    assert "conflict_signal" not in params


def test_single_span_diff() -> None:
    assert single_span_diff(["a", "は", "x", "いよ"], ["a", "は", "x", "くないよ"]) == ("いよ", "くないよ")
    assert single_span_diff(["a", "は", "x", "いよ"], ["b", "は", "y", "いよ"]) is None
    assert single_span_diff(["a", "b"], ["a", "b"]) is None


def test_learns_opposition_from_text_only_dev_split() -> None:
    dev = json.loads((DATA / "dev_negation.json").read_text(encoding="utf-8"))
    learner = OppositionLearner()
    for u in dev["train"]:
        learner.observe(u["tokens"])
    pos = [c for c in dev["test"] if c["gt_is_contra"]]
    neg = [c for c in dev["test"] if not c["gt_is_contra"]]
    tp = sum(learner.contradicts(c["events"][0]["tokens"], c["events"][1]["tokens"]) is not None for c in pos)
    fp = sum(learner.contradicts(c["events"][0]["tokens"], c["events"][1]["tokens"]) is not None for c in neg)
    assert tp / len(pos) >= 0.85
    assert fp / len(neg) <= 0.05
    assert learner.negative_marker() is not None
    assert learner.polarity(["ぞう", "は", "あか", "くないよ"]) == -1
    assert learner.polarity(["ぞう", "は", "あか", "いよ"]) == 1


def test_four_sentences_are_not_enough_to_fix_direction() -> None:
    learner = OppositionLearner()
    for t in (["りんご", "は", "あか", "いよ"], ["りんご", "は", "あお", "くないよ"],
              ["ばなな", "は", "きいろ", "だよ"], ["ばなな", "は", "あか", "くないよ"]):
        learner.observe(t)
    # documented limitation: 4 sentences do not separate polarity opposition from subject contrast
    assert learner.negative_marker() is None
    assert learner.contradicts(["りんご", "は", "あか", "いよ"], ["りんご", "は", "あか", "くないよ"]) is None


def test_save_load_rebuilds_learner(tmp_path: Path) -> None:
    mind = BabyMind()
    for _ in range(3):
        for s in ("ねこはしろいよ", "ねこはくろくないよ", "いぬはくろいよ", "いぬはしろくないよ"):
            mind.hear(s, speaker_id="mom")
    path = tmp_path / "b.json"
    mind.save_brain(path)
    back = BabyMind.load_brain(path)
    assert back.opposition.n_utt == len(back.memory.events)
    assert back.opposition.summary()["opposed_pairs"] == mind.opposition.summary()["opposed_pairs"]
