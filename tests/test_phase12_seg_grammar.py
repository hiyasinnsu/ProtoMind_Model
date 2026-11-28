"""Tests for Task 12-2: zero-knowledge start, pruning, statistical segmentation vs baselines,
inverted-index LCS grammar induction. (Polarity: see tests/test_phase12_negation.py; the conflict-signal format was discarded 2026-11-26.)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baby_mind.build_phase12_data import DATA_DIR
from baby_mind.grammar import ExactStringMemoryParser, GrammarInducer
from baby_mind.segmentation import (
    NaiveNgramSegmenter,
    RawBranchingEntropySegmenter,
    StatisticalSegmenter,
    boundary_prf,
    char_script,
)


def test_zero_knowledge_start_and_turn1_non_lexicalization_and_pruning() -> None:
    seg = StatisticalSegmenter()
    assert len(seg.words) == 0
    assert len(seg.candidates) == 0
    assert char_script("り") == "HIRA" and char_script("ポ") == "KATA"

    # Unit invariant (§4.1): 1st sighting MUST NOT promote anything to WORD
    seg.observe_utterance("りんごはあかい")
    assert len(seg.words) == 0

    # Verify bounded table pruning triggers cleanly under capacity limit
    small_seg = StatisticalSegmenter()
    small_seg.cfg.max_entries = 200
    small_seg.cfg.prune_age_turns = 5
    for i in range(60):
        small_seg.observe_utterance(f"てすと{i:04d}ぶんしょう")
    assert len(small_seg.substrs) <= 220


def test_segmentation_curriculum_beats_simple_baselines() -> None:
    t12a = json.loads((DATA_DIR / "test_12a_seg.json").read_text(encoding="utf-8"))
    curr = t12a["curricula"][0]["utterances"]

    seg = StatisticalSegmenter()
    b_ngram = NaiveNgramSegmenter()
    b_rbe = RawBranchingEntropySegmenter()

    for u in curr:
        seg.observe_utterance(u["text"])
        b_ngram.observe_utterance(u["text"])
        b_rbe.observe_utterance(u["text"])

    eval_slice = curr[-100:]
    golds = [u["gold_tokens"] for u in eval_slice]
    res_ours = boundary_prf([seg.segment(u["text"]) for u in eval_slice], golds)
    res_ng = boundary_prf([b_ngram.segment(u["text"]) for u in eval_slice], golds)
    res_rbe = boundary_prf([b_rbe.segment(u["text"]) for u in eval_slice], golds)

    assert res_ours["f1"] >= 0.78
    assert res_ours["f1"] > res_ng["f1"] + 0.10
    assert res_ours["f1"] > res_rbe["f1"] + 0.10


def test_grammar_induction_generalizes_over_exact_baseline_and_polarity() -> None:
    t12b = json.loads((DATA_DIR / "test_12b_grammar.json").read_text(encoding="utf-8"))
    curr = t12b["curricula"][0]

    gi = GrammarInducer()
    exact_bl = ExactStringMemoryParser()
    for tr in curr["train"]:
        gi.observe_utterance(tr["tokens"])
        exact_bl.observe_utterance(tr["tokens"], tr["gold_slots"])

    # Held-out combinations unseen verbatim in train
    hits_ours = hits_bl = 0
    for tc in curr["test_heldout_combos"]:
        pm = gi.parse_tokens(tc["tokens"])
        hits_ours += int(all(s in pm.core_tokens for s in tc["gold_slots"]) and pm.construction_id is not None)
        hits_bl += int(exact_bl.parse_tokens(tc["tokens"]) == tc["gold_slots"])

    acc_ours = hits_ours / len(curr["test_heldout_combos"])
    acc_bl = hits_bl / len(curr["test_heldout_combos"])
    assert acc_ours >= 0.85
    assert acc_bl < 0.05



def test_meaning_grounded_segmentation_rejects_fragments_and_retains_long_term_words() -> None:
    seg = StatisticalSegmenter()
    # Repeated exposure to 'りんご' and 'くるま' with experiential meaning + varied particles
    for _ in range(4):
        seg.observe_meaning_grounding("りんごはあかい", ["ev_fruit", "ev_red"], ["ev_vehicle"])
        seg.observe_utterance("りんごはあかい")
        seg.observe_meaning_grounding("りんごがまるい", ["ev_fruit", "ev_round"], ["ev_vehicle"])
        seg.observe_utterance("りんごがまるい")
        seg.observe_meaning_grounding("りんごをたべる", ["ev_fruit", "ev_sweet"], ["ev_vehicle"])
        seg.observe_utterance("りんごをたべる")

        seg.observe_meaning_grounding("くるまははしる", ["ev_vehicle", "ev_moves"], ["ev_fruit"])
        seg.observe_utterance("くるまははしる")
        seg.observe_meaning_grounding("くるまがおおきい", ["ev_vehicle", "ev_wheels"], ["ev_fruit"])
        seg.observe_utterance("くるまがおおきい")
        seg.observe_meaning_grounding("くるまをのる", ["ev_vehicle", "ev_moves"], ["ev_fruit"])
        seg.observe_utterance("くるまをのる")

        # Filler contexts so boundary chars 'は','が','を' have diverse left/right chars
        seg.observe_utterance("いぬはしろい")
        seg.observe_utterance("ねこがねむる")
        seg.observe_utterance("ほんをよむ")
        seg.observe_utterance("みかんはあまい")

    assert "りんご" in seg.words
    assert "くるま" in seg.words
    # Dependent internal fragments must NEVER be promoted to WORD
    for frag in ("りん", "んご", "くる", "るま"):
        assert frag not in seg.words

    assert seg.segment("りんごはあかい")[0] == "りんご"

    # Scroll >400 unrelated turns past the 320-turn recent window; established words must NOT be forgotten
    for k in range(420):
        idx = k % 10
        seg.observe_utterance(f"てすとご{idx}はあたらしい")
    assert "りんご" in seg.words
    assert "くるま" in seg.words
