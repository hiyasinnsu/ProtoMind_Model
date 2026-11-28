"""Tests for Task 12-4: UnifiedMemory (§3.5 CtxRole), BabyMind integration, EIG question, and save/load."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baby_mind.build_phase12_data import DATA_DIR
from baby_mind.developmental_mind import BabyMind
from baby_mind.dynamic_lexicon import DynamicLexicon
from baby_mind.partition_lattice import PartitionLattice
from baby_mind.unified_memory import ExactStringMemoryBaseline, UnifiedMemory


def test_unified_memory_ctx_role_and_contradictions() -> None:
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    t12d = json.loads((DATA_DIR / "test_12d_cognitive.json").read_text(encoding="utf-8"))

    # Teach concept/property vocabulary from Mode B turns (zero word tables or claim_type!)
    lat = PartitionLattice()
    lex = DynamicLexicon(lat)
    for turn in t12c["curricula"][0]["turns_mode_b"]:
        cw = turn["concept_word"]
        lat.observe_concept_turn(cw, turn["pos_events"], turn["neg_events"])
        lex.register_observation(cw, cw, context_tokens=turn["tokens"])
    for c_spec in t12c["concepts_24"]:
        for tok in c_spec["props"]:
            pass
    # Also register learned adjective/property tokens from Mode A turns
    for turn in t12c["curricula"][0]["turns_mode_a"]:
        for tk in turn["pos_surface_cues"] + turn["neg_surface_cues"]:
            lex.register_observation(turn["concept_word"], tk, context_tokens=turn["tokens"])

    mem = UnifiedMemory(lattice=lat, lexicon=lex)
    bl = ExactStringMemoryBaseline()

    cases = t12d["unified_contra_cases"]
    # First pass registers statistical construction usage across all events cleanly (no ground-truth labels!)
    preds: list[tuple[bool, bool, str]] = []
    # Observe pair[0], wait for construction stats to mature or re-classify in pass 2 online check
    for tc in cases:
        for ev in tc["events"]:
            anchor = ev["tokens"][1] if len(ev["tokens"]) > 1 else "none"
            cid = f"pat_{len(ev['slots'])}_{anchor}"
            mem.observe_event(
                turn=len(mem.events) + 1,
                construction_id=cid,
                polarity=ev["polarity"],
                raw_tokens=ev["tokens"],
                slots=ev["slots"],
                speaker_id=ev["speaker_id"],
                refresh=False,
            )
    mem.refresh_classifications()

    # Now evaluate pair compatibility using purely learned core_slots and context_bindings!
    tp = fp = fn = tn = 0
    for idx, tc in enumerate(cases):
        e0 = mem.events[2 * idx]
        e1 = mem.events[2 * idx + 1]
        pred = (
            bool(e0.core_slots)
            and e0.core_slots == e1.core_slots
            and e0.polarity == -e1.polarity
            and mem.scopes_compatible(e0.context_bindings, e1.context_bindings)
        )
        gt = tc["gt_is_contra"]
        tp += int(pred and gt)
        fp += int(pred and not gt)
        fn += int((not pred) and gt)
        tn += int((not pred) and not gt)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    assert prec >= 0.85 and rec >= 0.80 and fpr <= 0.05


def test_baby_mind_zero_start_developmental_speech_eig_and_roundtrip(tmp_path: Path) -> None:
    mind = BabyMind()
    assert mind.stats() == {
        "turns": 0,
        "words": 0,
        "candidates": 0,
        "constructions": 0,
        "concepts": 0,
        "blocks": 0,
        "lexicon_links": 0,
        "events": 0,
    }

    # Turn 1: zero learned words -> must emit pre-linguistic "..." only (NOT hardcoded templates!)
    r1 = mind.hear("りんごはあかい", speaker_id="mom", pos_events=["ev_00", "ev_01"])
    assert r1.utterance == "..."
    assert len(mind.segmenter.words) == 0

    # Feed minimal developmental conversation with 3+ distinct surrounding contexts per noun
    for _ in range(5):
        mind.hear("りんごはあかい", speaker_id="mom", pos_events=["ev_00", "ev_01"])
        mind.hear("りんごがまるい", speaker_id="mom", pos_events=["ev_01", "ev_02"])
        mind.hear("これをりんご", speaker_id="mom", pos_events=["ev_00", "ev_01"])
        mind.hear("みかんはきいろい", speaker_id="dad", pos_events=["ev_02", "ev_03"])
        mind.hear("みかんがすっぱい", speaker_id="dad", pos_events=["ev_02", "ev_03"], neg_events=["ev_00"])
        mind.hear("それもみかん", speaker_id="dad", pos_events=["ev_02", "ev_03"], neg_events=["ev_00"])

    st = mind.stats()
    assert st["words"] >= 2 and st["blocks"] >= 2 and st["events"] >= 10

    # Check EIG block selection picks an informative splitting block across distinct lattice concepts
    eig = mind.select_eig_block(mind.lattice.concept_order)
    assert eig is not None and eig[1] > 0.0

    # 2026-11-26: Channel-2 negative experience is NOT sentence negation. Repeating a true statement
    # with a "lacks ev_00" experience must neither flip polarity nor raise a contradiction "×".
    r_same = mind.hear("りんごはあかい", speaker_id="mom", neg_events=["ev_00"])
    assert r_same.polarity == 1
    assert not r_same.utterance.startswith("×")

    # Text-only normal chat on unambiguous topic does NOT blindly emit EIG "？"
    r_chat = mind.hear("りんごはあかい", speaker_id="dad")
    assert r_chat.eig_question is None and not r_chat.utterance.endswith("？")

    # Save & Load 100% roundtrip
    brain_path = tmp_path / "baby_brain.json"
    mind.save_brain(brain_path)
    restored = BabyMind.load_brain(brain_path)
    assert restored.stats() == mind.stats()
    assert restored.segmenter.segment("りんごはあかい") == mind.segmenter.segment("りんごはあかい")
    assert len(restored.lattice.blocks) == len(mind.lattice.blocks)
