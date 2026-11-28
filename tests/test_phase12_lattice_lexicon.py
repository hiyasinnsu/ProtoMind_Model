"""Tests for Task 12-3: 3-state & MDL split/merge PartitionLattice + CSR cache + DynamicLexicon."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baby_mind.build_phase12_data import DATA_DIR
from baby_mind.dynamic_lexicon import DynamicLexicon, ExactStringLexiconBaseline
from baby_mind.partition_lattice import (
    NaiveInstantSplitLattice,
    PartitionLattice,
    StaticCooccurrenceClusterer,
)


def _ari(pred_labels: list[int], true_labels: list[int]) -> float:
    from math import comb
    n = len(pred_labels)
    if n <= 1:
        return 1.0
    from collections import Counter
    contingency: dict[tuple[int, int], int] = Counter(zip(pred_labels, true_labels))
    row_sums = Counter(pred_labels)
    col_sums = Counter(true_labels)
    sum_comb_c = sum(comb(v, 2) for v in contingency.values())
    sum_comb_a = sum(comb(v, 2) for v in row_sums.values())
    sum_comb_b = sum(comb(v, 2) for v in col_sums.values())
    total_comb = comb(n, 2)
    expected = (sum_comb_a * sum_comb_b) / max(1, total_comb)
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    return (sum_comb_c - expected) / denom if denom > 0 else 1.0


def test_abc_12turn_trace_and_merge_and_csr_equivalence() -> None:
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    trace = t12c["abc_trace_12turn"]

    lat = PartitionLattice()
    for step in trace:
        nb = lat.observe_concept_turn(step["concept"], step["pos_events"], step["neg_events"])
        assert nb == step["expected_blocks"], f"Turn {step['turn']} expected {step['expected_blocks']} blocks, got {nb}"

    # Verify Merge reduces k -> k-1 when two confirmed blocks share identical polarity signature
    lat_m = PartitionLattice()
    for _ in range(2):
        lat_m.observe_concept_turn("cA", ["e1"], [])
    for _ in range(2):
        lat_m.observe_concept_turn("cB", ["e2"], [])
    # Force two separate blocks with matching confirmed polarity on cA (+1) and cB (+1)
    for _ in range(2):
        lat_m.observe_concept_turn("cB", ["e1"], [])
        lat_m.observe_concept_turn("cA", ["e2"], [])
    assert lat_m.num_blocks() == 1  # Equivalent blocks merged automatically!

    # Verify CSR sparse product matches dense product to < 1e-9
    q_mu, q_w = lat.elements_to_block_evidence(["p_red", "p_round"], ["p_sweet"])
    csr_scores = lat.batch_compatibility_scores(q_mu, q_w)
    dense = lat.compile_csr().toarray()
    q_dense = np.array([q_mu.get(bid, 0.0) * q_w.get(bid, 1.0) for bid in lat._block_id_order])
    dense_scores = dense @ q_dense
    assert np.allclose(csr_scores, dense_scores, atol=1e-9)

    # Unit invariant: empty lexicon base case |C|==0 returns P(NEW) == 1.0
    empty_lat = PartitionLattice()
    empty_lex = DynamicLexicon(empty_lat)
    probs, best_c, p_new = empty_lex.score_word_hypotheses({0: 1.0}, {0: 1.0})
    assert p_new == 1.0 and best_c is None and probs == {"NEW": 1.0}


def test_lattice_24_concepts_mode_b_vs_baselines_and_register() -> None:
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    t12d = json.loads((DATA_DIR / "test_12d_cognitive.json").read_text(encoding="utf-8"))

    lat = PartitionLattice()
    static_bl = StaticCooccurrenceClusterer()
    naive_bl = NaiveInstantSplitLattice()

    for turn in t12c["curricula"][0]["turns_mode_b"]:
        lat.observe_concept_turn(turn["concept_word"], turn["pos_events"], turn["neg_events"])
        static_bl.observe_concept_turn(turn["concept_word"], turn["pos_events"], turn["neg_events"])
        naive_bl.observe_concept_turn(turn["concept_word"], turn["pos_events"], turn["neg_events"])

    # Avoid over-splitting vs NaiveInstantSplit & true block count
    true_blocks = t12c["num_true_blocks"]
    assert lat.num_blocks() <= max(true_blocks * 1.6, 10)
    assert static_bl.num_blocks() == 1

    # Concept clustering ARI >= 0.80
    gt_cluster = {c["word"]: c["cluster"] for c in t12c["concepts_24"]}
    pred_clusters = lat.cluster_concepts(n_clusters=6)
    y_true = [gt_cluster[w] for w in gt_cluster]
    y_pred = [pred_clusters[w] for w in gt_cluster]
    ari = _ari(y_pred, y_true)
    assert ari >= 0.80

    # Dynamic Register check on curriculum 0
    lex = DynamicLexicon(lat)
    exact_bl = ExactStringLexiconBaseline()
    reg_cases = [rc for rc in t12d["register_cases"] if rc["curriculum_idx"] == 0]
    hits = hits_bl = 0
    for rc in reg_cases:
        lex_local = DynamicLexicon(lat)
        bl_local = ExactStringLexiconBaseline()
        for obs in rc["train_observations"]:
            lex_local.register_observation(
                obs["concept_id"], obs["surface"], obs["speaker_id"], obs["context_tokens"],
            )
            bl_local.register_observation(obs["concept_id"], obs["surface"])
        pred_surf = lex_local.select_surface(rc["concept_id"], rc["query_speaker_id"], rc["query_context_tokens"])
        pred_bl = bl_local.select_surface(rc["concept_id"])
        hits += int(pred_surf == rc["gt_surface"])
        hits_bl += int(pred_bl == rc["gt_surface"])
    assert (hits / len(reg_cases)) >= 0.85
    assert (hits / len(reg_cases)) > (hits_bl / len(reg_cases)) + 0.15


def test_dynamic_lexicon_element_alias_and_intra_block_novel_split() -> None:
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    t12d = json.loads((DATA_DIR / "test_12d_cognitive.json").read_text(encoding="utf-8"))
    cid_to_word = {c["cid"]: c["word"] for c in t12c["concepts_24"]}

    lat = PartitionLattice()
    for turn in t12c["curricula"][0]["turns_mode_b"]:
        lat.observe_concept_turn(turn["concept_word"], turn["pos_events"], turn["neg_events"])
    lex = DynamicLexicon(lat)
    init_order = list(lat.concept_order)

    # Alias cases (including noisy glitches) resolve to CONFIRMED_ALIAS with gt_w in tied_concepts
    a_cases = [x for x in t12d["alias_cases"] if x["curriculum_idx"] == 0]
    tp_a = fp_a = fn_a = 0
    for ac in a_cases:
        hyp = None
        for t in ac["turns"]:
            hyp = lex.observe_unknown_word_evidence(
                ac["word"],
                predicate_context=t["predicate"],
                pos_events=t["pos_events"],
                neg_events=t["neg_events"],
                mutate_lattice_on_novel=False,
            )
        ok = hyp is not None and hyp.status == "CONFIRMED_ALIAS" and cid_to_word[ac["gt_concept_id"]] in hyp.tied_concepts
        tp_a += int(ok)
        if not ok:
            fn_a += 1
            if hyp is not None and hyp.status == "CONFIRMED_ALIAS":
                fp_a += 1
    assert (2 * tp_a / max(1, 2 * tp_a + fp_a + fn_a)) >= 0.85

    # Novel cases splitting multi-element blocks resolve to NOVEL_CONCEPT without mutating lattice
    n_cases = [x for x in t12d["novel_cases"] if x["curriculum_idx"] == 0]
    tp_n = fn_n = 0
    for nc in n_cases:
        hyp = None
        for t in nc["turns"]:
            hyp = lex.observe_unknown_word_evidence(
                nc["word"],
                predicate_context=t["predicate"],
                pos_events=t["pos_events"],
                neg_events=t["neg_events"],
                mutate_lattice_on_novel=False,
            )
        if hyp is not None and hyp.status == "NOVEL_CONCEPT":
            tp_n += 1
        else:
            fn_n += 1
    assert (2 * tp_n / max(1, 2 * tp_n + fn_n)) >= 0.85
    assert lat.concept_order == init_order
