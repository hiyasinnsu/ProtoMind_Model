"""Tests verifying Task 11-1 Benchmark-First datasets, SHA256 manifest, sample sizes, and split disjointness."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concept_mind.build_phase11_data import DATA_DIR, verify_manifest
from concept_mind.ontology_ref import (
    DEV_NOVEL_WORDS,
    HELDOUT_UNSEEN_CONCEPTS,
    SEED_CONCEPT_BY_ID,
    SEED_CONCEPT_SPECS,
    TEST_11C_NOVEL_WORDS,
    TEST_11D_NOVEL_WORDS,
)


def test_phase11_manifest_sha256_integrity() -> None:
    hashes = verify_manifest(DATA_DIR)
    assert len(hashes) == 6


def test_phase11_benchmark_sizes_and_disjointness() -> None:
    assert len(SEED_CONCEPT_SPECS) == 73
    held_ids = {c["id"] for c in HELDOUT_UNSEEN_CONCEPTS}
    assert held_ids.isdisjoint(SEED_CONCEPT_BY_ID.keys())

    assert set(DEV_NOVEL_WORDS).isdisjoint(TEST_11C_NOVEL_WORDS)
    assert set(DEV_NOVEL_WORDS).isdisjoint(TEST_11D_NOVEL_WORDS)
    assert set(TEST_11C_NOVEL_WORDS).isdisjoint(TEST_11D_NOVEL_WORDS)

    d11a = json.loads((DATA_DIR / "test_11a.json").read_text(encoding="utf-8"))
    assert len(d11a["pairs"]) == 300
    assert sum(p["is_similar"] for p in d11a["pairs"]) == 150
    assert len(d11a["unseen_assign"]) == 120
    assert sum(u["is_noisy"] for u in d11a["unseen_assign"]) == 60

    d11b = json.loads((DATA_DIR / "test_11b.json").read_text(encoding="utf-8"))
    assert len(d11b["alias_convergence"]) == 200
    assert len(d11b["contradictions"]) == 300
    assert sum(c["gt_is_contra"] for c in d11b["contradictions"]) == 150
    assert len(d11b["surface_selection"]) == 200

    d11c = json.loads((DATA_DIR / "test_11c.json").read_text(encoding="utf-8"))
    assert len(d11c["masked_context"]) == 200
    assert len(d11c["novel_acquisition"]) == 120
    assert sum(n["gt_outcome"] == "CONFIRMED_ALIAS" for n in d11c["novel_acquisition"]) == 72
    assert sum(n["gt_outcome"] == "NOVEL_CONCEPT" for n in d11c["novel_acquisition"]) == 48

    d11ear = json.loads((DATA_DIR / "test_11d_ear.json").read_text(encoding="utf-8"))
    assert len(d11ear["utterances"]) == 120

    d11d = json.loads((DATA_DIR / "test_11d.json").read_text(encoding="utf-8"))
    assert len(d11d["scenarios"]) == 300
    assert all(len(s["variants"]) == 3 for s in d11d["scenarios"])
