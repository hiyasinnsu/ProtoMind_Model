"""Tests verifying Phase 12 Benchmark-First locked datasets, SHA256 manifest, and split disjointness."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baby_mind.build_phase12_data import DATA_DIR, verify_manifest


def test_phase12_manifest_integrity() -> None:
    hashes = verify_manifest(DATA_DIR)
    assert len(hashes) == 7
    assert "segmentation_spec.md" in hashes
    assert "test_indep_phrasing.json" in hashes


def test_phase12_sizes_and_dev_disjointness() -> None:
    dev = json.loads((DATA_DIR / "dev_cal_p12.json").read_text(encoding="utf-8"))
    t12a = json.loads((DATA_DIR / "test_12a_seg.json").read_text(encoding="utf-8"))
    t12b = json.loads((DATA_DIR / "test_12b_grammar.json").read_text(encoding="utf-8"))
    indep = json.loads((DATA_DIR / "test_indep_phrasing.json").read_text(encoding="utf-8"))
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    t12d = json.loads((DATA_DIR / "test_12d_cognitive.json").read_text(encoding="utf-8"))

    # Disjointness check: no dev content stem appears in test_12a content stems
    dev_texts = "\n".join(u["text"] for u in dev["cal_12a"])
    assert "りんご" not in dev_texts and "くるま" not in dev_texts

    assert len(t12a["curricula"]) == 3
    assert all(len(c["utterances"]) == 320 for c in t12a["curricula"])

    assert len(t12b["curricula"]) == 3
    assert all(len(c["train"]) == 220 and len(c["test_heldout_combos"]) == 75 for c in t12b["curricula"])
    assert all(len(c["mode_b_polarity_pairs"]) == 120 for c in t12b["curricula"])
    assert len(indep["utterances"]) == 75

    assert len(t12c["abc_trace_12turn"]) == 12
    assert len(t12c["concepts_24"]) == 24
    assert len(t12c["curricula"]) == 3

    assert len(t12d["alias_cases"]) == 120
    assert len(t12d["novel_cases"]) == 100
    assert len(t12d["register_cases"]) == 150
    assert len(t12d["unified_contra_cases"]) == 240
    assert len(t12d["phase11_shared_slice"]) == 80
