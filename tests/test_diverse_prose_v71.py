"""CPU-only unit tests for Diverse-Syntax Prose Evaluation (v7.1, Review §4.4)."""

from __future__ import annotations

import ast
import inspect
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import eval_diverse_prose_v71 as dp  # noqa: E402
from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ProtoMindCore  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402
from scripts.train_neural_extractor import DEV_DOMAINS, HOLDOUT_FORBIDDEN, TRAIN_DOMAINS  # noqa: E402


def test_diverse_prose_suite_balance_holdout_and_no_manual_injection() -> None:
    tree = ast.parse(inspect.getsource(dp))
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "add_verified_claim" not in attrs
    assert "add_causal_link" not in attrs
    assert "read_document" in attrs

    assert len(dp.DIVERSE_PROSE_CASES) == 24
    langs = Counter(c["lang"] for c in dp.DIVERSE_PROSE_CASES)
    styles = Counter(c["style"] for c in dp.DIVERSE_PROSE_CASES)
    assert langs["ja"] == 12 and langs["en"] == 12
    assert len(styles) == 3 and all(v == 8 for v in styles.values())

    train_entities = {
        str(d[k]).lower()
        for dom_list in (TRAIN_DOMAINS, DEV_DOMAINS)
        for d in dom_list
        for k in ("ja_sub", "ja_sub2", "en_sub", "en_sub2")
    }
    for c in dp.DIVERSE_PROSE_CASES:
        blob = (" ".join(c["prose"]) + " " + c["prompt"]).lower()
        for fw in HOLDOUT_FORBIDDEN:
            assert fw not in blob, f"Stage 0 holdout entity {fw!r} leaked into {c['id']}"
        for ent in train_entities:
            if len(ent) >= 2:
                assert ent not in blob, f"Stage 1 train entity {ent!r} leaked into {c['id']}"


def test_diverse_prose_cpu_dry_run() -> None:
    d = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not d.exists():
        d = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(d / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    chat = UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats,
        metacog=mc, device=torch.device("cpu"),
    )

    rep = dp.evaluate_diverse_prose(chat, cases=dp.DIVERSE_PROSE_CASES[:6], max_new_tokens=6, n_candidates=1)
    assert rep["summary"]["n_scored"] == 6
    assert rep["summary"]["desk_untouched_all"] is True
    assert "alignment_crosstab" in rep["summary"]
    assert "grader_sha256" in rep
