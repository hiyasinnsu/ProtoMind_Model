"""CPU-only unit tests verifying the prose-only E2E reading-to-reasoning benchmark."""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import eval_e2e_reading_reasoning as e2e_mod  # noqa: E402
from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ProtoMindCore  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402


def _build_tiny_cpu_chat() -> UnifiedProtoMindChat:
    v60_dir = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not v60_dir.exists():
        v60_dir = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(v60_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(v60_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    return UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats, metacog=mc, device=torch.device("cpu")
    )


def test_e2e_benchmark_uses_no_manual_graph_injection() -> None:
    tree = ast.parse(inspect.getsource(e2e_mod))
    called_attrs = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
    }
    assert "add_verified_claim" not in called_attrs
    assert "add_causal_link" not in called_attrs
    assert "read_document" in called_attrs


def test_e2e_reading_benchmark_cpu_dry_run() -> None:
    chat = _build_tiny_cpu_chat()
    rep = e2e_mod.evaluate_e2e_reading_on_agent(
        chat, max_new_tokens_direct=8, max_new_tokens_why=8, n_candidates=1
    )
    assert rep["manual_graph_injection_used"] is False
    assert rep["summary"]["total_cases"] == 4
    assert rep["summary"]["desk_untouched_all"] is True
    for dom in ("penguin", "seal"):
        for lang in ("ja", "en"):
            entry = rep["domains"][dom][lang]
            assert entry["extraction_metrics"]["n_is_a_links"] >= 1, f"[{dom}/{lang}] {entry}"
            assert entry["extraction_metrics"]["desk_untouched_after_reading"] is True
