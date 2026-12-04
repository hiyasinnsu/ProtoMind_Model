"""CPU-only unit tests for Stage 2 Intrinsic Self-Directed Thought Development."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.intrinsic_learner import (  # noqa: E402
    masked_reason_likelihood_reward,
    run_step_and_innate_ablation,
)
from models.protomind_core import ProtoMindCore, STATE_DERIVED, ThoughtBox  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402
from scripts.train_intrinsic_development import (  # noqa: E402
    INTRINSIC_DEV_SCENARIOS,
    INTRINSIC_TRAIN_SCENARIOS,
    _verify_no_holdout,
)


def _build_cpu_agent() -> UnifiedProtoMindChat:
    d = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not d.exists():
        d = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(d / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(d / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64, calibrated_init=True)
    return UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats, device=torch.device("cpu"), metacog=mc
    )


def test_intrinsic_scenarios_zero_holdout_leakage() -> None:
    _verify_no_holdout(INTRINSIC_TRAIN_SCENARIOS + INTRINSIC_DEV_SCENARIOS)


def test_masked_reason_reward_and_step_ablation_cpu() -> None:
    agent = _build_cpu_agent()
    tb = ThoughtBox(
        speech_act=2,
        epistemic_state=STATE_DERIVED,
        meta_class=0,
        provenance_trace=(0.35, 0.0, 1.0, 0.5),
        tension_trace=(0.0, 0.2, 0.0, 0.0),
    )
    rm = masked_reason_likelihood_reward(
        agent,
        "Whales live in cold oceans.",
        "Why cannot whales walk on land?",
        "Because thick blubber makes bodies heavy.",
        tb,
    )
    assert all(torch.isfinite(torch.tensor(float(v))) for v in rm.values())

    abl = run_step_and_innate_ablation(agent, INTRINSIC_TRAIN_SCENARIOS[:2], step_counts=(1, 2, 4, 6))
    for mode in ("innate_only", "learned_policy"):
        for k in (1, 2, 4, 6):
            row = abl[mode][f"K={k}"]
            assert 0.0 <= row["closure_rate"] <= 1.0
            assert row["n_scenarios"] == 2
