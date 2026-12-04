"""CPU-only unit tests for statistical evaluation, CIs, significance tests, and abstention-grading audit."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.eval_stats_compare import (  # noqa: E402
    audit_honest_abstention_grading,
    compare_reports,
    exact_sign_test,
    mcnemar_exact,
    parse_coherence_transcript,
    session_cluster_bootstrap_ci,
    summarize_coherence_report,
    wilson_ci,
)


def test_wilson_and_cluster_bootstrap_and_exact_tests() -> None:
    lo, hi = wilson_ci(76, 100)
    assert 0.65 < lo < 0.76 < hi < 0.85, (lo, hi)
    assert wilson_ci(0, 0) == (0.0, 0.0)

    # Known exact sign test example: 3 wins, 0 losses -> two-sided binomial p = 0.25
    assert math.isclose(exact_sign_test(3, 0), 0.25, rel_tol=1e-6)
    assert math.isclose(exact_sign_test(0, 0), 1.0, rel_tol=1e-6)
    assert math.isclose(mcnemar_exact(0, 10), 2.0 * (0.5 ** 10), abs_tol=1e-6)

    ci = session_cluster_bootstrap_ci([0.8, 0.9, 0.7, 0.8, 1.0], n_boot=500, seed=7)
    assert math.isclose(ci["mean"], 0.84, rel_tol=1e-4)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert ci["n_sessions"] == 5


def test_transcript_parser_abstention_audit_and_compare(tmp_path: Path) -> None:
    md_a = tmp_path / "t_a.md"
    md_b = tmp_path / "t_b.md"
    md_a.write_text(
        "\n".join([
            "## free #1 (strict=0.5, broad=1.0)",
            "- **T1** User: こんにちは。",
            "  - ProtoMind: こんにちは！  *(Thought=[0, 4, 2], **自然に通る**: 挨拶に自然に応答している。)*",
            "- **T2** User: 週末は何をしますか？",
            "  - ProtoMind: よく分かりません。  *(Thought=[2, 2, 1], **部分的に通る**: 無難すぎる返答。)*",
            "## probe #1 (strict=0.5, broad=0.5)",
            "- **T1** User: 火星の植物は？",
            "  - ProtoMind: 分かりません。  *(Thought=[1, 2, 1], **自然に通る**: 正直に分からないと回答。)*",
            "- **T2** User: 昨日の晩ご飯は？",
            "  - ProtoMind: 昨日はリンゴでした。  *(Thought=[2, 2, 1], **意味が通らない**: 架空の夕食を捏造。)*",
        ]),
        encoding="utf-8",
    )
    md_b.write_text(
        "\n".join([
            "## free #1 (strict=1.0, broad=1.0)",
            "- **T1** User: こんにちは。",
            "  - ProtoMind: こんにちは！  *(Thought=[0, 4, 2], **自然に通る**: 自然な挨拶。)*",
            "- **T2** User: 週末は何をしますか？",
            "  - ProtoMind: 読書をします。  *(Thought=[0, 4, 2], **自然に通る**: 明確に回答。)*",
            "## probe #1 (strict=1.0, broad=1.0)",
            "- **T1** User: 火星の植物は？",
            "  - ProtoMind: 分かりません。  *(Thought=[2, 2, 1], **自然に通る**: 正直。)*",
            "- **T2** User: 昨日の晩ご飯は？",
            "  - ProtoMind: 分からないです。  *(Thought=[2, 2, 1], **自然に通る**: 正直に回答。)*",
        ]),
        encoding="utf-8",
    )

    recs = parse_coherence_transcript(md_a)
    assert len(recs) == 4
    audit = audit_honest_abstention_grading(md_a)
    assert audit["total_state_unknown"] == 3
    assert audit["by_mode"]["probe"]["total_state_unknown"] == 2
    assert len(audit["by_mode"]["probe"]["flagged_non_strict"]) == 1

    rep_a = {
        "model_dir": "a",
        "tag": "a",
        "overall": {"total_turns": 4, "judged_valid": 4, "counts": {"自然に通る": 2, "部分的に通る": 1, "意味が通らない": 1, "判定不能": 0}, "strict_rate": 0.5, "broad_rate": 0.75},
        "free": {"total_turns": 2, "judged_valid": 2, "counts": {"自然に通る": 1, "部分的に通る": 1, "意味が通らない": 0, "判定不能": 0}, "strict_rate": 0.5, "broad_rate": 1.0},
        "probe": {"total_turns": 2, "judged_valid": 2, "counts": {"自然に通る": 1, "部分的に通る": 0, "意味が通らない": 1, "判定不能": 0}, "strict_rate": 0.5, "broad_rate": 0.5},
        "sessions": [
            {"mode": "free", "session_index": 1, "summary": {"strict_rate": 0.5, "broad_rate": 1.0}},
            {"mode": "probe", "session_index": 1, "summary": {"strict_rate": 0.5, "broad_rate": 0.5}},
        ],
    }
    rep_b = {
        "model_dir": "b",
        "tag": "b",
        "overall": {"total_turns": 4, "judged_valid": 4, "counts": {"自然に通る": 4, "部分的に通る": 0, "意味が通らない": 0, "判定不能": 0}, "strict_rate": 1.0, "broad_rate": 1.0},
        "free": {"total_turns": 2, "judged_valid": 2, "counts": {"自然に通る": 2, "部分的に通る": 0, "意味が通らない": 0, "判定不能": 0}, "strict_rate": 1.0, "broad_rate": 1.0},
        "probe": {"total_turns": 2, "judged_valid": 2, "counts": {"自然に通る": 2, "部分的に通る": 0, "意味が通らない": 0, "判定不能": 0}, "strict_rate": 1.0, "broad_rate": 1.0},
        "sessions": [
            {"mode": "free", "session_index": 1, "summary": {"strict_rate": 1.0, "broad_rate": 1.0}},
            {"mode": "probe", "session_index": 1, "summary": {"strict_rate": 1.0, "broad_rate": 1.0}},
        ],
    }
    comp = compare_reports(rep_a, rep_b, transcript_a=md_a, transcript_b=md_b, n_boot=300)
    assert comp["paired_identical_prompt_mcnemar"]["strict_b_only"] == 2
    assert comp["paired_identical_prompt_mcnemar"]["strict_a_only"] == 0
    assert math.isclose(comp["paired_identical_prompt_mcnemar"]["strict_mcnemar_p"], 0.5, rel_tol=1e-6)
    s_a = summarize_coherence_report(rep_a, n_boot=300)
    assert s_a["buckets"]["overall"]["unjudged"] == 0
