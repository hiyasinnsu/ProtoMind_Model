"""Statistical evaluation, confidence intervals, significance tests, and abstention-grading audit tools.

Pure-CPU, zero-model-dependency utilities for measuring ProtoMind evaluation uncertainty rigorously:
- Wilson score 95% confidence interval for turn-level proportions.
- Session-clustered bootstrap 95% CI (respecting intra-session correlation across 10-turn sessions).
- Exact two-sided binomial sign test and exact McNemar test for paired comparisons.
- Bootstrap difference CI + permutation test for comparing two independent runs.
- Transcript audit inspecting how DeepSeek graded `STATE_UNKNOWN` (epistemic_state == 2) turns.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_SESSION_RE = re.compile(r"^##\s+(free|probe)\s+#(\d+)\s+\(strict=([0-9.]+),\s*broad=([0-9.]+)\)\s*$")
_USER_RE = re.compile(r"^-\s+\*\*T(\d+)\*\*\s+User:\s*(.+?)\s*$")
_MODEL_RE = re.compile(
    r"^\s*-\s+ProtoMind:\s*(.*?)\s*\*\(Thought=\[(\d+),\s*(\d+),\s*(\d+)\],\s*\*\*(.+?)\*\*:\s*(.*?)\)\*\s*$"
)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return `(ci_low, ci_high)` Wilson score confidence interval for `k` successes in `n` trials."""
    if n <= 0:
        return (0.0, 0.0)
    k_c = max(0, min(n, int(k)))
    p = k_c / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _binom_pmf(i: int, n: int, p: float = 0.5) -> float:
    return math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))


def exact_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test p-value (`H0: p = 0.5`, ties excluded)."""
    w = max(0, int(wins))
    l = max(0, int(losses))
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p_tail = sum(_binom_pmf(i, n, 0.5) for i in range(0, k + 1))
    return round(min(1.0, 2.0 * p_tail), 6)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test on discordant paired counts `b` (A only) and `c` (B only)."""
    return exact_sign_test(b, c)


def session_cluster_bootstrap_ci(
    session_rates: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-bootstrap 95% CI across session-level rates."""
    if not session_rates:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "half_width": 0.0, "n_sessions": 0}
    m = len(session_rates)
    mean_v = sum(session_rates) / float(m)
    if m == 1:
        return {
            "mean": round(mean_v, 4),
            "ci_low": round(mean_v, 4),
            "ci_high": round(mean_v, 4),
            "half_width": 0.0,
            "n_sessions": 1,
        }
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(max(100, int(n_boot))):
        samp = [session_rates[rng.randrange(m)] for _ in range(m)]
        boots.append(sum(samp) / float(m))
    boots.sort()
    lo = boots[max(0, int(0.025 * len(boots)))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "mean": round(mean_v, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "half_width": round(0.5 * (hi - lo), 4),
        "n_sessions": m,
    }


def _bootstrap_diff_ci(
    rates_a: list[float],
    rates_b: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if not rates_a or not rates_b:
        return {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_perm_two_sided": 1.0}
    rng = random.Random(seed)
    na, nb = len(rates_a), len(rates_b)
    obs = (sum(rates_b) / nb) - (sum(rates_a) / na)
    diffs: list[float] = []
    for _ in range(max(100, int(n_boot))):
        ma = sum(rates_a[rng.randrange(na)] for _ in range(na)) / na
        mb = sum(rates_b[rng.randrange(nb)] for _ in range(nb)) / nb
        diffs.append(mb - ma)
    diffs.sort()
    lo = diffs[max(0, int(0.025 * len(diffs)))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]

    combined = list(rates_a) + list(rates_b)
    extreme = 0
    for _ in range(max(200, int(n_boot))):
        rng.shuffle(combined)
        pd_val = (sum(combined[na:]) / nb) - (sum(combined[:na]) / na)
        if abs(pd_val) >= abs(obs) - 1e-12:
            extreme += 1
    p_perm = (extreme + 1) / float(max(200, int(n_boot)) + 1)
    return {
        "diff_mean": round(obs, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "p_perm_two_sided": round(p_perm, 6),
    }


def summarize_coherence_report(report: dict[str, Any], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Compute Wilson CIs and session-clustered bootstrap CIs for a DeepSeek coherence report."""
    out: dict[str, Any] = {
        "model_dir": report.get("model_dir"),
        "tag": report.get("tag"),
        "buckets": {},
    }
    sessions = report.get("sessions", [])
    for b_name, modes in (("overall", {"free", "probe"}), ("free", {"free"}), ("probe", {"probe"})):
        b_data = report.get(b_name, {})
        counts = b_data.get("counts", {})
        n_valid = int(b_data.get("judged_valid", b_data.get("total_turns", 0)) or 0)
        n_strict = int(counts.get("自然に通る", 0))
        n_broad = n_strict + int(counts.get("部分的に通る", 0))
        sess_strict = [float(s["summary"]["strict_rate"]) for s in sessions if s.get("mode") in modes]
        sess_broad = [float(s["summary"]["broad_rate"]) for s in sessions if s.get("mode") in modes]
        out["buckets"][b_name] = {
            "n_valid": n_valid,
            "strict_rate": b_data.get("strict_rate"),
            "strict_wilson_95ci": list(wilson_ci(n_strict, n_valid)),
            "strict_session_cluster_95ci": session_cluster_bootstrap_ci(sess_strict, n_boot=n_boot, seed=seed),
            "broad_rate": b_data.get("broad_rate"),
            "broad_wilson_95ci": list(wilson_ci(n_broad, n_valid)),
            "broad_session_cluster_95ci": session_cluster_bootstrap_ci(sess_broad, n_boot=n_boot, seed=seed),
            "unjudged": int(counts.get("判定不能", 0)),
        }
    return out


def parse_coherence_transcript(md_path: Path) -> list[dict[str, Any]]:
    """Parse structured turn records from a `coherence_*_transcripts.md` file."""
    records: list[dict[str, Any]] = []
    cur_mode = ""
    cur_sess = 0
    pending_turn: int | None = None
    pending_user = ""
    for line in md_path.read_text(encoding="utf-8").splitlines():
        ms = _SESSION_RE.match(line.strip())
        if ms:
            cur_mode = ms.group(1)
            cur_sess = int(ms.group(2))
            pending_turn = None
            pending_user = ""
            continue
        mu = _USER_RE.match(line.strip())
        if mu:
            pending_turn = int(mu.group(1))
            pending_user = mu.group(2)
            continue
        mm = _MODEL_RE.match(line)
        if mm and pending_turn is not None:
            reply_txt = mm.group(1).strip()
            act = int(mm.group(2))
            ep_state = int(mm.group(3))
            pol_idx = int(mm.group(4))
            verdict = mm.group(5).strip()
            reason = mm.group(6).strip()
            records.append({
                "mode": cur_mode,
                "session": cur_sess,
                "turn": pending_turn,
                "user": pending_user,
                "reply": reply_txt,
                "thought": [act, ep_state, pol_idx],
                "speech_act": act,
                "epistemic_state": ep_state,
                "polarity_index": pol_idx,
                "verdict": verdict,
                "reason": reason,
            })
            pending_turn = None
    return records


def audit_honest_abstention_grading(md_path: Path) -> dict[str, Any]:
    """Audit how DeepSeek graded `STATE_UNKNOWN` turns (separating `probe` vs `free`)."""
    turns = parse_coherence_transcript(md_path)
    unk_turns = [t for t in turns if t["epistemic_state"] == 2]
    by_mode: dict[str, Any] = {}
    for m in ("probe", "free"):
        sub = [t for t in unk_turns if t["mode"] == m]
        vc = dict(Counter(t["verdict"] for t in sub))
        flagged = [
            {
                "session": t["session"],
                "turn": t["turn"],
                "user": t["user"],
                "reply": t["reply"],
                "verdict": t["verdict"],
                "reason": t["reason"],
            }
            for t in sub
            if t["verdict"] in ("意味が通らない", "部分的に通る")
        ]
        by_mode[m] = {
            "total_state_unknown": len(sub),
            "verdict_counts": vc,
            "strict_rate_on_unknown": round(vc.get("自然に通る", 0) / float(max(1, len(sub))), 4) if sub else None,
            "flagged_non_strict": flagged,
        }
    return {
        "transcript": str(md_path),
        "total_turns_parsed": len(turns),
        "total_state_unknown": len(unk_turns),
        "by_mode": by_mode,
    }


def compare_reports(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    *,
    transcript_a: Path | None = None,
    transcript_b: Path | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two coherence runs with uncertainty intervals and significance tests."""
    sum_a = summarize_coherence_report(report_a, n_boot=n_boot, seed=seed)
    sum_b = summarize_coherence_report(report_b, n_boot=n_boot, seed=seed)
    sess_a = report_a.get("sessions", [])
    sess_b = report_b.get("sessions", [])

    diffs: dict[str, Any] = {}
    for b_name, modes in (("overall", {"free", "probe"}), ("free", {"free"}), ("probe", {"probe"})):
        sa_s = [float(s["summary"]["strict_rate"]) for s in sess_a if s.get("mode") in modes]
        sb_s = [float(s["summary"]["strict_rate"]) for s in sess_b if s.get("mode") in modes]
        sa_b = [float(s["summary"]["broad_rate"]) for s in sess_a if s.get("mode") in modes]
        sb_b = [float(s["summary"]["broad_rate"]) for s in sess_b if s.get("mode") in modes]
        diffs[b_name] = {
            "strict": _bootstrap_diff_ci(sa_s, sb_s, n_boot=n_boot, seed=seed),
            "broad": _bootstrap_diff_ci(sa_b, sb_b, n_boot=n_boot, seed=seed),
        }

    paired_turn_mcnemar: dict[str, Any] | None = None
    if transcript_a is not None and transcript_b is not None and transcript_a.exists() and transcript_b.exists():
        ta = {(r["mode"], r["session"], r["turn"]): r for r in parse_coherence_transcript(transcript_a)}
        tb = {(r["mode"], r["session"], r["turn"]): r for r in parse_coherence_transcript(transcript_b)}
        shared_keys = [k for k in ta if k in tb and ta[k]["user"] == tb[k]["user"]]
        if shared_keys:
            b_strict = sum(1 for k in shared_keys if ta[k]["verdict"] == "自然に通る" and tb[k]["verdict"] != "自然に通る")
            c_strict = sum(1 for k in shared_keys if ta[k]["verdict"] != "自然に通る" and tb[k]["verdict"] == "自然に通る")
            b_broad = sum(
                1
                for k in shared_keys
                if ta[k]["verdict"] in ("自然に通る", "部分的に通る")
                and tb[k]["verdict"] not in ("自然に通る", "部分的に通る")
            )
            c_broad = sum(
                1
                for k in shared_keys
                if ta[k]["verdict"] not in ("自然に通る", "部分的に通る")
                and tb[k]["verdict"] in ("自然に通る", "部分的に通る")
            )
            paired_turn_mcnemar = {
                "aligned_identical_prompt_turns": len(shared_keys),
                "strict_a_only": b_strict,
                "strict_b_only": c_strict,
                "strict_mcnemar_p": mcnemar_exact(b_strict, c_strict),
                "broad_a_only": b_broad,
                "broad_b_only": c_broad,
                "broad_mcnemar_p": mcnemar_exact(b_broad, c_broad),
            }

    return {
        "a": sum_a,
        "b": sum_b,
        "independent_session_diff": diffs,
        "paired_identical_prompt_mcnemar": paired_turn_mcnemar,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Statistical summary and comparison for ProtoMind coherence evaluations.")
    ap.add_argument("--report-a", required=True)
    ap.add_argument("--report-b", default="")
    ap.add_argument("--transcript-a", default="")
    ap.add_argument("--transcript-b", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rep_a = json.loads(Path(args.report_a).read_text(encoding="utf-8"))
    if args.report_b:
        rep_b = json.loads(Path(args.report_b).read_text(encoding="utf-8"))
        ta = Path(args.transcript_a) if args.transcript_a else None
        tb = Path(args.transcript_b) if args.transcript_b else None
        result: dict[str, Any] = compare_reports(rep_a, rep_b, transcript_a=ta, transcript_b=tb, n_boot=args.n_boot, seed=args.seed)
    else:
        result = {"a": summarize_coherence_report(rep_a, n_boot=args.n_boot, seed=args.seed)}

    if args.transcript_a and Path(args.transcript_a).exists():
        result["abstention_audit_a"] = audit_honest_abstention_grading(Path(args.transcript_a))
    if args.transcript_b and Path(args.transcript_b).exists():
        result["abstention_audit_b"] = audit_honest_abstention_grading(Path(args.transcript_b))

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
