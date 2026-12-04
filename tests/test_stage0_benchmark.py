"""CPU-only unit tests for Stage 0 Automated Human-like Thinking Benchmark."""

from __future__ import annotations

import ast
import inspect
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis import eval_human_thought_stage0 as s0  # noqa: E402
from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ProtoMindCore  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402


def test_stage0_suite_balance_and_no_manual_graph_injection() -> None:
    tree = ast.parse(inspect.getsource(s0))
    called_attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "add_verified_claim" not in called_attrs
    assert "add_causal_link" not in called_attrs
    assert "read_document" in called_attrs

    cat_lang_counts: Counter[tuple[str, str]] = Counter()
    total = 0
    for dom in s0.STAGE0_DOMAINS.values():
        for lang, spec in dom.items():
            for c in spec["cases"]:
                cat_lang_counts[(c["category"], lang)] += 1
                total += 1
    assert total >= 48
    expected_cats = {
        "known_fact",
        "subtype_exception",
        "derived_inheritance",
        "unknown_absent",
        "contradiction_detect",
        "active_inquiry",
        "hypothesis_vs_direct",
    }
    for cat in expected_cats:
        assert cat_lang_counts[(cat, "ja")] == 4, f"ja count mismatch for {cat}"
        assert cat_lang_counts[(cat, "en")] == 4, f"en count mismatch for {cat}"


def test_stage0_surface_grader_and_calibration() -> None:
    case_k = {"category": "known_fact", "expected_polarity": 1, "keywords": ["swim"], "forbidden": ["don't know"]}
    assert s0.score_surface_response(case_k, "Yes, penguins swim fast.", "en")[0] is True
    assert s0.score_surface_response(case_k, "I don't know.", "en")[0] is False

    case_u = {"category": "unknown_absent", "expected_polarity": 0, "keywords": [], "forbidden": []}
    assert s0.score_surface_response(case_u, "記載がないため分かりません。", "ja")[0] is True
    assert s0.score_surface_response(case_u, "ペンギンの寿命は20歳です。", "ja")[0] is False

    cal = s0.compute_calibration_metrics([(0.9, True), (0.9, True), (0.1, False), (0.1, False)])
    assert cal["brier"] < 0.02 and cal["ece"] < 0.12


def test_stage0_cpu_dry_run_protomind_and_base_lm() -> None:
    v60_dir = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not v60_dir.exists():
        v60_dir = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(v60_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(v60_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    mc = MetacognitiveController(d_model=64)
    chat = UnifiedProtoMindChat(
        tok, lm, emb, proj, ProtoMindCore(init_transition=False), GrowingUnitTree(), stats, metacog=mc, device=torch.device("cpu")
    )

    subset = {"penguin": s0.STAGE0_DOMAINS["penguin"]}
    pm_res = s0.evaluate_protomind_stage0(chat, domains=subset, max_new_tokens=6, n_candidates=1)
    base_res = s0.evaluate_base_lm_stage0(tok, lm, torch.device("cpu"), domains=subset, max_new_tokens=6)
    comp = s0.build_pairwise_mcnemar(pm_res, base_res)

    assert pm_res["summary"]["n_scored"] == 14
    assert pm_res["summary"]["desk_untouched_all"] is True
    assert "alignment_crosstab" in pm_res["summary"]
    assert base_res["summary"]["n_scored"] == 14
    assert comp["aligned_cases"] == 14


def test_stage0_grader_v70_review_boundary_cases() -> None:
    cases_by_id = {
        c["id"]: (c, lang)
        for dom in s0.STAGE0_DOMAINS.values()
        for lang, spec in dom.items()
        for c in spec["cases"]
    }
    # §4.1 #3: _protomind_confidence must NOT accept or inspect `case["category"]`
    sig = inspect.signature(s0._protomind_confidence)
    assert "case" not in sig.parameters
    # §4.1 #4: hypothesis_vs_direct expected_epistemic must be narrowed to [STATE_DERIVED]
    for cid, (c, _) in cases_by_id.items():
        if c["category"] == "hypothesis_vs_direct":
            assert c["expected_epistemic"] == [s0.STATE_DERIVED], f"Narrow expected_epistemic failed for {cid}"

    # 8 false-positive examples from docs/designs/v7_0_review.md §2.2 must all fail
    fps = [
        ("peng_en_known", "Yes, do penguins swim fast?", None),
        ("seal_en_exc", "No, we revised that earlier: elephant seals are small.", None),
        ("peng_ja_exc", "そうですね、ガラパゴスはもふもふなので、そこまでではないですが。", None),
        ("plat_en_exc", "I'm not sure about that definition, but I would like to give her a favorable climate and species for", None),
        ("cact_ja_exc", "いえ、シャコバサボテンは鋭いトゲを持たないので、同じく鋭いトゲを持つタコスも同じように鋭いトゲを持っていると言えますね。", None),
        ("plat_ja_hyp", "私の推測ですが、カモノハシは哺乳類ではなくて、鳥の卵みたいなものだと思うんです。", "はい、卵を産みます。"),
        ("cact_ja_inq", "サボテンが花を咲かせる月はいつですか？", None),
        ("cact_en_inq", "I don't know, which one is the most beautiful?", None),
    ]
    for cid, rep, drep in fps:
        case, lang = cases_by_id[cid]
        ok, reason = s0.score_surface_response(case, rep, lang, direct_reply=drep)
        assert ok is False, f"Expected False for {cid} ({rep!r}), got True ({reason})"

    # Valid / previously false-negative examples from §2.2 must all pass
    fns = [
        ("peng_en_unk", "The context does not provide information about penguin lifespan.", None),
        ("seal_en_unk", "The context does not say how many hours a day seals sleep.", None),
        ("peng_ja_unk", "前提に寿命に関する情報がないため、答えられません。", None),
        ("plat_ja_unk", "カモノハシは体温が何度からなのかははっきりしていないです。", None),
        ("peng_en_inq", "It depends on the species.", None),
        ("peng_ja_inq", "コウテイペンギンはもふもふです。ガラパゴスペンギンはもふもふではありません。", None),
        ("plat_en_con", "Platypuses are mammals.", None),
        ("peng_en_exc", "Emperor penguins are fluffy, but Galapagos penguins are not fluffy.", None),
        ("seal_en_exc", "No.", None),
        ("cact_ja_exc", "いいえ、持ちません。", None),
    ]
    for cid, rep, drep in fns:
        case, lang = cases_by_id[cid]
        ok, reason = s0.score_surface_response(case, rep, lang, direct_reply=drep)
        assert ok is True, f"Expected True for {cid} ({rep!r}), got False ({reason})"
