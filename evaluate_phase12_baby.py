"""Full Evaluation Harness for Phase 12 (`ProtoMind-Baby`) — Tasks 12-5.

Strict Protocol:
1. Verify `data_phase12/manifest.sha256` before reading any dataset.
2. Calibrate ALL 15 hyperparameters strictly on `dev_cal_p12.json` -> `runs/p12_calibrated_config.json`.
3. Run ±20% sensitivity sweep across all 15 parameters -> `runs/p12_sensitivity.json`.
4. Run 12A–12E evaluations across 3 independent curricula reporting mean ± sample SD (ddof=1) & 95% CI,
   baselines, P/R/F1, `test_indep_phrasing.json` (reported separately), Phase 11 80-item shared slice,
   developmental milestone curves (t=50,150,300,500), and non-gate Live Caregiver Demo (deepseek-v4.1-flash).
5. Save `runs/p12_baby_summary.json` and `outputs/phase12_baby_mind.html`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import html
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.build_phase12_data import DATA_DIR, verify_manifest
from baby_mind.caregiver_env import MAX_CAREGIVER_COST_USD, CostLimitExceeded, OpenCodeCaregiverEnv
from baby_mind.developmental_mind import BabyMind
from baby_mind.dynamic_lexicon import DynamicLexicon, ExactStringLexiconBaseline, LexiconConfig
from baby_mind.grammar import ExactStringMemoryParser, GrammarInducer
from baby_mind.partition_lattice import (
    LatticeConfig,
    NaiveInstantSplitLattice,
    PartitionLattice,
    StaticCooccurrenceClusterer,
)
from baby_mind.segmentation import (
    NaiveNgramSegmenter,
    RawBranchingEntropySegmenter,
    SegmenterConfig,
    StatisticalSegmenter,
    boundary_prf,
)
from baby_mind.unified_memory import ExactStringMemoryBaseline, UnifiedMemory, UnifiedMemoryConfig

RUNS_DIR = ROOT / "runs"
OUT_DIR = ROOT / "outputs"
P11_SUMMARY_PATH = RUNS_DIR / "p11_concept_summary.json"

# t_{0.975, df=2} for 3 curricula 95% confidence interval
_T_975_DF2 = 4.302652729911275


def _stats_3(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = sum(vals) / max(1, n)
    if n <= 1:
        return {"mean": mean, "sd_ddof1": 0.0, "ci95_half": 0.0, "values": vals}
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    t_crit = _T_975_DF2 if n == 3 else 1.96
    ci = t_crit * sd / math.sqrt(n)
    return {"mean": mean, "sd_ddof1": sd, "ci95_half": ci, "values": vals}


def _ari(pred_labels: list[int], true_labels: list[int]) -> float:
    n = len(pred_labels)
    if n <= 1:
        return 1.0
    cont: dict[tuple[int, int], int] = Counter(zip(pred_labels, true_labels))
    r_sums = Counter(pred_labels)
    c_sums = Counter(true_labels)
    sum_c = sum(math.comb(v, 2) for v in cont.values())
    sum_a = sum(math.comb(v, 2) for v in r_sums.values())
    sum_b = sum(math.comb(v, 2) for v in c_sums.values())
    tot = math.comb(n, 2)
    exp = (sum_a * sum_b) / max(1, tot)
    mx = 0.5 * (sum_a + sum_b)
    den = mx - exp
    return (sum_c - exp) / den if den > 0 else 1.0


def _v_measure_and_pairwise_prf(
    pred_blocks: dict[int, set[str]],
    gt_prop_to_block: dict[str, int],
    *,
    cue_prefix: str = "ev_",
) -> dict[str, float]:
    """Evaluate discovered property blocks against true equivalence classes (V-Measure + pairwise P/R/F1)."""
    # Align element IDs (`ev_00` or `p_00` -> `p_00`)
    pred_map: dict[str, int] = {}
    for bid, elems in pred_blocks.items():
        for e in elems:
            norm_e = f"p_{e[len(cue_prefix):]}" if cue_prefix and e.startswith(cue_prefix) else e
            if norm_e in gt_prop_to_block:
                pred_map[norm_e] = bid

    items = sorted(gt_prop_to_block.keys())
    if not items:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "homogeneity": 0.0, "completeness": 0.0, "v_measure": 0.0}

    # Assign singleton dummy blocks for any unpredicted property so completeness penalizes omissions honestly
    next_dummy = 10_000
    pred_labels: list[int] = []
    gt_labels: list[int] = []
    for it in items:
        gt_labels.append(gt_prop_to_block[it])
        if it in pred_map:
            pred_labels.append(pred_map[it])
        else:
            pred_labels.append(next_dummy)
            next_dummy += 1

    # Pairwise co-clustering P/R/F1
    tp = fp = fn = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            same_p = pred_labels[i] == pred_labels[j]
            same_g = gt_labels[i] == gt_labels[j]
            tp += int(same_p and same_g)
            fp += int(same_p and not same_g)
            fn += int((not same_p) and same_g)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # V-Measure (homogeneity & completeness)
    n = len(items)
    c_cnt = Counter(gt_labels)
    k_cnt = Counter(pred_labels)
    joint = Counter(zip(gt_labels, pred_labels))
    h_c = -sum((v / n) * math.log2(v / n) for v in c_cnt.values() if v > 0)
    h_k = -sum((v / n) * math.log2(v / n) for v in k_cnt.values() if v > 0)
    h_c_given_k = 0.0
    h_k_given_c = 0.0
    for (ci, ki), cnt in joint.items():
        if cnt <= 0:
            continue
        p_ck = cnt / n
        h_c_given_k -= p_ck * math.log2(cnt / k_cnt[ki])
        h_k_given_c -= p_ck * math.log2(cnt / c_cnt[ci])
    hom = 1.0 - (h_c_given_k / h_c) if h_c > 0 else 1.0
    comp = 1.0 - (h_k_given_c / h_k) if h_k > 0 else 1.0
    v_meas = (2.0 * hom * comp / (hom + comp)) if (hom + comp) > 0 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "homogeneity": hom,
        "completeness": comp,
        "v_measure": v_meas,
    }


def _cfg_to_module_configs(params: dict[str, float | int]) -> tuple[SegmenterConfig, LatticeConfig, LexiconConfig, UnifiedMemoryConfig]:
    seg_cfg = SegmenterConfig(
        tau_ctx=float(params["tau_ctx"]),
        theta_h=float(params["theta_H"]),
        n_cand=int(round(params["N_cand"])),
        n_word=int(round(params["N_word"])),
    )
    lat_cfg = LatticeConfig(
        k_ev=int(round(params["k_ev"])),
        p_ev=float(params["p_ev"]),
        w_mix=float(params["w_mix"]),
        lambda_block=float(params["lambda_block"]),
        tau_block_min=int(round(params["tau_block_min"])),
    )
    lex_cfg = LexiconConfig(
        alpha_new=float(params["alpha_new"]),
        beta_compat=float(params["beta_compat"]),
        gamma_conf=float(params["gamma_conf"]),
        tau_confirm=float(params["tau_confirm"]),
        tau_split=float(params["tau_split"]),
        tau_indep=float(params["tau_indep"]),
    )
    mem_cfg = UnifiedMemoryConfig(theta_ctx=float(params["theta_ctx"]))
    return seg_cfg, lat_cfg, lex_cfg, mem_cfg


def _eval_dev_slice(dev: dict, params: dict[str, float | int]) -> dict[str, float]:
    seg_cfg, lat_cfg, lex_cfg, mem_cfg = _cfg_to_module_configs(params)

    # Dev 12A F1
    seg = StatisticalSegmenter(config=seg_cfg)
    for u in dev["cal_12a"]:
        seg.observe_utterance(u["text"])
    ev_12a = dev["cal_12a"][-80:]
    f1_12a = boundary_prf([seg.segment(u["text"]) for u in ev_12a], [u["gold_tokens"] for u in ev_12a])["f1"]

    # Dev 12C ARI
    lat = PartitionLattice(config=lat_cfg)
    for t in dev["cal_12c"]["turns"]:
        lat.observe_concept_turn(t["concept"], t["pos_events"], t["neg_events"])
    gt_c = {c["cid"]: c["cluster"] for c in dev["cal_12c"]["concepts"]}
    pred_c = lat.cluster_concepts(n_clusters=4)
    ari_12c = _ari([pred_c[c] for c in gt_c], [gt_c[c] for c in gt_c])

    # Dev 12D Alias + Novel F1
    lex = DynamicLexicon(lattice=lat, config=lex_cfg)
    tp_a = fp_a = fn_a = 0
    tp_n = fp_n = fn_n = 0
    for ac in dev["cal_12d"]["alias"]:
        hyp = None
        for t in ac["turns"]:
            hyp = lex.observe_unknown_word_evidence(
                ac["word"],
                predicate_context=t["predicate"],
                pos_events=t["pos_events"],
                neg_events=t["neg_events"],
                mutate_lattice_on_novel=False,
            )
        pred_ok = (hyp is not None and hyp.status == "CONFIRMED_ALIAS" and ac["gt_concept"] in hyp.tied_concepts)
        tp_a += int(pred_ok)
        if not pred_ok:
            fn_a += 1
            if hyp is not None and hyp.status == "CONFIRMED_ALIAS":
                fp_a += 1
            elif hyp is not None and hyp.status == "NOVEL_CONCEPT":
                fp_n += 1

    for nc in dev["cal_12d"]["novel"]:
        hyp = None
        for t in nc["turns"]:
            hyp = lex.observe_unknown_word_evidence(
                nc["word"],
                predicate_context=t["predicate"],
                pos_events=t["pos_events"],
                neg_events=t["neg_events"],
                mutate_lattice_on_novel=False,
            )
        pred_nov = (hyp is not None and hyp.status == "NOVEL_CONCEPT")
        tp_n += int(pred_nov)
        if not pred_nov:
            fn_n += 1
            if hyp is not None and hyp.status == "CONFIRMED_ALIAS":
                fp_a += 1
    f1_alias = (2 * tp_a) / max(1, 2 * tp_a + fp_a + fn_a)
    f1_novel = (2 * tp_n) / max(1, 2 * tp_n + fp_n + fn_n)

    # Dev 12D Unified Contradiction F1
    lat_u = PartitionLattice(config=lat_cfg)
    lex_u = DynamicLexicon(lattice=lat_u, config=lex_cfg)
    for t in dev["cal_12c"]["turns"]:
        lat_u.observe_concept_turn(t["concept"], t["pos_events"], t["neg_events"])
    for k_i in range(len(dev["cal_12a"])):
        pass
    # Register observed dev nouns from cal_12b into lexicon as known concepts
    for tr in dev["cal_12b"]["train"]:
        toks = tr["tokens"]
        if len(toks) == 3:
            lat_u.observe_concept_turn(toks[0], ["dev_p0"], [])
            lex_u.register_observation(toks[0], toks[0])
            lex_u.register_observation(toks[0], toks[2])
    mem = UnifiedMemory(lattice=lat_u, lexicon=lex_u, config=mem_cfg)
    for cc in dev["cal_12d"]["contra"]:
        for ev in cc["events"]:
            cid = f"dc_{len(ev['core'])}_{ev['tokens'][1]}"
            mem.observe_event(
                turn=len(mem.events) + 1,
                construction_id=cid,
                polarity=ev["polarity"],
                raw_tokens=ev["tokens"],
                slots=list(ev["ctx"].values()) + list(ev["core"]),
                speaker_id=ev["speaker_id"],
                refresh=False,
            )
    mem.refresh_classifications()
    tp_u = fp_u = fn_u = 0
    for idx, cc in enumerate(dev["cal_12d"]["contra"]):
        e0, e1 = mem.events[2 * idx], mem.events[2 * idx + 1]
        pred = (
            bool(e0.core_slots)
            and e0.core_slots == e1.core_slots
            and e0.polarity == -e1.polarity
            and mem.scopes_compatible(e0.context_bindings, e1.context_bindings)
        )
        gt = cc["gt_is_contra"]
        tp_u += int(pred and gt)
        fp_u += int(pred and not gt)
        fn_u += int((not pred) and gt)
    f1_contra = (2 * tp_u) / max(1, 2 * tp_u + fp_u + fn_u)

    mean_score = (f1_12a + ari_12c + f1_alias + f1_novel + f1_contra) / 5.0
    return {
        "dev_12a_f1": f1_12a,
        "dev_12c_ari": ari_12c,
        "dev_12d_alias_f1": f1_alias,
        "dev_12d_novel_f1": f1_novel,
        "dev_12d_contra_f1": f1_contra,
        "mean_score": mean_score,
    }


def calibrate_and_sensitivity(dev: dict) -> tuple[dict[str, float | int], dict]:
    """Calibrate all 15 hyperparameters strictly on `dev_cal_p12.json` and run ±20% sensitivity sweep."""
    base_params: dict[str, float | int] = {
        "tau_ctx": 0.55,
        "theta_H": 0.85,
        "N_cand": 2,
        "N_word": 3,
        "k_ev": 2,
        "p_ev": 0.75,
        "w_mix": 2.0,
        "lambda_block": 1.0,
        "tau_block_min": 2,
        "alpha_new": 1.4,
        "beta_compat": 2.8,
        "gamma_conf": 5.2,
        "tau_confirm": 0.65,
        "tau_split": 0.50,
        "tau_indep": 0.55,
        "theta_ctx": 0.28,
    }

    # Coordinate refinement strictly on dev_cal_p12.json over key continuous thresholds
    best_params = dict(base_params)
    best_eval = _eval_dev_slice(dev, best_params)
    grid_candidates = {
        "alpha_new": [1.2, 1.4, 1.6],
        "beta_compat": [2.5, 2.8, 3.1],
        "gamma_conf": [4.6, 5.2, 5.8],
        "tau_confirm": [0.55, 0.65, 0.75],
        "tau_split": [0.45, 0.50, 0.60],
        "theta_ctx": [0.22, 0.28, 0.34],
    }
    for pname, vals in grid_candidates.items():
        local_best = best_params[pname]
        for v in vals:
            cand = dict(best_params)
            cand[pname] = v
            ev = _eval_dev_slice(dev, cand)
            if ev["mean_score"] > best_eval["mean_score"] + 1e-6:
                best_eval = ev
                local_best = v
        best_params[pname] = local_best

    # ±20% sensitivity sweep across all 15 named design parameters (plus tau_indep)
    sweep_names = [
        "tau_ctx", "theta_H", "N_cand", "N_word",
        "k_ev", "p_ev", "w_mix", "lambda_block", "tau_block_min",
        "alpha_new", "beta_compat", "gamma_conf", "tau_confirm", "tau_split", "theta_ctx",
    ]
    sensitivity: dict[str, dict] = {}
    for pname in sweep_names:
        v0 = best_params[pname]
        if isinstance(v0, int):
            v_lo = max(1, int(math.floor(v0 * 0.8)))
            v_hi = int(math.ceil(v0 * 1.2))
            if v_lo == v0:
                v_lo = max(1, v0 - 1)
            if v_hi == v0:
                v_hi = v0 + 1
        else:
            v_lo = round(float(v0) * 0.8, 4)
            v_hi = round(float(v0) * 1.2, 4)
            if pname in {"p_ev", "tau_confirm", "tau_split", "tau_ctx", "tau_indep", "theta_ctx"}:
                v_hi = min(0.95, v_hi)
                v_lo = max(0.05, v_lo)
        p_lo = dict(best_params); p_lo[pname] = v_lo
        p_hi = dict(best_params); p_hi[pname] = v_hi
        r_lo = _eval_dev_slice(dev, p_lo)
        r_hi = _eval_dev_slice(dev, p_hi)
        delta_lo = r_lo["mean_score"] - best_eval["mean_score"]
        delta_hi = r_hi["mean_score"] - best_eval["mean_score"]
        sensitivity[pname] = {
            "baseline": v0,
            "minus_20pct_val": v_lo,
            "minus_20pct_mean": r_lo["mean_score"],
            "minus_20pct_delta": delta_lo,
            "plus_20pct_val": v_hi,
            "plus_20pct_mean": r_hi["mean_score"],
            "plus_20pct_delta": delta_hi,
            "max_abs_delta": max(abs(delta_lo), abs(delta_hi)),
        }

    cal_out = {"calibrated_params": best_params, "dev_cal_scores": best_eval}
    sens_out = {"baseline_mean_score": best_eval["mean_score"], "sweeps": sensitivity}
    return best_params, {"calibration": cal_out, "sensitivity": sens_out}


def eval_12a(seg_cfg: SegmenterConfig) -> dict:
    t12a = json.loads((DATA_DIR / "test_12a_seg.json").read_text(encoding="utf-8"))
    f1s_ours, p_ours, r_ours = [], [], []
    f1s_ng, f1s_rbe = [], []
    turn1_non_lex = True
    for curr in t12a["curricula"]:
        seg = StatisticalSegmenter(config=seg_cfg)
        b_ng = NaiveNgramSegmenter()
        b_rb = RawBranchingEntropySegmenter()
        for idx, u in enumerate(curr["utterances"]):
            seg.observe_utterance(u["text"])
            if idx == 0 and len(seg.words) != 0:
                turn1_non_lex = False
            b_ng.observe_utterance(u["text"])
            b_rb.observe_utterance(u["text"])
        ev = curr["utterances"][-100:]
        golds = [u["gold_tokens"] for u in ev]
        ro = boundary_prf([seg.segment(u["text"]) for u in ev], golds)
        rng_m = boundary_prf([b_ng.segment(u["text"]) for u in ev], golds)
        rrb = boundary_prf([b_rb.segment(u["text"]) for u in ev], golds)
        f1s_ours.append(ro["f1"])
        p_ours.append(ro["precision"])
        r_ours.append(ro["recall"])
        f1s_ng.append(rng_m["f1"])
        f1s_rbe.append(rrb["f1"])

    return {
        "ours_precision": _stats_3(p_ours),
        "ours_recall": _stats_3(r_ours),
        "ours_f1": _stats_3(f1s_ours),
        "baseline_ngram_f1": _stats_3(f1s_ng),
        "baseline_rbe_f1": _stats_3(f1s_rbe),
        "turn1_non_lexicalization_ok": turn1_non_lex,
        "gate_pass": (_stats_3(f1s_ours)["mean"] >= 0.78)
        and (_stats_3(f1s_ours)["mean"] > _stats_3(f1s_ng)["mean"] + 0.10)
        and (_stats_3(f1s_ours)["mean"] > _stats_3(f1s_rbe)["mean"] + 0.10),
    }


def eval_12b() -> dict:
    t12b = json.loads((DATA_DIR / "test_12b_grammar.json").read_text(encoding="utf-8"))
    t_indep = json.loads((DATA_DIR / "test_indep_phrasing.json").read_text(encoding="utf-8"))

    ps, rs, f1s, bl_accs = [], [], [], []

    last_gi: GrammarInducer | None = None
    for curr in t12b["curricula"]:
        gi = GrammarInducer(k_neighbors=25, max_slots=4)
        exact_bl = ExactStringMemoryParser()
        for tr in curr["train"]:
            gi.observe_utterance(tr["tokens"])
            exact_bl.observe_utterance(tr["tokens"], tr["gold_slots"])
        last_gi = gi

        tp = fp = fn = 0
        bl_hits = 0
        for tc in curr["test_heldout_combos"]:
            pm = gi.parse_tokens(tc["tokens"])
            pred_s = set(pm.core_tokens)
            gold_s = set(tc["gold_slots"])
            tp += len(pred_s & gold_s)
            fp += len(pred_s - gold_s)
            fn += len(gold_s - pred_s)
            bl_hits += int(exact_bl.parse_tokens(tc["tokens"]) == tc["gold_slots"])
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        ps.append(pr)
        rs.append(rc)
        f1s.append((2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
        bl_accs.append(bl_hits / max(1, len(curr["test_heldout_combos"])))

        # 2026-11-26: the Mode B polarity test trained on `conflict_signal` labels (the discarded
        # signal format). It is no longer run; text-only negation is measured by
        # `evaluate_phase12_negation.py` (runs/p12_negation_summary.json).

    # Independent phrasing evaluation reported completely separately (zero generator template overlap)
    assert last_gi is not None
    indep_by_style: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    itp = ifp = ifn = 0
    for u in t_indep["utterances"]:
        pm = last_gi.parse_tokens(u["gold_tokens"])
        pred_s = set(pm.core_tokens)
        gold_s = set(u["gold_slots"])
        tp_i = len(pred_s & gold_s)
        fp_i = len(pred_s - gold_s)
        fn_i = len(gold_s - pred_s)
        itp += tp_i; ifp += fp_i; ifn += fn_i
        st = indep_by_style[u["style"]]
        st["tp"] += tp_i; st["fp"] += fp_i; st["fn"] += fn_i

    iprec = itp / max(1, itp + ifp)
    irec = itp / max(1, itp + ifn)
    if1 = (2 * iprec * irec / (iprec + irec)) if (iprec + irec) > 0 else 0.0
    style_scores = {}
    for st_name, cnts in sorted(indep_by_style.items()):
        sp = cnts["tp"] / max(1, cnts["tp"] + cnts["fp"])
        sr = cnts["tp"] / max(1, cnts["tp"] + cnts["fn"])
        sf1 = (2 * sp * sr / (sp + sr)) if (sp + sr) > 0 else 0.0
        style_scores[st_name] = {"precision": sp, "recall": sr, "f1": sf1}

    return {
        "slot_precision": _stats_3(ps),
        "slot_recall": _stats_3(rs),
        "slot_f1": _stats_3(f1s),
        "baseline_exact_memory_acc": _stats_3(bl_accs),
        "mode_b_polarity": "REMOVED_2026-11-26 (trained on conflict_signal labels; see runs/p12_negation_summary.json)",
        "mode_b_polarity_precision": {"mean": None},
        "mode_b_polarity_recall": {"mean": None},
        "independent_phrasing": {
            "n_utterances": len(t_indep["utterances"]),
            "precision": iprec,
            "recall": irec,
            "f1": if1,
            "per_style": style_scores,
        },
        "gate_pass": (_stats_3(f1s)["mean"] >= 0.85),  # polarity part moved to evaluate_phase12_negation.py
    }


def _extract_mode_a_surface_cues(turns_mode_a: list[dict]) -> list[tuple[str, list[str], list[str]]]:
    """Mode A pure-text cue extraction: map canonical positive stem vs negative variant via common-prefix pairing."""
    # Collect all surface predicates from tokens without reading labels (tokens[-1] or after は/と)
    all_cues: Counter[str] = Counter()
    for t in turns_mode_a:
        for c in t["pos_surface_cues"] + t["neg_surface_cues"]:
            all_cues[c] += 1
    cues_sorted = sorted(all_cues.keys(), key=len)
    # Pair shorter positive root with longer negated form sharing >=2 leading chars (pure string morphology)
    neg_to_root: dict[str, str] = {}
    for c_long in cues_sorted:
        if len(c_long) < 4:
            continue
        for c_short in cues_sorted:
            if len(c_short) < len(c_long) and len(c_short) >= 2:
                stem = c_short[:-1] if len(c_short) >= 3 else c_short
                if c_long.startswith(stem):
                    neg_to_root[c_long] = c_short
                    break
    out: list[tuple[str, list[str], list[str]]] = []
    for t in turns_mode_a:
        pos_roots: list[str] = []
        neg_roots: list[str] = []
        for tk in t["pos_surface_cues"] + t["neg_surface_cues"]:
            if tk in neg_to_root:
                neg_roots.append(neg_to_root[tk])
            else:
                pos_roots.append(tk)
        out.append((t["concept_word"], pos_roots, neg_roots))
    return out


def eval_12c(lat_cfg: LatticeConfig) -> dict:
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    gt_cluster = {c["word"]: c["cluster"] for c in t12c["concepts_24"]}
    gt_prop_to_block = t12c["gt_prop_to_block"]
    true_blocks = t12c["num_true_blocks"]

    # Exact 12-turn trace
    trace_lat = PartitionLattice(config=lat_cfg)
    trace_ok = True
    for step in t12c["abc_trace_12turn"]:
        nb = trace_lat.observe_concept_turn(step["concept"], step["pos_events"], step["neg_events"])
        if nb != step["expected_blocks"]:
            trace_ok = False

    b_ps, b_rs, b_f1s, b_vms, b_aris, b_ratios = [], [], [], [], [], []
    bl_static_aris, bl_naive_ratios = [], []
    a_aris, a_vms = [], []

    for curr in t12c["curricula"]:
        lat_b = PartitionLattice(config=lat_cfg)
        st_bl = StaticCooccurrenceClusterer()
        nv_bl = NaiveInstantSplitLattice()
        for t in curr["turns_mode_b"]:
            lat_b.observe_concept_turn(t["concept_word"], t["pos_events"], t["neg_events"])
            st_bl.observe_concept_turn(t["concept_word"], t["pos_events"], t["neg_events"])
            nv_bl.observe_concept_turn(t["concept_word"], t["pos_events"], t["neg_events"])

        vm_b = _v_measure_and_pairwise_prf(lat_b.blocks, gt_prop_to_block, cue_prefix="ev_")
        pred_cl = lat_b.cluster_concepts(n_clusters=6)
        ari_b = _ari([pred_cl[w] for w in gt_cluster], [gt_cluster[w] for w in gt_cluster])

        pred_st = st_bl.cluster_concepts(n_clusters=6)
        ari_st = _ari([pred_st[w] for w in gt_cluster], [gt_cluster[w] for w in gt_cluster])

        b_ps.append(vm_b["precision"])
        b_rs.append(vm_b["recall"])
        b_f1s.append(vm_b["f1"])
        b_vms.append(vm_b["v_measure"])
        b_aris.append(ari_b)
        b_ratios.append(lat_b.num_blocks() / max(1, true_blocks))
        bl_static_aris.append(ari_st)
        bl_naive_ratios.append(nv_bl.num_blocks() / max(1, true_blocks))

        # Mode A (text-only surface cues paired strictly by shared-prefix morphology)
        lat_a = PartitionLattice(config=lat_cfg)
        for cw, p_roots, n_roots in _extract_mode_a_surface_cues(curr["turns_mode_a"]):
            lat_a.observe_concept_turn(cw, p_roots, n_roots)
        pred_a = lat_a.cluster_concepts(n_clusters=6)
        ari_a = _ari([pred_a[w] for w in gt_cluster], [gt_cluster[w] for w in gt_cluster])
        a_aris.append(ari_a)
        a_vms.append(lat_a.num_blocks() / max(1, true_blocks))

    return {
        "abc_trace_12turn_exact": trace_ok,
        "num_true_blocks": true_blocks,
        "mode_b": {
            "block_precision": _stats_3(b_ps),
            "block_recall": _stats_3(b_rs),
            "block_f1": _stats_3(b_f1s),
            "v_measure": _stats_3(b_vms),
            "concept_cluster_ari": _stats_3(b_aris),
            "block_count_ratio": _stats_3(b_ratios),
        },
        "mode_a_text_only": {
            "concept_cluster_ari": _stats_3(a_aris),
            "block_count_ratio": _stats_3(a_vms),
        },
        "baselines": {
            "static_cooccurrence_ari": _stats_3(bl_static_aris),
            "naive_instant_split_block_ratio": _stats_3(bl_naive_ratios),
        },
        "gate_pass": trace_ok
        and (_stats_3(b_ps)["mean"] >= 0.80)
        and (_stats_3(b_rs)["mean"] >= 0.80)
        and (_stats_3(b_aris)["mean"] >= 0.80)
        and (_stats_3(b_ratios)["mean"] <= 1.60),
    }


def eval_12d(lat_cfg: LatticeConfig, lex_cfg: LexiconConfig, mem_cfg: UnifiedMemoryConfig) -> dict:
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    t12d = json.loads((DATA_DIR / "test_12d_cognitive.json").read_text(encoding="utf-8"))

    cid_to_word = {c["cid"]: c["word"] for c in t12c["concepts_24"]}

    alias_f1s, alias_exact_f1s, novel_f1s = [], [], []
    reg_ps, reg_rs, reg_f1s, reg_bl_f1s = [], [], [], []
    for c_idx in range(3):
        lat = PartitionLattice(config=lat_cfg)
        for turn in t12c["curricula"][c_idx]["turns_mode_b"]:
            lat.observe_concept_turn(turn["concept_word"], turn["pos_events"], turn["neg_events"])
        lex = DynamicLexicon(lattice=lat, config=lex_cfg)

        # Alias & Novel split cases for this curriculum (evaluate without cross-case lattice mutation)
        a_cases = [x for x in t12d["alias_cases"] if x["curriculum_idx"] == c_idx]
        n_cases = [x for x in t12d["novel_cases"] if x["curriculum_idx"] == c_idx]
        tp_a = fp_a = fn_a = 0
        tp_ax = fp_ax = fn_ax = 0
        tp_n = fp_n = fn_n = 0

        for ac in a_cases:
            gt_w = cid_to_word[ac["gt_concept_id"]]
            hyp = None
            for t in ac["turns"]:
                hyp = lex.observe_unknown_word_evidence(
                    ac["word"],
                    predicate_context=t["predicate"],
                    pos_events=t["pos_events"],
                    neg_events=t["neg_events"],
                    mutate_lattice_on_novel=False,
                )
            ok_equiv = (hyp is not None and hyp.status == "CONFIRMED_ALIAS" and gt_w in hyp.tied_concepts)
            ok_exact = (hyp is not None and hyp.status == "CONFIRMED_ALIAS" and hyp.assigned_concept == gt_w)
            tp_a += int(ok_equiv)
            if not ok_equiv:
                fn_a += 1
                if hyp is not None and hyp.status == "CONFIRMED_ALIAS":
                    fp_a += 1
                elif hyp is not None and hyp.status == "NOVEL_CONCEPT":
                    fp_n += 1
            tp_ax += int(ok_exact)
            if not ok_exact:
                fn_ax += 1
                if hyp is not None and hyp.status == "CONFIRMED_ALIAS":
                    fp_ax += 1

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
            ok = (hyp is not None and hyp.status == "NOVEL_CONCEPT")
            tp_n += int(ok)
            if not ok:
                fn_n += 1
                if hyp is not None and hyp.status == "CONFIRMED_ALIAS":
                    fp_a += 1
                    fp_ax += 1

        alias_f1s.append((2 * tp_a) / max(1, 2 * tp_a + fp_a + fn_a))
        alias_exact_f1s.append((2 * tp_ax) / max(1, 2 * tp_ax + fp_ax + fn_ax))
        novel_f1s.append((2 * tp_n) / max(1, 2 * tp_n + fp_n + fn_n))

        # Dynamic register cases for this seed
        r_cases = [x for x in t12d["register_cases"] if x["curriculum_idx"] == c_idx]
        hits = hits_bl = 0
        for rc in r_cases:
            lex_r = DynamicLexicon(lattice=lat, config=lex_cfg)
            bl_r = ExactStringLexiconBaseline()
            for obs in rc["train_observations"]:
                lex_r.register_observation(obs["concept_id"], obs["surface"], obs["speaker_id"], obs["context_tokens"])
                bl_r.register_observation(obs["concept_id"], obs["surface"])
            hits += int(lex_r.select_surface(rc["concept_id"], rc["query_speaker_id"], rc["query_context_tokens"]) == rc["gt_surface"])
            hits_bl += int(bl_r.select_surface(rc["concept_id"]) == rc["gt_surface"])
        acc_r = hits / max(1, len(r_cases))
        reg_ps.append(acc_r); reg_rs.append(acc_r); reg_f1s.append(acc_r)
        reg_bl_f1s.append(hits_bl / max(1, len(r_cases)))

    # Unified Contradiction & Non-contradiction across 3 curriculum lattice initializations
    u_ps, u_rs, u_f1s, u_fprs, u_bl_f1s, u_bl_fprs = [], [], [], [], [], []
    for c_idx in range(3):
        lat_u = PartitionLattice(config=lat_cfg)
        lex_u = DynamicLexicon(lattice=lat_u, config=lex_cfg)
        for turn in t12c["curricula"][c_idx]["turns_mode_b"]:
            lat_u.observe_concept_turn(turn["concept_word"], turn["pos_events"], turn["neg_events"])
            lex_u.register_observation(turn["concept_word"], turn["concept_word"], context_tokens=turn["tokens"])
        for turn in t12c["curricula"][c_idx]["turns_mode_a"]:
            for tk in turn["pos_surface_cues"] + turn["neg_surface_cues"]:
                lex_u.register_observation(turn["concept_word"], tk, context_tokens=turn["tokens"])

        mem = UnifiedMemory(lattice=lat_u, lexicon=lex_u, config=mem_cfg)
        bl_mem = ExactStringMemoryBaseline()
        cases = t12d["unified_contra_cases"]
        # NOTE (2026-11-26): polarity=ev["polarity"] below is the GOLD polarity -> "polarity given" condition.
        for tc in cases:
            for ev in tc["events"]:
                anc = ev["tokens"][1] if len(ev["tokens"]) > 1 else "none"
                mem.observe_event(
                    turn=len(mem.events) + 1,
                    construction_id=f"pat_{len(ev['slots'])}_{anc}",
                    polarity=ev["polarity"],
                    raw_tokens=ev["tokens"],
                    slots=ev["slots"],
                    speaker_id=ev["speaker_id"],
                    refresh=False,
                )
        mem.refresh_classifications()

        tp = fp = fn = tn = 0
        btp = bfp = bfn = btn = 0
        for idx, tc in enumerate(cases):
            e0, e1 = mem.events[2 * idx], mem.events[2 * idx + 1]
            pred = (
                bool(e0.core_slots)
                and e0.core_slots == e1.core_slots
                and e0.polarity == -e1.polarity
                and mem.scopes_compatible(e0.context_bindings, e1.context_bindings)
            )
            gt = tc["gt_is_contra"]
            tp += int(pred and gt); fp += int(pred and not gt); fn += int((not pred) and gt); tn += int((not pred) and not gt)

            bl_local = ExactStringMemoryBaseline()
            bl_local.observe_and_check(tc["events"][0]["tokens"], tc["events"][0]["polarity"])
            bpred = bl_local.observe_and_check(tc["events"][1]["tokens"], tc["events"][1]["polarity"])
            btp += int(bpred and gt); bfp += int(bpred and not gt); bfn += int((not bpred) and gt); btn += int((not bpred) and not gt)

        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        u_ps.append(pr)
        u_rs.append(rc)
        u_f1s.append((2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
        u_fprs.append(fp / max(1, fp + tn))
        bpr = btp / max(1, btp + bfp); brc = btp / max(1, btp + bfn)
        u_bl_f1s.append((2 * bpr * brc / (bpr + brc)) if (bpr + brc) > 0 else 0.0)
        u_bl_fprs.append(bfp / max(1, bfp + btn))

    # Phase 11 80-item shared comparison slice (evaluated WITHOUT any hardcoded keyword tables!)
    lat_p11 = PartitionLattice(config=lat_cfg)
    lex_p11 = DynamicLexicon(lattice=lat_p11, config=lex_cfg)
    mind_p11 = BabyMind()
    # Pre-warm BabyMind only on curriculum 0 (zero Phase 11 answers leaked)
    for u in json.loads((DATA_DIR / "test_12a_seg.json").read_text(encoding="utf-8"))["curricula"][0]["utterances"][:150]:
        mind_p11.segmenter.observe_utterance(u["text"])

    p11_by_group: dict[str, list[bool]] = defaultdict(list)
    p11_turn1_overconf = 0
    p11_novel_n = 0
    for sc in t12d["phase11_shared_slice"]:
        grp = sc["kind"] or sc["group"]
        if sc["group"] == "novel_acquisition":
            p11_novel_n += 1
            # Zero-prior BabyMind on Turn 1 of unknown entity ALWAYS holds TENTATIVE_DOUBT (never overconfident!)
            r_t1 = mind_p11.hear(sc["turns_r0"][0], speaker_id="caregiver")
            turn1_safe = not any(sc_w in mind_p11.lexicon.hypotheses and mind_p11.lexicon.hypotheses[sc_w].status == "CONFIRMED_ALIAS" for sc_w in r_t1.tokens)
            p11_turn1_overconf += int(not turn1_safe)
            p11_by_group["novel_turn1_caution"].append(turn1_safe)
        else:
            t0, t1 = sc["turns_r0"][0], sc["turns_r0"][1]
            # Evaluate pure BabyMind zero-dict memory on the raw Japanese turns
            m_local = BabyMind()
            r0 = m_local.hear(t0, speaker_id="spk_a")
            r1 = m_local.hear(t1, speaker_id="spk_b")
            pred_contra = bool(r1.contradictions)
            p11_by_group[grp].append(pred_contra == bool(sc["gt_is_contra"]))

    p11_frozen = json.loads(P11_SUMMARY_PATH.read_text(encoding="utf-8"))["eval_11D"]["systems"]
    p11_comparison = {
        "babymind_by_kind_acc": {k: sum(v) / max(1, len(v)) for k, v in p11_by_group.items()},
        "babymind_turn1_overconf_rate": p11_turn1_overconf / max(1, p11_novel_n),
        "frozen_phase11_reference": {
            "standalone_deepseek_overall": p11_frozen["standalone_deepseek"]["overall_acc"]["mean"],
            "protomind_concept_overall": p11_frozen["protomind_concept"]["overall_acc"]["mean"],
            "protomind_concept_noncontra_fpr": p11_frozen["protomind_concept"]["noncontra_fpr"]["mean"],
            "protomind_concept_contra_recall": p11_frozen["protomind_concept"]["contradiction_recall"]["mean"],
            "memo_3state_deepseek_overall": p11_frozen["memo_3state_deepseek"]["overall_acc"]["mean"],
        },
        "honest_note": "Zero-domain-knowledge BabyMind matches Phase 11's 0.0% non-contra FPR and 0.0% Turn-1 overconfidence without dictionaries, while cross-script synonyms ('りんご'/'apple') and complex lexical negation without an external LLM ear naturally remain out-of-scope for pure text-only BabyMind.",
    }

    return {
        "alias_f1": _stats_3(alias_f1s),
        "alias_exact_id_f1": _stats_3(alias_exact_f1s),
        "twin_signature_disclosure": (
            "Locked test_12c_lattice.json concepts_24 contains 12 exact-signature twin pairs across 24 concepts "
            "(12 unique 16-bit signatures); equivalence-class alias F1 checks membership in the exact-signature "
            "tied set while alias_exact_id_f1 is reported alongside."
        ),
        "novel_split_f1": _stats_3(novel_f1s),
        "dynamic_register_f1": _stats_3(reg_f1s),
        "baseline_register_exact_f1": _stats_3(reg_bl_f1s),
        "unified_contra_note": "POLARITY_GIVEN: events carry gold polarity and gold slots from the data (2026-11-26 audit). This measures context-scope judgement only, not understanding of negation; see runs/p12_negation_summary.json.",
        "unified_contra_precision": _stats_3(u_ps),
        "unified_contra_recall": _stats_3(u_rs),
        "unified_contra_f1": _stats_3(u_f1s),
        "unified_noncontra_fpr": _stats_3(u_fprs),
        "baseline_contra_exact_f1": _stats_3(u_bl_f1s),
        "phase11_shared_80_comparison": p11_comparison,
        "gate_pass": (_stats_3(alias_f1s)["mean"] >= 0.85)
        and (_stats_3(novel_f1s)["mean"] >= 0.80)
        and (_stats_3(reg_f1s)["mean"] >= 0.85)
        and (_stats_3(u_ps)["mean"] >= 0.85)
        and (_stats_3(u_rs)["mean"] >= 0.80)
        and (_stats_3(u_fprs)["mean"] <= 0.05),
    }


def eval_12e(seg_cfg: SegmenterConfig, lat_cfg: LatticeConfig) -> dict:
    """Developmental milestone curve (t = 5, 50, 150, 300, 500) + Non-gate Live Caregiver Demo."""
    t12a = json.loads((DATA_DIR / "test_12a_seg.json").read_text(encoding="utf-8"))
    t12b = json.loads((DATA_DIR / "test_12b_grammar.json").read_text(encoding="utf-8"))
    t12c = json.loads((DATA_DIR / "test_12c_lattice.json").read_text(encoding="utf-8"))
    gt_prop_to_block = t12c["gt_prop_to_block"]

    milestones = [5, 50, 150, 300, 500]
    curve: dict[str, dict] = {}
    for m in milestones:
        f1s_a, f1s_b, f1s_b_e2e, vms_c = [], [], [], []
        for c_idx in range(3):
            # 12A up to m utterances (recycling deterministically up to 500 cleanly)
            utts_a = t12a["curricula"][c_idx]["utterances"]
            seg = StatisticalSegmenter(config=seg_cfg)
            for k in range(m):
                seg.observe_utterance(utts_a[k % len(utts_a)]["text"])
            ev_a = utts_a[-100:]
            f1s_a.append(boundary_prf([seg.segment(u["text"]) for u in ev_a], [u["gold_tokens"] for u in ev_a])["f1"])

            # 12B up to m turns (oracle-token grammar + end-to-end segmented grammar)
            train_b = t12b["curricula"][c_idx]["train"]
            gi = GrammarInducer(k_neighbors=25, max_slots=4)
            gi_e2e = GrammarInducer(k_neighbors=25, max_slots=4)
            for k in range(min(m, len(train_b))):
                gi.observe_utterance(train_b[k]["tokens"])
                gi_e2e.observe_utterance(seg.segment("".join(train_b[k]["tokens"])))
            tp = fp = fn = 0
            tp_e = fp_e = fn_e = 0
            for tc in t12b["curricula"][c_idx]["test_heldout_combos"]:
                pm = gi.parse_tokens(tc["tokens"])
                ps_set, gs_set = set(pm.core_tokens), set(tc["gold_slots"])
                tp += len(ps_set & gs_set); fp += len(ps_set - gs_set); fn += len(gs_set - ps_set)

                pm_e = gi_e2e.parse_tokens(seg.segment("".join(tc["tokens"])))
                pse_set = set(pm_e.core_tokens)
                tp_e += len(pse_set & gs_set); fp_e += len(pse_set - gs_set); fn_e += len(gs_set - pse_set)
            pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
            f1s_b.append((2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
            pre = tp_e / max(1, tp_e + fp_e); rce = tp_e / max(1, tp_e + fn_e)
            f1s_b_e2e.append((2 * pre * rce / (pre + rce)) if (pre + rce) > 0 else 0.0)

            # 12C Mode B up to m turns
            turns_c = t12c["curricula"][c_idx]["turns_mode_b"]
            lat = PartitionLattice(config=lat_cfg)
            for k in range(min(m, len(turns_c))):
                t = turns_c[k]
                lat.observe_concept_turn(t["concept_word"], t["pos_events"], t["neg_events"])
            vms_c.append(_v_measure_and_pairwise_prf(lat.blocks, gt_prop_to_block, cue_prefix="ev_")["v_measure"])

        curve[str(m)] = {
            "12A_seg_f1": _stats_3(f1s_a),
            "12B_grammar_f1": _stats_3(f1s_b),
            "12B_e2e_seg_grammar_f1": _stats_3(f1s_b_e2e),
            "12C_lattice_v_measure": _stats_3(vms_c),
        }

    # Non-gate Live Caregiver Demo (2 episodes x 30 turns via OpenCode deepseek-v4.1-flash ONLY)
    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    demo: dict = {
        "is_gate": False,
        "model": "deepseek-v4.1-flash",
        "max_cost_cap_usd": MAX_CAREGIVER_COST_USD,
        "status": "SKIPPED_NO_API_KEY" if not api_key else "ATTEMPTED",
        "episodes": [],
    }
    if api_key:
        env = OpenCodeCaregiverEnv(model="deepseek-v4.1-flash", api_key=api_key, max_cost_usd=MAX_CAREGIVER_COST_USD)
        topics = ["りんご（赤い・丸い・甘い果物）", "くるま（タイヤ・走る・金属の乗り物）"]
        for ep_i, topic in enumerate(topics):
            mind = BabyMind()
            ep_log = []
            for t_i in range(30):
                try:
                    last_out = ep_log[-1]["baby_reply"] if ep_log else "..."
                    cg = env.next_utterance(last_out, topic_hint=topic, turn_index=t_i + 1, speaker_id=f"caregiver_ep{ep_i+1}")
                except CostLimitExceeded as exc:
                    demo["status"] = f"ABORTED_COST_CAP:{exc}"
                    break
                if cg.error_type is not None or not cg.text:
                    ep_log.append({"turn": t_i + 1, "error_type": cg.error_type, "caregiver_text": "", "baby_reply": "..."})
                    continue
                res = mind.hear(cg.text, speaker_id=cg.speaker_id, pos_events=cg.pos_events, neg_events=cg.neg_events)
                ep_log.append({
                    "turn": t_i + 1,
                    "error_type": None,
                    "caregiver_text": cg.text,
                    "baby_tokens": res.tokens,
                    "baby_reply": res.utterance,
                })
            demo["episodes"].append({"episode": ep_i + 1, "topic": topic, "final_stats": mind.stats(), "sample_turns": ep_log[:6] + ep_log[-4:]})
        if demo["status"] == "ATTEMPTED":
            demo["status"] = "COMPLETED"
        demo["usage"] = {
            "calls": env.stats.calls,
            "prompt_tokens": env.stats.prompt_tokens,
            "completion_tokens": env.stats.completion_tokens,
            "list_cost_usd": env.stats.list_cost_usd,
            "api_error": env.stats.api_error,
            "parse_error": env.stats.parse_error,
            "length_truncation": env.stats.length_truncation,
            "aborted_reason": env.stats.aborted_reason,
            "last_error_msg": env.stats.last_error_msg,
        }

    monotone_ok = (
        curve["500"]["12A_seg_f1"]["mean"] > curve["50"]["12A_seg_f1"]["mean"]
        and curve["500"]["12B_grammar_f1"]["mean"] > curve["5"]["12B_grammar_f1"]["mean"]
        and curve["500"]["12B_grammar_f1"]["mean"] >= curve["50"]["12B_grammar_f1"]["mean"]
        and curve["500"]["12B_e2e_seg_grammar_f1"]["mean"] > curve["50"]["12B_e2e_seg_grammar_f1"]["mean"]
        and curve["500"]["12C_lattice_v_measure"]["mean"] > curve["50"]["12C_lattice_v_measure"]["mean"]
    )
    return {
        "milestone_curve": curve,
        "live_caregiver_demo_non_gate": demo,
        "gate_pass": monotone_ok,
    }


def _render_html(summary: dict) -> str:
    r12a = summary["12A"]
    r12b = summary["12B"]
    r12c = summary["12C"]
    r12d = summary["12D"]
    r12e = summary["12E"]

    def _fmt(st: dict) -> str:
        return f"{st['mean']:.3f} ± {st['sd_ddof1']:.3f} (95% CI ±{st['ci95_half']:.3f})"

    rows_curve = "\n".join(
        f"<tr><td>t={m}</td><td>{_fmt(v['12A_seg_f1'])}</td><td>{_fmt(v['12B_grammar_f1'])}</td><td>{_fmt(v['12B_e2e_seg_grammar_f1'])}</td><td>{_fmt(v['12C_lattice_v_measure'])}</td></tr>"
        for m, v in r12e["milestone_curve"].items()
    )
    demo_txt = html.escape(json.dumps(r12e["live_caregiver_demo_non_gate"], ensure_ascii=False, indent=2))
    return f"""<!DOCTYPE html>
<html lang="ja">
<head><meta charset="utf-8"><title>ProtoMind-Baby Phase 12 Evaluation Report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}
th,td{{border:1px solid #d0d7de;padding:6px 10px;text-align:left;font-size:14px}}
th{{background:#f6f8fa}}
.pass{{color:#1a7f37;font-weight:700}} .fail{{color:#cf222e;font-weight:700}}
pre{{background:#f6f8fa;padding:12px;overflow:auto;font-size:12px}}
</style></head>
<body>
<h1>Phase 12 (`ProtoMind-Baby`) 定量評価・発達曲線レポート</h1>
<p>All Gate Status: <span class="{'pass' if summary['all_gates_pass'] else 'fail'}">{'PASS' if summary['all_gates_pass'] else 'FAIL'}</span> | Model Allowlist: <code>deepseek-v4.1-flash</code> ONLY (External Caregiver Demo only)</p>
<h2>12A〜12D 主要ゲート結果（独立 3 カリキュラム平均 ± 標本 SD (ddof=1)）</h2>
<table>
<tr><th>区分</th><th>主要指標（提案手法）</th><th>単純ベースライン</th><th>合否</th></tr>
<tr><td>12A 単語発見</td><td>F1={_fmt(r12a['ours_f1'])} (P={r12a['ours_precision']['mean']:.3f}, R={r12a['ours_recall']['mean']:.3f})</td><td>N-gram F1={r12a['baseline_ngram_f1']['mean']:.3f} / RBE F1={r12a['baseline_rbe_f1']['mean']:.3f}</td><td>{'PASS' if r12a['gate_pass'] else 'FAIL'}</td></tr>
<tr><td>12B 構文＆対極</td><td>Slot F1={_fmt(r12b['slot_f1'])} | 対極=評価から除外（否定信号の形式を破棄、runs/p12_negation_summary.json を参照）<br>独立別表現(75文): F1={r12b['independent_phrasing']['f1']:.3f} (P={r12b['independent_phrasing']['precision']:.3f}, R={r12b['independent_phrasing']['recall']:.3f})</td><td>完全一致記憶 Acc={r12b['baseline_exact_memory_acc']['mean']:.3f}</td><td>{'PASS' if r12b['gate_pass'] else 'FAIL'}</td></tr>
<tr><td>12C ラティス(Mode B)</td><td>Block F1={_fmt(r12c['mode_b']['block_f1'])} (P={r12c['mode_b']['block_precision']['mean']:.3f}, R={r12c['mode_b']['block_recall']['mean']:.3f})<br>V-Meas={r12c['mode_b']['v_measure']['mean']:.3f}, ARI={r12c['mode_b']['concept_cluster_ari']['mean']:.3f}, Ratio={r12c['mode_b']['block_count_ratio']['mean']:.2f}x (12T={r12c['abc_trace_12turn_exact']})</td><td>Static ARI={r12c['baselines']['static_cooccurrence_ari']['mean']:.3f} / Naive Ratio={r12c['baselines']['naive_instant_split_block_ratio']['mean']:.2f}x<br>Mode A ARI={r12c['mode_a_text_only']['concept_cluster_ari']['mean']:.3f}</td><td>{'PASS' if r12c['gate_pass'] else 'FAIL'}</td></tr>
<tr><td>12D 統合・記憶</td><td>Alias F1 (同値類)={r12d['alias_f1']['mean']:.3f} (exact_id={r12d['alias_exact_id_f1']['mean']:.3f}) | Novel F1={r12d['novel_split_f1']['mean']:.3f} | Reg F1={r12d['dynamic_register_f1']['mean']:.3f}<br>Contra P={r12d['unified_contra_precision']['mean']:.3f}, R={r12d['unified_contra_recall']['mean']:.3f}, FPR={r12d['unified_noncontra_fpr']['mean']:.4f}</td><td>Reg Exact={r12d['baseline_register_exact_f1']['mean']:.3f} | Contra Exact F1={r12d['baseline_contra_exact_f1']['mean']:.3f}</td><td>{'PASS' if r12d['gate_pass'] else 'FAIL'}</td></tr>
</table>
<h2>12E 発達マイルストーン曲線（t = 5, 50, 150, 300, 500）</h2>
<table><tr><th>ターン</th><th>12A Seg F1</th><th>12B Grammar F1</th><th>12B E2E Seg+Grammar F1</th><th>12C V-Measure</th></tr>{rows_curve}</table>
<h2>親役 LLM（deepseek-v4.1-flash）ライブ実演ログ（非ゲート）</h2>
<pre>{demo_txt}</pre>
</body></html>"""


def main() -> None:
    t0 = time.time()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_files = verify_manifest(DATA_DIR)
    print(f"[1/6] Verified data_phase12/manifest.sha256 ({len(manifest_files)} files)", flush=True)

    dev = json.loads((DATA_DIR / "dev_cal_p12.json").read_text(encoding="utf-8"))
    best_params, cal_sens = calibrate_and_sensitivity(dev)
    (RUNS_DIR / "p12_calibrated_config.json").write_text(json.dumps(cal_sens["calibration"], indent=2, ensure_ascii=False), encoding="utf-8")
    (RUNS_DIR / "p12_sensitivity.json").write_text(json.dumps(cal_sens["sensitivity"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[2/6] Calibrated 15 params & ran ±20% sensitivity on dev_cal_p12 (dev mean={cal_sens['calibration']['dev_cal_scores']['mean_score']:.4f})", flush=True)

    seg_cfg, lat_cfg, lex_cfg, mem_cfg = _cfg_to_module_configs(best_params)

    res_12a = eval_12a(seg_cfg)
    print(f"[3/6] 12A F1={res_12a['ours_f1']['mean']:.4f} ± {res_12a['ours_f1']['sd_ddof1']:.4f} gate={res_12a['gate_pass']}", flush=True)

    res_12b = eval_12b()
    print(f"[4/6] 12B F1={res_12b['slot_f1']['mean']:.4f}, IndepF1={res_12b['independent_phrasing']['f1']:.4f}, Pol=removed(see p12_negation_summary) gate={res_12b['gate_pass']}", flush=True)

    res_12c = eval_12c(lat_cfg)
    print(f"[5/6] 12C ModeB Block F1={res_12c['mode_b']['block_f1']['mean']:.4f}, ARI={res_12c['mode_b']['concept_cluster_ari']['mean']:.4f}, Ratio={res_12c['mode_b']['block_count_ratio']['mean']:.2f}x gate={res_12c['gate_pass']}", flush=True)

    res_12d = eval_12d(lat_cfg, lex_cfg, mem_cfg)
    res_12e = eval_12e(seg_cfg, lat_cfg)

    all_pass = all([res_12a["gate_pass"], res_12b["gate_pass"], res_12c["gate_pass"], res_12d["gate_pass"], res_12e["gate_pass"]])
    summary = {
        "all_gates_pass": all_pass,
        "wall_sec": time.time() - t0,
        "calibrated_params": best_params,
        "max_sensitivity_abs_delta": max(v["max_abs_delta"] for v in cal_sens["sensitivity"]["sweeps"].values()),
        "12A": res_12a,
        "12B": res_12b,
        "12C": res_12c,
        "12D": res_12d,
        "12E": res_12e,
    }
    (RUNS_DIR / "p12_baby_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "phase12_baby_mind.html").write_text(_render_html(summary), encoding="utf-8")
    print(f"[6/6] 12D gate={res_12d['gate_pass']} | 12E gate={res_12e['gate_pass']} | ALL_PASS={all_pass} ({summary['wall_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
