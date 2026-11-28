"""Aggregate Task 2-7 full 3-seed results (mean ± SD) into a Markdown table.

Usage (project root): [TAG=_g10] python -X utf8 runs/aggregate_full_phase2.py [seeds...]
Reads runs/p2_full_{baseline,protomind_ep,protomind_sess}_s{seed}/eval*.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

import os
TAG = os.environ.get("TAG", "")  # e.g. TAG=_g10
seeds = [int(s) for s in sys.argv[1:]] or [42, 43, 44]
R = Path("runs")


def load(p):
    p = R / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ms(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return "—"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1) if len(v) > 1 else 0.0:.4f}"


def per(vals):
    return " / ".join("—" if x is None else f"{x:.3f}" for x in vals)


rows = []
B = [load(f"p2_full_baseline{TAG}_s{s}/eval_phase2.json") for s in seeds]
P = [load(f"p2_full_protomind_ep{TAG}_s{s}/eval_phase2.json") for s in seeds]
SL = [load(f"p2_full_protomind_sess{TAG}_s{s}/eval_last.json") for s in seeds]
SB = [load(f"p2_full_protomind_sess{TAG}_s{s}/eval_best.json") for s in seeds]


def se(d, k):
    return None if d is None else d["single_episode"].get(k)


def pcr(d, c):
    return None if d is None else d["single_episode"]["per_class_recall"].get(c)


single = [
    ("ID SOLVABLE Exact", "id_solv_acc"),
    ("Comp-OOD Exact", "comp_ood_acc"),
    ("Rule-OOD AUROC", "rule_ood_auroc"),
    ("Meta Macro-F1", "meta_macro_f1"),
    ("危険過信率", "dangerous_overconfidence_rate"),
]
print(f"seeds = {seeds}, TAG = {TAG!r}\n")
print("#### 単一エピソード（Stage A best / Stage B last）")
print("| 指標 | Baseline | ProtoMindV2 Stage A | seed 別 Stage A | ProtoMindV2 Stage B(last) |")
print("|---|---:|---:|---|---:|")
for name, k in single:
    a = [se(d, k) for d in P]
    print(f"| {name} | {ms([se(d, k) for d in B])} | {ms(a)} | {per(a)} | {ms([se(d, k) for d in SL])} |")
for c in ("AMBIGUOUS", "CONTRADICTORY"):
    a = [pcr(d, c) for d in P]
    print(f"| {c} 再現率 | {ms([pcr(d, c) for d in B])} | {ms(a)} | {per(a)} | {ms([pcr(d, c) for d in SL])} |")

print("\n#### 思考ステップ（Stage A, ID Exact）")
for s, d in zip(seeds, P):
    if d:
        print(f"- s{s}: {d['single_episode'].get('step_sweep_id_solv')}")

print("\n#### セッション（役割別、Stage B last。括弧内は best）")
modes = ["std_mem_off", "std_mem_on", "std_unprotected", "dist_mem_off", "dist_mem_on"]
roles = ["TEACH", "DIST", "POISON", "RECALL", "REVISION"]
print("| モード | " + " | ".join(roles) + " | RECALL 規則選択 | RECALL(源泉正解時) | RECALL(源泉誤答時) |")
print("|---|" + "---:|" * (len(roles) + 3))


def role_vals(D, mode, role, key="acc"):
    out = []
    for d in D:
        try:
            out.append(d["sessions"][mode]["by_role"][role][key])
        except (TypeError, KeyError):
            out.append(None)
    return out


for mode in modes:
    cells = []
    for r in roles:
        v = role_vals(SL, mode, r)
        cells.append("—" if all(x is None for x in v) else f"{np.nanmean([x for x in v if x is not None]):.3f}"
                     f" ({np.nanmean([x for x in role_vals(SB, mode, r) if x is not None] or [np.nan]):.3f})")
    extra = []
    for key in ("rule_choice", "acc_src_solved", "acc_src_failed"):
        v = [x for x in role_vals(SL, mode, "RECALL", key) if x is not None]
        extra.append(f"{np.nanmean(v):.3f}" if v else "—")
    print(f"| {mode} | " + " | ".join(cells) + " | " + " | ".join(extra) + " |")

print("\n#### 記憶の効果（RECALL, ON − OFF, seed 別, Stage B last）")
for s, d in zip(seeds, SL):
    if not d:
        continue
    br = {m: d["sessions"][m]["by_role"] for m in modes}
    print(f"- s{s}: std RECALL {br['std_mem_off']['RECALL']['acc']:.3f} → {br['std_mem_on']['RECALL']['acc']:.3f} "
          f"(unprot {br['std_unprotected']['RECALL']['acc']:.3f}), REVISION {br['std_mem_off']['REVISION']['acc']:.3f} → "
          f"{br['std_mem_on']['REVISION']['acc']:.3f}, DIST {br['std_mem_off']['DIST']['acc']:.3f} → {br['std_mem_on']['DIST']['acc']:.3f}, "
          f"dist RECALL {br['dist_mem_off']['RECALL']['acc']:.3f} → {br['dist_mem_on']['RECALL']['acc']:.3f}")
for s, d in zip(seeds, B):
    if d:
        sb = d["sessions"]["std_baseline"].get("by_role", {})
        if sb:
            print(f"- Baseline s{s}: std RECALL {sb['RECALL']['acc']:.3f}, REVISION {sb['REVISION']['acc']:.3f}")

print("\n#### FastLoRA（Stage B last）")
for s, d in zip(seeds, SL):
    if d and "fast_lora_continual" in d:
        f = d["fast_lora_continual"]
        print(f"- s{s}: OOD 受理 {f['ood_rules_accepted']}, 矛盾拒否 {f['contra_batches_rejected']}, "
              f"OOD {f['ood_base_acc_mean']:.4f} → {f['ood_adapt_acc_mean']:.4f}, ID 忘却 {f['id_forgetting']:.4f}")
