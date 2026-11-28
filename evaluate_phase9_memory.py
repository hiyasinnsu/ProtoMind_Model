"""Phase 9 (Task 9-4): Full 3-seed evaluation (`42, 43, 44`) + minimal PCA SVG HTML (`outputs/phase9_memory_space.html`).

Run:
  python -X utf8 evaluate_phase9_memory.py --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.assoc_language import all_entry_sentences, encode_assoc_text, sample_fuzzy_cue
from models.assoc_language import (
    JapaneseAssocEncoder,
    query_fuzzy_with_system2,
    query_memory_by_japanese,
)
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine
from train_phase9_memory import _subspace_sep


def _exact_hits(pred: torch.Tensor, qy: torch.Tensor, qm: torch.Tensor) -> tuple[int, int]:
    hits = int((graph_exact_accuracy(pred, qy, qm) > 0.999).sum().item())
    return hits, int(qy.shape[0])


def evaluate_seed(seed: int, device: torch.device, collect_vis: bool = False) -> tuple[dict, dict | None]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck9 = torch.load(f"runs/p9_memory_s{seed}/best.pt", map_location="cpu", weights_only=False)
    enc = MemoryCoordEncoder().to(device).eval()
    enc.load_state_dict(ck9["model_state"])
    tau = float(ck9["tau_verify"])
    mem = AssociativeMemorySpace(vs, enc)

    ck_jp = torch.load(f"runs/p9_lang_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vocab = ck_jp["vocab"]
    max_len = int(ck_jp["max_len"])
    lang_net = JapaneseAssocEncoder(vocab_size=len(vocab), max_len=max_len).to(device).eval()
    lang_net.load_state_dict(ck_jp["model_state"])

    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    n_tot = int(spec["origin"].shape[0])
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    traces: list[dict] = []

    # 9A Subspace separation & ID retrieval (120 eps)
    id_ds = torch.load("data_graph/phase9/id_mem_test.pt", weights_only=True)
    with torch.no_grad():
        qo = enc(
            id_ds["support_x"].to(device),
            id_ds["support_y"].to(device),
            id_ds["support_edges"].to(device),
            id_ds["support_mask"].to(device),
        )
    sep_pre = _subspace_sep(qo["e_pre"], id_ds["cond_fam"].to(device))
    sep_delta = _subspace_sep(qo["e_delta"], id_ds["act_fam"].to(device))

    id_t5, id_ex, id_qt = 0, 0, 0
    for i in range(int(id_ds["support_x"].shape[0])):
        r = mem.retrieve_and_verify_single(
            id_ds["support_x"][i], id_ds["support_y"][i], id_ds["support_edges"][i], id_ds["support_mask"][i],
            id_ds["query_x"][i], id_ds["query_edges"][i], id_ds["query_mask"][i], top_k=10, tau_verify=tau,
        )
        id_t5 += int(int(id_ds["target_mem_idx"][i].item()) in r["top_k_ids"][:5])
        h, qt = _exact_hits(r["pred_qy"], id_ds["query_y"][i].to(device), id_ds["query_mask"][i].to(device))
        id_ex += h
        id_qt += qt

    # 9B 2-Hop Causal Chains (120 eps, ON vs OFF, <=64 pairs)
    ch = torch.load("data_graph/phase9/chain_assoc_test.pt", weights_only=True)
    ch_on, ch_off, ch_qt, max_pairs = 0, 0, 0, 0
    for i in range(int(ch["support_x"].shape[0])):
        qm, qy = ch["query_mask"][i].to(device), ch["query_y"][i].to(device)
        r_on = mem.retrieve_and_verify_chain(
            ch["support_x"][i], ch["support_y"][i], ch["support_edges"][i], ch["support_mask"][i],
            ch["query_x"][i], ch["query_edges"][i], ch["query_mask"][i], use_spreading=True, pair_budget=64, tau_verify=tau,
        )
        r_off = mem.retrieve_and_verify_chain(
            ch["support_x"][i], ch["support_y"][i], ch["support_edges"][i], ch["support_mask"][i],
            ch["query_x"][i], ch["query_edges"][i], ch["query_mask"][i], use_spreading=False, pair_budget=64, tau_verify=tau,
        )
        max_pairs = max(max_pairs, int(r_on["n_pairs_checked"]), int(r_off["n_pairs_checked"]))
        h1, qt1 = _exact_hits(r_on["pred_qy"], qy, qm)
        h0, _ = _exact_hits(r_off["pred_qy"], qy, qm)
        ch_on += h1
        ch_off += h0
        ch_qt += qt1
        if collect_vis and i == 1:
            t_gt = int(ch["target_mem_idx"][i].item())
            traces.append({
                "scenario": "9B 2-Hop Spreading Activation (Ep#1)",
                "status": f"ON:{r_on['status']} / OFF:{r_off['status']}",
                "detail": f"GT=({t_gt // 1000}, {t_gt % 1000}), ON pred={r_on['pair']} exact={h1}/{qt1} ({r_on['n_pairs_checked']} pairs), OFF pred={r_off['pair']} exact={h0}/{qt1}",
            })

    # 9D Pure-Neural Japanese Associative Querying (heldout OOD + fuzzy multimodal System-2)
    l_t5, l_t1, l_tot, name_hits, trunc_cnt = 0, 0, 0, 0, 0
    for i in range(n_base):
        for sh in all_entry_sentences(spec, i, split="heldout"):
            name_hits += int(mem.find_by_name(sh) is not None)
            ids, _, tr = query_memory_by_japanese(mem, lang_net, vocab, sh, device, top_k=5, max_len=max_len)
            trunc_cnt += int(tr)
            l_t5 += int(i in ids)
            l_t1 += int(ids[0] == i)
            l_tot += 1
            if collect_vis and len(traces) < 2 and i == 0:
                traces.append({
                    "scenario": "9D Held-out OOD Japanese Recall (Ep#0)",
                    "status": f"Top-1={ids[0]} (GT={i})",
                    "detail": f"Query='{sh}' | Top-5={ids} | name_match={mem.find_by_name(sh)}",
                })

    rng = np.random.default_rng(seed + 9400)
    fz_ex, fz_qt = 0, 0
    fz_trace_added = False
    for i in range(int(id_ds["support_x"].shape[0])):
        mid = int(id_ds["target_mem_idx"][i].item())
        if int(spec["kind"][mid].item()) != 0:
            continue
        r_gt = int(spec["gt_atomic_rule"][mid].item())
        ft, fkind = sample_fuzzy_cue(rng, r_gt // 14, r_gt % 14, split="heldout")
        _, tr_f = encode_assoc_text(ft, vocab, max_len=max_len)
        trunc_cnt += int(tr_f)
        res_f = query_fuzzy_with_system2(
            mem, lang_net, vocab, ft,
            id_ds["support_x"][i], id_ds["support_y"][i], id_ds["support_edges"][i], id_ds["support_mask"][i],
            id_ds["query_x"][i], id_ds["query_edges"][i], id_ds["query_mask"][i],
            device=device, top_k=18, tau_verify=tau, max_len=max_len,
        )
        hf, qtf = _exact_hits(res_f["pred_qy"], id_ds["query_y"][i].to(device), id_ds["query_mask"][i].to(device))
        fz_ex += hf
        fz_qt += qtf
        if collect_vis and not fz_trace_added and hf == qtf:
            fz_trace_added = True
            traces.append({
                "scenario": "9D Fuzzy Japanese + 1 Visual Board System-2",
                "status": res_f["status"],
                "detail": f"Cue({fkind})='{ft}' | Verified mem_id={res_f['mem_id']} (GT={mid}) | exact={hf}/{qtf}",
            })

    # Dynamic OOD insertion WITHOUT retraining -> 9A ood_dynamic_test (90 eps)
    for i in range(n_base, n_tot):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="dynamic")
    mem.rebuild_associative_graph()

    ood_ds = torch.load("data_graph/phase9/ood_dynamic_test.pt", weights_only=True)
    ood_t5, ood_ex, ood_qt = 0, 0, 0
    for i in range(int(ood_ds["support_x"].shape[0])):
        r = mem.retrieve_and_verify_single(
            ood_ds["support_x"][i], ood_ds["support_y"][i], ood_ds["support_edges"][i], ood_ds["support_mask"][i],
            ood_ds["query_x"][i], ood_ds["query_edges"][i], ood_ds["query_mask"][i], top_k=10, tau_verify=tau,
        )
        tgt = int(ood_ds["target_mem_idx"][i].item())
        ood_t5 += int(tgt in r["top_k_ids"][:5])
        ho, qto = _exact_hits(r["pred_qy"], ood_ds["query_y"][i].to(device), ood_ds["query_mask"][i].to(device))
        ood_ex += ho
        ood_qt += qto
        if collect_vis and i == 0:
            traces.append({
                "scenario": "9A Dynamic Online OOD Insertion (No Retrain)",
                "status": r["status"],
                "detail": f"GT={tgt} ({mem.entries[tgt].kind}), Top-5={r['top_k_ids'][:5]}, Verified mem_id={r['mem_id']}, exact={ho}/{qto}",
            })

    # 9C Absent / Contradictory Rejection (60 eps)
    ab_ds = torch.load("data_graph/phase9/absent_distractor_test.pt", weights_only=True)
    rej = 0
    for i in range(int(ab_ds["support_x"].shape[0])):
        r = mem.retrieve_and_verify_single(
            ab_ds["support_x"][i], ab_ds["support_y"][i], ab_ds["support_edges"][i], ab_ds["support_mask"][i],
            ab_ds["query_x"][i], ab_ds["query_edges"][i], ab_ds["query_mask"][i], top_k=10, tau_verify=tau,
        )
        rej += int(r["status"] == "NO_MATCH")
        if collect_vis and i == 0:
            traces.append({
                "scenario": "9C Absent Distractor Guard (System-2)",
                "status": r["status"],
                "detail": f"Top-5 near-neighbors={r['top_k_ids'][:5]} -> Rejected (best_mm={r['best_mm']}, best_err={r['best_err']:.3f} >= tau={tau:.3f})",
            })

    n_atom = sum(1 for e in mem.entries if e.kind == "atomic")
    vis_payload = None
    if collect_vis:
        assert mem._M_coord is not None
        coords = mem._M_coord.detach().cpu()
        coords_c = coords - coords.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(coords_c, full_matrices=False)
        xy = (coords_c @ vt[:2].T).numpy()
        pts = [
            {
                "x": float(xy[i, 0]),
                "y": float(xy[i, 1]),
                "kind": mem.entries[i].kind,
                "origin": mem.entries[i].origin,
                "name": mem.entries[i].name,
            }
            for i in range(len(mem.entries))
        ]
        vis_payload = {"points": pts, "traces": traces}

    vram_gb = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    res = {
        "seed": seed,
        "tau_verify": tau,
        "peak_vram_gb": vram_gb,
        "9A": {
            "sep_pre": sep_pre,
            "sep_delta": sep_delta,
            "id_top5": id_t5 / float(id_ds["support_x"].shape[0]),
            "id_exact": id_ex / float(id_qt),
            "ood_dyn_top5": ood_t5 / float(ood_ds["support_x"].shape[0]),
            "ood_dyn_exact": ood_ex / float(ood_qt),
        },
        "9B": {
            "chain_on_exact": ch_on / float(ch_qt),
            "chain_off_exact": ch_off / float(ch_qt),
            "chain_on_vs_off_gain": (ch_on - ch_off) / float(ch_qt),
            "max_pairs_checked": max_pairs,
            "chain_pair_ratio": 64.0 / float(max(1, n_atom * (n_atom - 1))),
        },
        "9C": {
            "absent_reject_rate": rej / float(ab_ds["support_x"].shape[0]),
        },
        "9D": {
            "lang_ood_top5": l_t5 / float(l_tot),
            "lang_ood_top1": l_t1 / float(l_tot),
            "lang_fuzzy_exact": fz_ex / float(fz_qt),
            "name_match_rate": name_hits / float(l_tot),
            "truncation_count": trunc_cnt,
        },
    }
    return res, vis_payload


def _write_plain_html(vis: dict, summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = vis["points"]
    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    dx = max(1e-6, x_max - x_min)
    dy = max(1e-6, y_max - y_min)

    colors = {"atomic": "#1f77b4", "compound": "#2ca02c", "if_branch": "#d62728"}
    circles = []
    for p in pts:
        cx = 30.0 + ((p["x"] - x_min) / dx) * 580.0
        cy = 30.0 + ((p["y"] - y_min) / dy) * 340.0
        col = colors.get(p["kind"], "#555")
        if p["origin"] == "dynamic":
            circles.append(
                f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='5' fill='none' stroke='{col}' stroke-width='2'>"
                f"<title>{html.escape(p['name'])} ({p['kind']}, {p['origin']})</title></circle>"
            )
        else:
            circles.append(
                f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='4' fill='{col}' opacity='0.85'>"
                f"<title>{html.escape(p['name'])} ({p['kind']}, {p['origin']})</title></circle>"
            )

    rows = "\n".join(
        f"<tr><td>{html.escape(t['scenario'])}</td><td>{html.escape(t['status'])}</td>"
        f"<td>{html.escape(t['detail'])}</td></tr>"
        for t in vis["traces"]
    )
    m = summary["mean"]
    doc = (
        "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
        "<title>Phase 9 Associative Memory Space</title></head><body>"
        "<h1>Phase 9 R^96 Associative Memory Space (3-Seed Mean)</h1>"
        f"<p>9A Sep(pre/delta): {m['sep_pre']:.3f} / {m['sep_delta']:.3f} | "
        f"ID Top5/Exact: {m['id_top5']:.3f} / {m['id_exact']:.3f} | "
        f"OOD Dyn Top5/Exact: {m['ood_dyn_top5']:.3f} / {m['ood_dyn_exact']:.3f}</p>"
        f"<p>9B Chain Spreading ON: {m['chain_on_exact']:.3f} vs OFF: {m['chain_off_exact']:.3f} "
        f"(+{m['chain_on_vs_off_gain']:.3f}, budget ratio={m['chain_pair_ratio']:.4f})</p>"
        f"<p>9C Absent Reject: {m['absent_reject_rate']:.3f} | "
        f"9D Japanese OOD Top5/Top1: {m['lang_ood_top5']:.3f} / {m['lang_ood_top1']:.3f} | "
        f"Fuzzy+Sys2: {m['lang_fuzzy_exact']:.3f} | NameMatch: {m['name_match_rate']:.3f} | "
        f"Peak VRAM: {m['peak_vram_gb']:.3f} GB</p>"
        "<h2>2D PCA Projection of 192 Memories (Filled=Base, Ring=Dynamic OOD; Blue=Atomic, Green=Compound, Red=IfBranch)</h2>"
        "<svg width='640' height='400' style='border:1px solid #ccc'>"
        + "".join(circles)
        + "</svg>"
        "<h2>Verification Traces (Seed 42)</h2>"
        "<table border='1' cellpadding='6' cellspacing='0'>"
        "<tr><th>Scenario</th><th>Status</th><th>Detail</th></tr>"
        f"{rows}</table></body></html>"
    )
    path.write_text(doc, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_seed = []
    vis_s42 = None
    t0 = time.time()
    for idx, s in enumerate(args.seeds):
        r, vis = evaluate_seed(s, device=device, collect_vis=(idx == 0))
        per_seed.append(r)
        if idx == 0:
            vis_s42 = vis
        print(
            f"[eval s{s}] 9A sep=({r['9A']['sep_pre']:.3f},{r['9A']['sep_delta']:.3f}) "
            f"id=({r['9A']['id_top5']:.3f},{r['9A']['id_exact']:.3f}) "
            f"ood=({r['9A']['ood_dyn_top5']:.3f},{r['9A']['ood_dyn_exact']:.3f}) | "
            f"9B on={r['9B']['chain_on_exact']:.3f} off={r['9B']['chain_off_exact']:.3f} (+{r['9B']['chain_on_vs_off_gain']:.3f}) | "
            f"9C rej={r['9C']['absent_reject_rate']:.3f} | "
            f"9D jp5={r['9D']['lang_ood_top5']:.3f} jp1={r['9D']['lang_ood_top1']:.3f} fz={r['9D']['lang_fuzzy_exact']:.3f} "
            f"vram={r['peak_vram_gb']:.3f}GB",
            flush=True,
        )

    mean = {
        "sep_pre": float(np.mean([r["9A"]["sep_pre"] for r in per_seed])),
        "sep_delta": float(np.mean([r["9A"]["sep_delta"] for r in per_seed])),
        "id_top5": float(np.mean([r["9A"]["id_top5"] for r in per_seed])),
        "id_exact": float(np.mean([r["9A"]["id_exact"] for r in per_seed])),
        "ood_dyn_top5": float(np.mean([r["9A"]["ood_dyn_top5"] for r in per_seed])),
        "ood_dyn_exact": float(np.mean([r["9A"]["ood_dyn_exact"] for r in per_seed])),
        "chain_on_exact": float(np.mean([r["9B"]["chain_on_exact"] for r in per_seed])),
        "chain_off_exact": float(np.mean([r["9B"]["chain_off_exact"] for r in per_seed])),
        "chain_on_vs_off_gain": float(np.mean([r["9B"]["chain_on_vs_off_gain"] for r in per_seed])),
        "chain_pair_ratio": float(np.max([r["9B"]["chain_pair_ratio"] for r in per_seed])),
        "max_pairs_checked": float(np.max([r["9B"]["max_pairs_checked"] for r in per_seed])),
        "absent_reject_rate": float(np.mean([r["9C"]["absent_reject_rate"] for r in per_seed])),
        "lang_ood_top5": float(np.mean([r["9D"]["lang_ood_top5"] for r in per_seed])),
        "lang_ood_top1": float(np.mean([r["9D"]["lang_ood_top1"] for r in per_seed])),
        "lang_fuzzy_exact": float(np.mean([r["9D"]["lang_fuzzy_exact"] for r in per_seed])),
        "name_match_rate": float(np.max([r["9D"]["name_match_rate"] for r in per_seed])),
        "truncation_count": float(np.sum([r["9D"]["truncation_count"] for r in per_seed])),
        "peak_vram_gb": float(np.max([r["peak_vram_gb"] for r in per_seed])),
    }
    gates = {
        "9A_sep_pre_ge_0.45": mean["sep_pre"] >= 0.45,
        "9A_sep_delta_ge_0.45": mean["sep_delta"] >= 0.45,
        "9A_id_top5_ge_0.92": mean["id_top5"] >= 0.92,
        "9A_id_exact_ge_0.90": mean["id_exact"] >= 0.90,
        "9A_ood_top5_ge_0.85": mean["ood_dyn_top5"] >= 0.85,
        "9A_ood_exact_ge_0.85": mean["ood_dyn_exact"] >= 0.85,
        "9B_chain_on_ge_0.85": mean["chain_on_exact"] >= 0.85,
        "9B_gain_vs_off_ge_0.20": mean["chain_on_vs_off_gain"] >= 0.20,
        "9B_pair_ratio_lt_0.10": mean["chain_pair_ratio"] < 0.10 and mean["max_pairs_checked"] <= 64,
        "9C_absent_reject_ge_0.95": mean["absent_reject_rate"] >= 0.95,
        "9D_lang_ood_top5_ge_0.85": mean["lang_ood_top5"] >= 0.85,
        "9D_lang_ood_top1_ge_0.70": mean["lang_ood_top1"] >= 0.70,
        "9D_lang_fuzzy_exact_ge_0.88": mean["lang_fuzzy_exact"] >= 0.88,
        "9D_name_match_0": mean["name_match_rate"] == 0.0,
        "truncation_0": mean["truncation_count"] == 0.0,
        "vram_lt_2.5": mean["peak_vram_gb"] < 2.5,
    }
    summary = {
        "mean": mean,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "per_seed": per_seed,
        "elapsed_sec": time.time() - t0,
    }
    Path("runs").mkdir(parents=True, exist_ok=True)
    with open("runs/p9_memory_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    assert vis_s42 is not None
    _write_plain_html(vis_s42, summary, Path("outputs/phase9_memory_space.html"))
    print("GATES:", json.dumps(gates, indent=2))
    print("ALL_GATES_PASS:", summary["all_gates_pass"])


if __name__ == "__main__":
    main()
