"""Phase 10 (Task 10-4): Full 3-seed evaluation (`42, 43, 44`) + ProtoMindV3 horizon probe + minimal HTML.

Run:
  python -X utf8 evaluate_phase10_abstraction.py --seeds 42 43 44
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
from env_graph.perception_world import SensorPhysics
from env_graph.situation_language import encode_situation_text, sample_situation_sentences
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.protomind_v2 import ProtoMindV2
from models.scene_abstractor import (
    SceneAbstractor,
    induce_and_predict_raw_episode,
    pack_salient_graph,
    retrieve_raw_memory_chain,
    retrieve_raw_memory_single,
    score_raw_prediction_exact,
)
from models.situation_language import SituationLangAbstractor, query_situation_to_raw_scene, query_situation_top_k
from models.version_space import VersionSpaceEngine


@torch.no_grad()
def _eval_10a_metrics(abs_net: SceneAbstractor, ds: dict[str, torch.Tensor], device: torch.device) -> dict[str, float]:
    """Evaluate clutter F1, attr accuracy & causal-edge accuracy across BOTH support pairs & query frames."""
    B, K, M, _ = ds["s_obs_x"].shape
    Q = ds["q_obs_x"].shape[1]
    tp = fp = fn = 0
    attr_ok = attr_tot = 0
    edge_ok = edge_tot = 0
    eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)

    # Support pairs (chunked)
    sx = ds["s_obs_x"].reshape(-1, M, 32)
    sy = ds["s_obs_y"].reshape(-1, M, 32)
    rx = ds["s_rel_x"].reshape(-1, M, M, 12)
    ry = ds["s_rel_y"].reshape(-1, M, M, 12)
    sm = ds["s_obs_mask"].reshape(-1, M).bool()
    ssal = ds["s_gt_sal_mask"].reshape(-1, M).bool()
    sgx = ds["s_gt_x_full"].reshape(-1, M, 4)
    sgy = ds["s_gt_y_full"].reshape(-1, M, 4)
    sge = ds["s_gt_e_full"].reshape(-1, M, M)

    for st in range(0, sx.shape[0], 64):
        ed = st + 64
        out = abs_net.forward_pair(sx[st:ed].to(device), sy[st:ed].to(device), rx[st:ed].to(device), ry[st:ed].to(device), sm[st:ed].to(device))
        sal_d = ssal[st:ed].to(device)
        m_d = sm[st:ed].to(device)
        ps = (torch.sigmoid(out["sal_p"]) > 0.5) & m_d
        tp += int((ps & sal_d).sum().item())
        fp += int((ps & (~sal_d) & m_d).sum().item())
        fn += int(((~ps) & sal_d).sum().item())
        attr_ok += int((out["nx_p"].argmax(-1)[sal_d] == sgx[st:ed].to(device)[sal_d]).sum().item())
        attr_ok += int((out["ny_p"].argmax(-1)[sal_d] == sgy[st:ed].to(device)[sal_d]).sum().item())
        attr_tot += 2 * int(sgx[st:ed].to(device)[sal_d].numel())
        ep = (sal_d.unsqueeze(2) & sal_d.unsqueeze(1)) & (~eye)
        edge_ok += int((out["e_p"].argmax(-1)[ep] == sge[st:ed].to(device)[ep]).sum().item())
        edge_tot += int(ep.sum().item())

    # Query single frames (chunked)
    qx = ds["q_obs_x"].reshape(-1, M, 32)
    qr = ds["q_rel_x"].reshape(-1, M, M, 12)
    qm = ds["q_obs_mask"].reshape(-1, M).bool()
    qsal = ds["q_gt_sal_mask"].reshape(-1, M).bool()
    qgx = ds["q_gt_x_full"].reshape(-1, M, 4)
    qge = ds["q_gt_e_full"].reshape(-1, M, M)

    for st in range(0, qx.shape[0], 64):
        ed = st + 64
        fq = abs_net.encode_scene(qx[st:ed].to(device), qr[st:ed].to(device), qm[st:ed].to(device))
        sal_d = qsal[st:ed].to(device)
        m_d = qm[st:ed].to(device)
        ps = (torch.sigmoid(fq["sal_logits"]) > 0.5) & m_d
        tp += int((ps & sal_d).sum().item())
        fp += int((ps & (~sal_d) & m_d).sum().item())
        fn += int(((~ps) & sal_d).sum().item())
        attr_ok += int((fq["node_logits"].argmax(-1)[sal_d] == qgx[st:ed].to(device)[sal_d]).sum().item())
        attr_tot += int(qgx[st:ed].to(device)[sal_d].numel())
        ep = (sal_d.unsqueeze(2) & sal_d.unsqueeze(1)) & (~eye)
        edge_ok += int((fq["edge_logits"].argmax(-1)[ep] == qge[st:ed].to(device)[ep]).sum().item())
        edge_tot += int(ep.sum().item())

    del B, K, Q
    return {
        "clutter_f1": (2.0 * tp) / max(1, 2 * tp + fp + fn),
        "attr_acc": attr_ok / max(1, attr_tot),
        "edge_acc": edge_ok / max(1, edge_tot),
    }


def evaluate_seed(seed: int, device: torch.device, collect_vis: bool = False) -> tuple[dict, list[dict]]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck9 = torch.load(f"runs/p9_memory_s{seed}/best.pt", map_location="cpu", weights_only=False)
    enc9 = MemoryCoordEncoder().to(device).eval()
    enc9.load_state_dict(ck9["model_state"])
    tau9 = float(ck9["tau_verify"])
    mem = AssociativeMemorySpace(vs, enc9)
    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    ck10 = torch.load(f"runs/p10_abstractor_s{seed}/best.pt", map_location="cpu", weights_only=False)
    abs_net = SceneAbstractor().to(device).eval()
    abs_net.load_state_dict(ck10["model_state"])

    ck_l = torch.load(f"runs/p10_lang_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vocab = ck_l["vocab"]
    max_len = int(ck_l["max_len"])
    sit_net = SituationLangAbstractor(vocab_size=len(vocab), max_len=max_len).to(device).eval()
    sit_net.load_state_dict(ck_l["model_state"])

    traces: list[dict] = []

    # 10A
    id_ds = torch.load("data_graph/phase10/id_scene_test.pt", weights_only=True)
    ood_ds = torch.load("data_graph/phase10/ood_shift_clutter_test.pt", weights_only=True)
    m_10a_id = _eval_10a_metrics(abs_net, id_ds, device)
    m_10a_ood = _eval_10a_metrics(abs_net, ood_ds, device)

    # 10B-1 raw_id_exact & raw_ood_exact
    def _eval_raw_rule_ds(ds: dict[str, torch.Tensor]) -> float:
        hits = tot = 0
        Q = ds["q_obs_x"].shape[1]
        for b in range(int(ds["s_obs_x"].shape[0])):
            r = induce_and_predict_raw_episode(
                abs_net, vs,
                ds["s_obs_x"][b], ds["s_obs_y"][b], ds["s_rel_x"][b], ds["s_rel_y"][b], ds["s_obs_mask"][b],
                ds["q_obs_x"][b], ds["q_rel_x"][b], ds["q_obs_mask"][b],
                use_topdown=True,
            )
            for q in range(Q):
                hits += int(score_raw_prediction_exact(r["pred_qy"][q], r["q_sels"][q], ds["q_gt_y_full"][b, q], ds["q_gt_sal_mask"][b, q]))
                tot += 1
        return hits / max(1, tot)

    raw_id_exact = _eval_raw_rule_ds(id_ds)
    raw_ood_exact = _eval_raw_rule_ds(ood_ds)

    # 10B-2 heavy_occlusion Top-Down vs Bottom-Up
    occ_ds = torch.load("data_graph/phase10/heavy_occlusion_test.pt", weights_only=True)
    td_h = bu_h = occ_tot = 0
    for b in range(int(occ_ds["s_obs_x"].shape[0])):
        r_td = induce_and_predict_raw_episode(
            abs_net, vs,
            occ_ds["s_obs_x"][b], occ_ds["s_obs_y"][b], occ_ds["s_rel_x"][b], occ_ds["s_rel_y"][b], occ_ds["s_obs_mask"][b],
            occ_ds["q_obs_x"][b], occ_ds["q_rel_x"][b], occ_ds["q_obs_mask"][b],
            use_topdown=True,
        )
        r_bu = induce_and_predict_raw_episode(
            abs_net, vs,
            occ_ds["s_obs_x"][b], occ_ds["s_obs_y"][b], occ_ds["s_rel_x"][b], occ_ds["s_rel_y"][b], occ_ds["s_obs_mask"][b],
            occ_ds["q_obs_x"][b], occ_ds["q_rel_x"][b], occ_ds["q_obs_mask"][b],
            use_topdown=False,
        )
        ep_td = ep_bu = 0
        for q in range(4):
            ok_td = int(score_raw_prediction_exact(r_td["pred_qy"][q], r_td["q_sels"][q], occ_ds["q_gt_y_full"][b, q], occ_ds["q_gt_sal_mask"][b, q]))
            ok_bu = int(score_raw_prediction_exact(r_bu["pred_qy"][q], r_bu["q_sels"][q], occ_ds["q_gt_y_full"][b, q], occ_ds["q_gt_sal_mask"][b, q]))
            td_h += ok_td; bu_h += ok_bu; occ_tot += 1
            ep_td += ok_td; ep_bu += ok_bu
        if collect_vis and ep_td == 4 and ep_bu == 0 and len(traces) < 1:
            traces.append({
                "scenario": f"10B Heavy Occlusion Top-Down Repair (Ep#{b})",
                "status": f"TD:{r_td['status']} (4/4) vs BU:{r_bu['status']} (0/4)",
                "detail": f"TD hyp={r_td['hyp'].desc if r_td['hyp'] else None} | Cluttered Query slots={r_td['q_sels'][0]}",
            })

    # 10B-3 raw_mem_test & raw_chain_test
    rm_ds = torch.load("data_graph/phase10/raw_mem_test.pt", weights_only=True)
    rm_h = rm_tot = 0
    for b in range(int(rm_ds["s_obs_x"].shape[0])):
        r_m = retrieve_raw_memory_single(
            abs_net, mem,
            rm_ds["s_obs_x"][b], rm_ds["s_obs_y"][b], rm_ds["s_rel_x"][b], rm_ds["s_rel_y"][b], rm_ds["s_obs_mask"][b],
            rm_ds["q_obs_x"][b], rm_ds["q_rel_x"][b], rm_ds["q_obs_mask"][b],
            tau_verify=tau9,
        )
        for q in range(4):
            rm_h += int(score_raw_prediction_exact(r_m["pred_qy"][q], r_m["q_sels"][q], rm_ds["q_gt_y_full"][b, q], rm_ds["q_gt_sal_mask"][b, q]))
            rm_tot += 1

    rc_ds = torch.load("data_graph/phase10/raw_chain_test.pt", weights_only=True)
    rc_h = rc_tot = max_pairs = 0
    for b in range(int(rc_ds["s_obs_x"].shape[0])):
        r_ch = retrieve_raw_memory_chain(
            abs_net, mem,
            rc_ds["s_obs_x"][b], rc_ds["s_obs_y"][b], rc_ds["s_rel_x"][b], rc_ds["s_rel_y"][b], rc_ds["s_obs_mask"][b],
            rc_ds["q_obs_x"][b], rc_ds["q_rel_x"][b], rc_ds["q_obs_mask"][b],
            pair_budget=64, tau_verify=tau9,
        )
        max_pairs = max(max_pairs, int(r_ch["n_pairs_checked"]))
        ep_ok = 0
        for q in range(4):
            ok = int(score_raw_prediction_exact(r_ch["pred_qy"][q], r_ch["q_sels"][q], rc_ds["q_gt_y_full"][b, q], rc_ds["q_gt_sal_mask"][b, q]))
            rc_h += ok; rc_tot += 1; ep_ok += ok
        if collect_vis and b == 1:
            t_gt = int(rc_ds["target_mem_idx"][b].item())
            traces.append({
                "scenario": "10B Raw Cluttered 2-Hop Chain (Ep#1)",
                "status": f"{r_ch['status']} ({ep_ok}/4)",
                "detail": f"GT=({t_gt // 1000}, {t_gt % 1000}) | Pred={r_ch['pair']} | pairs={r_ch['n_pairs_checked']}",
            })

    # 10B-4 raw_contra_test (ep_type=0 rule contradictions; ep_type=1 absent memory)
    ctr_ds = torch.load("data_graph/phase10/raw_contra_test.pt", weights_only=True)
    rej_h = rej_tot = 0
    for b in range(int(ctr_ds["s_obs_x"].shape[0])):
        if int(ctr_ds["ep_type"][b].item()) == 0:
            rc = induce_and_predict_raw_episode(
                abs_net, vs,
                ctr_ds["s_obs_x"][b], ctr_ds["s_obs_y"][b], ctr_ds["s_rel_x"][b], ctr_ds["s_rel_y"][b], ctr_ds["s_obs_mask"][b],
                ctr_ds["q_obs_x"][b], ctr_ds["q_rel_x"][b], ctr_ds["q_obs_mask"][b],
                use_topdown=True,
            )
            hit = int(rc["status"] == "CONTRADICTORY")
            st_lbl = rc["status"]
        else:
            rm_c = retrieve_raw_memory_single(
                abs_net, mem,
                ctr_ds["s_obs_x"][b], ctr_ds["s_obs_y"][b], ctr_ds["s_rel_x"][b], ctr_ds["s_rel_y"][b], ctr_ds["s_obs_mask"][b],
                ctr_ds["q_obs_x"][b], ctr_ds["q_rel_x"][b], ctr_ds["q_obs_mask"][b],
                tau_verify=tau9,
            )
            hit = int(rm_c["status"] == "NO_MATCH")
            st_lbl = rm_c["status"]
        rej_h += hit; rej_tot += 1
        if collect_vis and b == 0:
            traces.append({
                "scenario": "10B Raw Contradiction Guard (Ep#0)",
                "status": st_lbl,
                "detail": "Rejected contradictory noisy support without hallucinating repair",
            })

    # 10C Verbose/noisy Japanese situation abstraction + cluttered raw scene
    physics = SensorPhysics(seed=10001)
    rng = np.random.default_rng(10400 + seed)
    l_t5 = l_tot = l_ex = l_ex_tot = name_hits = trunc_cnt = unk_cnt = 0
    unk_id = vocab["<unk>"]
    for i in range(n_base):
        for idx_s, sh in enumerate(sample_situation_sentences(spec, i, split="heldout")[:2]):
            name_hits += int(mem.find_by_name(sh) is not None)
            ids_chk, tr_chk = encode_situation_text(sh, vocab, max_len=max_len)
            trunc_cnt += int(tr_chk)
            unk_cnt += int(unk_id in ids_chk)
            top_ids, _, tr = query_situation_top_k(sit_net, mem, vocab, sh, device, top_k=5, max_len=max_len)
            trunc_cnt += int(tr)
            l_t5 += int(i in top_ids)
            l_tot += 1
            if idx_s == 0:
                r_s = physics.render_scene_pair(spec["sx"][i, 0].numpy(), spec["sy"][i, 0].numpy(), spec["se"][i, 0].numpy(), spec["sm"][i, 0].numpy(), rng)
                r_q = physics.render_single_scene(spec["sx"][i, 1].numpy(), spec["sy"][i, 1].numpy(), spec["se"][i, 1].numpy(), spec["sm"][i, 1].numpy(), rng, occ_node=0.0, occ_edge=0.0)
                res_s = query_situation_to_raw_scene(
                    sit_net, vocab, sh, abs_net, mem,
                    torch.from_numpy(r_q["obs_x"]), torch.from_numpy(r_q["rel_x"]), torch.from_numpy(r_q["obs_mask"]),
                    sx_obs=torch.from_numpy(r_s["obs_x"]), sy_obs=torch.from_numpy(r_s["obs_y"]),
                    se_x=torch.from_numpy(r_s["rel_x"]), se_y=torch.from_numpy(r_s["rel_y"]), sm_obs=torch.from_numpy(r_s["obs_mask"]),
                    device=device, max_len=max_len,
                )
                ok_s = int(score_raw_prediction_exact(res_s["pred_qy"][0], res_s["q_sels"][0], torch.from_numpy(r_q["gt_y_full"]), torch.from_numpy(r_q["gt_sal_mask"])))
                l_ex += ok_s; l_ex_tot += 1
                if collect_vis and i == 0:
                    traces.append({
                        "scenario": "10C Verbose Noisy Japanese -> Cluttered Query (Id#0)",
                        "status": f"mem_id={res_s['mem_id']} exact={ok_s}",
                        "detail": f"Text='{sh}' | name_match={mem.find_by_name(sh)} | Top-5={top_ids}",
                    })

    # 10D ProtoMindV3 Horizon Probe (`beyond_v2_probe.pt`: N_causal=10 + continuous diffusion)
    v3_ds = torch.load("data_graph/phase10/beyond_v2_probe.pt", weights_only=True)
    # Check SceneAbstractor native capacity on N_causal=10 (M=16) without any MAX_ENTITIES=8 cap
    v3_s_ds = {
        k: v3_ds[k]
        for k in (
            "s_obs_x", "s_obs_y", "s_rel_x", "s_rel_y", "s_obs_mask",
            "s_gt_x_full", "s_gt_y_full", "s_gt_e_full", "s_gt_sal_mask",
            "q_obs_x", "q_rel_x", "q_obs_mask",
            "q_gt_x_full", "q_gt_y_full", "q_gt_e_full", "q_gt_sal_mask",
        )
    }
    m_10d_native = _eval_10a_metrics(abs_net, v3_s_ds, device)
    # Check ProtoMindV2 exact rate when forced through MAX_ENTITIES=8 packing on N_causal=10
    v2_trunc_hits = v2_trunc_tot = 0
    for b in range(int(v3_ds["s_obs_x"].shape[0])):
        r10 = induce_and_predict_raw_episode(
            abs_net, vs,
            v3_ds["s_obs_x"][b], v3_ds["s_obs_y"][b], v3_ds["s_rel_x"][b], v3_ds["s_rel_y"][b], v3_ds["s_obs_mask"][b],
            v3_ds["q_obs_x"][b], v3_ds["q_rel_x"][b], v3_ds["q_obs_mask"][b],
            use_topdown=True,
        )
        for q in range(2):
            v2_trunc_hits += int(score_raw_prediction_exact(r10["pred_qy"][q], r10["q_sels"][q], v3_ds["q_gt_y_full"][b, q], v3_ds["q_gt_sal_mask"][b, q]))
            v2_trunc_tot += 1
    cont_ey = v3_ds["cont_ey"]
    quant_ey = cont_ey.round().clamp(0.0, 3.0)
    cont_quant_mse = float(((cont_ey - quant_ey) ** 2).mean().item())

    vram_gb = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
    out = {
        "seed": seed,
        "peak_vram_gb": vram_gb,
        "10A": {
            "id_clutter_f1": m_10a_id["clutter_f1"],
            "id_attr_acc": m_10a_id["attr_acc"],
            "id_edge_acc": m_10a_id["edge_acc"],
            "ood_clutter_f1": m_10a_ood["clutter_f1"],
            "ood_attr_acc": m_10a_ood["attr_acc"],
            "ood_edge_acc": m_10a_ood["edge_acc"],
        },
        "10B": {
            "raw_id_exact": raw_id_exact,
            "raw_ood_exact": raw_ood_exact,
            "raw_mem_exact": rm_h / max(1, rm_tot),
            "raw_chain_exact": rc_h / max(1, rc_tot),
            "raw_chain_max_pairs": max_pairs,
            "raw_contra_reject": rej_h / max(1, rej_tot),
            "occ_topdown_exact": td_h / max(1, occ_tot),
            "occ_bottomup_exact": bu_h / max(1, occ_tot),
            "occ_topdown_vs_bottomup_gain": (td_h - bu_h) / max(1, occ_tot),
        },
        "10C": {
            "sit_lang_ood_top5": l_t5 / max(1, l_tot),
            "sit_lang_raw_exact": l_ex / max(1, l_ex_tot),
            "name_match_rate": name_hits / max(1, l_tot),
            "truncation_count": trunc_cnt,
            "unk_count": unk_cnt,
        },
        "10D_v3_probe": {
            "n10_native_clutter_f1": m_10d_native["clutter_f1"],
            "n10_native_attr_acc": m_10d_native["attr_acc"],
            "n10_native_edge_acc": m_10d_native["edge_acc"],
            "n10_v2_truncated_exact": v2_trunc_hits / max(1, v2_trunc_tot),
            "cont_diffusion_quant_mse": cont_quant_mse,
        },
    }
    print(
        f"[eval p10 s{seed}] 10A id=({m_10a_id['clutter_f1']:.3f},{m_10a_id['attr_acc']:.3f},{m_10a_id['edge_acc']:.3f}) "
        f"ood=({m_10a_ood['clutter_f1']:.3f},{m_10a_ood['attr_acc']:.3f},{m_10a_ood['edge_acc']:.3f}) | "
        f"10B id={raw_id_exact:.3f} ood={raw_ood_exact:.3f} mem={out['10B']['raw_mem_exact']:.3f} ch={out['10B']['raw_chain_exact']:.3f} "
        f"rej={out['10B']['raw_contra_reject']:.3f} occ(TD={out['10B']['occ_topdown_exact']:.3f},BU={out['10B']['occ_bottomup_exact']:.3f}) | "
        f"10C jp5={out['10C']['sit_lang_ood_top5']:.3f} ex={out['10C']['sit_lang_raw_exact']:.3f} | vram={vram_gb:.3f}GB",
        flush=True,
    )
    return out, traces


def _write_html(summary: dict, traces: list[dict], out_path: Path) -> None:
    m = summary["mean"]
    v3 = summary["v3_trigger"]
    bars = [
        ("10A ID Attr Acc", m["id_attr_acc"], "#1f77b4"),
        ("10A OOD Attr Acc", m["ood_attr_acc"], "#1f77b4"),
        ("10B Raw ID Exact", m["raw_id_exact"], "#2ca02c"),
        ("10B Raw OOD Exact", m["raw_ood_exact"], "#2ca02c"),
        ("10B Raw Mem Exact", m["raw_mem_exact"], "#2ca02c"),
        ("10B Raw Chain Exact", m["raw_chain_exact"], "#2ca02c"),
        ("10B Contra Reject", m["raw_contra_reject"], "#9467bd"),
        ("10B Occ Bottom-Up", m["occ_bottomup_exact"], "#d62728"),
        ("10B Occ Top-Down", m["occ_topdown_exact"], "#17becf"),
        ("10C Sit Lang Top-5", m["sit_lang_ood_top5"], "#ff7f0e"),
        ("10C Sit Raw Exact", m["sit_lang_raw_exact"], "#ff7f0e"),
    ]
    svg_rows = []
    for idx, (lbl, val, col) in enumerate(bars):
        y = 14 + idx * 24
        w = max(1.0, val * 300.0)
        svg_rows.append(
            f"<text x='8' y='{y + 13}' font-size='12'>{html.escape(lbl)}</text>"
            f"<rect x='175' y='{y}' width='{w:.1f}' height='16' fill='{col}'/>"
            f"<text x='{182 + w:.1f}' y='{y + 13}' font-size='12'>{val:.3f}</text>"
        )
    tr_rows = "".join(
        f"<tr><td>{html.escape(t['scenario'])}</td><td>{html.escape(t['status'])}</td><td>{html.escape(t['detail'])}</td></tr>"
        for t in traces
    )
    doc = (
        "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'><title>Phase 10 Perception Abstraction</title></head><body>"
        "<h1>Phase 10 現実状況の抽象化（Perception-to-Graph + Top-Down 予測符号化 + V3 判定）</h1>"
        f"<p>All Gates Pass: <b>{summary['all_gates_pass']}</b> | Peak VRAM: {m['peak_vram_gb']:.3f} GB | V3 Verdict: <b>{html.escape(v3['verdict'])}</b></p>"
        f"<svg width='560' height='{20 + len(bars) * 24}' style='border:1px solid #ccc'>{''.join(svg_rows)}</svg>"
        "<h2>ProtoMindV3 Horizon Probe (10D, Non-Gate)</h2>"
        f"<p>N=10 SceneAbstractor Native (F1/Attr/Edge): {v3['n10_native_clutter_f1']:.3f} / {v3['n10_native_attr_acc']:.3f} / {v3['n10_native_edge_acc']:.3f} "
        f"| V2 MAX_ENTITIES=8 Truncated Exact: {v3['n10_v2_truncated_exact']:.3f} | Continuous Diffusion 4-Level Quant MSE: {v3['cont_diffusion_quant_mse']:.4f}</p>"
        "<h2>Representative Seed 42 Traces</h2>"
        f"<table border='1' cellpadding='6' cellspacing='0'><tr><th>Scenario</th><th>Status</th><th>Detail</th></tr>{tr_rows}</table>"
        "</body></html>"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_seed = []
    vis_traces: list[dict] = []
    for idx, s in enumerate(args.seeds):
        r, tr = evaluate_seed(s, dev, collect_vis=(idx == 0))
        per_seed.append(r)
        if idx == 0:
            vis_traces = tr

    n = float(len(per_seed))
    mean = {
        "id_clutter_f1": sum(r["10A"]["id_clutter_f1"] for r in per_seed) / n,
        "id_attr_acc": sum(r["10A"]["id_attr_acc"] for r in per_seed) / n,
        "id_edge_acc": sum(r["10A"]["id_edge_acc"] for r in per_seed) / n,
        "ood_clutter_f1": sum(r["10A"]["ood_clutter_f1"] for r in per_seed) / n,
        "ood_attr_acc": sum(r["10A"]["ood_attr_acc"] for r in per_seed) / n,
        "ood_edge_acc": sum(r["10A"]["ood_edge_acc"] for r in per_seed) / n,
        "raw_id_exact": sum(r["10B"]["raw_id_exact"] for r in per_seed) / n,
        "raw_ood_exact": sum(r["10B"]["raw_ood_exact"] for r in per_seed) / n,
        "raw_mem_exact": sum(r["10B"]["raw_mem_exact"] for r in per_seed) / n,
        "raw_chain_exact": sum(r["10B"]["raw_chain_exact"] for r in per_seed) / n,
        "raw_contra_reject": sum(r["10B"]["raw_contra_reject"] for r in per_seed) / n,
        "occ_topdown_exact": sum(r["10B"]["occ_topdown_exact"] for r in per_seed) / n,
        "occ_bottomup_exact": sum(r["10B"]["occ_bottomup_exact"] for r in per_seed) / n,
        "occ_topdown_vs_bottomup_gain": sum(r["10B"]["occ_topdown_vs_bottomup_gain"] for r in per_seed) / n,
        "sit_lang_ood_top5": sum(r["10C"]["sit_lang_ood_top5"] for r in per_seed) / n,
        "sit_lang_raw_exact": sum(r["10C"]["sit_lang_raw_exact"] for r in per_seed) / n,
        "name_match_rate": sum(r["10C"]["name_match_rate"] for r in per_seed) / n,
        "truncation_count": float(sum(r["10C"]["truncation_count"] for r in per_seed)),
        "unk_count": float(sum(r["10C"]["unk_count"] for r in per_seed)),
        "peak_vram_gb": max(r["peak_vram_gb"] for r in per_seed),
    }

    gates = {
        "10A_id_clutter_f1_ge_0.95": mean["id_clutter_f1"] >= 0.95,
        "10A_id_attr_acc_ge_0.95": mean["id_attr_acc"] >= 0.95,
        "10A_id_edge_acc_ge_0.95": mean["id_edge_acc"] >= 0.95,
        "10A_ood_clutter_f1_ge_0.90": mean["ood_clutter_f1"] >= 0.90,
        "10A_ood_attr_acc_ge_0.90": mean["ood_attr_acc"] >= 0.90,
        "10A_ood_edge_acc_ge_0.90": mean["ood_edge_acc"] >= 0.90,
        "10B_raw_id_exact_ge_0.85": mean["raw_id_exact"] >= 0.85,
        "10B_raw_ood_exact_ge_0.80": mean["raw_ood_exact"] >= 0.80,
        "10B_raw_mem_exact_ge_0.85": mean["raw_mem_exact"] >= 0.85,
        "10B_raw_chain_exact_ge_0.80": mean["raw_chain_exact"] >= 0.80,
        "10B_raw_contra_reject_ge_0.90": mean["raw_contra_reject"] >= 0.90,
        "10B_occ_topdown_exact_ge_0.80": mean["occ_topdown_exact"] >= 0.80,
        "10B_occ_gain_ge_0.10": mean["occ_topdown_vs_bottomup_gain"] >= 0.10,
        "10C_sit_lang_top5_ge_0.85": mean["sit_lang_ood_top5"] >= 0.85,
        "10C_sit_lang_raw_exact_ge_0.85": mean["sit_lang_raw_exact"] >= 0.85,
        "10C_name_match_0": mean["name_match_rate"] == 0.0,
        "10C_truncation_0": mean["truncation_count"] == 0.0,
        "10C_unk_0": mean["unk_count"] == 0.0,
        "vram_lt_2.5": mean["peak_vram_gb"] < 2.5,
    }
    all_pass = all(gates.values())

    v3_mean = {
        "n10_native_clutter_f1": sum(r["10D_v3_probe"]["n10_native_clutter_f1"] for r in per_seed) / n,
        "n10_native_attr_acc": sum(r["10D_v3_probe"]["n10_native_attr_acc"] for r in per_seed) / n,
        "n10_native_edge_acc": sum(r["10D_v3_probe"]["n10_native_edge_acc"] for r in per_seed) / n,
        "n10_v2_truncated_exact": sum(r["10D_v3_probe"]["n10_v2_truncated_exact"] for r in per_seed) / n,
        "cont_diffusion_quant_mse": sum(r["10D_v3_probe"]["cont_diffusion_quant_mse"] for r in per_seed) / n,
        "verdict": "EXTEND_V2_SUFFICIENT_FOR_N8_DISCRETE" if all_pass else "TRIGGER_V3_RECOMMENDED",
    }

    summary = {
        "mean": mean,
        "gates": gates,
        "all_gates_pass": all_pass,
        "v3_trigger": v3_mean,
        "per_seed": per_seed,
        "elapsed_sec": time.time() - t0,
    }
    Path("runs").mkdir(parents=True, exist_ok=True)
    Path("runs/p10_abstraction_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_html(summary, vis_traces, Path("outputs/phase10_perception_abstraction.html"))
    print("GATES:", json.dumps(gates, indent=2))
    print("V3_TRIGGER:", json.dumps(v3_mean, indent=2))
    print(f"ALL_GATES_PASS: {all_pass}")


if __name__ == "__main__":
    main()
