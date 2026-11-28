"""Audit Recommendation #8: ±20% Sensitivity Analysis of Hand-Tuned Constants (Seed 42).

Evaluates Phase 8, Phase 9, and Phase 10 constants strictly read-only without modifying any `models/*.py`.
Usage (from PROTO_MIND root):
  python -X utf8 -u analysis/audit_constant_sensitivity.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ModelConfigV2
from env_graph.assoc_language import encode_assoc_text, sample_fuzzy_cue
from env_graph.inquiry_world import extract_ep_meta, oracle_eval_board
from models.active_inquiry import ActiveInquiryAgent, InquiryValueNet
from models.assoc_language import JapaneseAssocEncoder
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from models.scene_abstractor import SceneAbstractor, induce_and_predict_raw_episode, score_raw_prediction_exact
from models.version_space import VersionSpaceEngine
from train import set_seed


@torch.no_grad()
def _solve_p8_br_custom_hyps(
    agent: ActiveInquiryAgent,
    sx: torch.Tensor, sy: torch.Tensor, se: torch.Tensor, sm: torch.Tensor,
    qx: torch.Tensor, qe: torch.Tensor, qm: torch.Tensor,
    oracle_fn,
    tau_contra: float,
    max_hyps: int,
) -> dict:
    hyps, status, _ = agent.vs.build_branch_vs(sx, sy, se, sm, tau_contra=tau_contra, max_hyps=max_hyps)
    n_asked = 0
    if status == "AMBIGUOUS" and oracle_fn is not None:
        for _ in range(2):
            if status != "AMBIGUOUS" or len(hyps) <= 1:
                break
            px, pe, pm, _, _ = agent.synth.synthesize(hyps, sx, sy, se, sm)
            y_obs = oracle_fn(px.numpy(), pe.numpy(), pm.numpy())
            n_asked += 1
            hyps, status = agent.vs.update_vs(hyps, px, torch.from_numpy(y_obs).long(), pe, pm)
    if not hyps or status == "CONTRADICTORY":
        pred_qy = qx.to(agent.vs.dev).clone()
    else:
        pred_qy = agent.vs.rollout_hypotheses(hyps[:1], qx, qe, qm)[0]
    return {"pred_qy": pred_qy, "status": status, "is_contra": status == "CONTRADICTORY", "n_asked": n_asked}


@torch.no_grad()
def _query_p9_fuzzy_scaled(
    mem: AssociativeMemorySpace,
    lang_enc: JapaneseAssocEncoder,
    vocab: dict[str, int],
    text: str,
    sx: torch.Tensor, sy: torch.Tensor, se: torch.Tensor, sm: torch.Tensor,
    qx: torch.Tensor, qe: torch.Tensor, qm: torch.Tensor,
    dev: torch.device,
    vis_scale: float = 1.0,
    tau_verify: float = 0.16,
) -> dict:
    ids, _ = encode_assoc_text(text, vocab, max_len=128)
    out_l = lang_enc(torch.tensor([ids], dtype=torch.long, device=dev))
    cue_probs = F.softmax(out_l["cue_logits"][0], dim=-1)
    sx1 = sx[:1] if sx.ndim == 3 else sx.unsqueeze(0)
    sy1 = sy[:1] if sy.ndim == 3 else sy.unsqueeze(0)
    se1 = se[:1] if se.ndim == 3 else se.unsqueeze(0)
    sm1 = sm[:1] if sm.ndim == 2 else sm.unsqueeze(0)
    out_v = mem.encode_examples(sx1, sy1, se1, sm1)

    d_sub = lang_enc.d_sub
    ql = out_l["coord"][0] * math.sqrt(3.0)
    qv = out_v["coord"][0] * math.sqrt(3.0)
    w_l_pre = float(cue_probs[0] + 1.5 * cue_probs[1] + 0.05 * cue_probs[2])
    w_v_pre = vis_scale * float(0.4 * cue_probs[0] + 0.25 * cue_probs[1] + 1.4 * cue_probs[2])
    w_l_del = float(cue_probs[0] + 0.05 * cue_probs[1] + 1.5 * cue_probs[2])
    w_v_del = vis_scale * float(0.4 * cue_probs[0] + 1.4 * cue_probs[1] + 0.25 * cue_probs[2])
    w_str = float(0.5 * cue_probs[0] + 0.3)

    score = (
        w_l_pre * (mem._M_pre @ ql[:d_sub])
        + w_v_pre * (mem._M_pre @ qv[:d_sub])
        + w_l_del * (mem._M_delta @ ql[d_sub : 2 * d_sub])
        + w_v_del * (mem._M_delta @ qv[d_sub : 2 * d_sub])
        + w_str * (0.5 * (mem._M_struct @ ql[2 * d_sub :]) + 0.5 * (mem._M_struct @ qv[2 * d_sub :]))
    ) / max(1e-6, w_l_pre + w_v_pre + w_l_del + w_v_del + w_str)
    top_ids = [int(i) for i in torch.topk(score, k=18).indices.tolist()]
    cand_hyps = [mem.entries[i].hypothesis for i in top_ids]
    # Verify on all provided support boards (`sx`) using `sx[:1]` visual encoding, matching query_fuzzy_with_system2
    mms, ces = mem._eval_hyps_support_error(cand_hyps, sx, sy, se, sm)
    best_k = min(range(len(top_ids)), key=lambda k: (mms[k], ces[k] >= 0.05, -float(score[top_ids[k]].item()), ces[k]))
    if mms[best_k] > 1 or ces[best_k] >= tau_verify + 0.05:
        return {"pred_qy": qx.to(dev).clone()}
    return {"pred_qy": mem.vs.rollout_hypotheses([cand_hyps[best_k]], qx, qe, qm)[0]}


def main() -> None:
    t0 = time.time()
    set_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**ck2["model_config"])).to(dev).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    # ======================== Phase 8 ========================
    ck8 = torch.load("runs/p8_inquiry_s42/best.pt", map_location="cpu", weights_only=False)
    vnet = InquiryValueNet().to(dev).eval()
    vnet.load_state_dict(ck8["model_state"])
    p8_agent = ActiveInquiryAgent(vs, value_net=vnet, seed=42 + 8500)

    amb_ac = torch.load("data_graph/phase8/ambig_ac_test.pt", weights_only=True)
    amb_br = torch.load("data_graph/phase8/ambig_br_test.pt", weights_only=True)
    crt_br = torch.load("data_graph/phase8/certain_br_test.pt", weights_only=True)
    cnt_br = torch.load("data_graph/phase8/contra_br_test.pt", weights_only=True)

    p8_tau = {}
    for tc in (0.144, 0.180, 0.216):
        h_ac = tot_ac = 0
        for i in range(int(amb_ac["support_x"].shape[0])):
            meta = extract_ep_meta(amb_ac, i)
            r = p8_agent.solve_episode(
                amb_ac["support_x"][i], amb_ac["support_y"][i], amb_ac["support_edges"][i], amb_ac["support_mask"][i],
                amb_ac["query_x"][i], amb_ac["query_edges"][i], amb_ac["query_mask"][i],
                oracle_fn=lambda x, e, m, _m=meta: oracle_eval_board(_m, x, e, m),
                mode="ac", budget=2, strategy="eig_synth", tau_contra=tc,
            )
            h_ac += int((graph_exact_accuracy(r["pred_qy"], amb_ac["query_y"][i].to(dev), amb_ac["query_mask"][i].to(dev)) > 0.999).sum().item())
            tot_ac += int(amb_ac["query_y"][i].shape[0])
        rej_br = 0
        for i in range(int(cnt_br["support_x"].shape[0])):
            r_c = p8_agent.solve_episode(
                cnt_br["support_x"][i], cnt_br["support_y"][i], cnt_br["support_edges"][i], cnt_br["support_mask"][i],
                cnt_br["query_x"][i], cnt_br["query_edges"][i], cnt_br["query_mask"][i],
                oracle_fn=lambda x, e, m: x, mode="branch", budget=2, strategy="eig_synth", tau_contra=tc,
            )
            rej_br += int(r_c["is_contra"])
        p8_tau[str(tc)] = {"ambig_ac_b2": h_ac / tot_ac, "contra_br_reject": rej_br / int(cnt_br["support_x"].shape[0])}
        print(f"[p8 tau_contra={tc}] {p8_tau[str(tc)]}", flush=True)

    p8_max_hyps = {}
    for mh in (19, 24, 29):
        h_br = tot_br = stop_c = 0
        for i in range(int(amb_br["support_x"].shape[0])):
            meta = extract_ep_meta(amb_br, i)
            r = _solve_p8_br_custom_hyps(
                p8_agent, amb_br["support_x"][i], amb_br["support_y"][i], amb_br["support_edges"][i], amb_br["support_mask"][i],
                amb_br["query_x"][i], amb_br["query_edges"][i], amb_br["query_mask"][i],
                lambda x, e, m, _m=meta: oracle_eval_board(_m, x, e, m), 0.18, mh,
            )
            h_br += int((graph_exact_accuracy(r["pred_qy"], amb_br["query_y"][i].to(dev), amb_br["query_mask"][i].to(dev)) > 0.999).sum().item())
            tot_br += int(amb_br["query_y"][i].shape[0])
        for i in range(int(crt_br["support_x"].shape[0])):
            meta = extract_ep_meta(crt_br, i)
            r = _solve_p8_br_custom_hyps(
                p8_agent, crt_br["support_x"][i], crt_br["support_y"][i], crt_br["support_edges"][i], crt_br["support_mask"][i],
                crt_br["query_x"][i], crt_br["query_edges"][i], crt_br["query_mask"][i],
                lambda x, e, m, _m=meta: oracle_eval_board(_m, x, e, m), 0.18, mh,
            )
            stop_c += int(r["n_asked"] == 0 and r["status"] == "CERTAIN")
        p8_max_hyps[str(mh)] = {"ambig_br_b2": h_br / tot_br, "certain_br_stop": stop_c / int(crt_br["support_x"].shape[0])}
        print(f"[p8 max_hyps={mh}] {p8_max_hyps[str(mh)]}", flush=True)

    # ======================== Phase 9 ========================
    ck9 = torch.load("runs/p9_memory_s42/best.pt", map_location="cpu", weights_only=False)
    enc9 = MemoryCoordEncoder().to(dev).eval()
    enc9.load_state_dict(ck9["model_state"])
    mem = AssociativeMemorySpace(vs, enc9)
    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    ch9 = torch.load("data_graph/phase9/chain_assoc_test.pt", weights_only=True)
    p9_budget = {}
    for pb in (51, 64, 77):
        h = tot = 0
        for i in range(int(ch9["support_x"].shape[0])):
            r = mem.retrieve_and_verify_chain(
                ch9["support_x"][i], ch9["support_y"][i], ch9["support_edges"][i], ch9["support_mask"][i],
                ch9["query_x"][i], ch9["query_edges"][i], ch9["query_mask"][i],
                use_spreading=True, pair_budget=pb, tau_verify=0.16,
            )
            h += int((graph_exact_accuracy(r["pred_qy"], ch9["query_y"][i].to(dev), ch9["query_mask"][i].to(dev)) > 0.999).sum().item())
            tot += int(ch9["query_y"][i].shape[0])
        p9_budget[str(pb)] = {"chain_on_exact": h / tot}
        print(f"[p9 pair_budget={pb}] {p9_budget[str(pb)]}", flush=True)

    id9 = torch.load("data_graph/phase9/id_mem_test.pt", weights_only=True)
    abs9 = torch.load("data_graph/phase9/absent_distractor_test.pt", weights_only=True)
    p9_tau = {}
    for tv in (0.128, 0.160, 0.192):
        h = tot = 0
        for i in range(int(id9["support_x"].shape[0])):
            r = mem.retrieve_and_verify_single(
                id9["support_x"][i], id9["support_y"][i], id9["support_edges"][i], id9["support_mask"][i],
                id9["query_x"][i], id9["query_edges"][i], id9["query_mask"][i], top_k=10, tau_verify=tv,
            )
            h += int((graph_exact_accuracy(r["pred_qy"], id9["query_y"][i].to(dev), id9["query_mask"][i].to(dev)) > 0.999).sum().item())
            tot += int(id9["query_y"][i].shape[0])
        rej = 0
        for i in range(int(abs9["support_x"].shape[0])):
            r_a = mem.retrieve_and_verify_single(
                abs9["support_x"][i], abs9["support_y"][i], abs9["support_edges"][i], abs9["support_mask"][i],
                abs9["query_x"][i], abs9["query_edges"][i], abs9["query_mask"][i], top_k=10, tau_verify=tv,
            )
            rej += int(r_a["status"] == "NO_MATCH")
        p9_tau[str(tv)] = {"id_exact": h / tot, "absent_reject_rate": rej / int(abs9["support_x"].shape[0])}
        print(f"[p9 tau_verify={tv}] {p9_tau[str(tv)]}", flush=True)

    ck_jp = torch.load("runs/p9_lang_s42/best.pt", map_location="cpu", weights_only=False)
    vocab9 = ck_jp["vocab"]
    lang9 = JapaneseAssocEncoder(vocab_size=len(vocab9), max_len=int(ck_jp["max_len"])).to(dev).eval()
    lang9.load_state_dict(ck_jp["model_state"])
    p9_vis_scale = {}
    for vsc in (0.8, 1.0, 1.2):
        rng_f = np.random.default_rng(42 + 9400)
        h = tot = 0
        for i in range(int(id9["support_x"].shape[0])):
            mid = int(id9["target_mem_idx"][i].item())
            if int(spec["kind"][mid].item()) != 0:
                continue
            r_id = int(spec["gt_atomic_rule"][mid].item())
            ftxt, _ = sample_fuzzy_cue(rng_f, r_id // 14, r_id % 14, split="heldout")
            res_f = _query_p9_fuzzy_scaled(
                mem, lang9, vocab9, ftxt,
                id9["support_x"][i], id9["support_y"][i], id9["support_edges"][i], id9["support_mask"][i],
                id9["query_x"][i], id9["query_edges"][i], id9["query_mask"][i],
                dev, vis_scale=vsc, tau_verify=0.16,
            )
            h += int((graph_exact_accuracy(res_f["pred_qy"], id9["query_y"][i].to(dev), id9["query_mask"][i].to(dev)) > 0.999).sum().item())
            tot += int(id9["query_y"][i].shape[0])
        p9_vis_scale[str(vsc)] = {"lang_fuzzy_exact": h / tot}
        print(f"[p9 vis_scale={vsc}] {p9_vis_scale[str(vsc)]}", flush=True)

    # ======================== Phase 10 ========================
    ck10 = torch.load("runs/p10_abstractor_s42/best.pt", map_location="cpu", weights_only=False)
    abs_net = SceneAbstractor().to(dev).eval()
    abs_net.load_state_dict(ck10["model_state"])
    ood10 = torch.load("data_graph/phase10/ood_shift_clutter_test.pt", weights_only=True)
    occ10 = torch.load("data_graph/phase10/heavy_occlusion_test.pt", weights_only=True)
    ctr10 = torch.load("data_graph/phase10/raw_contra_test.pt", weights_only=True)

    def _eval_p10_cfg(tau_conf: float, temp: float, tau_lpc: float, tau_contra: float) -> dict[str, float]:
        ood_h = ood_t = occ_h = occ_t = rej = 0
        for b in range(int(ood10["s_obs_x"].shape[0])):
            r = induce_and_predict_raw_episode(
                abs_net, vs, ood10["s_obs_x"][b], ood10["s_obs_y"][b], ood10["s_rel_x"][b], ood10["s_rel_y"][b], ood10["s_obs_mask"][b],
                ood10["q_obs_x"][b], ood10["q_rel_x"][b], ood10["q_obs_mask"][b],
                use_topdown=True, tau_conf=tau_conf, tau_contra=tau_contra, temp=temp, tau_lpc=tau_lpc,
            )
            for q in range(4):
                ood_h += int(score_raw_prediction_exact(r["pred_qy"][q], r["q_sels"][q], ood10["q_gt_y_full"][b, q], ood10["q_gt_sal_mask"][b, q]))
                ood_t += 1
        for b in range(int(occ10["s_obs_x"].shape[0])):
            r = induce_and_predict_raw_episode(
                abs_net, vs, occ10["s_obs_x"][b], occ10["s_obs_y"][b], occ10["s_rel_x"][b], occ10["s_rel_y"][b], occ10["s_obs_mask"][b],
                occ10["q_obs_x"][b], occ10["q_rel_x"][b], occ10["q_obs_mask"][b],
                use_topdown=True, tau_conf=tau_conf, tau_contra=tau_contra, temp=temp, tau_lpc=tau_lpc,
            )
            for q in range(4):
                occ_h += int(score_raw_prediction_exact(r["pred_qy"][q], r["q_sels"][q], occ10["q_gt_y_full"][b, q], occ10["q_gt_sal_mask"][b, q]))
                occ_t += 1
        for b in range(30):  # rule-level contradictions (`ep_type == 0`)
            r = induce_and_predict_raw_episode(
                abs_net, vs, ctr10["s_obs_x"][b], ctr10["s_obs_y"][b], ctr10["s_rel_x"][b], ctr10["s_rel_y"][b], ctr10["s_obs_mask"][b],
                ctr10["q_obs_x"][b], ctr10["q_rel_x"][b], ctr10["q_obs_mask"][b],
                use_topdown=True, tau_conf=tau_conf, tau_contra=tau_contra, temp=temp, tau_lpc=tau_lpc,
            )
            rej += int(r["status"] == "CONTRADICTORY")
        return {"raw_ood_exact": ood_h / ood_t, "occ_topdown_exact": occ_h / occ_t, "contra_rule_reject": rej / 30.0}

    p10_base = _eval_p10_cfg(0.98, 1.8, 0.36, 0.25)
    p10_sweeps = {
        "baseline": p10_base,
        "temp": {str(v): (p10_base if v == 1.8 else _eval_p10_cfg(0.98, v, 0.36, 0.25)) for v in (1.44, 1.8, 2.16)},
        "tau_conf": {str(v): (p10_base if v == 0.98 else _eval_p10_cfg(v, 1.8, 0.36, 0.25)) for v in (0.95, 0.976, 0.98, 0.984, 0.99)},
        "tau_lpc": {str(v): (p10_base if v == 0.36 else _eval_p10_cfg(0.98, 1.8, v, 0.25)) for v in (0.288, 0.36, 0.432)},
        "tau_contra": {str(v): (p10_base if v == 0.25 else _eval_p10_cfg(0.98, 1.8, 0.36, v)) for v in (0.20, 0.25, 0.30)},
    }
    print("[p10 sweeps done]", json.dumps(p10_sweeps, indent=2), flush=True)

    out = {
        "seed": 42,
        "phase8": {"tau_contra": p8_tau, "max_hyps": p8_max_hyps},
        "phase9": {"pair_budget": p9_budget, "tau_verify": p9_tau, "fuzzy_vis_scale": p9_vis_scale},
        "phase10": p10_sweeps,
        "elapsed_sec": time.time() - t0,
    }
    Path("runs/audit_constant_sensitivity_s42.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved runs/audit_constant_sensitivity_s42.json", flush=True)


if __name__ == "__main__":
    main()
