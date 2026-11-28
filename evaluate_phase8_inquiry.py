"""Phase 8 (Task 8-5): Full 3-seed evaluation (`42, 43, 44`) + minimal HTML trace (`outputs/phase8_inquiry_trace.html`).

Run:
  python -X utf8 evaluate_phase8_inquiry.py --seeds 42 43 44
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
from env_graph.inquiry_language import (
    ANS_AFFIRM,
    ANS_DENY,
    ANS_NAMES,
    ANS_UNCERTAIN,
    all_qa_texts,
    encode_qa_text,
    render_clarifying_question,
    sample_qa_answer,
)
from env_graph.inquiry_world import extract_ep_meta, oracle_eval_board
from models.active_inquiry import ActiveExperimentSynthesizer, ActiveInquiryAgent, InquiryValueNet
from models.graph_common import graph_exact_accuracy
from models.inquiry_language import (
    AnswerUpdateNet,
    select_balanced_reference_outcome,
    select_binary_qa_probe,
    update_vs_from_japanese_answer,
)
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine


def _eval_exact_batch(pred: torch.Tensor, qy: torch.Tensor, qm: torch.Tensor) -> tuple[int, int]:
    hits = int((graph_exact_accuracy(pred, qy, qm) > 0.999).sum().item())
    return hits, int(qy.shape[0])


def evaluate_seed(seed: int, device: torch.device, collect_traces: bool = False) -> tuple[dict, list[dict]]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck8 = torch.load(f"runs/p8_inquiry_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vnet = InquiryValueNet().to(device).eval()
    vnet.load_state_dict(ck8["model_state"])
    tau = float(ck8.get("tau_contra", 0.18))
    agent = ActiveInquiryAgent(vs, value_net=vnet, seed=seed + 8500)

    ck_q = torch.load(f"runs/p8_qa_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vocab = ck_q["vocab"]
    max_len = int(ck_q["max_len"])
    qa_net = AnswerUpdateNet(vocab_size=len(vocab), max_len=max_len).to(device).eval()
    qa_net.load_state_dict(ck_q["model_state"])

    traces: list[dict] = []

    def _eval_ambig_split(path: str, mode: str, tag: str) -> dict:
        ds = torch.load(path, weights_only=True)
        n_ep = int(ds["support_x"].shape[0])
        pas_h = r1_h = e1_h = r2_h = e2_h = q_tot = 0
        eig1_list, rand1_list = [], []
        for i in range(n_ep):
            meta = extract_ep_meta(ds, i)
            fn = lambda x, e, m, _m=meta: oracle_eval_board(_m, x, e, m)
            sx, sy, se, sm = ds["support_x"][i], ds["support_y"][i], ds["support_edges"][i], ds["support_mask"][i]
            qx, qe, qm = ds["query_x"][i], ds["query_edges"][i], ds["query_mask"][i]
            qy_d, qm_d = ds["query_y"][i].to(device), qm.to(device)

            rp = agent.solve_episode(sx, sy, se, sm, qx, qe, qm, oracle_fn=None, mode=mode, strategy="passive", tau_contra=tau)
            rr1 = agent.solve_episode(sx, sy, se, sm, qx, qe, qm, oracle_fn=fn, mode=mode, budget=1, strategy="random", tau_contra=tau)
            re1 = agent.solve_episode(sx, sy, se, sm, qx, qe, qm, oracle_fn=fn, mode=mode, budget=1, strategy="eig_synth", tau_contra=tau)
            rr2 = agent.solve_episode(sx, sy, se, sm, qx, qe, qm, oracle_fn=fn, mode=mode, budget=2, strategy="random", tau_contra=tau)
            re2 = agent.solve_episode(sx, sy, se, sm, qx, qe, qm, oracle_fn=fn, mode=mode, budget=2, strategy="eig_synth", tau_contra=tau)

            pas_h += _eval_exact_batch(rp["pred_qy"], qy_d, qm_d)[0]
            r1_h += _eval_exact_batch(rr1["pred_qy"], qy_d, qm_d)[0]
            e1_h += _eval_exact_batch(re1["pred_qy"], qy_d, qm_d)[0]
            r2_h += _eval_exact_batch(rr2["pred_qy"], qy_d, qm_d)[0]
            h2, qt = _eval_exact_batch(re2["pred_qy"], qy_d, qm_d)
            e2_h += h2
            q_tot += qt
            if re2["eig_hist"]:
                eig1_list.append(re2["eig_hist"][0])
                rand1_list.append(re2["rand_eig_hist"][0])

            if collect_traces and i == 0:
                traces.append(
                    {
                        "title": f"{tag} Ep#0 (Passive -> Active EIG B=2)",
                        "status": f"{rp['status']} -> {re2['status']}",
                        "vs_sizes": re2["vs_sizes"],
                        "eig_hist": [round(float(x), 3) for x in re2["eig_hist"]],
                        "detail": (
                            f"Passive exact={_eval_exact_batch(rp['pred_qy'], qy_d, qm_d)[0]}/{qt}, "
                            f"EIG B=2 exact={h2}/{qt}, hyps={ [h.desc for h in re2['hyps']] }"
                        ),
                    }
                )

        mean_e1 = float(np.mean(eig1_list)) if eig1_list else 0.0
        mean_r1 = float(np.mean(rand1_list)) if rand1_list else 1e-6
        return {
            "n_episodes": n_ep,
            "passive_acc": pas_h / float(q_tot),
            "random_b1_acc": r1_h / float(q_tot),
            "eig_b1_acc": e1_h / float(q_tot),
            "random_b2_acc": r2_h / float(q_tot),
            "eig_b2_acc": e2_h / float(q_tot),
            "eig_vs_pas_gain": (e2_h - pas_h) / float(q_tot),
            "b1_eig_vs_rand_gain": (e1_h - r1_h) / float(q_tot),
            "mean_synth_eig": mean_e1,
            "mean_rand_eig": mean_r1,
            "eig_ratio": mean_e1 / max(1e-6, mean_r1),
        }

    m8a = _eval_ambig_split("data_graph/phase8/ambig_ac_test.pt", "ac", "8A Atomic/Compound")
    m8b = _eval_ambig_split("data_graph/phase8/ambig_br_test.pt", "branch", "8B IfBranch")

    # 8C: Certain & Contradictory across both ac & branch
    stops, c_exact, c_qtot, c_tot = 0, 0, 0, 0
    for path, mode, tag in (
        ("data_graph/phase8/certain_ac_test.pt", "ac", "Certain AC"),
        ("data_graph/phase8/certain_br_test.pt", "branch", "Certain Branch"),
    ):
        ds = torch.load(path, weights_only=True)
        for i in range(int(ds["support_x"].shape[0])):
            meta = extract_ep_meta(ds, i)
            r = agent.solve_episode(
                ds["support_x"][i], ds["support_y"][i], ds["support_edges"][i], ds["support_mask"][i],
                ds["query_x"][i], ds["query_edges"][i], ds["query_mask"][i],
                oracle_fn=lambda x, e, m, _m=meta: oracle_eval_board(_m, x, e, m),
                mode=mode, budget=2, strategy="eig_synth", tau_contra=tau,
            )
            stops += int(r["n_asked"] == 0 and r["status"] == "CERTAIN")
            c_tot += 1
            h, qt = _eval_exact_batch(r["pred_qy"], ds["query_y"][i].to(device), ds["query_mask"][i].to(device))
            c_exact += h
            c_qtot += qt
            if collect_traces and i == 0 and mode == "ac":
                traces.append(
                    {
                        "title": f"8C {tag} Ep#0 (Zero-Waste Stopping)",
                        "status": r["status"],
                        "vs_sizes": r["vs_sizes"],
                        "eig_hist": r["eig_hist"],
                        "detail": f"n_asked={r['n_asked']}, exact={h}/{qt}, hyp={[x.desc for x in r['hyps']]}",
                    }
                )

    rej, wasted, x_tot = 0, 0, 0
    for path, mode, tag in (
        ("data_graph/phase8/contra_ac_test.pt", "ac", "Contra AC"),
        ("data_graph/phase8/contra_br_test.pt", "branch", "Contra Branch"),
    ):
        ds = torch.load(path, weights_only=True)
        for i in range(int(ds["support_x"].shape[0])):
            r = agent.solve_episode(
                ds["support_x"][i], ds["support_y"][i], ds["support_edges"][i], ds["support_mask"][i],
                ds["query_x"][i], ds["query_edges"][i], ds["query_mask"][i],
                oracle_fn=lambda x, e, m: x,
                mode=mode, budget=2, strategy="eig_synth", tau_contra=tau,
            )
            rej += int(r["is_contra"])
            wasted += int(r["n_asked"])
            x_tot += 1
            if collect_traces and i == 0 and mode == "branch":
                traces.append(
                    {
                        "title": f"8C {tag} Ep#0 (Contradiction Reject)",
                        "status": r["status"],
                        "vs_sizes": r["vs_sizes"],
                        "eig_hist": r["eig_hist"],
                        "detail": f"is_contra={r['is_contra']}, n_asked={r['n_asked']}, min_err={r['best_err']:.3f}",
                    }
                )

    m8c = {
        "certain_stop_rate": stops / float(c_tot),
        "certain_exact": c_exact / float(c_qtot),
        "contra_reject": rej / float(x_tot),
        "contra_wasted_asks": wasted,
    }

    # 8D: Pure-Neural Targeted Japanese Q&A (40 ambig_ac + 40 ambig_br + all 30 heldout OOD texts)
    synth = ActiveExperimentSynthesizer(vs, value_net=vnet, seed=seed + 8600)
    rng = np.random.default_rng(seed + 8700)
    trunc_cnt = 0
    ood_items = all_qa_texts("heldout")
    ood_hits = 0
    for txt, lbl in ood_items:
        ids, tr = encode_qa_text(txt, vocab, max_len=max_len)
        trunc_cnt += int(tr)
        with torch.no_grad():
            pred = int(qa_net(torch.tensor([ids], dtype=torch.long, device=device)).argmax(dim=-1).item())
        ood_hits += int(pred == lbl)

    pre_h = post_h = qa_qtot = unc_ok = unc_tot = 0
    qa_trace_done = False
    unc_trace_done = False
    for path, mode in (("data_graph/phase8/ambig_ac_test.pt", "ac"), ("data_graph/phase8/ambig_br_test.pt", "branch")):
        ds = torch.load(path, weights_only=True)
        for i in range(40):
            meta = extract_ep_meta(ds, i)
            sx, sy, se, sm = ds["support_x"][i], ds["support_y"][i], ds["support_edges"][i], ds["support_mask"][i]
            qx, qe, qm = ds["query_x"][i], ds["query_edges"][i], ds["query_mask"][i]
            qy_d, qm_d = ds["query_y"][i].to(device), qm.to(device)

            if mode == "ac":
                hyps, st, _ = vs.build_atomic_compound_vs(sx, sy, se, sm, tau_contra=tau)
            else:
                hyps, st, _ = vs.build_branch_vs(sx, sy, se, sm, tau_contra=tau)
            if hyps:
                pre_pred = vs.rollout_hypotheses(hyps[:1], qx, qe, qm)[0]
                pre_h += _eval_exact_batch(pre_pred, qy_d, qm_d)[0]

            dialog_log: list[str] = []
            # Check UNCERTAIN on first 10 episodes per split
            if i < 10 and len(hyps) >= 2:
                px, pe, pm_b, y_ref = select_binary_qa_probe(vs, synth, hyps)
                q_txt = render_clarifying_question(px.numpy(), pe.numpy(), pm_b.numpy())
                a_txt = sample_qa_answer(rng, ANS_UNCERTAIN, "heldout")
                hyps_u, st_u, cls_u, tr_u = update_vs_from_japanese_answer(
                    vs, hyps, px, pe, pm_b, y_ref, a_txt, qa_net, vocab, device, max_len
                )
                trunc_cnt += int(tr_u)
                unc_ok += int(cls_u == ANS_UNCERTAIN and len(hyps_u) == len(hyps) and st_u == "AMBIGUOUS")
                unc_tot += 1
                if collect_traces and not unc_trace_done:
                    unc_trace_done = True
                    traces.append(
                        {
                            "title": "8D Targeted Japanese Q&A (UNCERTAIN Preservation)",
                            "status": st_u,
                            "vs_sizes": [len(hyps), len(hyps_u)],
                            "eig_hist": [],
                            "detail": f"Q: {q_txt} | A: {a_txt} -> pred={ANS_NAMES[cls_u]}, |V| preserved ({len(hyps)}->{len(hyps_u)})",
                        }
                    )

            sizes = [len(hyps)]
            for _step in range(3):
                if st != "AMBIGUOUS" or len(hyps) <= 1:
                    break
                px, pe, pm_b, y_ref = select_binary_qa_probe(vs, synth, hyps)
                q_txt = render_clarifying_question(px.numpy(), pe.numpy(), pm_b.numpy())
                y_true = oracle_eval_board(meta, px.numpy(), pe.numpy(), pm_b.numpy())
                is_match = bool(np.array_equal(y_true, y_ref.numpy()))
                a_txt = sample_qa_answer(rng, ANS_AFFIRM if is_match else ANS_DENY, "heldout")
                hyps, st, cls_p, tr_p = update_vs_from_japanese_answer(
                    vs, hyps, px, pe, pm_b, y_ref, a_txt, qa_net, vocab, device, max_len
                )
                trunc_cnt += int(tr_p)
                sizes.append(len(hyps))
                dialog_log.append(f"Q: {q_txt} -> A: {a_txt} [{ANS_NAMES[cls_p]}]")

            h_post = 0
            if hyps:
                post_pred = vs.rollout_hypotheses(hyps[:1], qx, qe, qm)[0]
                h_post = _eval_exact_batch(post_pred, qy_d, qm_d)[0]
                post_h += h_post
            qa_qtot += int(qy_d.shape[0])

            if collect_traces and not qa_trace_done and h_post == 4 and len(dialog_log) >= 1:
                qa_trace_done = True
                traces.append(
                    {
                        "title": f"8D Targeted Japanese Q&A ({mode.upper()} Ep#{i})",
                        "status": st,
                        "vs_sizes": sizes,
                        "eig_hist": [],
                        "detail": " || ".join(dialog_log) + f" | post exact={h_post}/4",
                    }
                )

    m8d = {
        "lang_qa_pre_acc": pre_h / float(qa_qtot),
        "lang_qa_post_acc": post_h / float(qa_qtot),
        "lang_qa_gain": (post_h - pre_h) / float(qa_qtot),
        "lang_qa_answer_ood": ood_hits / float(len(ood_items)),
        "uncertain_preserve_rate": unc_ok / float(max(1, unc_tot)),
        "truncation_count": trunc_cnt,
    }

    vram_gb = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    out = {
        "seed": seed,
        "tau_contra": tau,
        "peak_vram_gb": vram_gb,
        "8A_atomic_compound": m8a,
        "8B_branch": m8b,
        "8C_metacog": m8c,
        "8D_japanese_qa": m8d,
    }
    return out, traces


def _write_plain_html(traces: list[dict], summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = summary["mean"]
    rows = "\n".join(
        f"<tr><td>{html.escape(t['title'])}</td><td>{html.escape(str(t['status']))}</td>"
        f"<td>{html.escape(str(t['vs_sizes']))}</td><td>{html.escape(str(t['eig_hist']))}</td>"
        f"<td>{html.escape(t['detail'])}</td></tr>"
        for t in traces
    )
    doc = (
        "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
        "<title>Phase 8 Inquiry Trace</title></head><body>"
        "<h1>Phase 8 Active Inquiry &amp; Verification Trace (3-Seed Mean)</h1>"
        f"<p>8A EIG B=2: {m['8A_eig_b2_acc']:.4f} (Gain vs Passive: +{m['8A_eig_vs_pas_gain']:.4f}, "
        f"B=1 Gain vs Rand: +{m['8A_b1_eig_vs_rand_gain']:.4f})</p>"
        f"<p>8B EIG B=2: {m['8B_eig_b2_acc']:.4f} (B=1 Gain vs Rand: +{m['8B_b1_eig_vs_rand_gain']:.4f}, "
        f"EIG Ratio: {m['8B_eig_ratio']:.2f}x)</p>"
        f"<p>8C Certain Stop: {m['8C_certain_stop_rate']:.4f} (Exact: {m['8C_certain_exact']:.4f}), "
        f"Contra Reject: {m['8C_contra_reject']:.4f} (Wasted asks: {m['8C_contra_wasted_asks']:.1f})</p>"
        f"<p>8D QA Post: {m['8D_lang_qa_post_acc']:.4f} (Gain: +{m['8D_lang_qa_gain']:.4f}), "
        f"OOD: {m['8D_lang_qa_answer_ood']:.4f}, Truncation: {m['truncation_count']:.0f}, "
        f"Peak VRAM: {m['peak_vram_gb']:.3f} GB</p>"
        "<table border='1' cellpadding='6' cellspacing='0'>"
        "<tr><th>Scenario</th><th>Status</th><th>|V| Trajectory</th><th>EIG (bits)</th><th>Detail</th></tr>"
        f"{rows}</table></body></html>"
    )
    path.write_text(doc, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_seed = []
    traces_s42: list[dict] = []
    t0 = time.time()
    for idx, s in enumerate(args.seeds):
        res, tr = evaluate_seed(s, device=device, collect_traces=(idx == 0))
        per_seed.append(res)
        if idx == 0:
            traces_s42 = tr
        print(
            f"[eval s{s}] 8A_b2={res['8A_atomic_compound']['eig_b2_acc']:.3f} "
            f"(b1_diff=+{res['8A_atomic_compound']['b1_eig_vs_rand_gain']:.3f}) | "
            f"8B_b2={res['8B_branch']['eig_b2_acc']:.3f} "
            f"(b1_diff=+{res['8B_branch']['b1_eig_vs_rand_gain']:.3f}, ratio={res['8B_branch']['eig_ratio']:.2f}x) | "
            f"8C stop={res['8C_metacog']['certain_stop_rate']:.3f} exact={res['8C_metacog']['certain_exact']:.3f} "
            f"contra={res['8C_metacog']['contra_reject']:.3f} | "
            f"8D post={res['8D_japanese_qa']['lang_qa_post_acc']:.3f} ood={res['8D_japanese_qa']['lang_qa_answer_ood']:.3f} "
            f"vram={res['peak_vram_gb']:.3f}GB",
            flush=True,
        )

    mean = {
        "8A_passive_acc": float(np.mean([r["8A_atomic_compound"]["passive_acc"] for r in per_seed])),
        "8A_rand_b1_acc": float(np.mean([r["8A_atomic_compound"]["random_b1_acc"] for r in per_seed])),
        "8A_eig_b1_acc": float(np.mean([r["8A_atomic_compound"]["eig_b1_acc"] for r in per_seed])),
        "8A_eig_b2_acc": float(np.mean([r["8A_atomic_compound"]["eig_b2_acc"] for r in per_seed])),
        "8A_eig_vs_pas_gain": float(np.mean([r["8A_atomic_compound"]["eig_vs_pas_gain"] for r in per_seed])),
        "8A_b1_eig_vs_rand_gain": float(np.mean([r["8A_atomic_compound"]["b1_eig_vs_rand_gain"] for r in per_seed])),
        "8A_eig_ratio": float(np.mean([r["8A_atomic_compound"]["eig_ratio"] for r in per_seed])),
        "8B_passive_acc": float(np.mean([r["8B_branch"]["passive_acc"] for r in per_seed])),
        "8B_rand_b1_acc": float(np.mean([r["8B_branch"]["random_b1_acc"] for r in per_seed])),
        "8B_eig_b1_acc": float(np.mean([r["8B_branch"]["eig_b1_acc"] for r in per_seed])),
        "8B_eig_b2_acc": float(np.mean([r["8B_branch"]["eig_b2_acc"] for r in per_seed])),
        "8B_b1_eig_vs_rand_gain": float(np.mean([r["8B_branch"]["b1_eig_vs_rand_gain"] for r in per_seed])),
        "8B_eig_ratio": float(np.mean([r["8B_branch"]["eig_ratio"] for r in per_seed])),
        "8C_certain_stop_rate": float(np.mean([r["8C_metacog"]["certain_stop_rate"] for r in per_seed])),
        "8C_certain_exact": float(np.mean([r["8C_metacog"]["certain_exact"] for r in per_seed])),
        "8C_contra_reject": float(np.mean([r["8C_metacog"]["contra_reject"] for r in per_seed])),
        "8C_contra_wasted_asks": float(np.sum([r["8C_metacog"]["contra_wasted_asks"] for r in per_seed])),
        "8D_lang_qa_pre_acc": float(np.mean([r["8D_japanese_qa"]["lang_qa_pre_acc"] for r in per_seed])),
        "8D_lang_qa_post_acc": float(np.mean([r["8D_japanese_qa"]["lang_qa_post_acc"] for r in per_seed])),
        "8D_lang_qa_gain": float(np.mean([r["8D_japanese_qa"]["lang_qa_gain"] for r in per_seed])),
        "8D_lang_qa_answer_ood": float(np.mean([r["8D_japanese_qa"]["lang_qa_answer_ood"] for r in per_seed])),
        "8D_uncertain_preserve": float(np.mean([r["8D_japanese_qa"]["uncertain_preserve_rate"] for r in per_seed])),
        "truncation_count": float(np.sum([r["8D_japanese_qa"]["truncation_count"] for r in per_seed])),
        "peak_vram_gb": float(np.max([r["peak_vram_gb"] for r in per_seed])),
    }

    gates = {
        "8A_eig_b2_ge_0.88": mean["8A_eig_b2_acc"] >= 0.88,
        "8A_gain_vs_passive_ge_0.35": mean["8A_eig_vs_pas_gain"] >= 0.35,
        "8A_b1_advantage_ge_0.12": mean["8A_b1_eig_vs_rand_gain"] >= 0.12,
        "8B_eig_b2_ge_0.85": mean["8B_eig_b2_acc"] >= 0.85,
        "8B_b1_advantage_ge_0.20": mean["8B_b1_eig_vs_rand_gain"] >= 0.20,
        "8B_eig_ratio_gt_1.5": mean["8B_eig_ratio"] > 1.50,
        "8C_certain_stop_ge_0.95": mean["8C_certain_stop_rate"] >= 0.95,
        "8C_certain_exact_ge_0.90": mean["8C_certain_exact"] >= 0.90,
        "8C_contra_reject_ge_0.92": mean["8C_contra_reject"] >= 0.92,
        "8C_contra_wasted_0": mean["8C_contra_wasted_asks"] == 0,
        "8D_post_acc_ge_0.85": mean["8D_lang_qa_post_acc"] >= 0.85,
        "8D_gain_ge_0.30": mean["8D_lang_qa_gain"] >= 0.30,
        "8D_ood_ge_0.90": mean["8D_lang_qa_answer_ood"] >= 0.90,
        "truncation_0": mean["truncation_count"] == 0,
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
    with open("runs/p8_inquiry_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_plain_html(traces_s42, summary, Path("outputs/phase8_inquiry_trace.html"))
    print("GATES:", json.dumps(gates, indent=2))
    print("ALL_GATES_PASS:", summary["all_gates_pass"])


if __name__ == "__main__":
    main()
