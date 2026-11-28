"""Phase 5 Milestone 5A (Task 5-3): Train & evaluate `CompoundLogicReasoner`.

Trains `CompoundCondProposer` on `data_graph/phase5/train.pt` against frozen Phase 2 `g15`, builds
unsupervised `(proc_c_bank, proc_a_bank)` from `data_graph/full/train.pt`, calibrates `tau_contra`
on `val.pt`, and evaluates `val` (`EVAL_TEST=0`) or `test_id / test_comp_ood / test_depth3_ood` (`EVAL_TEST=1`).

Run:
  EVAL_TEST=0 python -X utf8 train_phase5_cond.py runs/p2_full_protomind_sess_g15_s42/last.pt 42 25 runs/p5_cond_s42
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.compound_logic import (
    CAT_AND,
    CAT_CONTRA,
    CAT_DEPTH3,
    CAT_NAND,
    CAT_NAMES,
    CAT_NEG,
    CAT_NOR,
    CAT_OR,
    CAT_REL,
    CAT_REL_LOGIC,
    CAT_SINGLE,
    CAT_XOR,
    OP_SINGLE,
)
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS, sample_random_graph
from env_graph.rules import ID_RULE_IDS, NUM_ACTIONS, NUM_CONDITIONS, apply_known_rule
from models.compound_cond import (
    CompoundLogicReasoner,
    blend_mask_and_action,
    combine_logic_masks_soft,
    encode_phi_q,
    eval_action_probs,
    eval_literal_soft,
)
from models.graph_common import graph_ce_loss, graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed


@torch.no_grad()
def _precompute_atom_banks(pm: ProtoMindV2, seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute canonical 64D `(c_dir_bank [20, 64], a_dir_bank [14, 64])` from `ID_RULE_IDS` ONLY."""
    rng = np.random.default_rng(seed + 15007)
    D = pm.d_model
    half = D // 2
    c_acc = torch.zeros((NUM_CONDITIONS, half), device=dev)
    c_cnt = torch.zeros((NUM_CONDITIONS,), device=dev)
    a_acc = torch.zeros((NUM_ACTIONS, half), device=dev)
    a_cnt = torch.zeros((NUM_ACTIONS,), device=dev)
    M_EP, K, N = 4, 4, 8

    for r in ID_RULE_IDS:
        c_idx, a_idx = r // NUM_ACTIONS, r % NUM_ACTIONS
        sx = torch.zeros((M_EP, K, N, NUM_ATTRS), dtype=torch.long, device=dev)
        sy = torch.zeros((M_EP, K, N, NUM_ATTRS), dtype=torch.long, device=dev)
        se = torch.zeros((M_EP, K, N, N), dtype=torch.long, device=dev)
        sm = torch.zeros((M_EP, K, N), dtype=torch.bool, device=dev)
        for m in range(M_EP):
            for k in range(K):
                g = sample_random_graph(rng)
                for _ in range(20):
                    y_np = apply_known_rule(r, g.nodes, g.edges, g.node_mask)
                    if not np.array_equal(y_np, g.nodes):
                        break
                    g = sample_random_graph(rng)
                sx[m, k] = torch.from_numpy(g.nodes)
                sy[m, k] = torch.from_numpy(y_np)
                se[m, k] = torch.from_numpy(g.edges)
                sm[m, k] = torch.from_numpy(g.node_mask)
        o = pm(sx, sy, se, sm, sx[:, 0], se[:, 0], sm[:, 0], use_memory=False)
        zm = o["z_win"].mean(dim=0)
        c_acc[c_idx] += zm[:half]
        c_cnt[c_idx] += 1.0
        a_acc[a_idx] += zm[half:]
        a_cnt[a_idx] += 1.0

    c_bank = c_acc / c_cnt.clamp(min=1.0).unsqueeze(-1)
    a_bank = a_acc / a_cnt.clamp(min=1.0).unsqueeze(-1)
    return c_bank, a_bank


@torch.no_grad()
def _build_unsupervised_proc_mem(reasoner: CompoundLogicReasoner, seed: int, dev: torch.device) -> None:
    """Populate `(proc_c_bank, proc_a_bank)` strictly via unsupervised behavioral consolidation on `full/train.pt`."""
    d = torch.load("data_graph/full/train.pt", weights_only=True)
    clean_idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0][:4096]
    zs, errs = [], []
    pm = reasoner.pm
    for s in range(0, len(clean_idx), 64):
        idx = clean_idx[s : s + 64]
        sx = d["support_x"][idx].to(dev)
        sy = d["support_y"][idx].to(dev)
        se = d["support_edges"][idx].to(dev)
        sm = d["support_mask"][idx].to(dev)
        o = pm(sx, sy, se, sm, d["query_x"][idx].to(dev), d["query_edges"][idx].to(dev), d["query_mask"][idx].to(dev), use_memory=False)
        bm = o["hyp_errs"].argmin(dim=1)
        zb = o["hyp_slots"][torch.arange(len(idx), device=dev), bm]
        be = o["hyp_errs"][torch.arange(len(idx), device=dev), bm]
        ok = be < 0.015
        if bool(ok.any()):
            zs.append(zb[ok].cpu())
            errs.append(be[ok].cpu())
    z_ex = torch.cat(zs, dim=0)
    e_ex = torch.cat(errs, dim=0)

    rng = np.random.default_rng(seed + 999)
    pgs = [sample_random_graph(rng) for _ in range(16)]
    px = torch.from_numpy(np.stack([g.nodes for g in pgs])).to(dev)
    pe = torch.from_numpy(np.stack([g.edges for g in pgs])).to(dev)
    pmask = torch.from_numpy(np.stack([g.node_mask for g in pgs])).bool().to(dev)
    reasoner.build_behavioral_memory(
        z_ex, e_ex, px, pe, pmask, min_count=6, max_c=24, max_a=18, c_agree_thresh=0.92
    )


def _to_dev(ds: dict[str, torch.Tensor], idx: torch.Tensor, dev: torch.device) -> dict[str, torch.Tensor]:
    return {k: v[idx].to(dev) for k, v in ds.items()}


@torch.no_grad()
def _collect_eval(
    reasoner: CompoundLogicReasoner,
    ds: dict[str, torch.Tensor],
    dev: torch.device,
    max_lits: int = 3,
) -> dict[str, torch.Tensor]:
    reasoner.eval()
    N = len(ds["n_lits"])
    q_ok, sup_acc, errs, pred_d = [], [], [], []
    for s in range(0, N, 32):
        idx = torch.arange(s, min(s + 32, N))
        b = _to_dev(ds, idx, dev)
        res = reasoner.solve(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            b["query_x"], b["query_edges"], b["query_mask"],
            max_lits=max_lits, use_proc_mem=True,
        )
        ok = graph_exact_accuracy(res["query_pred"], b["query_y"], b["query_mask"]).cpu()
        q_ok.append(ok)
        sup_acc.append(res["best_sup_acc"].cpu())
        errs.append(res["best_err"].cpu())
        pred_d.append(res["pred_depth"].cpu())
    return {
        "q_ok": torch.cat(q_ok),
        "sup_acc": torch.cat(sup_acc),
        "best_err": torch.cat(errs),
        "pred_depth": torch.cat(pred_d),
        "category": ds["category"].cpu(),
        "is_contra": ds["is_contra"].cpu(),
    }


def _metrics_from_raw(raw: dict[str, torch.Tensor], tau_contra: float) -> dict[str, float]:
    q_ok = raw["q_ok"]
    err = raw["best_err"]
    cat = raw["category"]
    is_c = raw["is_contra"] == 1
    pred_c = err >= tau_contra
    solvable_acc = torch.where(~pred_c, q_ok, torch.zeros_like(q_ok))

    out: dict[str, float] = {}
    for cid, cname in enumerate(CAT_NAMES):
        m = (cat == cid) & (~is_c)
        if bool(m.any()):
            out[cname] = round(float(solvable_acc[m].mean().item()), 4)

    # Aggregated gates
    logic2_m = (cat >= CAT_AND) & (cat <= CAT_XOR) & (~is_c)
    if bool(logic2_m.any()):
        out["logic2"] = round(float(solvable_acc[logic2_m].mean().item()), 4)
    rel_all_m = ((cat == CAT_REL) | (cat == CAT_REL_LOGIC)) & (~is_c)
    if bool(rel_all_m.any()):
        out["rel_all"] = round(float(solvable_acc[rel_all_m].mean().item()), 4)

    solv = ~is_c
    if bool(solv.any()):
        out["solvable_all"] = round(float(solvable_acc[solv].mean().item()), 4)
        out["false_contra_rate"] = round(float(pred_c[solv].float().mean().item()), 4)
    if bool(is_c.any()):
        out["contra_recall"] = round(float(pred_c[is_c].float().mean().item()), 4)
    return out


def _calibrate_tau_contra(raw_va: dict[str, torch.Tensor]) -> float:
    err = raw_va["best_err"]
    is_c = raw_va["is_contra"] == 1
    best_tau, best_score = 0.25, -1e9
    for t in np.linspace(0.05, 0.80, 31):
        pred_c = err >= float(t)
        rec = float(pred_c[is_c].float().mean().item()) if bool(is_c.any()) else 0.0
        fcr = float(pred_c[~is_c].float().mean().item()) if bool((~is_c).any()) else 0.0
        sc = rec - fcr
        if sc > best_score + 1e-9:
            best_score, best_tau = sc, float(t)
    return round(best_tau, 4)


def main() -> None:
    ck = sys.argv[1]
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(f"runs/p5_cond_v2_s{seed}")
    eval_test = os.environ.get("EVAL_TEST") == "1"
    eval_ckpt = os.environ.get("EVAL_CKPT")

    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pm_pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
    pm.load_state_dict(pm_pl["model_state"])
    pm.eval()

    reasoner = CompoundLogicReasoner(pm, n_slots=8, n_slot_layers=2).to(dev)
    c_bank, a_bank = _precompute_atom_banks(pm, seed=seed, dev=dev)
    _build_unsupervised_proc_mem(reasoner, seed=seed, dev=dev)

    data_dir = Path("data_graph/phase5")
    tr = torch.load(data_dir / "train.pt", weights_only=True)
    va = torch.load(data_dir / "val.pt", weights_only=True)
    solv_tr = (tr["is_contra"] == 0).nonzero(as_tuple=True)[0]

    out_dir.mkdir(parents=True, exist_ok=True)
    if eval_ckpt:
        epochs = 0

    opt = torch.optim.AdamW(reasoner.proposer.parameters(), lr=8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)

    t0 = time.time()
    BS = 32
    best_score = -1.0
    hist: list[dict] = []
    wp = pm.world_predictor

    for ep in range(1, epochs + 1):
        reasoner.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        perm = solv_tr[torch.randperm(len(solv_tr))]
        tot_loss = 0.0
        n_steps = 0

        for s in range(0, len(perm), BS):
            idx = perm[s : s + BS]
            b = _to_dev(tr, idx, dev)
            sx, sy, se, sm = b["support_x"], b["support_y"], b["support_edges"], b["support_mask"]
            B_s, K_s, N_s, _ = sx.shape
            n_lits = b["n_lits"]
            a_idx = b["a_idx"]
            lit_c = b["lit_c"]
            lit_neg = b["lit_neg"]
            lit_rel = b["lit_rel"]
            ops = b["ops"]

            out = reasoner.propose(sx, sy, se, sm)

            # 1. Action supervision (cosine + changed-node Stage-2 CE)
            za_tgt = a_bank[a_idx]
            l_act_cos = (1.0 - F.cosine_similarity(out["z_a_pred"], za_tgt, dim=-1)).mean()
            p_act = eval_action_probs(
                wp,
                sx.reshape(B_s * K_s, N_s, NUM_ATTRS),
                se.reshape(B_s * K_s, N_s, N_s),
                sm.reshape(B_s * K_s, N_s),
                out["z_a_pred"].unsqueeze(1).expand(B_s, K_s, -1).reshape(B_s * K_s, -1),
            ).view(B_s, K_s, N_s, NUM_ATTRS, ATTR_CARD)
            chg_cells = (sx != sy) & sm.unsqueeze(-1)
            if bool(chg_cells.any()):
                log_p = torch.log(p_act.clamp(min=1e-7))
                nll = -log_p.gather(-1, sy.long().clamp(0, ATTR_CARD - 1).unsqueeze(-1)).squeeze(-1)
                l_act_ce = nll[chg_cells].mean()
            else:
                l_act_ce = torch.zeros((), device=dev)

            # 2. Disjoint WTA matching across the 8 literal slots for k=0 (and k=1 when n_lits==2)
            n_slots = out["lit_z_c"].shape[1]
            used_slots = torch.zeros((B_s, n_slots), dtype=torch.bool, device=dev)
            win_slots: list[torch.Tensor] = []
            l_lit = torch.zeros((), device=dev)
            for k_lit in range(2):
                active_k = n_lits > k_lit
                if not bool(active_k.any()):
                    break
                zc_tgt = c_bank[lit_c[:, k_lit].clamp(min=0)].unsqueeze(1)  # (B, 1, 64)
                neg_tgt = lit_neg[:, k_lit].float().unsqueeze(1).expand(-1, n_slots)
                rel_tgt = lit_rel[:, k_lit].unsqueeze(1).expand(-1, n_slots)

                c_cos = 1.0 - F.cosine_similarity(out["lit_z_c"], zc_tgt, dim=-1)
                c_neg = F.binary_cross_entropy_with_logits(out["lit_neg_logits"], neg_tgt, reduction="none")
                c_rel = F.cross_entropy(out["lit_rel_logits"].reshape(-1, 11), rel_tgt.reshape(-1), reduction="none").view(B_s, n_slots)
                cost_k = (c_cos + 0.3 * c_neg + 0.3 * c_rel).masked_fill(used_slots, 1e6)
                win_k = cost_k.argmin(dim=1)
                used_slots = used_slots | F.one_hot(win_k, num_classes=n_slots).bool()
                win_slots.append(win_k)
                l_lit = l_lit + cost_k[torch.arange(B_s, device=dev), win_k][active_k].mean()

            # 3. Operator & compound flag losses
            op_tgt = torch.where(n_lits >= 2, ops[:, 0].clamp(min=0), torch.full_like(n_lits, OP_SINGLE))
            l_op = F.cross_entropy(out["op_logits"], op_tgt)
            l_cmp = F.binary_cross_entropy_with_logits(out["is_compound_logit"], (n_lits >= 2).float())

            # 4. End-to-end differentiable blend through frozen world_predictor using winning literal slots
            with torch.no_grad():
                q_f_sup = encode_phi_q(
                    wp,
                    sx.reshape(B_s * K_s, N_s, NUM_ATTRS),
                    se.reshape(B_s * K_s, N_s, N_s),
                    sm.reshape(B_s * K_s, N_s).bool(),
                )
            se_f = se.reshape(B_s * K_s, N_s, N_s)
            sm_f = sm.reshape(B_s * K_s, N_s)
            bi_ar = torch.arange(B_s, device=dev)

            def _eval_slot(w_idx: torch.Tensor) -> torch.Tensor:
                zc_w = out["lit_z_c"][bi_ar, w_idx].unsqueeze(1).expand(B_s, K_s, -1).reshape(B_s * K_s, -1)
                neg_w = torch.sigmoid(out["lit_neg_logits"][bi_ar, w_idx]).unsqueeze(1).expand(B_s, K_s).reshape(B_s * K_s)
                rel_w = F.softmax(out["lit_rel_logits"][bi_ar, w_idx], dim=-1).unsqueeze(1).expand(B_s, K_s, -1).reshape(B_s * K_s, -1)
                return eval_literal_soft(wp, q_f_sup, se_f, sm_f, zc_w, neg_w, rel_w)

            m0 = _eval_slot(win_slots[0])
            m1 = _eval_slot(win_slots[1]) if len(win_slots) > 1 else m0
            op_one = F.one_hot(op_tgt, num_classes=4).float().unsqueeze(1).expand(B_s, K_s, -1).reshape(B_s * K_s, 4)
            m_comb = combine_logic_masks_soft(m0, m1, op_one, sm_f).view(B_s, K_s, N_s)
            lg_e2e = blend_mask_and_action(sx, m_comb, p_act)
            l_e2e = graph_ce_loss(lg_e2e, sy, sx, sm, change_weight=3.0)

            loss = l_act_cos + l_act_ce + l_lit + 0.5 * l_op + 0.3 * l_cmp + l_e2e
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reasoner.proposer.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss)
            n_steps += 1

        sched.step()
        if ep % 5 == 0 or ep == epochs:
            raw_va = _collect_eval(reasoner, va, dev, max_lits=2)
            tau_c = _calibrate_tau_contra(raw_va)
            vm = _metrics_from_raw(raw_va, tau_c)
            score = (
                0.20 * vm.get("single", 0.0)
                + 0.35 * vm.get("logic2", 0.0)
                + 0.25 * vm.get("rel_all", 0.0)
                + 0.20 * vm.get("contra_recall", 0.0)
            )
            peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0
            row = {"ep": ep, "loss": round(tot_loss / max(1, n_steps), 4), "score": round(score, 4), "tau_contra": tau_c, "peak_vram_gb": peak_gb, **vm}
            hist.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if score > best_score:
                best_score = score
                atomic_save_checkpoint({
                    "version": "p5_cond_v2",
                    "teacher": ck,
                    "seed": seed,
                    "epoch": ep,
                    "tau_contra": tau_c,
                    "d_model": pm.d_model,
                    "n_slots": 8,
                    "n_slot_layers": 2,
                    "proposer_state": reasoner.proposer.state_dict(),
                    "proc_c_bank": reasoner.proc_c_bank.cpu(),
                    "proc_a_bank": reasoner.proc_a_bank.cpu(),
                    "val_metrics": vm,
                }, out_dir / "best.pt")

    if not eval_ckpt:
        atomic_save_checkpoint({
            "version": "p5_cond_v2",
            "teacher": ck,
            "seed": seed,
            "epoch": epochs,
            "tau_contra": hist[-1]["tau_contra"] if hist else 0.25,
            "d_model": pm.d_model,
            "n_slots": 8,
            "n_slot_layers": 2,
            "proposer_state": reasoner.proposer.state_dict(),
            "proc_c_bank": reasoner.proc_c_bank.cpu(),
            "proc_a_bank": reasoner.proc_a_bank.cpu(),
        }, out_dir / "last.pt")

    best_pl = torch.load(eval_ckpt if eval_ckpt else (out_dir / "best.pt"), map_location=dev, weights_only=False)
    reasoner.proposer.load_state_dict(best_pl["proposer_state"])
    reasoner.load_procedural_memory(best_pl["proc_c_bank"], best_pl["proc_a_bank"])

    raw_va = _collect_eval(reasoner, va, dev, max_lits=2)
    tau_best = _calibrate_tau_contra(raw_va) if eval_ckpt else float(best_pl["tau_contra"])
    val_best = _metrics_from_raw(raw_va, tau_best)
    if eval_ckpt and abs(tau_best - float(best_pl.get("tau_contra", -1.0))) > 1e-6:
        best_pl["tau_contra"] = tau_best
        best_pl["val_metrics"] = val_best
        atomic_save_checkpoint(best_pl, Path(eval_ckpt))
    res: dict = {
        "version": "p5_cond_v2",
        "seed": seed,
        "teacher": ck,
        "params_trainable": sum(p.numel() for p in reasoner.proposer.parameters()),
        "best_epoch": best_pl.get("epoch"),
        "tau_contra": tau_best,
        "sec": round(time.time() - t0, 1),
        "hist": hist,
        "val_best": val_best,
    }
    if eval_test:
        for sp, ml in (("test_id", 2), ("test_comp_ood", 2), ("test_depth3_ood", 3)):
            ds = torch.load(data_dir / f"{sp}.pt", weights_only=True)
            raw_sp = _collect_eval(reasoner, ds, dev, max_lits=ml)
            res[sp] = _metrics_from_raw(raw_sp, tau_best)

    print(json.dumps(res, ensure_ascii=False), flush=True)
    out_json = out_dir / ("eval_test.json" if eval_ckpt else "result.json")
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    main()
