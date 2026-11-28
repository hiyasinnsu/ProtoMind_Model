"""Phase 6 (Task 6-3): Train `AbstractionRetriever` across 3 seeds (`s42 / s43 / s44`).

Trains strictly on synthetic `ID_RULE_IDS` and `!is_comp_ood_spec` macro, compound-predicate,
and causal-relay episodes (ZERO `COMP_OOD`, ZERO `data_graph/phase6` leakage).

Run:
  python -X utf8 train_phase6_retriever.py runs/p2_full_protomind_sess_g15_s42/last.pt 42 12 runs/p6_retriever_s42
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.abstraction_world import (
    NestedCondNode,
    _collect_state_relay_pairs,
    apply_nested_cond_rule,
)
from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_XOR,
    REL_SELF,
    _sample_spec_for_category,
    eval_compound_mask,
    is_comp_ood_spec,
)
from env_graph.concept_world import ATTR_CARD, ATTR_STATE, NUM_ATTRS, sample_random_graph
from env_graph.multistep import apply_rule_sequence, rule_writes_attr
from env_graph.rules import ID_RULE_IDS, NUM_ACTIONS, apply_known_rule
from models.abstraction_library import SpontaneousAbstractionLibrary
from models.abstraction_reasoner import AbstractionRetriever
from models.compound_cond import encode_phi_q
from models.graph_common import predict_graph_from_logits
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed
from train_phase5_lang import precompute_crisp_atom_banks


def _build_synthetic_pools(
    pm: ProtoMindV2,
    c_bank: torch.Tensor,
    a_bank: torch.Tensor,
    lib: SpontaneousAbstractionLibrary,
    rng: np.random.Generator,
    dev: torch.device,
) -> dict:
    """Build synthetic ID-only macro pool, Depth-2 predicate pool, and ID relay pool with probe sigs."""
    # 1. Synthetic ID 2-step macros (120 distinct pairs)
    P_m = 12
    px_m = lib.probe_x[:P_m].to(dev)
    pe_m = lib.probe_edges[:P_m].to(dev)
    pm_m = lib.probe_mask[:P_m].to(dev)
    id_list = list(ID_RULE_IDS)
    mac_pairs: list[tuple[int, int]] = []
    mac_deltas: list[torch.Tensor] = []
    mac_zs: list[torch.Tensor] = []

    seen_p: set[tuple[int, int]] = set()
    while len(mac_pairs) < 96:
        r1 = int(id_list[int(rng.integers(0, len(id_list)))])
        r2 = int(id_list[int(rng.integers(0, len(id_list)))])
        if r1 == r2 or (r1, r2) in seen_p or rule_writes_attr(r1) == rule_writes_attr(r2):
            continue
        z1 = torch.cat([c_bank[r1 // NUM_ACTIONS], a_bank[r1 % NUM_ACTIONS]], dim=-1)
        z2 = torch.cat([c_bank[r2 // NUM_ACTIONS], a_bank[r2 % NUM_ACTIONS]], dim=-1)
        with torch.no_grad():
            lg1 = pm.world_predictor(px_m, pe_m, pm_m, z1.unsqueeze(0).expand(P_m, -1)).view(P_m, px_m.shape[1], NUM_ATTRS, ATTR_CARD)
            y1 = predict_graph_from_logits(lg1, pm_m)
            lg2 = pm.world_predictor(y1, pe_m, pm_m, z2.unsqueeze(0).expand(P_m, -1)).view(P_m, px_m.shape[1], NUM_ATTRS, ATTR_CARD)
            y2 = predict_graph_from_logits(lg2, pm_m)
        if torch.equal(y2, px_m):
            continue
        seen_p.add((r1, r2))
        delta = ((y2 != px_m) & pm_m.unsqueeze(-1)).float().sum(dim=1) / pm_m.sum(dim=1, keepdim=True).clamp(min=1).float()
        mac_pairs.append((r1, r2))
        mac_deltas.append(delta.reshape(-1).cpu())
        mac_zs.append((0.5 * (z1 + z2)).cpu())

    # 2. Synthetic non-OOD Depth-2 compound predicates (64 distinct)
    P = lib.probe_x.shape[0]
    px_p = lib.probe_x.to(dev)
    pe_p = lib.probe_edges.to(dev)
    pm_p = lib.probe_mask.to(dev)
    pred_specs: list[CompoundRuleSpec] = []
    pred_feats: list[torch.Tensor] = []
    pred_zs: list[torch.Tensor] = []
    seen_pred: set[tuple] = set()
    cats = ("and", "or", "nor", "nand", "xor", "rel_logic")

    while len(pred_specs) < 64:
        cat = cats[len(pred_specs) % len(cats)]
        sp = _sample_spec_for_category(rng, cat, want_ood=False)
        if is_comp_ood_spec(sp):
            continue
        key = (tuple(sorted((l.c_idx, l.neg, l.rel_mode) for l in sp.lits)), sp.ops)
        if key in seen_pred:
            continue
        seen_pred.add(key)
        masks_np = np.stack([eval_compound_mask(sp, lib.probe_x[k].numpy(), lib.probe_edges[k].numpy(), lib.probe_mask[k].numpy()) for k in range(P)])
        m_t = torch.from_numpy(masks_np).bool()
        feat = torch.where(lib.probe_mask, torch.where(m_t, 1.0, -1.0), 0.0).reshape(-1)
        zc_m = 0.5 * (c_bank[sp.lits[0].c_idx] + c_bank[sp.lits[1].c_idx]).cpu()
        pred_specs.append(CompoundRuleSpec(sp.lits, sp.ops, 0))
        pred_feats.append(feat)
        pred_zs.append(zc_m)

    # 3. ID State-Relay vs Non-Relay 2-step pairs
    relays = _collect_state_relay_pairs(ID_RULE_IDS, require_comp_ood=False)
    return {
        "mac_pairs": mac_pairs,
        "mac_deltas": torch.stack(mac_deltas, dim=0),
        "mac_zs": torch.stack(mac_zs, dim=0),
        "pred_specs": pred_specs,
        "pred_feats": torch.stack(pred_feats, dim=0),
        "pred_zs": torch.stack(pred_zs, dim=0),
        "id_relays": relays,
        "id_rules": id_list,
    }


def _sample_macro_batch(
    rng: np.random.Generator,
    pools: dict,
    batch_size: int,
    n_cands: int = 8,
    k_sup: int = 4,
    dev: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cand_ids = rng.choice(len(pools["mac_pairs"]), size=n_cands, replace=False).tolist()
    md = pools["mac_deltas"][cand_ids].to(dev)
    mz = pools["mac_zs"][cand_ids].to(dev)
    id_rules = pools["id_rules"]

    sx_l, sy_l, se_l, sm_l, tgt_l = [], [], [], [], []
    for bi in range(batch_size):
        pos_slot = bi % n_cands
        mr1, mr2 = pools["mac_pairs"][cand_ids[pos_slot]]
        u = rng.random()
        if u < 0.35:
            seq = [mr1, mr2]
        elif u < 0.70:
            rx = int(id_rules[int(rng.integers(0, len(id_rules)))])
            seq = [mr1, mr2, rx] if rng.random() < 0.5 else [rx, mr1, mr2]
        else:
            rx = int(id_rules[int(rng.integers(0, len(id_rules)))])
            ry = int(id_rules[int(rng.integers(0, len(id_rules)))])
            seq = [mr1, mr2, rx, ry]
        bx, by, be, bm = [], [], [], []
        for _ in range(k_sup):
            for _t in range(15):
                g = sample_random_graph(rng)
                y, _ = apply_rule_sequence(seq, g.nodes, g.edges, g.node_mask)
                if np.any(y != g.nodes):
                    break
            bx.append(torch.from_numpy(g.nodes))
            by.append(torch.from_numpy(y))
            be.append(torch.from_numpy(g.edges))
            bm.append(torch.from_numpy(g.node_mask))
        sx_l.append(torch.stack(bx)); sy_l.append(torch.stack(by)); se_l.append(torch.stack(be)); sm_l.append(torch.stack(bm))
        tgt_l.append(pos_slot)

    return (
        torch.stack(sx_l).to(dev),
        torch.stack(sy_l).to(dev),
        torch.stack(se_l).to(dev),
        torch.stack(sm_l).to(dev),
        md,
        mz,
        torch.tensor(tgt_l, dtype=torch.long, device=dev),
    )


def _sample_pred_batch(
    rng: np.random.Generator,
    pools: dict,
    batch_size: int,
    n_cands: int = 8,
    k_sup: int = 4,
    dev: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cand_ids = rng.choice(len(pools["pred_specs"]), size=n_cands, replace=False).tolist()
    pf = pools["pred_feats"][cand_ids].to(dev)
    pz = pools["pred_zs"][cand_ids].to(dev)

    sx_l, sy_l, se_l, sm_l, tgt_l = [], [], [], [], []
    for bi in range(batch_size):
        pos_slot = bi % n_cands
        sp_pos = pools["pred_specs"][cand_ids[pos_slot]]
        u = rng.random()
        if u < 0.45:
            expr = sp_pos
        elif u < 0.80:
            c3 = int(rng.integers(1, 20))
            l3 = CompoundRuleSpec((AtomLit(c3, int(rng.random() < 0.35), REL_SELF),), (), 0)
            expr = NestedCondNode(int(rng.choice([OP_AND, OP_OR, OP_XOR])), sp_pos, l3)
        else:
            other_slot = (pos_slot + 1 + int(rng.integers(0, n_cands - 1))) % n_cands
            sp_other = pools["pred_specs"][cand_ids[other_slot]]
            expr = NestedCondNode(int(rng.choice([OP_AND, OP_OR, OP_XOR])), sp_pos, sp_other)
        ai = int(rng.integers(0, NUM_ACTIONS))
        # Ensure non-noop action if possible
        for _ in range(10):
            g_t = sample_random_graph(rng)
            if np.any(apply_nested_cond_rule(expr, ai, g_t.nodes, g_t.edges, g_t.node_mask) != g_t.nodes):
                break
            ai = int(rng.integers(0, NUM_ACTIONS))

        bx, by, be, bm = [], [], [], []
        for _ in range(k_sup):
            for _t in range(15):
                g = sample_random_graph(rng)
                y = apply_nested_cond_rule(expr, ai, g.nodes, g.edges, g.node_mask)
                if np.any(y != g.nodes):
                    break
            bx.append(torch.from_numpy(g.nodes))
            by.append(torch.from_numpy(y))
            be.append(torch.from_numpy(g.edges))
            bm.append(torch.from_numpy(g.node_mask))
        sx_l.append(torch.stack(bx)); sy_l.append(torch.stack(by)); se_l.append(torch.stack(be)); sm_l.append(torch.stack(bm))
        tgt_l.append(pos_slot)

    return (
        torch.stack(sx_l).to(dev),
        torch.stack(sy_l).to(dev),
        torch.stack(se_l).to(dev),
        torch.stack(sm_l).to(dev),
        pf,
        pz,
        torch.tensor(tgt_l, dtype=torch.long, device=dev),
    )


def _sample_relay_batch(
    rng: np.random.Generator,
    pools: dict,
    batch_size: int,
    k_sup: int = 4,
    dev: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    relays = pools["id_relays"]
    id_rules = pools["id_rules"]
    sx_l, sy_l, se_l, sm_l, is_rel, attr_t, val_t = [], [], [], [], [], [], []

    for bi in range(batch_size):
        pos = (bi % 2 == 0)
        if pos:
            r1, r2, sv = relays[int(rng.integers(0, len(relays)))]
            seq = [r1, r2]
        else:
            while True:
                ra = int(id_rules[int(rng.integers(0, len(id_rules)))])
                rb = int(id_rules[int(rng.integers(0, len(id_rules)))])
                if ra != rb and rule_writes_attr(ra) != rule_writes_attr(rb):
                    break
            seq = [ra, rb]
            sv = 0

        bx, by, be, bm = [], [], [], []
        for _ in range(k_sup):
            for _t in range(15):
                g = sample_random_graph(rng)
                y, _ = apply_rule_sequence(seq, g.nodes, g.edges, g.node_mask)
                if np.any(y != g.nodes):
                    break
            bx.append(torch.from_numpy(g.nodes))
            by.append(torch.from_numpy(y))
            be.append(torch.from_numpy(g.edges))
            bm.append(torch.from_numpy(g.node_mask))
        sx_l.append(torch.stack(bx)); sy_l.append(torch.stack(by)); se_l.append(torch.stack(be)); sm_l.append(torch.stack(bm))
        is_rel.append(1.0 if pos else 0.0)
        attr_t.append(ATTR_STATE)
        val_t.append(sv)

    return (
        torch.stack(sx_l).to(dev),
        torch.stack(sy_l).to(dev),
        torch.stack(se_l).to(dev),
        torch.stack(sm_l).to(dev),
        torch.tensor(is_rel, dtype=torch.float32, device=dev),
        torch.tensor(attr_t, dtype=torch.long, device=dev),
        torch.tensor(val_t, dtype=torch.long, device=dev),
    )


@torch.no_grad()
def _eval_retriever(ret: AbstractionRetriever, pools: dict, seed: int, dev: torch.device) -> dict[str, float]:
    ret.eval()
    rng = np.random.default_rng(seed + 88801)
    mac_top3, pred_top3, rel_acc, val_top2 = [], [], [], []
    for _ in range(4):
        sx, sy, se, sm, md, mz, tgt = _sample_macro_batch(rng, pools, 32, n_cands=8, dev=dev)
        sc = ret.score_macros(ret.encode_episode(sx, sy, se, sm)["q_ep"], md, mz)
        top3 = torch.argsort(sc, dim=-1, descending=True)[:, :3]
        mac_top3.append((top3 == tgt.unsqueeze(1)).any(dim=1).float().mean().item())

        sx, sy, se, sm, pf, pz, tgt = _sample_pred_batch(rng, pools, 32, n_cands=8, dev=dev)
        sc_p = ret.score_predicates(ret.encode_episode(sx, sy, se, sm)["q_ep"], pf, pz)
        top3_p = torch.argsort(sc_p, dim=-1, descending=True)[:, :3]
        pred_top3.append((top3_p == tgt.unsqueeze(1)).any(dim=1).float().mean().item())

        sx, sy, se, sm, is_r, _at, vt = _sample_relay_batch(rng, pools, 32, dev=dev)
        ep = ret.encode_episode(sx, sy, se, sm)
        rel_acc.append(((ep["relay_logit"] > 0.0).float() == is_r).float().mean().item())
        pos_m = is_r > 0.5
        if bool(pos_m.any()):
            vt2 = torch.argsort(ep["relay_val_logits"][pos_m], dim=-1, descending=True)[:, :2]
            val_top2.append((vt2 == vt[pos_m].unsqueeze(1)).any(dim=1).float().mean().item())

    ret.train()
    return {
        "macro_top3": round(float(np.mean(mac_top3)), 4),
        "pred_top3": round(float(np.mean(pred_top3)), 4),
        "relay_acc": round(float(np.mean(rel_acc)), 4),
        "relay_val_top2": round(float(np.mean(val_top2)), 4),
    }


def main() -> None:
    ck = sys.argv[1]
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(f"runs/p6_retriever_s{seed}")

    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm_pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
    pm.load_state_dict(pm_pl["model_state"])
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)

    lib = SpontaneousAbstractionLibrary(probe_seed=6061, n_probe=16)
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed=seed, dev=dev)
    rng_pool = np.random.default_rng(seed + 77001)
    pools = _build_synthetic_pools(pm, c_bank, a_bank, lib, rng_pool, dev)

    ret = AbstractionRetriever(d_model=pm.d_model).to(dev)
    opt = torch.optim.AdamW(ret.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 606)
    STEPS_PER_EP = 90
    BS = 32
    best_sc = -1.0
    t0 = time.time()
    hist: list[dict] = []

    for ep in range(1, epochs + 1):
        ret.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tot_l = 0.0
        for _step in range(STEPS_PER_EP):
            # 1. Macro contrastive batch
            sx, sy, se, sm, md, mz, tgt_m = _sample_macro_batch(rng, pools, BS, n_cands=8, dev=dev)
            sc_m = ret.score_macros(ret.encode_episode(sx, sy, se, sm)["q_ep"], md, mz)
            l_mac = F.cross_entropy(sc_m, tgt_m)

            # 2. Predicate contrastive batch
            sx_p, sy_p, se_p, sm_p, pf, pz, tgt_p = _sample_pred_batch(rng, pools, BS, n_cands=8, dev=dev)
            sc_p = ret.score_predicates(ret.encode_episode(sx_p, sy_p, se_p, sm_p)["q_ep"], pf, pz)
            l_pred = F.cross_entropy(sc_p, tgt_p)

            # 3. Relay batch
            sx_r, sy_r, se_r, sm_r, is_r, at_r, vt_r = _sample_relay_batch(rng, pools, BS, dev=dev)
            ep_r = ret.encode_episode(sx_r, sy_r, se_r, sm_r)
            l_rel = F.binary_cross_entropy_with_logits(ep_r["relay_logit"], is_r)
            pos_m = is_r > 0.5
            if bool(pos_m.any()):
                l_rel = l_rel + 0.5 * F.cross_entropy(ep_r["relay_attr_logits"][pos_m], at_r[pos_m]) + 0.5 * F.cross_entropy(ep_r["relay_val_logits"][pos_m], vt_r[pos_m])

            loss = l_mac + l_pred + 0.8 * l_rel
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ret.parameters(), 1.0)
            opt.step()
            tot_l += float(loss)

        sched.step()
        if ep % 4 == 0 or ep == epochs:
            vm = _eval_retriever(ret, pools, seed, dev)
            sc = 0.35 * vm["macro_top3"] + 0.35 * vm["pred_top3"] + 0.20 * vm["relay_acc"] + 0.10 * vm["relay_val_top2"]
            peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0
            row = {"ep": ep, "loss": round(tot_l / STEPS_PER_EP, 4), "score": round(sc, 4), "peak_vram_gb": peak_gb, **vm}
            hist.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if sc > best_sc:
                best_sc = sc
                atomic_save_checkpoint({
                    "version": "p6_retriever_v1",
                    "seed": seed,
                    "epoch": ep,
                    "d_model": pm.d_model,
                    "model_state": ret.state_dict(),
                    "val_metrics": vm,
                }, out_dir / "best.pt")

    res = {
        "version": "p6_retriever_v1",
        "seed": seed,
        "params": sum(p.numel() for p in ret.parameters()),
        "sec": round(time.time() - t0, 1),
        "hist": hist,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    main()
