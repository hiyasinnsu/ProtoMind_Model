"""Phase 6 (Task 6-2): Unsupervised 3-layer Wake-Sleep Spontaneous Abstraction Engine.

Zero `rule_id`, zero ground-truth macro/predicate/schema labels, zero regex/dictionaries:
1. `eval_tree_cond_expr_mask`: Evaluates flat Phase 5 dicts AND recursive Depth-3/4 `AutoPredicate` trees.
2. `consolidate_macros`: Behavioral-signature normalization + Byte-Pair MDL compression -> `DynamicChunkMemory`.
3. `consolidate_predicates`: Decoupled compound condition clustering across distinct actions -> `AutoPredicate`s.
4. `consolidate_relay_schemas`: Deduplicated causal attribute-relay anti-unification -> `AutoSchema`s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.compound_logic import OP_AND, OP_OR, OP_XOR, REL_SELF
from env_graph.concept_world import ATTR_CARD, ATTR_NAMES, MIN_ENTITIES, MAX_ENTITIES, NUM_ATTRS, sample_random_graph
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import (
    apply_rel_prop_soft,
    combine_logic_masks_soft,
    eval_atomic_cond_mask_from_qf,
    eval_literal_soft,
)
from models.graph_common import predict_graph_from_logits
from models.protomind_v2 import ProtoMindV2


def eval_tree_cond_expr_mask(
    wp: nn.Module,
    q_f: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    expr: dict,
) -> torch.Tensor:
    """Evaluate flat Phase 5 `CondExpr` OR nested `AutoPredicate` / binary-tree condition dicts -> `(B, N)`."""
    mask_f = node_mask.bool().float()
    if "z_c" in expr:
        return eval_literal_soft(
            wp,
            q_f,
            edges,
            node_mask,
            expr["z_c"].to(q_f.device).unsqueeze(0).expand(q_f.shape[0], -1),
            int(expr.get("neg", 0)),
            int(expr.get("rel_mode", REL_SELF)),
        )
    if "sub_expr" in expr:
        sub_m = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, expr["sub_expr"])
        mr = apply_rel_prop_soft(sub_m, edges, node_mask, int(expr.get("rel_mode", REL_SELF)))
        if int(expr.get("neg", 0)):
            return (1.0 - mr) * mask_f
        return mr
    if "left" in expr and "right" in expr:
        ml = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, expr["left"])
        mr = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, expr["right"])
        comb = combine_logic_masks_soft(ml, mr, int(expr["op"]), node_mask)
        if int(expr.get("neg", 0)):
            return (1.0 - comb) * mask_f
        return comb

    lits = expr["lits"]
    ops = expr["ops"]
    cur = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, lits[0])
    for idx, op_id in enumerate(ops):
        nxt = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, lits[idx + 1])
        cur = combine_logic_masks_soft(cur, nxt, int(op_id), node_mask)
    return cur


@dataclass
class AutoPredicate:
    """Spontaneously discovered reusable compound condition predicate (action-independent)."""

    pred_id: int
    name: str
    expr: dict
    probe_mask: torch.Tensor       # bool (P * N,) on active probe nodes
    probe_feat: torch.Tensor       # float32 (P * N,) signed mask feature in [-1, 1]
    z_summary: torch.Tensor        # float32 (64,) mean condition vector
    support_count: int
    distinct_actions: int
    description: str


@dataclass
class AutoSchema:
    """Spontaneously discovered parameterized causal attribute-relay schema."""

    schema_id: int
    name: str
    kind: str                      # "attr_relay"
    attr_idx: int
    support_count: int
    description: str


def _cond_only_clone(expr: dict) -> dict:
    if "left" in expr and "right" in expr:
        return {
            "op": int(expr["op"]),
            "left": _cond_only_clone(expr["left"]),
            "right": _cond_only_clone(expr["right"]),
            "neg": int(expr.get("neg", 0)),
        }
    if "sub_expr" in expr:
        return {
            "sub_expr": _cond_only_clone(expr["sub_expr"]),
            "neg": int(expr.get("neg", 0)),
            "rel_mode": int(expr.get("rel_mode", 0)),
        }
    return {
        "lits": [
            {"z_c": lt["z_c"].detach().cpu().clone(), "neg": int(lt["neg"]), "rel_mode": int(lt["rel_mode"])}
            if "z_c" in lt
            else _cond_only_clone(lt)
            for lt in expr["lits"]
        ],
        "ops": list(expr["ops"]),
    }


def _cond_mean_zc(expr: dict) -> torch.Tensor:
    zcs: list[torch.Tensor] = []
    if "z_c" in expr:
        zcs.append(expr["z_c"].detach().cpu())
    elif "sub_expr" in expr:
        zcs.append(_cond_mean_zc(expr["sub_expr"]))
    elif "left" in expr and "right" in expr:
        zcs.append(_cond_mean_zc(expr["left"]))
        zcs.append(_cond_mean_zc(expr["right"]))
    else:
        for lt in expr.get("lits", []):
            zcs.append(_cond_mean_zc(lt))
    return torch.stack(zcs, dim=0).mean(dim=0)


class SpontaneousAbstractionLibrary:
    """Unsupervised Wake-Sleep library mining macros, compound predicates, and relay schemas."""

    def __init__(self, probe_seed: int = 6061, n_probe: int = 32) -> None:
        rng = np.random.default_rng(probe_seed)
        pgs = [sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42)) for _ in range(n_probe)]
        self.probe_x = torch.from_numpy(np.stack([g.nodes for g in pgs])).long()
        self.probe_edges = torch.from_numpy(np.stack([g.edges for g in pgs])).long()
        self.probe_mask = torch.from_numpy(np.stack([g.node_mask for g in pgs])).bool()
        self.predicates: list[AutoPredicate] = []
        self.schemas: list[AutoSchema] = []
        self.macro_sigs: list[dict] = []  # {"slot_id": int, "name": str, "probe_delta": Tensor, "z_summary": Tensor}

    @torch.no_grad()
    def _rollout_probe_batch(
        self,
        pm: ProtoMindV2,
        z_list: list[torch.Tensor],
        max_p: int = 12,
    ) -> torch.Tensor:
        """Evaluate step vectors `(M, 128)` on first `max_p` probe boards -> `(M, P_m, N, 4)`."""
        dev = next(pm.parameters()).device
        P_m = min(max_p, self.probe_x.shape[0])
        px = self.probe_x[:P_m].to(dev)
        pe = self.probe_edges[:P_m].to(dev)
        pmask = self.probe_mask[:P_m].to(dev)
        N = px.shape[1]
        wp = pm.world_predictor
        outs: list[torch.Tensor] = []
        z_all = torch.stack([z.to(dev) for z in z_list], dim=0)
        for s in range(0, len(z_list), 64):
            zb = z_all[s : s + 64]
            B_c = zb.shape[0]
            lg = wp(
                px.unsqueeze(0).expand(B_c, P_m, N, NUM_ATTRS).reshape(B_c * P_m, N, NUM_ATTRS),
                pe.unsqueeze(0).expand(B_c, P_m, N, N).reshape(B_c * P_m, N, N),
                pmask.unsqueeze(0).expand(B_c, P_m, N).reshape(B_c * P_m, N),
                zb.unsqueeze(1).expand(B_c, P_m, -1).reshape(B_c * P_m, -1),
            ).view(B_c, P_m, N, NUM_ATTRS, ATTR_CARD)
            pr = predict_graph_from_logits(lg, pmask.unsqueeze(0).expand(B_c, P_m, N))
            outs.append(pr.cpu())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def consolidate_macros(
        self,
        pm: ProtoMindV2,
        verified_trajs: list[dict],
        chunk_mem: DynamicChunkMemory,
        tau_write: float = 0.25,
        min_freq: int = 4,
        mdl_overhead: float = 3.5,
        max_macros: int = 16,
    ) -> dict[str, int]:
        """Extract recurring multi-step macros via behavioral normalization + MDL BPE compression."""
        clean: list[dict] = []
        n_rejected = 0
        for tr in verified_trajs:
            if tr.get("is_contra", False) or float(tr.get("err", 1e9)) >= tau_write or not tr.get("z_steps"):
                n_rejected += 1
                continue
            clean.append(tr)
        if not clean:
            return {"n_clean": 0, "n_rejected": n_rejected, "n_macros": 0}

        # 1. Canonicalize all 128D step vectors by probe-board output agreement >= 0.96 (no rule_id labels!)
        all_z: list[torch.Tensor] = []
        all_err: list[float] = []
        traj_spans: list[tuple[int, int]] = []
        for tr in clean:
            st = len(all_z)
            for z in tr["z_steps"]:
                all_z.append(z.detach().cpu())
                all_err.append(float(tr["err"]))
            traj_spans.append((st, len(all_z)))

        P_m = min(32, self.probe_x.shape[0])
        px_m = self.probe_x[:P_m]
        pm_m = self.probe_mask[:P_m]
        n_active_cells = float(pm_m.sum().item() * NUM_ATTRS)
        pred_y_all = self._rollout_probe_batch(pm, all_z, max_p=P_m)

        # Sort indices by ascending episode error so clean medoids anchor clusters
        order = sorted(range(len(all_z)), key=lambda i: all_err[i])
        cluster_anchors: list[torch.Tensor] = []
        cluster_members: list[list[tuple[float, torch.Tensor, torch.Tensor]]] = []
        z_to_cid = [0] * len(all_z)

        for idx in order:
            yi = pred_y_all[idx]
            if not cluster_anchors:
                cluster_anchors.append(yi)
                cluster_members.append([(all_err[idx], yi, all_z[idx])])
                z_to_cid[idx] = 0
                continue
            med_stack = torch.stack(cluster_anchors, dim=0)
            eq_cells = ((med_stack == yi.unsqueeze(0)) & pm_m.unsqueeze(0).unsqueeze(-1)).sum(dim=(1, 2, 3)).float()
            agree = eq_cells / max(1.0, n_active_cells)
            best_c = int(agree.argmax().item())
            if float(agree[best_c].item()) >= 0.96:
                z_to_cid[idx] = best_c
                cluster_members[best_c].append((all_err[idx], yi, all_z[idx]))
            else:
                cluster_anchors.append(yi)
                cluster_members.append([(all_err[idx], yi, all_z[idx])])
                z_to_cid[idx] = len(cluster_anchors) - 1

        # Consensus medoid refinement + Sleep reconsolidation on majority-vote probe transition
        dev = next(pm.parameters()).device
        px_dev = px_m.to(dev)
        pe_dev = self.probe_edges[:P_m].to(dev)
        pm_dev = pm_m.to(dev)
        refined_clusters: list[tuple[torch.Tensor, torch.Tensor]] = []
        pm4 = pm_m.unsqueeze(-1)
        for members in cluster_members:
            if len(members) == 1:
                refined_clusters.append((members[0][1], members[0][2]))
                continue
            y_stack = torch.stack([m[1] for m in members], dim=0)  # (M_cl, P_m, N, 4)
            maj_y = torch.mode(y_stack, dim=0).values
            ag_vec = ((y_stack == maj_y.unsqueeze(0)) & pm4.unsqueeze(0)).sum(dim=(1, 2, 3)).float() / max(1.0, n_active_cells)
            best_m = max(range(len(members)), key=lambda u: (float(ag_vec[u].item()), -members[u][0]))
            best_ag = float(ag_vec[best_m].item())
            best_y, best_z = members[best_m][1], members[best_m][2]

            if len(members) >= 4 and best_ag < 0.9999:
                chg_cnt = ((maj_y != px_m) & pm4).sum(dim=(1, 2))
                P_s = min(6, P_m)
                top_p = torch.argsort(chg_cnt, descending=True)[:P_s]
                sx_r = px_m[top_p].unsqueeze(0).to(dev)
                sy_r = maj_y[top_p].unsqueeze(0).to(dev)
                se_r = self.probe_edges[:P_m][top_p].unsqueeze(0).to(dev)
                sm_r = pm_m[top_p].unsqueeze(0).to(dev)
                hyps = pm._induce_hypotheses(sx_r, sy_r, se_r, sm_r)
                herrs, _, _, evec, _ = pm._verify_hypotheses(hyps, sx_r, sy_r, se_r, sm_r, detach_predictor=True)
                pmin = herrs.min(dim=1).values
                for _t in range(1, pm.default_steps):
                    eg = torch.tanh(F.softplus(pm.err_gate_scale) * pmin.unsqueeze(-1).unsqueeze(-1))
                    hyps = hyps + eg * pm.hyp_refine(hyps + pm.err_fb_proj(evec).unsqueeze(1))
                    herrs, _, _, evec, _ = pm._verify_hypotheses(hyps, sx_r, sy_r, se_r, sm_r, detach_predictor=True)
                    pmin = herrs.min(dim=1).values
                z_ref = hyps[0, int(herrs[0].argmin().item())].detach().cpu()
                zf = z_ref.to(dev).unsqueeze(0).expand(P_m, -1)
                lg_ref = pm.world_predictor(px_dev, pe_dev, pm_dev, zf).view(P_m, px_m.shape[1], NUM_ATTRS, ATTR_CARD)
                y_ref = predict_graph_from_logits(lg_ref, pm_dev).cpu()
                ag_ref = float(((y_ref == maj_y) & pm4).sum().item()) / max(1.0, n_active_cells)
                if ag_ref > best_ag + 1e-6:
                    best_y, best_z = y_ref, z_ref

            refined_clusters.append((best_y, best_z))

        # Merge any refined clusters that now agree >= 0.99 across all P_m probe boards
        clusters: list[tuple[torch.Tensor, torch.Tensor]] = []
        cid_remap: dict[int, int] = {}
        for old_cid, (cy, cz) in enumerate(refined_clusters):
            if not clusters:
                clusters.append((cy, cz))
                cid_remap[old_cid] = 0
                continue
            m_st = torch.stack([c[0] for c in clusters], dim=0)
            ag_m = ((m_st == cy.unsqueeze(0)) & pm4.unsqueeze(0)).sum(dim=(1, 2, 3)).float() / max(1.0, n_active_cells)
            bc = int(ag_m.argmax().item())
            if float(ag_m[bc].item()) >= 0.99:
                cid_remap[old_cid] = bc
            else:
                cid_remap[old_cid] = len(clusters)
                clusters.append((cy, cz))
        z_to_cid = [cid_remap[c] for c in z_to_cid]

        sym_leaves: dict[int, list[torch.Tensor]] = {cid: [c[1]] for cid, c in enumerate(clusters)}
        sym_probe_y: dict[int, torch.Tensor] = {cid: c[0] for cid, c in enumerate(clusters)}
        seqs = [z_to_cid[st:en] for st, en in traj_spans]

        # 2. Iterative MDL Byte-Pair compression
        n_macros_added = 0
        next_sym = len(clusters)
        existing_macro_ys: list[torch.Tensor] = []

        while n_macros_added < max_macros:
            pair_counts: dict[tuple[int, int], int] = {}
            for sq in seqs:
                k_i = 0
                while k_i < len(sq) - 1:
                    pair = (sq[k_i], sq[k_i + 1])
                    if pair[0] != pair[1]:  # ignore redundant self-repeats
                        pair_counts[pair] = pair_counts.get(pair, 0) + 1
                    k_i += 1

            # Rank candidate pairs by frequency descending
            ranked = sorted(pair_counts.items(), key=lambda kv: -kv[1])
            chosen_pair: tuple[int, int] | None = None
            chosen_leaves: list[torch.Tensor] = []
            chosen_y: torch.Tensor | None = None
            chosen_freq = 0
            chosen_desc = ""

            for pair, freq in ranked:
                gain = float(freq) - mdl_overhead
                if freq < min_freq or gain <= 0.0:
                    break
                leaves = sym_leaves[pair[0]] + sym_leaves[pair[1]]
                if len(leaves) > 4:
                    continue
                # Verify combined sequence on probe boards: active & non-redundant vs pair[0] / pair[1] / existing macros
                cur = px_dev.clone()
                for zv in leaves:
                    zf = zv.to(dev).unsqueeze(0).expand(P_m, -1)
                    lg = pm.world_predictor(cur, pe_dev, pm_dev, zf).view(P_m, cur.shape[1], NUM_ATTRS, ATTR_CARD)
                    cur = predict_graph_from_logits(lg, pm_dev)
                cur_cpu = cur.cpu()
                eq0 = float(((cur_cpu == sym_probe_y[pair[0]]) & pm_m.unsqueeze(-1)).sum().item()) / max(1.0, n_active_cells)
                eq1 = float(((cur_cpu == sym_probe_y[pair[1]]) & pm_m.unsqueeze(-1)).sum().item()) / max(1.0, n_active_cells)
                eq_in = float(((cur_cpu == px_m) & pm_m.unsqueeze(-1)).sum().item()) / max(1.0, n_active_cells)
                if eq0 >= 0.9999 or eq1 >= 0.9999 or eq_in >= 0.9999:
                    continue
                if any(
                    float(((cur_cpu == ey) & pm_m.unsqueeze(-1)).sum().item()) / max(1.0, n_active_cells) >= 0.995
                    for ey in existing_macro_ys
                ):
                    continue
                chg_attrs = [ATTR_NAMES[a] for a in range(NUM_ATTRS) if bool(((cur_cpu[:, :, a] != px_m[:, :, a]) & pm_m).any())]
                chosen_pair = pair
                chosen_leaves = leaves
                chosen_y = cur_cpu
                chosen_freq = freq
                chosen_desc = f"自発発見({freq}回): [{'+'.join(chg_attrs)}]を連動更新する{len(leaves)}手手順"
                break

            if chosen_pair is None or chosen_y is None:
                break

            existing_macro_ys.append(chosen_y)

            macro_name = f"自動手順{len(self.macro_sigs) + 1}"
            items = [ProgramItem(kind="leaf", z=zv.detach().cpu().clone()) for zv in chosen_leaves]
            ok, sid = chunk_mem.register_chunk(
                name=macro_name,
                items=items,
                verify_err=0.0,
                origin="auto_macro",
                description=chosen_desc,
            )
            if not ok or sid is None:
                break

            P_delta = min(12, P_m)
            delta_attr = (
                ((chosen_y[:P_delta] != px_m[:P_delta]) & pm_m[:P_delta].unsqueeze(-1)).float().sum(dim=1)
                / pm_m[:P_delta].sum(dim=1, keepdim=True).clamp(min=1).float()
            )  # (P_delta, 4) -> 48-d matching AbstractionRetriever training
            z_sum = torch.stack(chosen_leaves, dim=0).mean(dim=0).cpu()
            self.macro_sigs.append({
                "slot_id": sid,
                "name": macro_name,
                "freq": chosen_freq,
                "probe_delta": delta_attr.reshape(-1),
                "z_summary": z_sum,
            })

            new_sym = next_sym
            next_sym += 1
            sym_leaves[new_sym] = chosen_leaves
            sym_probe_y[new_sym] = chosen_y

            # Replace chosen_pair greedily across sequences
            new_seqs: list[list[int]] = []
            for sq in seqs:
                out_sq: list[int] = []
                k_i = 0
                while k_i < len(sq):
                    if k_i + 1 < len(sq) and (sq[k_i], sq[k_i + 1]) == chosen_pair:
                        out_sq.append(new_sym)
                        k_i += 2
                    else:
                        out_sq.append(sq[k_i])
                        k_i += 1
                new_seqs.append(out_sq)
            seqs = new_seqs
            n_macros_added += 1

        return {"n_clean": len(clean), "n_rejected": n_rejected, "n_macros": n_macros_added}

    @torch.no_grad()
    def consolidate_predicates(
        self,
        pm: ProtoMindV2,
        verified_exprs: list[dict],
        base_c_bank: torch.Tensor,
        tau_write: float = 0.12,
        min_freq: int = 4,
        min_distinct_actions: int = 2,
        max_preds: int = 16,
    ) -> dict[str, int]:
        """Discover action-independent compound predicates from verified Depth-2+ solutions."""
        dev = next(pm.parameters()).device
        wp = pm.world_predictor
        px = self.probe_x.to(dev)
        pe = self.probe_edges.to(dev)
        pmask = self.probe_mask.to(dev)
        P, N, _ = px.shape
        from models.compound_cond import encode_phi_q, eval_action_probs
        qf = encode_phi_q(wp, px, pe, pmask)

        # Base atomic condition masks for novelty filtering
        C_b = base_c_bank.shape[0]
        base_m = (
            eval_atomic_cond_mask_from_qf(wp, qf, pmask, base_c_bank.to(dev).unsqueeze(0).expand(P, -1, -1)) >= 0.5
        ).permute(1, 0, 2) & pmask.unsqueeze(0)
        base_flat = base_m[:, pmask]  # (C_b, A_nodes)

        cands: list[tuple[float, dict, torch.Tensor, bytes]] = []
        n_rejected = 0
        Pa = min(8, P)
        for item in verified_exprs:
            if item.get("is_contra", False) or float(item.get("err", 1e9)) >= tau_write:
                n_rejected += 1
                continue
            ex = item["expr"]
            # Only consider genuinely compound conditions (>=2 literals or nested tree)
            is_compound = ("left" in ex and "right" in ex) or len(ex.get("lits", [])) >= 2
            if not is_compound:
                continue
            m = (eval_tree_cond_expr_mask(wp, qf, pe, pmask, ex) >= 0.5) & pmask
            m_flat = m[pmask].cpu()
            rate = float(m_flat.float().mean().item())
            if not (0.05 <= rate <= 0.95):
                continue
            # Filter out exact equivalents of existing atomic conditions or their complements
            agree_pos = (base_flat.cpu() == m_flat.unsqueeze(0)).float().mean(dim=1)
            agree_neg = (base_flat.cpu() == (~m_flat).unsqueeze(0)).float().mean(dim=1)
            if float(max(agree_pos.max().item(), agree_neg.max().item())) >= 0.99:
                continue

            pa = eval_action_probs(wp, px[:Pa], pe[:Pa], pmask[:Pa], ex["z_a"].to(dev).unsqueeze(0).expand(Pa, -1)).argmax(-1)
            pa = torch.where(pmask[:Pa].unsqueeze(-1), pa, torch.zeros_like(pa)).cpu().numpy().tobytes()
            cands.append((float(item["err"]), _cond_only_clone(ex), m_flat, pa))

        cands.sort(key=lambda x: x[0])
        # Store all cluster members: [action_sigs, medoid_mask_anchor, members=[(err, ex_c, m_flat)]]
        clusters: list[tuple[set[bytes], torch.Tensor, list[tuple[float, dict, torch.Tensor]]]] = []
        for err_c, ex_c, m_flat, a_sig in cands:
            placed = False
            if clusters:
                meds = torch.stack([cl[1] for cl in clusters], dim=0)
                agree = (meds == m_flat.unsqueeze(0)).float().mean(dim=1)
                best_cl = int(agree.argmax().item())
                if float(agree[best_cl].item()) >= 0.95:
                    a_set, _m_anchor, members = clusters[best_cl]
                    a_set.add(a_sig)
                    members.append((err_c, ex_c, m_flat))
                    placed = True
            if not placed:
                clusters.append(({a_sig}, m_flat, [(err_c, ex_c, m_flat)]))

        clusters.sort(key=lambda x: (-len(x[2]), -len(x[0])))
        existing_masks = [p.probe_mask for p in self.predicates]
        n_added = 0
        P_feat = min(16, P)
        n_active_16 = int(self.probe_mask[:P_feat].sum().item())
        for a_set, _m_anchor, members in clusters:
            if len(self.predicates) >= max_preds:
                break
            cnt = len(members)
            if cnt < min_freq or len(a_set) < min_distinct_actions:
                continue
            # Select consensus medoid maximizing Hamming agreement with cluster majority vote (tie-break: lowest err)
            mem_stack = torch.stack([m for _e, _ex, m in members], dim=0)
            maj_mask = mem_stack.float().mean(dim=0) >= 0.5
            maj_agree = (mem_stack == maj_mask.unsqueeze(0)).float().mean(dim=1)
            best_m_idx = max(range(len(members)), key=lambda u: (float(maj_agree[u].item()), -float(members[u][0])))
            _err_m, ex_m, m_m = members[best_m_idx]

            if existing_masks:
                em = torch.stack(existing_masks, dim=0)
                if float((em == m_m.unsqueeze(0)).float().mean(dim=1).max().item()) >= 0.94:
                    continue
                if float((em == (~m_m).unsqueeze(0)).float().mean(dim=1).max().item()) >= 0.94:
                    continue
            pid = len(self.predicates)
            # Reconstruct signed node mask on first min(16, P) probe boards so retriever dimension matches training
            full_m = torch.zeros((P_feat, N), dtype=torch.bool)
            full_m[self.probe_mask[:P_feat]] = m_m[:n_active_16]
            feat = torch.where(self.probe_mask[:P_feat], torch.where(full_m, 1.0, -1.0), 0.0).reshape(-1)
            pred_obj = AutoPredicate(
                pred_id=pid,
                name=f"自動条件{pid + 1}",
                expr=ex_m,
                probe_mask=m_m,
                probe_feat=feat,
                z_summary=_cond_mean_zc(ex_m),
                support_count=cnt,
                distinct_actions=len(a_set),
                description=f"自発発見({cnt}回, {len(a_set)}行動横断): 複合条件木を単一述語へ昇格",
            )
            self.predicates.append(pred_obj)
            existing_masks.append(m_m)
            n_added += 1

        return {"n_clean_cmp": len(cands), "n_rejected": n_rejected, "n_preds": n_added}

    @torch.no_grad()
    def consolidate_relay_schemas(
        self,
        pm: ProtoMindV2,
        verified_2step_trajs: list[dict],
        tau_write: float = 0.25,
        min_distinct_instances: int = 5,
    ) -> dict[str, int]:
        """Anti-unify causal `set_attr(a, v) -> if(attr[a]==v, act)` relay schemas across unique chains."""
        clean = [
            tr for tr in verified_2step_trajs
            if not tr.get("is_contra", False)
            and float(tr.get("err", 1e9)) < tau_write
            and len(tr.get("z_steps", [])) == 2
        ]
        if not clean:
            return {"n_unique_pairs": 0, "n_schemas": 0}

        P_r = min(12, self.probe_x.shape[0])
        dev = next(pm.parameters()).device
        px = self.probe_x[:P_r].to(dev)
        pe = self.probe_edges[:P_r].to(dev)
        pmask = self.probe_mask[:P_r].to(dev)

        z1_list = [tr["z_steps"][0] for tr in clean]
        z2_list = [tr["z_steps"][1] for tr in clean]
        y1_all = self._rollout_probe_batch(pm, z1_list, max_p=P_r)

        # Deduplicate by (sig(y1), sig(y2)) so repeated concrete macros only vote once
        seen_pairs: set[tuple[bytes, bytes]] = set()
        attr_votes = [0] * NUM_ATTRS
        px_cpu = self.probe_x[:P_r]
        pm_cpu = self.probe_mask[:P_r]

        for idx in range(len(clean)):
            y1 = y1_all[idx]
            sig1 = torch.where(pm_cpu.unsqueeze(-1), y1, torch.zeros_like(y1)).numpy().tobytes()
            z2_dev = z2_list[idx].to(dev).unsqueeze(0).expand(P_r, -1)
            lg2 = pm.world_predictor(y1.to(dev), pe, pmask, z2_dev).view(P_r, y1.shape[1], NUM_ATTRS, ATTR_CARD)
            y2 = predict_graph_from_logits(lg2, pmask).cpu()
            sig2 = torch.where(pm_cpu.unsqueeze(-1), y2, torch.zeros_like(y2)).numpy().tobytes()
            key = (sig1, sig2)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            chg1_any = ((y1 != px_cpu) & pm_cpu.unsqueeze(-1)).any(dim=-1)
            chg2_any = ((y2 != y1) & pm_cpu.unsqueeze(-1)).any(dim=-1)
            if int(chg1_any.sum().item()) < 2 or int(chg2_any.sum().item()) < 2:
                continue

            for a in range(NUM_ATTRS):
                # 1. Step 1 writes attr `a` to a consistent target value `v`
                chg1_a = (y1[:, :, a] != px_cpu[:, :, a]) & pm_cpu
                if int(chg1_a.sum().item()) < 2:
                    continue
                vals1 = y1[:, :, a][chg1_a]
                v_mode = int(torch.mode(vals1).values.item())
                if float((vals1 == v_mode).float().mean().item()) < 0.90:
                    continue
                # 2. Step 2 fires precisely on nodes where y1[:, :, a] == v_mode (non-trivial subset), including newly written ones
                y1_match = (y1[:, :, a] == v_mode) & pm_cpu
                match_frac = float(y1_match.sum().item()) / max(1, int(pm_cpu.sum().item()))
                if match_frac >= 0.88:
                    continue
                overlap = int((chg2_any & chg1_a).sum().item())
                if overlap < 2:
                    continue
                prec = float((chg2_any & y1_match).sum().item()) / max(1, int(chg2_any.sum().item()))
                rec = float((chg2_any & y1_match).sum().item()) / max(1, int(y1_match.sum().item()))
                if prec >= 0.94 and rec >= 0.62:
                    attr_votes[a] += 1

        existing_attrs = {s.attr_idx for s in self.schemas if s.kind == "attr_relay"}
        n_added = 0
        for a, cnt in enumerate(attr_votes):
            if cnt >= min_distinct_instances and a not in existing_attrs:
                sid = len(self.schemas)
                self.schemas.append(
                    AutoSchema(
                        schema_id=sid,
                        name=f"状態リレー({ATTR_NAMES[a]})",
                        kind="attr_relay",
                        attr_idx=a,
                        support_count=cnt,
                        description=f"自発発見({cnt}異例): {ATTR_NAMES[a]}=v 書込→{ATTR_NAMES[a]}==v 発火スキーマ",
                    )
                )
                n_added += 1

        return {"n_unique_pairs": len(seen_pairs), "n_schemas": n_added}
