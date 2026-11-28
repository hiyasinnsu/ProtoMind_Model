"""Phase 8 (Task 8-3): `InquiryValueNet`, `ActiveExperimentSynthesizer`, & `ActiveInquiryAgent`.

Zero `rule_id`, zero `ep_meta` inspection:
- `InquiryValueNet`: predicts epistemic status (`CERTAIN/AMBIGUOUS/CONTRADICTORY`) and
  candidate probe board EIG scores directly from support pairs `(sx, sy)` and candidate `x`.
- `ActiveExperimentSynthesizer`: discrete graph evolutionary synthesis maximizing exact
  Shannon EIG over Version Space `V`, returning `(x_probe*, e_probe*, m_probe*, eig*, rand_eig)`.
- `ActiveInquiryAgent`: metacognitive loop asking `0` queries on `CERTAIN` / `CONTRADICTORY`
  and up to `budget` active queries on `AMBIGUOUS` with black-box `oracle_fn`.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, MIN_ENTITIES, NUM_ATTRS, NUM_EDGE_TYPES, sample_random_graph
from models.graph_common import GraphEncoder, GraphPairDiffEncoder
from models.multistep_wm import _contrast_minmax
from models.version_space import Hypothesis, VersionSpaceEngine


class InquiryValueNet(nn.Module):
    """Neural epistemic classifier & EIG probe scorer (~0.7M params)."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, n_layers: int = 2, edge_rank: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.pair_enc = GraphPairDiffEncoder(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers, edge_rank=edge_rank, dropout=0.0, use_edge_val=True, sum_agg=True
        )
        self.probe_enc = GraphEncoder(
            d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers, edge_rank=edge_rank, dropout=0.0, use_edge_val=True, sum_agg=True
        )
        self.ep_proj = nn.Sequential(nn.Linear(5 * d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))
        self.epistemic_head = nn.Linear(d_model, 3)  # 0=CERTAIN, 1=AMBIGUOUS, 2=CONTRADICTORY
        self.probe_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.eig_bilinear = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def encode_episode(self, sx: torch.Tensor, sy: torch.Tensor, se: torch.Tensor, sm: torch.Tensor) -> dict[str, torch.Tensor]:
        B, K, N, _ = sx.shape
        x_f = sx.reshape(B * K, N, NUM_ATTRS)
        y_f = sy.reshape(B * K, N, NUM_ATTRS)
        e_f = se.reshape(B * K, N, N)
        m_f = sm.reshape(B * K, N).bool()
        h, _ = self.pair_enc(x_f, y_f, e_f, m_f)
        chg = ((x_f != y_f).any(dim=-1) & m_f).float().unsqueeze(-1)
        unc = ((~((x_f != y_f).any(dim=-1))) & m_f).float().unsqueeze(-1)
        ctx = _contrast_minmax(h, chg, unc, B, K, use_minmax=True)
        ep_h = self.ep_proj(ctx)
        return {"ep_h": ep_h, "epistemic_logits": self.epistemic_head(ep_h)}

    def score_probes(
        self,
        ep_h: torch.Tensor,
        cand_x: torch.Tensor,
        cand_e: torch.Tensor,
        cand_m: torch.Tensor,
    ) -> torch.Tensor:
        """Score `C` candidate boards `(B, C, N, 4)` or `(C, N, 4)` against `ep_h (B, D)` -> `(B, C)`."""
        B = ep_h.shape[0]
        if cand_x.ndim == 3:
            C, N, _ = cand_x.shape
            _, p_glob = self.probe_enc(cand_x, cand_e, cand_m)
            ph = self.probe_proj(p_glob).unsqueeze(0).expand(B, C, -1)
        else:
            _, C, N, _ = cand_x.shape
            _, p_glob = self.probe_enc(cand_x.reshape(B * C, N, NUM_ATTRS), cand_e.reshape(B * C, N, N), cand_m.reshape(B * C, N))
            ph = self.probe_proj(p_glob).view(B, C, -1)
        eh = ep_h.unsqueeze(1).expand(B, C, -1)
        return F.softplus(self.eig_bilinear(torch.cat([eh, ph, eh * ph], dim=-1)).squeeze(-1))


class ActiveExperimentSynthesizer:
    """Discrete graph evolutionary synthesizer maximizing exact Version Space EIG."""

    def __init__(
        self,
        vs_engine: VersionSpaceEngine,
        value_net: InquiryValueNet | None = None,
        seed: int = 8100,
    ) -> None:
        self.vs = vs_engine
        self.vnet = value_net.to(vs_engine.dev).eval() if value_net is not None else None
        self.dev = vs_engine.dev
        self.rng = np.random.default_rng(seed)

    def _build_seed_pool(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Build `36` diverse candidate probe boards (`10` random + `26` structured coverage boards)."""
        xs, es, ms = [], [], []
        # 10 pure random boards (first 10 also serve to measure mean random EIG!)
        for _ in range(10):
            g = sample_random_graph(self.rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.20, 0.42))
            xs.append(g.nodes)
            es.append(g.edges)
            ms.append(g.node_mask)
        n_rand = 10

        # 8 count==1 boards (4 kind, 4 state)
        for attr in (0, 1):
            for val in range(4):
                g = sample_random_graph(self.rng, 6, 8, edge_prob_range=(0.22, 0.40))
                nd = g.nodes.copy()
                nd[g.node_mask, attr] = (val + 1) % ATTR_CARD
                nd[0, attr] = val
                xs.append(nd)
                es.append(g.edges)
                ms.append(g.node_mask)

        # 8 uniform FORALL boards (4 kind, 4 state)
        for attr in (0, 1):
            for val in range(4):
                g = sample_random_graph(self.rng, 6, 8, edge_prob_range=(0.22, 0.40))
                nd = g.nodes.copy()
                nd[g.node_mask, attr] = val
                xs.append(nd)
                es.append(g.edges)
                ms.append(g.node_mask)

        # 10 mixed attribute overlap/isolator boards (`(k,s)` quadrants + isolated / high-deg)
        for qi in range(10):
            g = sample_random_graph(self.rng, 6, 8, edge_prob_range=(0.20, 0.45))
            nd = g.nodes.copy()
            ed = g.edges.copy()
            k, s = qi % 4, (qi * 3 + 1) % 4
            nd[0, 0], nd[0, 1] = k, s
            nd[1, 0], nd[1, 1] = k, (s + 1) % 4
            nd[2, 0], nd[2, 1] = (k + 1) % 4, s
            nd[3, 0], nd[3, 1] = (k + 1) % 4, (s + 1) % 4
            if qi % 2 == 0:
                ed[0, :] = 0
                ed[:, 0] = 0
            xs.append(nd)
            es.append(ed)
            ms.append(g.node_mask)

        return (
            torch.from_numpy(np.stack(xs)).long().to(self.dev),
            torch.from_numpy(np.stack(es)).long().to(self.dev),
            torch.from_numpy(np.stack(ms)).bool().to(self.dev),
            n_rand,
        )

    def _mutate_boards(
        self,
        parents_x: torch.Tensor,
        parents_e: torch.Tensor,
        parents_m: torch.Tensor,
        n_children: int = 24,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        P = parents_x.shape[0]
        px = parents_x.cpu().numpy()
        pe = parents_e.cpu().numpy()
        pm = parents_m.cpu().numpy()

        cx, ce, cm = [], [], []
        for ci in range(n_children):
            pi = ci % P
            nx = px[pi].copy()
            ne = pe[pi].copy()
            nm = pm[pi].copy()
            act = np.flatnonzero(nm)
            op = ci % 4
            if op == 0 and len(act) > 0:
                # Single-node attribute mutation
                v = int(act[int(self.rng.integers(0, len(act)))])
                a = int(self.rng.integers(0, NUM_ATTRS))
                nx[v, a] = (int(nx[v, a]) + 1 + int(self.rng.integers(0, 3))) % ATTR_CARD
            elif op == 1 and len(act) >= 2:
                # Edge add / remove
                u, v = self.rng.choice(act, size=2, replace=False)
                ne[int(u), int(v)] = 0 if ne[int(u), int(v)] > 0 else int(self.rng.integers(1, NUM_EDGE_TYPES))
            elif op == 2 and len(act) > 0:
                # Count==1 isolate mutation
                a = int(self.rng.integers(0, 2))
                val = int(self.rng.integers(0, ATTR_CARD))
                nx[nm, a] = (val + 1) % ATTR_CARD
                nx[int(act[0]), a] = val
            else:
                # Uniform-attr FORALL mutation
                a = int(self.rng.integers(0, 2))
                val = int(self.rng.integers(0, ATTR_CARD))
                nx[nm, a] = val
            cx.append(nx)
            ce.append(ne)
            cm.append(nm)

        return (
            torch.from_numpy(np.stack(cx)).long().to(self.dev),
            torch.from_numpy(np.stack(ce)).long().to(self.dev),
            torch.from_numpy(np.stack(cm)).bool().to(self.dev),
        )

    @torch.no_grad()
    def synthesize(
        self,
        V: list[Hypothesis],
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        rounds: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        """Synthesize highest-EIG probe board `(x*, e*, m*, best_eig, rand_mean_eig)`."""
        cx, ce, cm, n_rand = self._build_seed_pool()
        eigs_init, _ = self.vs.compute_eig(V, cx, ce, cm)
        rand_mean_eig = float(eigs_init[:n_rand].mean().item())

        # Warm-start top selection combining exact seed EIG and neural prior if available
        score_init = eigs_init.clone()
        if self.vnet is not None:
            ep_h = self.vnet.encode_episode(
                sx.unsqueeze(0).to(self.dev), sy.unsqueeze(0).to(self.dev), se.unsqueeze(0).to(self.dev), sm.unsqueeze(0).to(self.dev)
            )["ep_h"]
            score_init = score_init + 0.05 * self.vnet.score_probes(ep_h, cx, ce, cm)[0]

        best_idx = int(eigs_init.argmax().item())
        best_x, best_e, best_m = cx[best_idx], ce[best_idx], cm[best_idx]
        best_eig = float(eigs_init[best_idx].item())

        target_eig = math.log2(max(2, len(V))) - 1e-4
        top_k = torch.topk(score_init, k=min(8, cx.shape[0])).indices
        cur_x, cur_e, cur_m = cx[top_k], ce[top_k], cm[top_k]

        for _r in range(rounds):
            if best_eig >= target_eig:
                break
            ch_x, ch_e, ch_m = self._mutate_boards(cur_x, cur_e, cur_m, n_children=24)
            ch_eigs, _ = self.vs.compute_eig(V, ch_x, ch_e, ch_m)
            mx_i = int(ch_eigs.argmax().item())
            mx_v = float(ch_eigs[mx_i].item())
            if mx_v > best_eig:
                best_eig = mx_v
                best_x, best_e, best_m = ch_x[mx_i], ch_e[mx_i], ch_m[mx_i]
            top_c = torch.topk(ch_eigs, k=min(8, ch_x.shape[0])).indices
            cur_x, cur_e, cur_m = ch_x[top_c], ch_e[top_c], ch_m[top_c]

        return best_x.cpu(), best_e.cpu(), best_m.cpu(), best_eig, rand_mean_eig


class ActiveInquiryAgent:
    """Metacognitive Active Inquiry solver across Passive / Random / EIG Synthesis strategies."""

    def __init__(
        self,
        vs_engine: VersionSpaceEngine,
        value_net: InquiryValueNet | None = None,
        seed: int = 8200,
    ) -> None:
        self.vs = vs_engine
        self.vnet = value_net.to(vs_engine.dev).eval() if value_net is not None else None
        self.synth = ActiveExperimentSynthesizer(vs_engine, value_net=value_net, seed=seed)
        self.rng = np.random.default_rng(seed + 17)

    @torch.no_grad()
    def solve_episode(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        oracle_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
        mode: str = "ac",
        budget: int = 2,
        strategy: str = "eig_synth",
        tau_contra: float = 0.25,
    ) -> dict:
        if mode == "ac":
            hyps, status, err = self.vs.build_atomic_compound_vs(sx, sy, se, sm, tau_contra=tau_contra)
        elif mode == "branch":
            hyps, status, err = self.vs.build_branch_vs(sx, sy, se, sm, tau_contra=tau_contra)
        else:
            raise ValueError(f"Unknown mode={mode}")

        n_asked = 0
        eig_hist: list[float] = []
        rand_eig_hist: list[float] = []
        vs_sizes: list[int] = [len(hyps)]

        if status == "AMBIGUOUS" and strategy != "passive" and oracle_fn is not None:
            for _step in range(budget):
                if status != "AMBIGUOUS" or len(hyps) <= 1:
                    break
                if strategy == "eig_synth":
                    px, pe, pm, best_eig, rand_eig = self.synth.synthesize(hyps, sx, sy, se, sm)
                    eig_hist.append(best_eig)
                    rand_eig_hist.append(rand_eig)
                elif strategy == "random":
                    g = sample_random_graph(self.rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.42))
                    px = torch.from_numpy(g.nodes).long()
                    pe = torch.from_numpy(g.edges).long()
                    pm = torch.from_numpy(g.node_mask).bool()
                    ev, _ = self.vs.compute_eig(hyps, px.unsqueeze(0), pe.unsqueeze(0), pm.unsqueeze(0))
                    eig_hist.append(float(ev[0].item()))
                else:
                    raise ValueError(f"Unknown strategy={strategy}")

                y_obs_np = oracle_fn(px.numpy(), pe.numpy(), pm.numpy())
                n_asked += 1
                hyps, status = self.vs.update_vs(hyps, px, torch.from_numpy(y_obs_np).long(), pe, pm)
                vs_sizes.append(len(hyps))

        if not hyps or status == "CONTRADICTORY":
            pred_qy = qx.to(self.vs.dev).clone()
        else:
            q_is_multi = qx.ndim == 3
            qx_in = qx if q_is_multi else qx.unsqueeze(0)
            qe_in = qe if q_is_multi else qe.unsqueeze(0)
            qm_in = qm if q_is_multi else qm.unsqueeze(0)
            out_q = self.vs.rollout_hypotheses(hyps[:1], qx_in, qe_in, qm_in)[0]
            pred_qy = out_q if q_is_multi else out_q[0]

        return {
            "pred_qy": pred_qy,
            "status": status,
            "is_contra": status == "CONTRADICTORY",
            "n_asked": n_asked,
            "eig_hist": eig_hist,
            "rand_eig_hist": rand_eig_hist,
            "vs_sizes": vs_sizes,
            "hyps": hyps,
            "best_err": err,
        }
