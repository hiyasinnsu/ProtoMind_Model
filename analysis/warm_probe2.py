"""Data-scaling probe: does ID accuracy keep growing with more SOLVABLE training episodes?

Trains ProtoMindV2 from scratch with the SOLVABLE-only induction warmup loss (the phase where
val ID already saturates in the full pilot) for EPOCHS epochs and reports val/test ID + Comp-OOD.
Eval sets are always data_graph/full (fixed). Extra training episodes come from a separate seed.
Run from project root: python -X utf8 <this> <n_solv> <seed>
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, ".")
from config import ModelConfigV2, TrainConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch, compute_episode_loss
from train import set_seed
from env_graph.generator import generate_episode_split

n_solv, seed = int(sys.argv[1]), int(sys.argv[2])
import os
HARD_G = float(os.environ.get('HARD_G', '0'))
EPOCHS = int(os.environ.get('EPOCHS', '8'))
dev = torch.device("cuda")
cache = Path(f"data_graph/scaling/solv_{n_solv}.pt")
if cache.exists():
    tr = torch.load(cache, weights_only=True)
else:
    full = torch.load("data_graph/full/train.pt", weights_only=True)
    fi = (full["meta_label"] == 0).nonzero(as_tuple=True)[0]
    parts = [{k: v[fi] for k, v in full.items()}]
    extra = n_solv - len(fi)
    if extra > 0:
        parts.append(generate_episode_split(np.random.default_rng(20261199), extra, 0, 0))
    tr = {k: torch.cat([p[k] for p in parts])[:n_solv] for k in parts[0]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tr, cache)
if os.environ.get("FILTER") == "edge":  # ANALYSIS ONLY: restrict training episodes to edge-condition rules
    from env_graph.rules import decode_known_rule
    keep = torch.tensor([decode_known_rule(int(r))["cond_family"] in ("in_edge", "out_edge") for r in tr["rule_id"].tolist()])
    tr = {k: v[keep] for k, v in tr.items()}
    print("edge-only train episodes:", int(keep.sum()), flush=True)
va = torch.load("data_graph/full/val.pt", weights_only=True)
te = torch.load("data_graph/full/test_id.pt", weights_only=True)
co = torch.load("data_graph/full/test_comp_ood.pt", weights_only=True)
NOISE_P = float(os.environ.get("NOISE_P", "0"))  # Phase 2.5: fraction of training episodes with 1 noisy support pair
from env_graph.nuisance import add_support_nuisance
va_n = add_support_nuisance(va, np.random.default_rng(778), n_noisy_pairs=1, meta_labels=(0,))
_noise_rng = np.random.default_rng(1000 + seed)
tr_clean = tr
sel = lambda d: (d["meta_label"] == 0).nonzero(as_tuple=True)[0]

set_seed(seed)
tcfg = TrainConfigV2()
import os
mcfg = ModelConfigV2(); mcfg.induct_pool = os.environ.get("POOL", "mean"); _sa = os.environ.get("SUMAGG", "0"); mcfg.sum_agg = _sa if _sa in ("deg", "deg_post", "res", "res_phi", "remb", "remb_phi") else _sa == "1"
if os.environ.get("COUNT_ONLY") == "1":  # ANALYSIS: drop the presence bits (first 8 dims -> 0), keep log1p counts
    import models.graph_common as _gc
    _orig_edf = _gc.edge_degree_feats
    def _count_only(edges, node_mask):
        f = _orig_edf(edges, node_mask).clone(); f[..., :8] = 0.0; return f
    _gc.edge_degree_feats = _count_only
model = ProtoMindV2(mcfg).to(dev)
if os.environ.get("DEG_RES") == "1":  # ANALYSIS: reserve last 16 dims of phi output for per-type degree stats (unmixed)
    import types, torch.nn.functional as _F
    from env_graph.concept_world import NUM_EDGE_TYPES as _NE
    _enc = model.world_predictor.phi; _orig = _enc.forward
    def _fwd(self, nodes, edges, node_mask):
        h, _g = _orig(nodes, edges, node_mask)
        m = node_mask.bool(); e = edges.long().clamp(0, _NE - 1); Nn = e.shape[-1]
        eye = torch.eye(Nn, device=e.device, dtype=torch.bool)
        pres = ((e > 0) & ~eye).float() * m.float().unsqueeze(-1) * m.float().unsqueeze(-2)
        po = pres.unsqueeze(-1) * _F.one_hot(e, _NE).float()[..., 1:]
        cnt = torch.cat([po.sum(-3), po.sum(-2)], -1)
        f = torch.cat([(cnt > 0).float() * 2 - 1, torch.log1p(cnt) - 0.5], -1) * m.float().unsqueeze(-1)  # 16 dims
        h = torch.cat([h[..., :-16], f], -1)
        g = (h * m.float().unsqueeze(-1)).sum(1) / m.float().sum(1, keepdim=True).clamp_min(1)
        return h, g
    _enc.forward = types.MethodType(_fwd, _enc)
AUX_W = float(os.environ.get("EDGE_AUX", "0"))  # ANALYSIS: self-supervised edge-type reconstruction from phi
if AUX_W > 0:
    from env_graph.concept_world import NUM_EDGE_TYPES as _NE
    _D = model.d_model; _R = 16
    aux_src = torch.nn.Linear(_D, _NE * _R).to(dev); aux_dst = torch.nn.Linear(_D, _NE * _R).to(dev)
    def edge_aux_loss(x, E, m):
        phi, _ = model.world_predictor.phi(x, E, m)
        B, Nn, _d = phi.shape
        s = aux_src(phi).view(B, Nn, _NE, _R); d_ = aux_dst(phi).view(B, Nn, _NE, _R)
        logit = torch.einsum("bukr,bvkr->buvk", s, d_) / _R ** 0.5          # (B,u,v,type)
        mm = m.bool().unsqueeze(-1) & m.bool().unsqueeze(-2) & ~torch.eye(Nn, dtype=torch.bool, device=dev)
        l = torch.nn.functional.cross_entropy(logit[mm], E.long().clamp(0, _NE - 1)[mm])
        if NODE_AUX:  # also reconstruct each node's own attributes (full graph autoencoding)
            from env_graph.concept_world import NUM_ATTRS as _NA, ATTR_CARD as _AC
            nl = aux_node(phi).view(B, Nn, _NA, _AC)[m.bool()]
            l = l + float(os.environ.get("NODE_W", "0.5")) / 0.5 * 0.5 * torch.nn.functional.cross_entropy(nl.reshape(-1, _AC), x.long().clamp(0, _AC - 1)[m.bool()].reshape(-1))
        return l
    NODE_AUX = os.environ.get("NODE_AUX") == "1"
    from env_graph.concept_world import NUM_ATTRS as _NA0, ATTR_CARD as _AC0
    aux_node = torch.nn.Linear(_D, _NA0 * _AC0).to(dev)
    params = list(model.parameters()) + list(aux_src.parameters()) + list(aux_dst.parameters()) + (list(aux_node.parameters()) if NODE_AUX else [])
else:
    params = model.parameters()
opt = torch.optim.AdamW(params, lr=tcfg.lr_ep, weight_decay=tcfg.weight_decay)


@torch.no_grad()
def evaluate(data, idxs):
    model.eval(); accs = []
    for s in range(0, len(idxs), 32):
        b = _to_device_batch(data, idxs[s:s + 32], dev)
        out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                    b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
        accs.append(graph_exact_accuracy(predict_graph_from_logits(out["query_logits"], b["query_mask"]),
                                         b["query_y"], b["query_mask"]).cpu())
    return round(float(torch.cat(accs).mean()), 4)


t0 = time.time(); hist = []
N = len(tr["meta_label"])
for ep in range(1, EPOCHS + 1):
    model.train()
    if NOISE_P > 0:  # fresh noise every epoch (augmentation); labels unchanged (still SOLVABLE)
        _nz = add_support_nuisance(tr_clean, _noise_rng, n_noisy_pairs=1)
        _sel = torch.from_numpy(_noise_rng.random(N) < NOISE_P).view(-1, 1, 1, 1)
        tr = dict(tr_clean); tr["support_y"] = torch.where(_sel, _nz["support_y"], tr_clean["support_y"])
    perm = torch.randperm(N)
    for s in range(0, N, 32):
        b = _to_device_batch(tr, perm[s:s + 32], dev)
        out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                    b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
        if HARD_G > 0:  # label-free hard-episode weighting: w_i = (l_i / mean l)^g, detached, clipped, mean-normalised
            from models.graph_common import graph_ce_loss
            s_ = b["meta_label"] == 0
            lq = graph_ce_loss(out["query_logits"][s_], b["query_y"][s_], b["query_x"][s_], b["query_mask"][s_],
                               change_weight=tcfg.change_weight, unchg_weight=tcfg.unchg_weight, reduction="none")
            lv = out["hyp_errs"][s_].min(dim=-1).values
            per = tcfg.query_weight * lq + tcfg.verify_weight * lv
            w = (per.detach() / per.detach().mean().clamp_min(1e-6)).pow(HARD_G).clamp(max=5.0); w = w / w.mean()
            loss = (w * per).mean()
        else:
            loss, _ = compute_episode_loss("protomind_v2", out, b, tcfg, induct_warmup=True)
        if AUX_W > 0:
            loss = loss + AUX_W * edge_aux_loss(b["query_x"], b["query_edges"], b["query_mask"])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip); opt.step()
    if ep in (EPOCHS // 2, EPOCHS):
        r = {"ep": ep, "val_id": evaluate(va, sel(va)), "val_id_noisy": evaluate(va_n, sel(va_n)), "test_id": evaluate(te, sel(te)), "comp_ood": evaluate(co, sel(co))}
        hist.append(r); print(r, flush=True)
    torch.cuda.empty_cache(); time.sleep(1.5)
print(json.dumps({"pool": mcfg.induct_pool, "sum_agg": mcfg.sum_agg, "n_solv": n_solv, "seed": seed, "hist": hist, "sec": round(time.time() - t0, 1),
                  "peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3)}), flush=True)
if os.environ.get("SAVE"):
    torch.save({"model_config": mcfg.__dict__, "model_state": model.state_dict()}, os.environ["SAVE"])
