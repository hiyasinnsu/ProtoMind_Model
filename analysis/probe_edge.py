"""Linear probes for edge-conditions (analysis only).
(1) Can node phi (query) linearly decode has_in_edge[k] / has_out_edge[k] (k=1..4)?  balanced acc per bit
(2) Can the winning hypothesis cond half c_h decode the condition index, restricted to edge-family episodes (8-way)?
(3) cond_mask exact-match on query per family.
Run: python -X utf8 <this> <ckpt>
"""
import sys, collections
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.rules import decode_known_rule, _eval_condition_scalar
dev = torch.device("cuda")
_pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = ProtoMindV2(ModelConfigV2(**_pl["model_config"])).to(dev)
model.load_state_dict(_pl["model_state"]); model.eval(); D = model.d_model

def collect(split, limit):
    d = torch.load(f"data_graph/full/{split}.pt", weights_only=True)
    idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0][:limit]
    P, Y, CH, CI, FAM, OK = [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            ii = idx[s:s+32]; b = _to_device_batch(d, ii, dev)
            out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            phi, _ = model.world_predictor.phi(b["query_x"], b["query_edges"], b["query_mask"])
            m = b["query_mask"].bool(); E = b["query_edges"].long(); mm = (m[:, :, None] & m[:, None, :]).long()
            eye = torch.eye(E.shape[1], device=dev, dtype=torch.long)[None]
            E = E * mm * (1 - eye)
            hin = torch.stack([(E == k).any(1) for k in range(1, 5)], -1)   # (B,N,4) any u: E[u,v]==k
            hout = torch.stack([(E == k).any(2) for k in range(1, 5)], -1)
            P.append(phi[m].cpu()); Y.append(torch.cat([hin, hout], -1)[m].cpu())
            win = out["hyp_slots"][torch.arange(len(ii)), out["pred_weights"].argmax(-1)]
            CH.append(win[:, :D//2].cpu())
            for j, r in enumerate(d["rule_id"][ii].tolist()):
                sp = decode_known_rule(r); CI.append(sp["c_idx"]); FAM.append(sp["cond_family"])
                nodes = b["query_x"][j].cpu().numpy(); edges = b["query_edges"][j].cpu().numpy()
                act = [v for v in range(nodes.shape[0]) if bool(b["query_mask"][j, v])]
                truth = np.array([_eval_condition_scalar(sp["cond_family"], sp["cond_param"], v, nodes, edges, act) for v in act])
                OK.append(float((truth == (out["cond_mask"][j, act] > 0.5).cpu().numpy()).all()))
    return torch.cat(P), torch.cat(Y), torch.cat(CH), torch.tensor(CI), FAM, np.array(OK)

def probe(Xtr, ytr, Xte, yte, ncls, steps=400):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5; Xtr, Xte = (Xtr-mu)/sd, (Xte-mu)/sd
    W = torch.zeros(Xtr.shape[1], ncls, requires_grad=True); bb = torch.zeros(ncls, requires_grad=True)
    cnt = torch.bincount(ytr.long(), minlength=ncls).float(); wt = (cnt.sum() / (cnt + 1)) ; wt = wt / wt.mean()
    opt = torch.optim.Adam([W, bb], lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(Xtr @ W + bb, ytr.long(), weight=wt) + 1e-3 * (W**2).sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pr = (Xte @ W + bb).argmax(-1); y = yte.long()
        return float(np.mean([float((pr[y == c] == c).float().mean()) for c in range(ncls) if (y == c).any()]))  # balanced acc

tr = collect("train", 3000); te = collect("test_id", 400)
print("(1) phi -> 辺の有無ビット（バランス正解率、偶然 0.5）")
print("   in :", [round(probe(tr[0], tr[1][:, k], te[0], te[1][:, k], 2), 3) for k in range(4)], " 陽性率", [round(float(te[1][:, k].float().mean()), 2) for k in range(4)])
print("   out:", [round(probe(tr[0], tr[1][:, 4+k], te[0], te[1][:, 4+k], 2), 3) for k in range(4)], " 陽性率", [round(float(te[1][:, 4+k].float().mean()), 2) for k in range(4)])
etr = torch.tensor([f in ("in_edge", "out_edge") for f in tr[4]]); ete = torch.tensor([f in ("in_edge", "out_edge") for f in te[4]])
ci_tr = tr[3][etr]; ci_te = te[3][ete]; u = sorted(set(ci_tr.tolist())); mp = {c: i for i, c in enumerate(u)}
print(f"(2) c_h -> 辺条件 {len(u)} 択（バランス正解率、偶然 {1/len(u):.3f}）:",
      round(probe(tr[2][etr], torch.tensor([mp[c] for c in ci_tr.tolist()]), te[2][ete], torch.tensor([mp[c] for c in ci_te.tolist()]), len(u)), 3))
by = collections.defaultdict(list)
for f, ok in zip(te[4], te[5]): by[f].append(ok)
print("(3) cond_mask 完全一致:", {k: round(float(np.mean(v)), 3) for k, v in sorted(by.items())})
