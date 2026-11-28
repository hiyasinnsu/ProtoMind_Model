"""Linear probes (analysis only; labels never touch model training).
(1) Matching side: can node-level phi(query_x) / q_cond_map(phi) linearly decode the node's own KIND / STATE?
(2) Induction side: can the winning hypothesis' condition half c_h (D/2) decode the true condition index (20-way)?
    Also: does the predicted cond_mask on the QUERY match the true condition mask (oracle eval)?
Run: python -X utf8 <this> <ckpt>
"""
import sys, collections
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.rules import decode_known_rule, ALL_CONDITIONS, _eval_condition_scalar

dev = torch.device("cuda")
_pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = ProtoMindV2(ModelConfigV2(**_pl["model_config"])).to(dev)
model.load_state_dict(_pl["model_state"]); model.eval()
D = model.d_model


def collect(split, limit):
    d = torch.load(f"data_graph/full/{split}.pt", weights_only=True)
    idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0][:limit]
    phi_f, q_f, kinds, states, ch, cidx, fam, cm_ok = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            ii = idx[s:s + 32]; b = _to_device_batch(d, ii, dev)
            out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                        b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            phi, _ = model.world_predictor.phi(b["query_x"], b["query_edges"], b["query_mask"])
            qf = model.world_predictor.q_cond_map(phi)
            m = b["query_mask"].bool()
            phi_f.append(phi[m].cpu()); q_f.append(qf[m].cpu())
            kinds.append(b["query_x"][..., 0][m].cpu()); states.append(b["query_x"][..., 1][m].cpu())
            w = out["pred_weights"]  # (B, M)
            hs = out["hyp_slots"]  # (B, M, D)
            win = hs[torch.arange(len(ii)), w.argmax(-1)]
            ch.append(win[:, : D // 2].cpu())
            # oracle condition mask on query vs model cond_mask
            for j, r in enumerate(d["rule_id"][ii].tolist()):
                spec = decode_known_rule(r)
                cidx.append(spec["c_idx"]); fam.append(spec["cond_family"])
                nodes = b["query_x"][j].cpu().numpy(); edges = b["query_edges"][j].cpu().numpy()
                act = [v for v in range(nodes.shape[0]) if bool(b["query_mask"][j, v])]
                truth = np.array([_eval_condition_scalar(spec["cond_family"], spec["cond_param"], v, nodes, edges, act) for v in act])
                pred = (out["cond_mask"][j, act] > 0.5).cpu().numpy()
                cm_ok.append(float((truth == pred).all()))
    return (torch.cat(phi_f), torch.cat(q_f), torch.cat(kinds), torch.cat(states), torch.cat(ch),
            torch.tensor(cidx), fam, np.array(cm_ok))


def probe(Xtr, ytr, Xte, yte, ncls, steps=400):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], ncls, requires_grad=True); b = torch.zeros(ncls, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(Xtr @ W + b, ytr.long()) + 1e-3 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float(((Xte @ W + b).argmax(-1) == yte.long()).float().mean())


tr = collect("train", 3000)
te = collect("test_id", 400)
print("(1) 当てはめ側: 物体表現から自分の属性を線形に読めるか（テスト正解率）")
for name, k in (("phi", 0), ("q_cond_map(phi)", 1)):
    print(f"   {name:16s} KIND={probe(tr[k], tr[2], te[k], te[2], 4):.3f}  STATE={probe(tr[k], tr[3], te[k], te[3], 4):.3f}")
print("(2) 推測側: 勝った仮説の条件半分 c_h から条件番号(20)を線形に読めるか")
acc = probe(tr[4], tr[5], te[4], te[5], 20)
print(f"   全体 {acc:.3f}（偶然 0.05）")
# per family decode accuracy on test
mu, sd = tr[4].mean(0), tr[4].std(0) + 1e-5
print("(3) 予測 cond_mask が真の条件マスクと完全一致する割合（クエリ上、条件系統別）")
by = collections.defaultdict(list)
for f, ok in zip(te[6], te[7]):
    by[f].append(ok)
print("   ", {k: round(float(np.mean(v)), 3) for k, v in sorted(by.items())}, "全体", round(float(te[7].mean()), 3))
