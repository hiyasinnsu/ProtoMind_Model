"""Layer-wise linear probe of edge-presence bits inside phi (analysis only). Run: <this> <ckpt>"""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import embed_graph_edges
from train_phase2 import _to_device_batch
dev = torch.device("cuda")
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); model.load_state_dict(pl["model_state"]); model.eval()
enc = model.world_predictor.phi
def collect(split, limit):
    d = torch.load(f"data_graph/full/{split}.pt", weights_only=True)
    idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0][:limit]
    feats = None; Y = []
    with torch.no_grad():
        for s in range(0, len(idx), 64):
            b = _to_device_batch(d, idx[s:s+64], dev); x, E0, m = b["query_x"], b["query_edges"], b["query_mask"]
            hs = []
            h = enc.embed(x, node_mask=m); hs.append(h)
            if enc.sum_agg is not None: h = enc.sum_agg(h, E0, m); hs.append(h)
            ef = embed_graph_edges(E0)
            for blk in enc.blocks: h = blk(h, ef, cond=None, node_mask=m); hs.append(h)
            hs.append(enc.out_norm(h))
            mb = m.bool()
            if feats is None: feats = [[] for _ in hs]
            for i, t in enumerate(hs): feats[i].append(t[mb].cpu())
            E = E0.long(); mm = (mb[:, :, None] & mb[:, None, :]).long(); E = E * mm * (1 - torch.eye(E.shape[1], device=dev, dtype=torch.long)[None])
            Y.append(torch.cat([torch.stack([(E == k).any(1) for k in range(1, 5)], -1), torch.stack([(E == k).any(2) for k in range(1, 5)], -1)], -1)[mb].cpu())
    return [torch.cat(f) for f in feats], torch.cat(Y)
def probe(Xtr, ytr, Xte, yte, steps=300):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5; Xtr, Xte = (Xtr-mu)/sd, (Xte-mu)/sd
    W = torch.zeros(Xtr.shape[1], 2, requires_grad=True); bb = torch.zeros(2, requires_grad=True)
    cnt = torch.bincount(ytr.long(), minlength=2).float(); wt = cnt.sum()/(cnt+1); wt = wt/wt.mean()
    opt = torch.optim.Adam([W, bb], lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(Xtr@W+bb, ytr.long(), weight=wt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pr = (Xte@W+bb).argmax(-1); y = yte.long(); return np.mean([float((pr[y==c]==c).float().mean()) for c in (0,1)])
ftr, ytr = collect("train", 2000); fte, yte = collect("test_id", 400)
names = ["embed"] + (["sum_agg"] if enc.sum_agg is not None else []) + [f"attn{i+1}" for i in range(len(enc.blocks))] + ["out_norm"]
for n, a, b in zip(names, ftr, fte):
    print(f"{n:9s}", "平均バランス正解率（8 ビット）", round(float(np.mean([probe(a, ytr[:, k], b, yte[:, k]) for k in range(8)])), 3))
