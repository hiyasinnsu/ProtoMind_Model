"""検算の各回で「雑音」と判定された量（雑音なしの val、解ける問題）。Run: <this> <ckpt>"""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE
from env_graph.nuisance import add_support_nuisance
dev = torch.device("cuda")
va = torch.load("data_graph/full/val.pt", weights_only=True)
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
orig = m._verify_hypotheses
for name, d in (("雑音なし", va), ("揺らぎ", add_support_nuisance(va, np.random.default_rng(31), kinds=("jitter",)))):
    rec = []
    def hooked(*a, **k):
        out = orig(*a, **k); rec[-1].append(float(m._last_noise.sum(-1).mean()) if m._last_noise is not None else 0.0); return out
    m._verify_hypotheses = hooked
    per_call = []
    with torch.no_grad():
        for s in range(0, len(si), 32):
            rec.append([]); b = _to_device_batch(d, si[s:s+32], dev)
            m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            per_call.append(rec[-1])
    m._verify_hypotheses = orig
    arr = np.array(per_call).mean(0)
    print(f"  {name}: 1 例あたりの「雑音」判定量（検算の回ごと）: " + " → ".join(f"{x:.3f}" for x in arr))
