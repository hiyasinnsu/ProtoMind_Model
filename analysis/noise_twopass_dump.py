"""雑音判定あり / なしの 2 回推論で、問題ごとの「矛盾」確率を保存する（推論のみ）。
Run: VAL_PATH=<val.pt> OUT=<out.pt> python -X utf8 analysis/noise_twopass_dump.py <ckpt>..."""
import sys, os, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY
from env_graph.nuisance import add_support_nuisance
dev = torch.device("cuda")
va = torch.load(os.environ["VAL_PATH"], weights_only=True)
sets = {"clean": va,
        "jitter": add_support_nuisance(va, np.random.default_rng(31), n_noisy_pairs=1, kinds=("jitter",)),
        "misread": add_support_nuisance(va, np.random.default_rng(32), n_noisy_pairs=1, kinds=("misread",))}
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
ci = (va["meta_label"] == META_CONTRADICTORY).nonzero(as_tuple=True)[0]
def run(m, d, idx):
    pc, am, ok = [], [], []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            b = _to_device_batch(d, idx[s:s+32], dev)
            o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            pc.append(o["meta_probs"][:, META_CONTRADICTORY].cpu()); am.append(o["meta_probs"].argmax(-1).cpu())
            ok.append(graph_exact_accuracy(predict_graph_from_logits(o["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
    return {"pc": torch.cat(pc), "am": torch.cat(am), "ok": torch.cat(ok)}
res = {}
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    for attr in (True, False):
        cfg = ModelConfigV2(**pl["model_config"]); cfg.noise_attr = attr
        m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
        r = {n: run(m, d, si) for n, d in sets.items()}; r["contra"] = run(m, va, ci)
        res[(ck, attr)] = r
        print(ck, attr, {n: (round(float(v["ok"].mean()), 3), round(float((v["am"] == META_CONTRADICTORY).float().mean()), 3)) for n, v in r.items()}, flush=True)
torch.save(res, os.environ["OUT"])
