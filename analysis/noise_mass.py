"""「雑音として脇に置いた量」（雑音らしさの合計）が、矛盾の問題と雑音入りの解ける問題で分かれるか（推論のみ）。
Run: python -X utf8 analysis/noise_mass.py <ckpt>..."""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY
from env_graph.nuisance import add_support_nuisance
from evaluate import compute_auroc
dev = torch.device("cuda")
va = torch.load("data_graph/eval_big/val_big.pt", weights_only=True)
nz = add_support_nuisance(va, np.random.default_rng(5), n_noisy_pairs=1)
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]; ci = (va["meta_label"] == META_CONTRADICTORY).nonzero(as_tuple=True)[0]
def mass(m, d, idx):
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), 64):
            b = _to_device_batch(d, idx[s:s+64], dev)
            o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            out.append(o["support_noise_score"].sum(dim=(1, 2)).cpu())
    return torch.cat(out).numpy()
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    a, b_, c = mass(m, va, si), mass(m, nz, si), mass(m, va, ci)
    q = lambda x: " / ".join(f"{v:.2f}" for v in np.percentile(x, [50, 90, 99]))
    print(f"## {ck}\n  雑音なしの解ける: {q(a)}（中央値 / 90% / 99%）\n  雑音入りの解ける: {q(b_)}\n  矛盾: {q(c)}\n"
          f"  矛盾と雑音入りの解けるを分ける AUROC: {compute_auroc(b_, c):.4f}、しきい値 1.5 で矛盾を止める割合 {np.mean(c > 1.5):.3f}・解けるを止めてしまう割合 {np.mean(b_ > 1.5):.3f}", flush=True)
