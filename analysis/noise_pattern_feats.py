"""雑音判定ありで、見逃された矛盾と雑音入りの解ける問題の「雑音の割り当て方」を比べる（推論のみ）。
特徴: 1 組の中で雑音 > 0.5 の物体の数の最大、組ごとの雑音量の最大、2 番目に大きい物体の雑音（全組）。
Run: VAL_PATH=<val.pt> python -X utf8 analysis/noise_pattern_feats.py <ckpt>..."""
import sys, os, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY as C
from env_graph.nuisance import add_support_nuisance
from evaluate import compute_auroc
dev = torch.device("cuda")
va = torch.load(os.environ["VAL_PATH"], weights_only=True)
sets = {"clean": va, "jitter": add_support_nuisance(va, np.random.default_rng(31), n_noisy_pairs=1, kinds=("jitter",)),
        "misread": add_support_nuisance(va, np.random.default_rng(32), n_noisy_pairs=1, kinds=("misread",))}
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
ci = (va["meta_label"] == C).nonzero(as_tuple=True)[0]
def run(m, d, idx):
    F, A = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            b = _to_device_batch(d, idx[s:s+32], dev)
            o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            nz = o["support_noise_score"]                       # (B,K,N)
            cnt = (nz > 0.5).sum(-1).max(-1).values.float()
            pmax = nz.sum(-1).max(-1).values
            second = nz.sort(-1, descending=True).values[..., 1].max(-1).values
            F.append(torch.stack([cnt, pmax, second], -1).cpu()); A.append(o["meta_probs"].argmax(-1).cpu())
    return torch.cat(F), torch.cat(A)
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    cfg = ModelConfigV2(**pl["model_config"]); cfg.noise_attr = True
    m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    fc, ac = run(m, va, ci); miss = ac != C
    neg = [run(m, sets[n], si) for n in ("clean", "jitter", "misread")]
    fn = torch.cat([f[a != C] for f, a in neg])   # solvable problems currently NOT flagged as contradiction
    line = f"{ck.split('/')[1]} 見逃し {int(miss.sum())}/{len(ci)}"
    for j, nm in enumerate(("1組の雑音物体数", "組ごと雑音量", "2番目の物体")):
        line += f" | {nm}: 見逃し中央値 {fc[miss, j].median():.2f} 解ける側 q99 {fn[:, j].quantile(.99):.2f} AUROC {compute_auroc(fn[:, j].numpy(), fc[miss, j].numpy()):.3f}"
    print(line, flush=True)
