"""Phase 2.5 雑音版のメタ判断（meta_head）だけを、雑音判定ありの入力で学び直す（他は凍結、推論で入力を一度だけ記録）。
学習: data_graph/full/train.pt の全 10,000 問（雑音なし）+ 同じ問題に毎回 1 か所の揺らぎを加えた版（学習時と同じ「揺らぎ」のみ）。
     ラベルは meta_label（解ける / 曖昧 / 矛盾）。rule_id や雑音の位置は使わない。
選択: 最後の epoch を使う（固定。val で最良の epoch を選ぶと 160 問の揺れに合わせ込むため）。val（小さい）は経過の記録だけ。
     大きい評価セットは見ない。
出力: runs/p25_metafit_s<seed>/last.pt（meta_head だけ差し替え）, meta_refit.json
Run: python -X utf8 analysis/meta_refit.py <seed> [epochs]"""
import sys, os, json, time, copy, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY as C
from env_graph.nuisance import add_support_nuisance
seed = int(sys.argv[1]); EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
torch.manual_seed(seed); dev = torch.device("cuda"); t0 = time.time()
src = f"runs/p25_ft_ep10_s{seed}/last.pt"
pl = torch.load(src, map_location=dev, weights_only=False)
cfg = ModelConfigV2(**pl["model_config"]); assert cfg.noise_attr and not getattr(cfg, "noise_meta", False)
m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
cap = []
h = m.meta_head.register_forward_hook(lambda mod, inp, out: cap.append(inp[0].detach()))
def feats(d, idx):
    cap.clear()
    with torch.no_grad():
        for s in range(0, len(idx), 64):
            b = _to_device_batch(d, idx[s:s+64], dev)
            m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
    return torch.cat(cap)
tr = torch.load("data_graph/full/train.pt", weights_only=True); ntr = len(tr["meta_label"]); all_tr = torch.arange(ntr)
tr_j = add_support_nuisance(tr, np.random.default_rng(seed + 50021), n_noisy_pairs=1, kinds=("jitter",))
X = torch.cat([feats(tr, all_tr), feats(tr_j, all_tr)]); Y = torch.cat([tr["meta_label"], tr["meta_label"]]).to(dev)
va = torch.load("data_graph/full/val.pt", weights_only=True)
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]; ci = (va["meta_label"] == C).nonzero(as_tuple=True)[0]
V = {"clean": feats(va, si), "jitter": feats(add_support_nuisance(va, np.random.default_rng(31), 1, ("jitter",)), si),
     "misread": feats(add_support_nuisance(va, np.random.default_rng(32), 1, ("misread",)), si), "contra": feats(va, ci)}
h.remove(); t_feat = time.time() - t0
head = copy.deepcopy(m.meta_head).train()
opt = torch.optim.Adam(head.parameters(), lr=3e-4)
def score(hd):
    with torch.no_grad():
        r = {k: float((hd(v).argmax(-1) == C).float().mean()) for k, v in V.items()}
    return r
log = [{"epoch": 0, **score(m.meta_head)}]; best = (log[0]["contra"] if max(log[0]["jitter"], log[0]["misread"]) <= 0.10 else -1, 0, copy.deepcopy(head.state_dict()))
g = torch.Generator(device="cpu").manual_seed(seed)
for ep in range(1, EPOCHS + 1):
    perm = torch.randperm(len(Y), generator=g)
    for s in range(0, len(Y), 256):
        i = perm[s:s+256].to(dev); loss = F.cross_entropy(head(X[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    head.eval(); r = score(head); head.train(); log.append({"epoch": ep, **r})
    print(f"ep{ep:2d} 雑音なし{r['clean']:.3f} 揺らぎ{r['jitter']:.3f} 読み違い{r['misread']:.3f} 矛盾の検出{r['contra']:.3f}", flush=True)
best = (log[-1]["contra"], EPOCHS, copy.deepcopy(head.state_dict()))
out = f"runs/p25_metafit_s{seed}"; os.makedirs(out, exist_ok=True)
st = dict(pl["model_state"]); st.update({f"meta_head.{k}": v for k, v in best[2].items()})
torch.save({**pl, "model_state": st, "meta_refit": {"src": src, "best_epoch": best[1]}}, f"{out}/last.pt")
json.dump({"seed": seed, "best_epoch": best[1], "best_val_contra": best[0], "log": log, "feat_sec": t_feat,
           "total_sec": time.time() - t0, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{out}/meta_refit.json", "w"), ensure_ascii=False, indent=1)
print(f"選んだ epoch {best[1]}（val 矛盾の検出 {best[0]:.3f}）, 入力記録 {t_feat:.0f} 秒, 合計 {time.time()-t0:.0f} 秒", flush=True)
