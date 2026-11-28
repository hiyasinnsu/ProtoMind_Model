"""Phase 2.5 の判定用評価（val）。雑音なし・揺らぎ・読み違い（学習で使わなかった種類）ごとの正答率と「矛盾」判断、
矛盾の問題の検出率、雑音らしさの値と隠した位置の AUROC。未知ルール検知 AUROC は test_rule_ood を副作用のチェックとして見るだけ。
Run: <this> <ckpt>..."""
import sys, collections, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY
from env_graph.nuisance import add_support_nuisance
from evaluate import compute_auroc
dev = torch.device("cuda")
import os as _os
va = torch.load(_os.environ.get("VAL_PATH", "data_graph/full/val.pt"), weights_only=True)
sets = {"雑音なし": va,
        "揺らぎ": add_support_nuisance(va, np.random.default_rng(31), n_noisy_pairs=1, kinds=("jitter",)),
        "読み違い": add_support_nuisance(va, np.random.default_rng(32), n_noisy_pairs=1, kinds=("misread",))}
ood = torch.load("data_graph/full/test_rule_ood.pt", weights_only=True)
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
ci = (va["meta_label"] == META_CONTRADICTORY).nonzero(as_tuple=True)[0]
def run(m, d, idx):
    acc, con, ve, ns, nt = [], 0, [], [], []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            b = _to_device_batch(d, idx[s:s+32], dev)
            o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            acc.append(graph_exact_accuracy(predict_graph_from_logits(o["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
            con += int((o["meta_probs"].argmax(-1) == META_CONTRADICTORY).sum()); ve.append(o["verify_err"].cpu())
            if "support_noise_score" in o and "support_noise" in b:
                k = b["support_mask"].bool(); ns.append(o["support_noise_score"][k].cpu()); nt.append(b["support_noise"].any(-1)[k].cpu())
    r = {"acc": float(torch.cat(acc).mean()), "con": con / len(idx), "ve": torch.cat(ve)}
    if ns:
        sc, tg = torch.cat(ns), torch.cat(nt); r["nz_auc"] = compute_auroc(sc[~tg].numpy(), sc[tg].numpy())
    return r
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    cfg = ModelConfigV2(**pl["model_config"])
    import os
    if os.environ.get("NOISE_ATTR") == "1": cfg.noise_attr = True
    if os.environ.get("NOISE_ATTR") == "0": cfg.noise_attr = False
    if os.environ.get("NOISE_REINDUCE") == "0": cfg.noise_reinduce = False
    if os.environ.get("NOISE_REINDUCE") == "select": cfg.noise_reinduce = "select"
    if os.environ.get("NOISE_AT"): cfg.noise_reinduce_at = os.environ["NOISE_AT"]
    if os.environ.get("NOISE_BUDGET") not in (None, "", "none"): cfg.noise_budget = float(os.environ["NOISE_BUDGET"])
    if os.environ.get("NOISE_BUDGET") == "none": cfg.noise_budget = None
    m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    out = [f"## {ck}（雑音の判定 {'あり' if cfg.noise_attr else 'なし'}、上限 {cfg.noise_budget}）"]
    for name, d in sets.items():
        r = run(m, d, si)
        out.append(f"  {name}: 正答率 {r['acc']:.3f}, 「矛盾」判断 {r['con']:.2f}" + (f", 雑音位置 AUROC {r['nz_auc']:.3f}" if "nz_auc" in r else ""))
        if name == "雑音なし": e_clean = r["ve"]
        if name == "揺らぎ": e_j = r["ve"]
    out.append(f"  矛盾の問題を「矛盾」と判断: {run(m, va, ci)['con']:.2f}")
    oe = run(m, ood, torch.arange(len(ood["meta_label"])))["ve"]
    out.append(f"  副作用のチェック: 未知ルール検知 AUROC 雑音なし {compute_auroc(e_clean.numpy(), oe.numpy()):.4f} / 揺らぎ {compute_auroc(e_j.numpy(), oe.numpy()):.4f}")
    print("\n".join(out), flush=True)
