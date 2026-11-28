"""FastLoRA の適応設定（手順数・学習率）を変えたときの、未知ルールのクエリ正答率（分析専用）。
未知ルールごとに支え 4 エピソードを 5 回引き直し、残りのエピソードで正答率を測る。Run: <this> <ckpt>"""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch
from env_graph.rules import NUM_OOD_RULES
dev = torch.device("cuda")
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
ood = torch.load("data_graph/full/test_rule_ood.pt", weights_only=True)
g = torch.Generator().manual_seed(0)
draws = []
for oid in range(NUM_OOD_RULES):
    r = (ood["rule_id"] == 1000 + oid).nonzero(as_tuple=True)[0]
    for _ in range(5):
        p = r[torch.randperm(len(r), generator=g)]; draws.append((p[:4], p[4:]))
for steps, lr in ((40, 5e-3), (15, 5e-3), (40, 1e-3), (80, 5e-3)):
    accs, accepted = [], 0
    for sup, ev in draws:
        b = _to_device_batch(ood, sup, dev)
        res = m.adapt_on_surprise(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], surprise_thresh=0.0,
                                  contra_thresh=1.01, steps=steps, lr=lr, min_rel_drop=0.25, holdout_drop=0.15, holdout_mode="episode_loo")
        if not res["accepted"]:
            continue
        accepted += 1
        a = []
        for s in range(0, len(ev), 32):
            be = _to_device_batch(ood, ev[s:s+32], dev)
            lg = m.predict_with_adapter(be["query_x"], be["query_edges"], be["query_mask"], res["lora_state"], res["z_adapt"])
            a.append(graph_exact_accuracy(predict_graph_from_logits(lg, be["query_mask"]), be["query_y"], be["query_mask"]).cpu())
        accs.append(float(torch.cat(a).mean()))
    print(f"  手順 {steps:3d}・学習率 {lr:.0e}: 受理 {accepted}/{len(draws)}, 受理時のクエリ正答率 平均 {np.mean(accs) if accs else 0:.3f}")
