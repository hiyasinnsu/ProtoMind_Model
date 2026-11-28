"""For edge-condition episodes: which oracle condition does the predicted query cond_mask match best? (analysis only)"""
import sys, collections, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.rules import decode_known_rule, _eval_condition_scalar, ALL_CONDITIONS
dev = torch.device("cuda")
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); model.load_state_dict(pl["model_state"]); model.eval()
d = torch.load("data_graph/full/test_id.pt", weights_only=True)
idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0]
cat = collections.Counter(); ex = collections.Counter(); n_true_pos = []; n_pred_pos = []
with torch.no_grad():
    for s in range(0, len(idx), 32):
        ii = idx[s:s+32]; b = _to_device_batch(d, ii, dev)
        out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
        for j, r in enumerate(d["rule_id"][ii].tolist()):
            sp = decode_known_rule(r)
            if sp["cond_family"] not in ("in_edge", "out_edge"): continue
            nodes = b["query_x"][j].cpu().numpy(); edges = b["query_edges"][j].cpu().numpy()
            act = [v for v in range(nodes.shape[0]) if bool(b["query_mask"][j, v])]
            pred = (out["cond_mask"][j, act] > 0.5).cpu().numpy()
            masks = {c: np.array([_eval_condition_scalar(c[0], c[1], v, nodes, edges, act) for v in act]) for c in ALL_CONDITIONS}
            true = (sp["cond_family"], sp["cond_param"])
            n_true_pos.append(masks[true].sum()); n_pred_pos.append(pred.sum())
            if (pred == masks[true]).all(): cat["正解"] += 1; continue
            hits = [c for c, m in masks.items() if (m == pred).all()]
            if not hits:
                cat["どの条件とも一致しない"] += 1
                diff = pred.astype(int) - masks[true].astype(int)
                ex["偽陽性あり" if (diff > 0).any() else "偽陰性のみ"] += 1
                if (diff > 0).any() and (diff < 0).any(): ex["偽陽性と偽陰性の両方"] += 1
                continue
            fams = {c[0] for c in hits}
            other = "out_edge" if true[0] == "in_edge" else "in_edge"
            if (other, true[1]) in hits: cat["入出の取り違え（同じ種類）"] += 1
            elif true[0] in fams: cat["同じ系統で種類違い"] += 1
            elif other in fams: cat["入出も種類も違う"] += 1
            else: cat["他の系統と一致: " + "/".join(sorted(fams))] += 1
tot = sum(cat.values())
print(f"辺条件エピソード {tot} 件")
for k, v in cat.most_common(): print(f"  {k}: {v} ({v/tot:.2f})")
print("  不一致の内訳:", dict(ex))
print(f"  クエリ上の陽性数 平均: 真 {np.mean(n_true_pos):.2f} / 予測 {np.mean(n_pred_pos):.2f}（物体数は最大 8）")
