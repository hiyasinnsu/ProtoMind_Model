"""雑音を加えた例で、学習済みモデルの正答率とメタ判断がどう変わるか（推論のみ、分析専用）。Run: <this> <ckpt>..."""
import sys, collections, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_NAMES
from env_graph.nuisance import add_support_nuisance
from env_graph.rules import find_consistent_single_rules
dev = torch.device("cuda")
clean = torch.load("data_graph/full/test_id.pt", weights_only=True)
noisy = add_support_nuisance(clean, np.random.default_rng(777), n_noisy_pairs=1, meta_labels=(META_SOLVABLE,))
si = (clean["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
n_cons = [len(find_consistent_single_rules(*(noisy[k][i].numpy() for k in ("support_x", "support_y", "support_edges", "support_mask")))) for i in si.tolist()]
print(f"厳密な全探索で、雑音入りの解ける問題に当てはまるルールの数: 0 個 {sum(c == 0 for c in n_cons)} / {len(n_cons)} 件")
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    print("##", ck)
    for name, d in (("雑音なし", clean), ("雑音あり", noisy)):
        acc, metas = [], collections.Counter()
        with torch.no_grad():
            for s in range(0, len(si), 32):
                b = _to_device_batch(d, si[s:s+32], dev)
                o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
                acc.append(graph_exact_accuracy(predict_graph_from_logits(o["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
                metas.update(o["meta_probs"].argmax(-1).tolist())
        tot = sum(metas.values())
        print(f"  {name}: 解ける問題の正答率 {float(torch.cat(acc).mean()):.3f}, メタ判断 " + ", ".join(f"{META_NAMES[k]} {v/tot:.2f}" for k, v in sorted(metas.items())))
