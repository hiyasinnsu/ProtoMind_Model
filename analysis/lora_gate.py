"""FastLoRA accept/reject analysis with larger samples (analysis only). Run: <this> <ckpt>
Same protocol as evaluate_phase2.eval_fast_lora_continual (surprise thresh, steps, lr, min_rel_drop, holdout_drop),
but: 40 CONTRADICTORY batches (vs 4) and 5 support draws per OOD rule (vs 1); records p_contra and reason."""
import sys, collections, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY
from env_graph.rules import NUM_OOD_RULES
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
dev = torch.device("cuda"); torch.manual_seed(0)
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
tid = torch.load("data_graph/full/test_id.pt", weights_only=True); ood = torch.load("data_graph/full/test_rule_ood.pt", weights_only=True)
si = (tid["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
with torch.no_grad():
    errs = []
    for s in range(0, min(len(si), 128), 32):
        b = _to_device_batch(tid, si[s:s+32], dev)
        errs.append(m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)["verify_err"].cpu())
    th = max(float(torch.quantile(torch.cat(errs), 0.90)), 0.25)
kw = dict(surprise_thresh=th, contra_thresh=1.01, steps=40, lr=5e-3, min_rel_drop=0.25, holdout_drop=0.15)
def run(data, idx):
    b = _to_device_batch(data, idx, dev)
    return m.adapt_on_surprise(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], **kw)
res = {"ood": [], "con": []}
g = torch.Generator().manual_seed(0)
for oid in range(NUM_OOD_RULES):
    r = (ood["rule_id"] == 1000 + oid).nonzero(as_tuple=True)[0]
    for k in range(5):
        res["ood"].append(run(ood, r[torch.randperm(len(r), generator=g)[:4]]))
ci = (tid["meta_label"] == META_CONTRADICTORY).nonzero(as_tuple=True)[0]
ci = ci[torch.randperm(len(ci), generator=g)]
for s in range(0, min(len(ci), 160), 4):
    res["con"].append(run(tid, ci[s:s+4]))
for k in ("ood", "con"):
    R = res[k]; acc = sum(r["accepted"] for r in R)
    print(f"  {('未知ルール' if k == 'ood' else '矛盾')} {len(R)} 件: 受理 {acc}（{acc/len(R):.2f}）, 理由 {dict(collections.Counter(r['reason'] for r in R))}, "
          f"矛盾スコア 平均 {np.mean([r['p_contra'] for r in R]):.3f}（最小 {min(r['p_contra'] for r in R):.3f} / 最大 {max(r['p_contra'] for r in R):.3f}）")
po = np.array([r["p_contra"] for r in res["ood"]]); pc = np.array([r["p_contra"] for r in res["con"]])
for t in (0.3, 0.5, 0.7):
    print(f"  もし矛盾スコア >= {t} で拒否したら: 未知ルールの受理 {sum(r['accepted'] and r['p_contra'] < t for r in res['ood'])}/{len(po)}, 矛盾の拒否 {sum((not r['accepted']) or r['p_contra'] >= t for r in res['con'])}/{len(pc)}")
