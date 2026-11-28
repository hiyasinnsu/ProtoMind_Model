"""Error breakdown on ID SOLVABLE (and Comp-OOD) queries: WHERE (which nodes change) vs WHAT (new values).

For each query: true changed-node set C* (nodes with y != x), predicted changed set C^ (pred != x).
  - where_ok : C^ == C*
  - what_ok  : on nodes in C* ∩ C^, predicted attributes == y
  - also: unchanged nodes wrongly modified (false positives), changed nodes missed (false negatives),
          and per-attribute accuracy on truly changed nodes.
Also checks the model's own cond_mask (Stage 1) against C*.
Run: python -X utf8 <this> <ckpt>
"""
import sys
import torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import predict_graph_from_logits
from train_phase2 import _to_device_batch

dev = torch.device("cuda")
_pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = ProtoMindV2(ModelConfigV2(**_pl["model_config"])).to(dev)
model.load_state_dict(_pl["model_state"])
model.eval()

for split in ("test_id", "test_comp_ood"):
    d = torch.load(f"data_graph/full/{split}.pt", weights_only=True)
    idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0]
    st = {k: 0.0 for k in ["n", "exact", "where_ok", "what_ok_given_where", "fp_any", "fn_any",
                           "cm_where_ok", "n_chg_nodes", "attr_ok_on_chg", "attr_tot_on_chg",
                           "chg_attr_ok", "chg_attr_tot", "keep_attr_ok", "keep_attr_tot"]}
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            b = _to_device_batch(d, idx[s:s + 32], dev)
            out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                        b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            m = b["query_mask"].bool()
            x, y = b["query_x"].long(), b["query_y"].long()
            p = predict_graph_from_logits(out["query_logits"], b["query_mask"]).long()
            act = m.unsqueeze(-1)
            exact = ((p == y) | ~act).all(-1).all(-1)
            true_c = (y != x).any(-1) & m
            pred_c = (p != x).any(-1) & m
            where_ok = (true_c == pred_c).all(-1)
            both = true_c & pred_c
            what_ok = (((p == y) | ~both.unsqueeze(-1)).all(-1)).all(-1)
            cm = (out["cond_mask"] > 0.5) & m
            st["n"] += len(x)
            st["exact"] += exact.sum().item()
            st["where_ok"] += where_ok.sum().item()
            st["what_ok_given_where"] += (what_ok & where_ok).sum().item()
            st["fp_any"] += ((pred_c & ~true_c).any(-1)).sum().item()
            st["fn_any"] += ((true_c & ~pred_c).any(-1)).sum().item()
            st["cm_where_ok"] += ((cm == true_c).all(-1)).sum().item()
            # per-attribute on truly changed nodes: attrs that change vs attrs that stay
            chg_attr = (y != x) & true_c.unsqueeze(-1)
            keep_attr = (y == x) & true_c.unsqueeze(-1)
            st["chg_attr_ok"] += ((p == y) & chg_attr).sum().item(); st["chg_attr_tot"] += chg_attr.sum().item()
            st["keep_attr_ok"] += ((p == y) & keep_attr).sum().item(); st["keep_attr_tot"] += keep_attr.sum().item()
    n = st["n"]
    print(f"== {split} SOLVABLE n={int(n)}")
    print(f"  完全正解                     {st['exact']/n:.3f}")
    print(f"  変化する物体の集合が正しい   {st['where_ok']/n:.3f}  (cond_mask>0.5 で正しい {st['cm_where_ok']/n:.3f})")
    print(f"  集合が正しく、中身も正しい   {st['what_ok_given_where']/n:.3f}  -> 集合正解時の中身正解率 {st['what_ok_given_where']/max(1,st['where_ok']):.3f}")
    print(f"  変わらない物体を変えた(FP)   {st['fp_any']/n:.3f}")
    print(f"  変わる物体を見逃した(FN)     {st['fn_any']/n:.3f}")
    print(f"  変化物体の『変わる属性』正解 {st['chg_attr_ok']/max(1,st['chg_attr_tot']):.3f} / 『変わらない属性』正解 {st['keep_attr_ok']/max(1,st['keep_attr_tot']):.3f}")
