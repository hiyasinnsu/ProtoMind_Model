import sys, collections, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import predict_graph_from_logits, graph_exact_accuracy
from train_phase2 import _to_device_batch
from env_graph.rules import decode_known_rule
dev = torch.device("cuda")
_pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
model = ProtoMindV2(ModelConfigV2(**_pl["model_config"])).to(dev)
model.load_state_dict(_pl["model_state"]); model.eval()
for split in ("test_id", "test_comp_ood"):
    d = torch.load(f"data_graph/full/{split}.pt", weights_only=True)
    idx = (d["meta_label"] == 0).nonzero(as_tuple=True)[0]
    fam = collections.defaultdict(list); act = collections.defaultdict(list); cond = collections.defaultdict(list)
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            ii = idx[s:s+32]; b = _to_device_batch(d, ii, dev)
            out = model(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            a = graph_exact_accuracy(predict_graph_from_logits(out["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]).cpu()
            for j, r in enumerate(d["rule_id"][ii].tolist()):
                spec = decode_known_rule(r)
                fam[spec["cond_family"]].append(float(a[j])); act[spec["action_family"]].append(float(a[j]))
                cond[f'{spec["cond_family"]}={spec["cond_param"]}'].append(float(a[j]))
    print(f"== {split}")
    print("  条件の系統:", {k: (round(sum(v)/len(v), 3), len(v)) for k, v in sorted(fam.items())})
    print("  行動の系統:", {k: (round(sum(v)/len(v), 3), len(v)) for k, v in sorted(act.items())})
    if split == "test_id":
        print("  条件ごと:", {k: (round(sum(v)/len(v), 2), len(v)) for k, v in sorted(cond.items())})
