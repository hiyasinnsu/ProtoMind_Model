"""雑音がどの段で効くかの切り分け（推論のみ）: 帰納と検算に、雑音なし／ありの例を別々に渡す。Run: <this> <ckpt>..."""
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
clean = torch.load("data_graph/full/test_id.pt", weights_only=True)
noisy = add_support_nuisance(clean, np.random.default_rng(777), n_noisy_pairs=1, meta_labels=(META_SOLVABLE,))
ood = torch.load("data_graph/full/test_rule_ood.pt", weights_only=True)
si = (clean["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    orig = m._induce_hypotheses
    print("##", ck)
    errs = {}
    for ind_name, ver_name in (("なし", "なし"), ("あり", "あり"), ("なし", "あり"), ("あり", "なし")):
        acc, con, ve = [], 0, []
        with torch.no_grad():
            for s in range(0, len(si), 32):
                idx = si[s:s+32]
                bi = _to_device_batch(clean if ind_name == "なし" else noisy, idx, dev)
                bv = _to_device_batch(clean if ver_name == "なし" else noisy, idx, dev)
                m._induce_hypotheses = lambda sx, sy, se, sm, _y=bi["support_y"]: orig(sx, _y, se, sm)
                o = m(bv["support_x"], bv["support_y"], bv["support_edges"], bv["support_mask"], bv["query_x"], bv["query_edges"], bv["query_mask"], use_memory=False)
                acc.append(graph_exact_accuracy(predict_graph_from_logits(o["query_logits"], bv["query_mask"]), bv["query_y"], bv["query_mask"]).cpu())
                con += int((o["meta_probs"].argmax(-1) == META_CONTRADICTORY).sum()); ve.append(o["verify_err"].cpu())
        m._induce_hypotheses = orig
        errs[(ind_name, ver_name)] = torch.cat(ve)
        print(f"  帰納に雑音{ind_name}・検算に雑音{ver_name}: 正答率 {float(torch.cat(acc).mean()):.3f}, 「矛盾」判断 {con/len(si):.2f}, 検算誤差の平均 {float(torch.cat(ve).mean()):.3f}")
    oe = []
    with torch.no_grad():
        for s in range(0, len(ood["meta_label"]), 32):
            b = _to_device_batch(ood, torch.arange(s, min(s+32, len(ood["meta_label"]))), dev)
            oe.append(m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)["verify_err"].cpu())
    oe = torch.cat(oe)
    for key in (("なし", "なし"), ("あり", "あり")):
        e = errs[key]
        y = np.r_[np.zeros(len(e)), np.ones(len(oe))]; sc = np.r_[e.numpy(), oe.numpy()]
        print(f"  検算誤差で 解ける問題（雑音{key[0]}）と 未知ルール を分ける AUROC: {compute_auroc(sc, y):.4f}")
