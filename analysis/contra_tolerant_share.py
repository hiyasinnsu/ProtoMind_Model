"""矛盾の問題のうち「雑音 1 か所を許せば 1 つのルールで説明できる」ものの割合と、
雑音版がそれらを見逃しているかを数える（推論 + 正解を知る全探索）。
Run: VAL_PATH=<val.pt> python -X utf8 analysis/contra_tolerant_share.py <ckpt>..."""
import sys, os, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.generator import META_CONTRADICTORY as C
from env_graph.nuisance import find_tolerant_rules
dev = torch.device("cuda")
va = torch.load(os.environ["VAL_PATH"], weights_only=True)
ci = (va["meta_label"] == C).nonzero(as_tuple=True)[0]
tol = torch.tensor([len(find_tolerant_rules(va["support_x"][i].numpy(), va["support_y"][i].numpy(), va["support_edges"][i].numpy(),
                                            va["support_mask"][i].numpy())) > 0 for i in ci.tolist()])
print(f"矛盾 {len(ci)} 問のうち、雑音 1 か所で説明できるもの {int(tol.sum())}（{float(tol.float().mean()):.3f}）", flush=True)
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    for attr in (True, False):
        cfg = ModelConfigV2(**pl["model_config"]); cfg.noise_attr = attr
        m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
        am = []
        with torch.no_grad():
            for s in range(0, len(ci), 32):
                b = _to_device_batch(va, ci[s:s+32], dev)
                o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
                am.append(o["meta_probs"].argmax(-1).cpu())
        det = torch.cat(am) == C
        print(f"{ck.split('/')[1]} 雑音判定{'あり' if attr else 'なし'}: 説明できない矛盾の検出 {float(det[~tol].float().mean()):.3f}, "
              f"説明できる矛盾の検出 {float(det[tol].float().mean()) if tol.any() else float('nan'):.3f}, 見逃し {int((~det).sum())} 件中 説明できるもの {int((~det & tol).sum())}", flush=True)
