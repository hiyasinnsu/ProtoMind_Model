"""Phase 2.5 雑音版の矛盾検出の低下の切り分け（推論のみ）。
(1) 雑音判定あり / なしで、大きい評価セットの矛盾の検出率と解ける問題の正答率を比べる。
(2) 雑音判定ありで、作り直した仮説を 32 問のどれも採らなかった処理単位の数を数える（11/22 修正の影響範囲）。
Run: VAL_PATH=data_graph/eval_big/val_big.pt python -X utf8 analysis/noise_contra_split.py <ckpt>..."""
import sys, os, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE, META_CONTRADICTORY
dev = torch.device("cuda")
va = torch.load(os.environ.get("VAL_PATH", "data_graph/eval_big/val_big.pt"), weights_only=True)
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
ci = (va["meta_label"] == META_CONTRADICTORY).nonzero(as_tuple=True)[0]

def instrument(m):
    st = {"after": None, "reject": 0, "batches": 0}
    oi, ov = m._induce_hypotheses, m._verify_hypotheses
    def ind(*a, noise_w=None, **k):
        if noise_w is not None and m.noise_reinduce_at == "last": st["after"] = 0
        return oi(*a, noise_w=noise_w, **k)
    def ver(*a, **k):
        if st["after"] is not None: st["after"] += 1
        return ov(*a, **k)
    m._induce_hypotheses, m._verify_hypotheses = ind, ver
    return st

def run(m, idx, st):
    acc, con = [], 0
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            b = _to_device_batch(va, idx[s:s+32], dev)
            if st is not None: st["after"] = None
            o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            if st is not None and st["after"] is not None:
                st["batches"] += 1; st["reject"] += int(st["after"] == 1)
            acc.append(graph_exact_accuracy(predict_graph_from_logits(o["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
            con += int((o["meta_probs"].argmax(-1) == META_CONTRADICTORY).sum())
    return float(torch.cat(acc).mean()), con / len(idx)

for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    for attr in (True, False):
        cfg = ModelConfigV2(**pl["model_config"]); cfg.noise_attr = attr
        m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
        st = instrument(m) if attr else None
        a_s, c_s = run(m, si, st); _, c_c = run(m, ci, st)
        extra = f", 作り直しを1問も採らなかった処理単位 {st['reject']}/{st['batches']}" if st else ""
        print(f"{ck} 雑音判定{'あり' if attr else 'なし'}: 解ける問題の正答率 {a_s:.3f}（誤って矛盾 {c_s:.3f}）, 矛盾の検出 {c_c:.3f}{extra}", flush=True)
