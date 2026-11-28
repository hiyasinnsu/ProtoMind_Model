"""手順 5 の切り分け: 定義付きで学習したエンコーダが、学習と同じ形（作り語＋定義）の文を val でどれだけ解けるか。
Run: python -X utf8 analysis/defs_diag.py <protomind_ckpt> <lang_enc_ckpt>"""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.language_encoder import SentenceToHypothesis
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from train_phase2 import _to_device_batch
from env_graph.language import rule_parts, heldout_with_definitions, DEF_TEMPLATE, FAKE_CHARS, JOINERS, encode
dev = torch.device("cuda")
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
pm = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); pm.load_state_dict(pl["model_state"]); pm.eval()
ep = torch.load(sys.argv[2], map_location=dev, weights_only=False); vocab, L = ep["vocab"], ep["max_len"]
enc = SentenceToHypothesis(len(vocab), d_model=pm.d_model, d_text=ep.get("enc_dim", 128), n_layers=ep.get("enc_layers", 3), max_len=L).to(dev)
enc.load_state_dict(ep["state"]); enc.eval()
va = torch.load("data_graph/full/val.pt", weights_only=True); si = (va["meta_label"] == 0).nonzero(as_tuple=True)[0]
rng = np.random.default_rng(0)
def fake(): return "".join(FAKE_CHARS[i] for i in rng.integers(0, len(FAKE_CHARS), rng.integers(2, 6)))
def make(r, mode):
    c, a = rule_parts(r, int(rng.integers(0, 2)), int(rng.integers(0, 2)))
    if mode == "plain": return JOINERS[0].format(c=c, a=a)
    if mode == "fake_both":
        fc, fa = fake(), fake()
        return DEF_TEMPLATE.format(new=fc, known=c) + DEF_TEMPLATE.format(new=fa, known=a) + JOINERS[0].format(c=fc, a=fa)
    if mode == "fake_both_nodef":
        return JOINERS[0].format(c=fake(), a=fake())
    if mode == "heldout_defs": return "".join(heldout_with_definitions(r))
    if mode == "known_with_defs":  # known phrases in the sentence, plus (redundant) definitions of the held-out phrases
        d, _ = heldout_with_definitions(r); return d + JOINERS[0].format(c=c, a=a)
with torch.no_grad():
    for mode in ("plain", "fake_both", "fake_both_nodef", "heldout_defs", "known_with_defs"):
        acc = []
        for s in range(0, len(si), 64):
            idx = si[s:s+64]; b = _to_device_batch(va, idx, dev)
            ids = torch.tensor([encode(make(int(r), mode), vocab, L) for r in va["rule_id"][idx].tolist()], device=dev)
            lg = pm.world_predictor(b["query_x"], b["query_edges"], b["query_mask"], enc(ids))
            acc.append(graph_exact_accuracy(predict_graph_from_logits(lg, b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
        print(f"  {mode}: {float(torch.cat(acc).mean()):.3f}")
