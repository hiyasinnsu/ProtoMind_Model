"""Phase 3 の対照実験: 学習済みの世界モデルを使わず、文と問題のグラフから答えを直接予測するモデルを、同じデータ・同じ言い回しで
最初から学習する。Comp-OOD（学習で見ていない条件と行動の組み合わせ）を文で解けるかを、接地版（凍結した ProtoMindV2 の世界モデル）と比べる。
Run: python -X utf8 analysis/lang_control.py <seed> [epochs]"""
import sys, json, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, ".")
from config import TrainConfigV2
from models.graph_common import GraphEncoder, graph_ce_loss, graph_exact_accuracy, predict_graph_from_logits, GRAPH_EDGE_DIM, embed_graph_edges
from models.relational import RelationalAttentionBlock
from models.language_encoder import SentenceToHypothesis
from env_graph.concept_world import NUM_ATTRS, ATTR_CARD
from env_graph.language import rule_sentences, build_char_vocab, encode
from train_phase2 import _to_device_batch
from train import set_seed
seed = int(sys.argv[1]); EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
dev = torch.device("cuda"); set_seed(seed); tc = TrainConfigV2()

class DirectModel(nn.Module):
    """文の埋め込み（128）を各物体のトークンに足し、関係注意で答えを直接予測する（構造化された仮説・世界モデルなし）。"""
    def __init__(self, vocab_size, D=128):
        super().__init__()
        self.text = SentenceToHypothesis(vocab_size, d_model=D)
        self.genc = GraphEncoder(d_model=D, n_heads=4, d_ff=256, n_layers=2, sum_agg=True)
        self.film = nn.Linear(D, 2 * D)
        self.blocks = nn.ModuleList([RelationalAttentionBlock(d_model=D, n_heads=4, d_ff=256, edge_dim=GRAPH_EDGE_DIM, edge_rank=32,
                                                              cond_dim=None, dropout=0.0, use_edge_val=True) for _ in range(2)])
        self.head = nn.Linear(D, NUM_ATTRS * ATTR_CARD)
    def forward(self, ids, x, e, m):
        s = self.text(ids)                                   # (B, D)
        h, _ = self.genc(x, e, m)
        g, b = self.film(s).chunk(2, dim=-1)
        h = h * (1 + g[:, None]) + b[:, None]
        ef = embed_graph_edges(e)
        for blk in self.blocks:
            h = blk(h, ef, cond=None, node_mask=m)
        return self.head(h).view(*h.shape[:2], NUM_ATTRS, ATTR_CARD)

vocab = build_char_vocab(); MAXL = 96
def load(name):
    d = torch.load(f"data_graph/full/{name}.pt", weights_only=True)
    i = (d["meta_label"] == 0).nonzero(as_tuple=True)[0] if "comp" not in name else torch.arange(len(d["meta_label"]))
    return {k: v[i] for k, v in d.items()}
tr, va, co = load("train"), load("val"), load("test_comp_ood")
rng = np.random.default_rng(seed); cache = {}
def ids_for(rids, split):
    out = []
    for r in rids:
        if (r, split) not in cache: cache[(r, split)] = rule_sentences(int(r), split)
        ss = cache[(r, split)]; out.append(encode(ss[rng.integers(0, len(ss))], vocab, MAXL))
    return torch.tensor(out, device=dev)
model = DirectModel(len(vocab)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
@torch.no_grad()
def ev(d, split):
    model.eval(); acc = []
    for s in range(0, len(d["rule_id"]), 64):
        idx = torch.arange(s, min(s + 64, len(d["rule_id"]))); b = _to_device_batch(d, idx, dev)
        lg = model(ids_for(d["rule_id"][idx].tolist(), split), b["query_x"], b["query_edges"], b["query_mask"])
        acc.append(graph_exact_accuracy(predict_graph_from_logits(lg, b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
    model.train(); return float(torch.cat(acc).mean())
t0 = time.time(); N = len(tr["rule_id"]); hist = []
for ep in range(1, EPOCHS + 1):
    perm = torch.randperm(N)
    for s in range(0, N, 64):
        idx = perm[s:s + 64]; b = _to_device_batch(tr, idx, dev)
        lg = model(ids_for(tr["rule_id"][idx].tolist(), "pair_train"), b["query_x"], b["query_edges"], b["query_mask"])
        loss = graph_ce_loss(lg, b["query_y"], b["query_x"], b["query_mask"], change_weight=tc.change_weight, unchg_weight=tc.unchg_weight)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if ep % 10 == 0 or ep == EPOCHS:
        hist.append({"ep": ep, "val": ev(va, "pair_train"), "val_heldout_pairs": ev(va, "pair_heldout")}); print(hist[-1], flush=True)
res = {"seed": seed, "epochs": EPOCHS, "hist": hist, "comp_ood_train_phr": ev(co, "pair_train"), "comp_ood_heldout_pairs": ev(co, "pair_heldout"),
       "params": sum(p.numel() for p in model.parameters()), "sec": round(time.time() - t0, 1)}
print(json.dumps(res, ensure_ascii=False), flush=True)
