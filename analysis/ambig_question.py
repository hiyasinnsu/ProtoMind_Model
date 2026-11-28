"""手順 4 の試し: 曖昧な問題で、上位 2 つの仮説をそれぞれ文にして質問を作る（推論のみ）。
Run: <this> <protomind_ckpt> <lang_dec_ckpt>"""
import sys, collections, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from models.language_encoder import HypothesisToSentence
from train_phase2 import _to_device_batch
from env_graph.generator import META_AMBIGUOUS, META_NAMES
from env_graph.language import all_rule_sentences
from env_graph.rules import find_consistent_single_rules
dev = torch.device("cuda")
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
pm = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); pm.load_state_dict(pl["model_state"]); pm.eval()
dp = torch.load(sys.argv[2], map_location=dev, weights_only=False); vocab = dp["vocab"]
dec = HypothesisToSentence(len(vocab), d_model=pm.d_model).to(dev); dec.load_state_dict(dp["state"]); dec.eval()
owner = {s: r for r, ss in all_rule_sentences("all").items() for s in ss}
def to_text(ids):
    out = []
    for i in ids:
        if i == 3: break
        if i >= 4: out.append(vocab[i])
    return "".join(out)
va = torch.load("data_graph/full/val.pt", weights_only=True)
ai = (va["meta_label"] == META_AMBIGUOUS).nonzero(as_tuple=True)[0]
cnt = collections.Counter(); examples = []
with torch.no_grad():
    for s in range(0, len(ai), 32):
        idx = ai[s:s+32]; b = _to_device_batch(va, idx, dev)
        o = pm(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
        import os
        if os.environ.get("PICK") == "distinct":
            # best hypothesis + the best one whose query prediction differs from it (a genuinely different reading)
            qp = o["hyp_q_logits"].argmax(-1)                                   # (B, M, N, A)
            errs = o["hyp_errs"].clone(); best = errs.argmin(1)
            same = (qp == qp[torch.arange(len(idx)), best][:, None]).flatten(2).all(-1)  # (B, M)
            errs2 = errs.masked_fill(same, float("inf"))
            second = torch.where(torch.isinf(errs2.min(1).values), errs.argsort(1)[:, 1], errs2.argmin(1))
            order = torch.stack([best, second], dim=1)
        else:
            order = o["hyp_errs"].argsort(dim=1)[:, :2]                          # two best hypotheses
        hs = o["hyp_slots"].gather(1, order[..., None].expand(-1, -1, o["hyp_slots"].shape[-1]))
        texts = [to_text(g.tolist()) for g in dec.generate(hs.reshape(-1, hs.shape[-1]))]
        meta = o["meta_probs"].argmax(-1).tolist()
        for j, i in enumerate(idx.tolist()):
            t1, t2 = texts[2 * j], texts[2 * j + 1]
            cons = set(find_consistent_single_rules(*(va[k][i].numpy() for k in ("support_x", "support_y", "support_edges", "support_mask"))))
            r1, r2 = owner.get(t1), owner.get(t2)
            cnt["曖昧と判断"] += meta[j] == META_AMBIGUOUS
            cnt["2 文とも有効なルール"] += r1 is not None and r2 is not None
            ok = r1 is not None and r2 is not None and r1 != r2 and r1 in cons and r2 in cons
            cnt["2 つの異なる候補がどちらも例と矛盾しない"] += ok
            cnt["少なくとも 1 つが例と矛盾しない"] += (r1 in cons) or (r2 in cons)
            cnt["2 文が同じルール"] += r1 is not None and r1 == r2
            cnt["1 位の文が例と矛盾"] += r1 is not None and r1 not in cons
            cnt["2 位の文が例と矛盾"] += r2 is not None and r2 not in cons
            if ok and len(examples) < 3:
                examples.append(f"「{t1}」それとも「{t2}」どちらのルールですか？")
n = len(ai)
print(f"曖昧な問題 {n} 件")
for k, v in cnt.items(): print(f"  {k}: {v / n:.3f}")
for e in examples: print("  質問の例:", e)
