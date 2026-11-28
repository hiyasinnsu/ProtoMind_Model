"""手順 4b: 雑音の判定を言葉で説明する（推論のみ）。雑音らしさの値が最大の物体を選び、その物体で入力と出力が食い違う属性から
雑音の種類の言葉（ENERGY→揺らぎ、TAG→読み違い）を選んで、「例 k の物体 v の〇〇を 1 か所無視しました」と述べる。
隠した雑音の位置（分析専用）と、例・物体・種類が一致するかを測る。Run: <this> <ckpt>..."""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch
from env_graph.generator import META_SOLVABLE
from env_graph.nuisance import add_support_nuisance, NOISE_KINDS
from env_graph.language import NOISE_PHRASES
from env_graph.concept_world import ATTR_ENERGY, ATTR_TAG
dev = torch.device("cuda")
va = torch.load("data_graph/full/val.pt", weights_only=True)
si = (va["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
for ck in sys.argv[1:]:
    pl = torch.load(ck, map_location=dev, weights_only=False)
    m = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    print("##", ck)
    for kind in NOISE_KINDS:
        d = add_support_nuisance(va, np.random.default_rng(41), n_noisy_pairs=1, kinds=(kind,))
        hit_pair = hit_node = hit_kind = n = 0; ex = ""
        with torch.no_grad():
            for s in range(0, len(si), 32):
                idx = si[s:s+32]; b = _to_device_batch(d, idx, dev)
                o = m(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"], b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
                sc = o["support_noise_score"]                                   # (B, K, N)
                B, K, Nn = sc.shape
                flat = sc.reshape(B, -1).argmax(-1); kk, vv = flat // Nn, flat % Nn
                for j in range(B):
                    truth = b["support_noise"][j].any(-1)                      # (K, N)
                    if not bool(truth.any()): continue
                    n += 1; tk, tv = [int(x) for x in truth.nonzero()[0]]
                    k, v = int(kk[j]), int(vv[j])
                    diff = (b["support_x"][j, k, v] != b["support_y"][j, k, v])
                    pk = "jitter" if bool(diff[ATTR_ENERGY]) and not bool(diff[ATTR_TAG]) else ("misread" if bool(diff[ATTR_TAG]) else "?")
                    hit_pair += k == tk; hit_node += (k == tk and v == tv); hit_kind += (k == tk and v == tv and pk == kind)
                    if not ex and k == tk and v == tv and pk == kind:
                        ex = f"例{k + 1}の物体{v + 1}の{NOISE_PHRASES[pk][0]}を1か所無視しました。"
        print(f"  {kind}: 例が一致 {hit_pair / n:.3f}、物体まで一致 {hit_node / n:.3f}、種類まで一致 {hit_kind / n:.3f}（{n} 件）  説明の例:「{ex}」")
