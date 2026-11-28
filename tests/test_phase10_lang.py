"""Phase 10 Tests (Task 10-3): Pure-neural verbose Japanese situation abstraction (zero name match)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ModelConfigV2
from env_graph.perception_world import SensorPhysics
from env_graph.situation_language import build_situation_char_vocab, encode_situation_text, sample_situation_sentences
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.protomind_v2 import ProtoMindV2
from models.scene_abstractor import SceneAbstractor, score_raw_prediction_exact
from models.situation_language import SituationLangAbstractor, query_situation_to_raw_scene, query_situation_top_k
from models.version_space import VersionSpaceEngine


def test_situation_vocab_zero_unk_and_zero_truncation() -> None:
    vocab = build_situation_char_vocab(max_len=128)
    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    unk = vocab["<unk>"]
    for split in ("train", "heldout"):
        for i in range(n_base):
            for s in sample_situation_sentences(spec, i, split=split):
                ids, trunc = encode_situation_text(s, vocab, max_len=128)
                assert not trunc, f"Truncated on {split}: {s}"
                assert unk not in ids, f"Found <unk> on {split}: {s}"


def test_situation_lang_abstraction_to_raw_scene_s42() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(dev).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])
    ck9 = torch.load("runs/p9_memory_s42/best.pt", map_location="cpu", weights_only=False)
    enc = MemoryCoordEncoder().to(dev).eval()
    enc.load_state_dict(ck9["model_state"])
    mem = AssociativeMemorySpace(vs, enc)

    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    ck_abs = torch.load("runs/p10_abstractor_s42/best.pt", map_location="cpu", weights_only=False)
    abs_net = SceneAbstractor().to(dev).eval()
    abs_net.load_state_dict(ck_abs["model_state"])

    ck_l = torch.load("runs/p10_lang_s42/best.pt", map_location="cpu", weights_only=False)
    vocab = ck_l["vocab"]
    sit_net = SituationLangAbstractor(vocab_size=len(vocab), max_len=int(ck_l["max_len"])).to(dev).eval()
    sit_net.load_state_dict(ck_l["model_state"])

    # Check heldout top-5 and zero exact name match over 60 base entries
    physics = SensorPhysics(seed=10001)
    rng = np.random.default_rng(10420)
    t5, ex, tot, name_hits = 0, 0, 0, 0
    for i in range(0, n_base, 3):
        sh = sample_situation_sentences(spec, i, split="heldout")[0]
        assert mem.find_by_name(sh) is None
        name_hits += int(mem.find_by_name(sh) is not None)
        ids, _, tr = query_situation_top_k(sit_net, mem, vocab, sh, dev, top_k=5)
        assert not tr
        t5 += int(i in ids)
        # Render 1 cluttered support pair + 1 cluttered query scene for entry i
        r_s = physics.render_scene_pair(spec["sx"][i, 0].numpy(), spec["sy"][i, 0].numpy(), spec["se"][i, 0].numpy(), spec["sm"][i, 0].numpy(), rng)
        r_q = physics.render_single_scene(spec["sx"][i, 1].numpy(), spec["sy"][i, 1].numpy(), spec["se"][i, 1].numpy(), spec["sm"][i, 1].numpy(), rng, occ_node=0.0, occ_edge=0.0)
        res = query_situation_to_raw_scene(
            sit_net, vocab, sh, abs_net, mem,
            torch.from_numpy(r_q["obs_x"]), torch.from_numpy(r_q["rel_x"]), torch.from_numpy(r_q["obs_mask"]),
            sx_obs=torch.from_numpy(r_s["obs_x"]), sy_obs=torch.from_numpy(r_s["obs_y"]),
            se_x=torch.from_numpy(r_s["rel_x"]), se_y=torch.from_numpy(r_s["rel_y"]), sm_obs=torch.from_numpy(r_s["obs_mask"]),
            device=dev,
        )
        ex += int(score_raw_prediction_exact(res["pred_qy"][0], res["q_sels"][0], torch.from_numpy(r_q["gt_y_full"]), torch.from_numpy(r_q["gt_sal_mask"])))
        tot += 1
    assert name_hits == 0
    assert t5 / tot >= 0.85, f"Situation heldout top5={t5/tot:.3f} < 0.85"
    assert ex / tot >= 0.85, f"Situation->raw exact={ex/tot:.3f} < 0.85"
