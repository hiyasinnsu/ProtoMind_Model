"""Phase 9 (Task 9-3) tests: Pure-neural Japanese associative recall, zero `<unk>`, zero name-match, & fuzzy multimodal."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from config import ModelConfigV2
from env_graph.assoc_language import (
    all_entry_sentences,
    build_assoc_char_vocab,
    encode_assoc_text,
    sample_fuzzy_cue,
)
from models.assoc_language import (
    JapaneseAssocEncoder,
    query_fuzzy_with_system2,
    query_memory_by_japanese,
)
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine


def test_assoc_lang_vocab_zero_unk_and_zero_overlap() -> None:
    vocab = build_assoc_char_vocab()
    unk_id = vocab["<unk>"]
    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_tot = int(spec["origin"].shape[0])
    for i in range(n_tot):
        tr_set = set(all_entry_sentences(spec, i, split="train"))
        for sh in all_entry_sentences(spec, i, split="heldout"):
            assert sh not in tr_set, f"Overlap on entry {i}: {sh}"
            ids, trunc = encode_assoc_text(sh, vocab, max_len=128)
            assert not trunc and unk_id not in ids, f"<unk> or trunc on heldout: {sh}"
    rng = np.random.default_rng(9301)
    for c in range(20):
        for a in range(14):
            ft, _ = sample_fuzzy_cue(rng, c, a, split="heldout")
            ids, trunc = encode_assoc_text(ft, vocab, max_len=128)
            assert not trunc and unk_id not in ids, f"<unk> or trunc on fuzzy: {ft}"


def test_assoc_lang_ood_recall_and_fuzzy_s42() -> None:
    ck_l = Path("runs/p9_lang_s42/best.pt")
    if not ck_l.exists():
        pytest.skip("runs/p9_lang_s42/best.pt not trained yet")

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
    tau = float(ck9["tau_verify"])
    mem = AssociativeMemorySpace(vs, enc)

    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    ck_jp = torch.load(ck_l, map_location="cpu", weights_only=False)
    vocab = ck_jp["vocab"]
    max_len = int(ck_jp["max_len"])
    lang_net = JapaneseAssocEncoder(vocab_size=len(vocab), max_len=max_len).to(dev).eval()
    lang_net.load_state_dict(ck_jp["model_state"])

    # 9D heldout OOD Japanese recall (zero exact name match)
    top5_hits, top1_hits, tot = 0, 0, 0
    for i in range(0, n_base, 2):
        for sh in all_entry_sentences(spec, i, split="heldout")[:2]:
            assert mem.find_by_name(sh) is None
            ids, _, trunc = query_memory_by_japanese(mem, lang_net, vocab, sh, dev, top_k=5, max_len=max_len)
            assert not trunc
            top5_hits += int(i in ids)
            top1_hits += int(ids[0] == i)
            tot += 1
    assert (top5_hits / float(tot)) >= 0.85 and (top1_hits / float(tot)) >= 0.70

    # 9D fuzzy cue + 1 visual board System-2 verification
    id_ds = torch.load("data_graph/phase9/id_mem_test.pt", weights_only=True)
    rng = np.random.default_rng(9305)
    fz_hits, fz_tot = 0, 0
    for i in range(60):
        mid = int(id_ds["target_mem_idx"][i].item())
        if int(spec["kind"][mid].item()) != 0:
            continue
        r_gt = int(spec["gt_atomic_rule"][mid].item())
        ft, _ = sample_fuzzy_cue(rng, r_gt // 14, r_gt % 14, split="heldout")
        res = query_fuzzy_with_system2(
            mem, lang_net, vocab, ft,
            id_ds["support_x"][i], id_ds["support_y"][i], id_ds["support_edges"][i], id_ds["support_mask"][i],
            id_ds["query_x"][i], id_ds["query_edges"][i], id_ds["query_mask"][i],
            device=dev, top_k=18, tau_verify=tau, max_len=max_len,
        )
        assert not res["truncated"]
        fz_hits += int((graph_exact_accuracy(res["pred_qy"], id_ds["query_y"][i].to(dev), id_ds["query_mask"][i].to(dev)) > 0.999).sum().item())
        fz_tot += 4
    assert (fz_hits / float(fz_tot)) >= 0.88
