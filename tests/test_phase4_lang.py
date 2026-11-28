"""Phase 4 Task 4-5 unit tests: SequentialSentenceToProgram gradients and strict invariances."""

from __future__ import annotations

import torch

from config import ModelConfigV2
from env_graph.language import build_char_vocab
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.program_language import (
    PHASE4_EXTRA_CHARS,
    SequentialSentenceToProgram,
    collate_memory_and_body,
    decode_program_steps,
    execute_leaf_program,
)
from models.protomind_v2 import ProtoMindV2


def _make_lang_model(dev: torch.device) -> tuple[SequentialSentenceToProgram, dict[str, int]]:
    vocab = build_char_vocab(split="train", extra=PHASE4_EXTRA_CHARS)
    vocab_idx = {ch: i for i, ch in enumerate(vocab)}
    model = SequentialSentenceToProgram(len(vocab), d_model=128, d_text=128, n_bound_layers=2, n_read_layers=3).to(dev)
    return model, vocab_idx


def test_program_language_all_trainable_grads():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    model, v_idx = _make_lang_model(dev)
    model.train()

    batch = [
        (["αβγ", "ほか"], "αβγをしてから、種類が1の物体は状態が2になる。"),
        (["\uE010\uE011\uE012", "ダミーA", "ダミーB"], "状態が0の物体はタグが3になる。次に\uE010\uE011\uE012を実行する。"),
    ]
    ids, codes, segs, grps, schs, mv, n_tr = collate_memory_and_body(batch, v_idx, 512, dev)
    assert n_tr == 0
    out = model(ids, codes, segs, grps, schs, mv)

    loss = (
        out["z_pred"].pow(2).mean()
        + out["halt_logits"].pow(2).mean()
        + out["is_chunk_logits"].pow(2).mean()
        + out["ptr_logits"].masked_fill(~mv.unsqueeze(1), 0.0).pow(2).mean()
    )
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"


def test_program_language_unseen_script_relabeling_invariance():
    torch.manual_seed(1)
    dev = torch.device("cpu")
    model, v_idx = _make_lang_model(dev)
    model.eval()

    body_tmpl = "{name}をしてから、種類が1の物体は状態が2になる。"
    items = [
        (["αβγ", "δεζ"], body_tmpl.format(name="αβγ")),
        (["\uE010\uE011\uE012", "\uE020\uE021\uE022"], body_tmpl.format(name="\uE010\uE011\uE012")),
    ]
    ids, codes, segs, grps, schs, mv, _ = collate_memory_and_body(items, v_idx, 512, dev)
    with torch.no_grad():
        out = model(ids, codes, segs, grps, schs, mv)

    assert torch.allclose(out["z_pred"][0], out["z_pred"][1], atol=1e-6)
    assert torch.allclose(out["halt_logits"][0], out["halt_logits"][1], atol=1e-6)
    assert torch.allclose(out["is_chunk_logits"][0], out["is_chunk_logits"][1], atol=1e-6)
    assert torch.allclose(out["ptr_logits"][0], out["ptr_logits"][1], atol=1e-6)


def test_program_language_distractor_memory_and_shift_invariance():
    torch.manual_seed(2)
    dev = torch.device("cpu")
    model, v_idx = _make_lang_model(dev)
    model.eval()

    body = "αβγをしてから、状態が1の物体はエネルギーが1増える。"
    only_one = [(["αβγ"], body)]
    with_many_prepend_append = [(
        ["δζθ", "λμν", "πρσ", "αβγ", "ダミー1", "ダミー2", "無関係手順", "あいうえお"],
        body,
    )]

    i1, c1, s1, g1, sc1, mv1, _ = collate_memory_and_body(only_one, v_idx, 512, dev)
    i2, c2, s2, g2, sc2, mv2, _ = collate_memory_and_body(with_many_prepend_append, v_idx, 512, dev)
    with torch.no_grad():
        o1 = model(i1, c1, s1, g1, sc1, mv1)
        o2 = model(i2, c2, s2, g2, sc2, mv2)

    assert torch.allclose(o1["z_pred"][0], o2["z_pred"][0], atol=1e-6)
    assert torch.allclose(o1["halt_logits"][0], o2["halt_logits"][0], atol=1e-6)
    assert torch.allclose(o1["is_chunk_logits"][0], o2["is_chunk_logits"][0], atol=1e-6)
    # Slot 0 in o1 corresponds to slot 3 in o2 after prepending 3 unrelated distractors
    assert torch.allclose(o1["ptr_logits"][0, :, 0], o2["ptr_logits"][0, :, 3], atol=1e-6)


def test_program_language_empty_memory_safe():
    torch.manual_seed(3)
    dev = torch.device("cpu")
    model, v_idx = _make_lang_model(dev)
    model.eval()

    ids, codes, segs, grps, schs, mv, _ = collate_memory_and_body(
        [([], ""), ([], "種類が0の物体は状態が1になる。")],
        v_idx,
        512,
        dev,
    )
    assert mv.shape == (2, 1) and not bool(mv.any())
    with torch.no_grad():
        out = model(ids, codes, segs, grps, schs, mv)
    assert torch.isfinite(out["z_pred"]).all()
    assert torch.isfinite(out["halt_logits"]).all()
    assert torch.isfinite(out["is_chunk_logits"]).all()
    assert torch.isfinite(out["ptr_logits"]).all()


def test_program_language_decode_level2_and_execute_vram():
    torch.manual_seed(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, v_idx = _make_lang_model(dev)
    model.eval()

    cfg = ModelConfigV2()
    cfg.sum_agg = True
    cfg.induct_pool = "minmax"
    cfg.edge_aux = "graph"
    pm = ProtoMindV2(cfg).to(dev)
    pm.eval()

    mem = DynamicChunkMemory(d_model=128)
    _, s_a = mem.register_chunk("αβγ", [ProgramItem("leaf", z=torch.randn(128, device=dev)),
                                        ProgramItem("leaf", z=torch.randn(128, device=dev))], verify_err=0.0)
    _, _s_b = mem.register_chunk("δζ", [ProgramItem("chunk_ref", ref_slot_id=s_a),
                                        ProgramItem("leaf", z=torch.randn(128, device=dev)),
                                        ProgramItem("leaf", z=torch.randn(128, device=dev))], verify_err=0.0)

    ids, codes, segs, grps, schs, mv, _ = collate_memory_and_body([(mem.slot_names(), "δζを実行する。")], v_idx, 512, dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model(ids, codes, segs, grps, schs, mv)
    # Override control flags to test 4-step concretize + rollout deterministically
    out["halt_logits"][0] = torch.tensor([-2.0, 2.0, 2.0, 2.0], device=dev)
    out["is_chunk_logits"][0] = torch.tensor([2.0, -2.0, -2.0, -2.0], device=dev)
    out["ptr_logits"][0, 0] = torch.tensor([-5.0, 5.0], device=dev)

    leaves, items, traces = decode_program_steps(out, mem, ep_idx=0)
    assert len(leaves) == 4 and len(items) == 1 and traces[0]["name"] == "δζ"
    qx = torch.randint(0, 4, (6, 4), device=dev)
    qe = torch.randint(0, 5, (6, 6), device=dev)
    qm = torch.ones(6, dtype=torch.bool, device=dev)
    q_fin = execute_leaf_program(pm.world_predictor, qx, qe, qm, leaves)
    assert q_fin.shape == (6, 4)
    if dev.type == "cuda":
        assert torch.cuda.max_memory_allocated() / 1024**3 < 1.5
