"""Phase 5 Milestone 5B (Task 5-4) unit tests: DynamicChunkMemory compound leaves,
CompoundSentenceToProgram gradients, strict invariances, no truncation/leakage, and execution.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.compound_language import (
    PHASE5_EXTRA_CHARS,
    build_compound_char_vocab,
    compound_vocab_dict,
    render_chunk_plus_rule,
    render_compound_clause,
    render_compound_sequence,
)
from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_XOR,
    REL_IN_1,
    REL_IN_ANY,
    REL_OUT_ANY,
    REL_SELF,
    apply_compound_rule,
    eval_all_actions_np,
    eval_all_atomic_masks,
)
from env_graph.concept_world import sample_random_graph
from env_graph.rules import ID_RULE_IDS, NUM_ACTIONS, apply_known_rule
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import encode_phi_q, eval_action_probs, eval_atomic_cond_mask_from_qf
from models.compound_language import (
    CompoundSentenceToProgram,
    collate_memory_and_body,
    decode_compound_steps,
    execute_compound_program,
)
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2


def _make_lang_model(dev: torch.device) -> tuple[CompoundSentenceToProgram, dict[str, int]]:
    vocab = build_compound_char_vocab(extra=PHASE5_EXTRA_CHARS, split="train")
    v_idx = compound_vocab_dict(vocab)
    model = CompoundSentenceToProgram(
        len(vocab), d_model=128, d_text=128, n_bound_layers=2, n_read_layers=4, max_len=512, max_steps=4
    ).to(dev)
    return model, v_idx


def test_chunk_memory_compound_leaves_and_overwrite():
    mem = DynamicChunkMemory(d_model=128)
    expr1 = {
        "z_a": torch.randn(64),
        "lits": [{"z_c": torch.randn(64), "neg": 1, "rel_mode": REL_SELF}, {"z_c": torch.randn(64), "neg": 1, "rel_mode": REL_IN_1}],
        "ops": [OP_AND],
    }
    expr2 = {
        "z_a": torch.randn(64),
        "lits": [{"z_c": torch.randn(64), "neg": 0, "rel_mode": REL_SELF}, {"z_c": torch.randn(64), "neg": 0, "rel_mode": REL_OUT_ANY}],
        "ops": [OP_XOR],
    }

    # Contradictory episode must be rejected
    bad_res = {"is_contra": torch.tensor([True]), "best_err": torch.tensor([0.55]), "best_exprs": [expr1]}
    ok_b, sid_b = mem.register_from_cond_result("α", bad_res, ep_idx=0, tau_write=0.10)
    assert not ok_b and sid_b is None and len(mem) == 0

    # Clean episode accepted
    good_res = {"is_contra": torch.tensor([False]), "best_err": torch.tensor([0.02]), "best_exprs": [expr1]}
    ok_g, sid_a = mem.register_from_cond_result("α", good_res, ep_idx=0, tau_write=0.10)
    assert ok_g and sid_a == 0 and len(mem) == 1

    # Level-2 chunk referencing α
    ok_l2, sid_l2 = mem.register_chunk(
        "β",
        [ProgramItem(kind="chunk_ref", ref_slot_id=sid_a), ProgramItem(kind="leaf", cond_expr=expr2)],
        verify_err=0.0,
    )
    assert ok_l2 and sid_l2 == 1
    items_l2 = mem.concretize_items(sid_l2)
    assert len(items_l2) == 2 and items_l2[0].cond_expr["ops"] == [OP_AND] and items_l2[1].cond_expr["ops"] == [OP_XOR]

    # Overwrite α dynamically propagates through β without mutating β definition
    ok_ow, sid_ow = mem.register_chunk("α", [ProgramItem(kind="leaf", cond_expr=expr2)], verify_err=0.0)
    assert ok_ow and sid_ow == sid_a and mem.slots[sid_a].version == 2
    items_l2_after = mem.concretize_items(sid_l2)
    assert len(items_l2_after) == 2 and items_l2_after[0].cond_expr["ops"] == [OP_XOR]
    assert mem.concretize_trace(sid_l2)["children"][0]["children"][0]["is_compound"]


def test_compound_lang_grads_and_empty_mem():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    model, v_idx = _make_lang_model(dev)
    model.train()

    batch = [
        (["αβγ", "ほか"], "『αβγ』をしてから、種類が1の物体でも状態が2の物体でもないなら、タグを3に変える。"),
        (["\uE010\uE011\uE012", "ダミーA"], "状態が0の物体かエネルギーが関係する物体ではなくタグが対象、手順『\uE010\uE011\uE012』を適用する。"),
        ([], ""),
    ]
    ids, codes, segs, grps, schs, mv, n_tr = collate_memory_and_body(batch, v_idx, 512, dev)
    assert n_tr == 0
    out = model(ids, codes, segs, grps, schs, mv)

    loss = (
        out["step_mode_logits"].pow(2).mean()
        + out["op_logits"].pow(2).mean()
        + out["lit1_z_c"].pow(2).mean()
        + out["lit2_z_c"].pow(2).mean()
        + out["lit1_neg_logit"].pow(2).mean()
        + out["lit2_neg_logit"].pow(2).mean()
        + out["lit1_rel_logits"].pow(2).mean()
        + out["lit2_rel_logits"].pow(2).mean()
        + out["z_a_pred"].pow(2).mean()
        + out["bound_logits"].pow(2).mean()
        + out["chunk_ptr_logits"].masked_fill(~mv.unsqueeze(1), 0.0).pow(2).mean()
    )
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"

    model.eval()
    ids_e, codes_e, segs_e, grps_e, schs_e, mv_e, _ = collate_memory_and_body([([], "")], v_idx, 512, dev)
    assert mv_e.shape == (1, 1) and not bool(mv_e.any())
    with torch.no_grad():
        out_e = model(ids_e, codes_e, segs_e, grps_e, schs_e, mv_e)
    for k, v in out_e.items():
        assert torch.isfinite(v).all(), f"Non-finite on empty memory {k}"


def test_compound_lang_strict_invariances():
    torch.manual_seed(1)
    dev = torch.device("cpu")
    model, v_idx = _make_lang_model(dev)
    model.eval()

    tmpl = "まず『{name}』をしてから、種類が1の物体と状態が2の物体の片方だけに当てはまるなら、タグを3に変える。"
    # 1. Unseen script relabeling (Greek αβγ vs Cyrillic ЖФЯ vs Hangul 가나다 — all chars outside train vocab)
    items = [
        (["αβγ", "δεζ"], tmpl.format(name="αβγ")),
        (["ЖФЯ", "БГД"], tmpl.format(name="ЖФЯ")),
        (["가나다", "라마바"], tmpl.format(name="가나다")),
    ]
    ids, codes, segs, grps, schs, mv, _ = collate_memory_and_body(items, v_idx, 512, dev)
    with torch.no_grad():
        out = model(ids, codes, segs, grps, schs, mv)

    for b_idx in (1, 2):
        for k in ("step_mode_logits", "op_logits", "lit1_z_c", "lit2_z_c", "lit1_neg_logit", "lit2_neg_logit", "lit1_rel_logits", "lit2_rel_logits", "z_a_pred", "bound_logits", "chunk_ptr_logits"):
            assert torch.allclose(out[k][0], out[k][b_idx], atol=1e-6), f"Script invariance failed on {k} idx={b_idx}"

    # 2. Distractor & slot permutation invariance
    body = tmpl.format(name="αβγ")
    only_one = [(["αβγ"], body)]
    with_distractors = [(["δζθ", "λμν", "ЖФЯ", "αβγ", "あいうえお", "ダミー1"], body)]
    i1, c1, s1, g1, sc1, mv1, _ = collate_memory_and_body(only_one, v_idx, 512, dev)
    i2, c2, s2, g2, sc2, mv2, _ = collate_memory_and_body(with_distractors, v_idx, 512, dev)
    with torch.no_grad():
        o1 = model(i1, c1, s1, g1, sc1, mv1)
        o2 = model(i2, c2, s2, g2, sc2, mv2)
    for k in ("step_mode_logits", "op_logits", "lit1_z_c", "lit2_z_c", "lit1_neg_logit", "lit2_neg_logit", "lit1_rel_logits", "lit2_rel_logits", "z_a_pred"):
        assert torch.allclose(o1[k][0], o2[k][0], atol=1e-6), f"Distractor invariance failed on {k}"
    assert torch.allclose(o1["bound_logits"][0][s1[0] == 1], o2["bound_logits"][0][s2[0] == 1], atol=1e-6), "Body bound_logits distractor invariance failed"
    assert torch.allclose(o1["chunk_ptr_logits"][0, :, 0], o2["chunk_ptr_logits"][0, :, 3], atol=1e-6)


def test_compound_lang_execute_all_ops():
    ck_path = Path("runs/p2_full_protomind_sess_g15_s42/last.pt")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if ck_path.exists():
        pl = torch.load(ck_path, map_location=dev, weights_only=False)
        pm = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev)
        pm.load_state_dict(pl["model_state"])
    else:
        cfg = ModelConfigV2()
        cfg.sum_agg = True
        cfg.induct_pool = "minmax"
        cfg.edge_aux = "graph"
        pm = ProtoMindV2(cfg).to(dev)
    pm.eval()

    rng = np.random.default_rng(123)
    if ck_path.exists():
        # Build crisp medoid c_bank & a_bank strictly from ID_RULE_IDS exemplars
        probe = [sample_random_graph(rng) for _ in range(12)]
        px = torch.from_numpy(np.stack([g.nodes for g in probe])).to(dev)
        pe = torch.from_numpy(np.stack([g.edges for g in probe])).to(dev)
        pmask = torch.from_numpy(np.stack([g.node_mask for g in probe])).bool().to(dev)
        qf = encode_phi_q(pm.world_predictor, px, pe, pmask)
        c_cands: dict[int, list[torch.Tensor]] = {c: [] for c in range(20)}
        a_cands: dict[int, list[torch.Tensor]] = {a: [] for a in range(14)}
        with torch.no_grad():
            for r in ID_RULE_IDS:
                c_i, a_i = r // NUM_ACTIONS, r % NUM_ACTIONS
                if len(c_cands[c_i]) >= 4 and len(a_cands[a_i]) >= 4:
                    continue
                gs_r = [sample_random_graph(rng) for _ in range(4)]
                sx = torch.from_numpy(np.stack([g.nodes for g in gs_r])).unsqueeze(0).to(dev)
                sy = torch.from_numpy(np.stack([apply_known_rule(r, g.nodes, g.edges, g.node_mask) for g in gs_r])).unsqueeze(0).to(dev)
                se = torch.from_numpy(np.stack([g.edges for g in gs_r])).unsqueeze(0).to(dev)
                sm = torch.from_numpy(np.stack([g.node_mask for g in gs_r])).unsqueeze(0).bool().to(dev)
                opm = pm(sx, sy, se, sm, sx[:, 0], se[:, 0], sm[:, 0], use_memory=False)
                bm = opm["hyp_errs"].argmin(dim=1)
                if float(opm["hyp_errs"][0, bm[0]].item()) < 0.02 or (len(c_cands[c_i]) == 0 or len(a_cands[a_i]) == 0):
                    zb = opm["hyp_slots"][0, bm[0]]
                    c_cands[c_i].append(zb[:64])
                    a_cands[a_i].append(zb[64:])
            gt_c = [torch.from_numpy(np.stack([eval_all_atomic_masks(g.nodes, g.edges, g.node_mask)[ci] for g in probe])).to(dev) for ci in range(20)]
            gt_a = [torch.from_numpy(np.stack([eval_all_actions_np(g.nodes, g.edges, g.node_mask)[ai] for g in probe])).to(dev) for ai in range(14)]
            c_bank = torch.stack([
                max(c_cands[ci], key=lambda z: float(((eval_atomic_cond_mask_from_qf(pm.world_predictor, qf, pmask, z.unsqueeze(0).expand(len(probe), -1)) > 0.5)[pmask] == gt_c[ci][pmask]).float().mean().item()))
                for ci in range(20)
            ])
            a_bank = torch.stack([
                max(a_cands[ai], key=lambda z: float((eval_action_probs(pm.world_predictor, px, pe, pmask, z.unsqueeze(0).expand(len(probe), -1)).argmax(-1)[pmask] == gt_a[ai][pmask]).float().mean().item()))
                for ai in range(14)
            ])

        specs = [
            CompoundRuleSpec((AtomLit(1, 0, REL_SELF),), (), 2),                               # single
            CompoundRuleSpec((AtomLit(5, 1, REL_SELF),), (), 6),                               # neg
            CompoundRuleSpec((AtomLit(5, 0, REL_IN_1),), (), 3),                               # rel
            CompoundRuleSpec((AtomLit(1, 0, REL_SELF), AtomLit(5, 0, REL_SELF)), (OP_AND,), 2), # and
            CompoundRuleSpec((AtomLit(1, 0, REL_SELF), AtomLit(5, 1, REL_SELF)), (OP_AND,), 3), # and_not
            CompoundRuleSpec((AtomLit(1, 1, REL_SELF), AtomLit(5, 1, REL_SELF)), (OP_AND,), 4), # nor
            CompoundRuleSpec((AtomLit(1, 0, REL_SELF), AtomLit(6, 0, REL_SELF)), (OP_OR,), 5),  # or
            CompoundRuleSpec((AtomLit(1, 1, REL_SELF), AtomLit(6, 1, REL_SELF)), (OP_OR,), 7),  # nand
            CompoundRuleSpec((AtomLit(1, 0, REL_SELF), AtomLit(5, 0, REL_SELF)), (OP_XOR,), 8), # xor
            CompoundRuleSpec((AtomLit(5, 0, REL_IN_1), AtomLit(6, 1, REL_OUT_ANY)), (OP_XOR,), 9), # rel_logic
        ]
        accs = []
        mem = DynamicChunkMemory(d_model=128)
        for sp in specs:
            expr = {
                "z_a": a_bank[sp.a_idx],
                "lits": [{"z_c": c_bank[lt.c_idx], "neg": lt.neg, "rel_mode": lt.rel_mode} for lt in sp.lits],
                "ops": list(sp.ops),
            }
            for _ in range(5):
                g = sample_random_graph(rng)
                y_np = apply_compound_rule(sp, g.nodes, g.edges, g.node_mask)
                gx = torch.from_numpy(g.nodes).to(dev)
                ge = torch.from_numpy(g.edges).to(dev)
                gm = torch.from_numpy(g.node_mask).to(dev)
                gy = torch.from_numpy(y_np).to(dev)
                pred, _, tr = execute_compound_program(pm, [ProgramItem("leaf", cond_expr=expr)], mem, gx, ge, gm)
                assert tr[0]["is_compound"]
                accs.append(float(graph_exact_accuracy(pred.unsqueeze(0), gy.unsqueeze(0), gm.unsqueeze(0))[0].item()))
        assert np.mean(accs) >= 0.90, f"Crisp CondExpr execution too low: {np.mean(accs):.4f}"
    else:
        mem = DynamicChunkMemory(d_model=128)
        expr = {"z_a": torch.randn(64, device=dev), "lits": [{"z_c": torch.randn(64, device=dev), "neg": 0, "rel_mode": REL_SELF}], "ops": []}
        gx = torch.randint(0, 4, (8, 4), device=dev)
        ge = torch.randint(0, 5, (8, 8), device=dev)
        gm = torch.ones(8, dtype=torch.bool, device=dev)
        pred, logits, _ = execute_compound_program(pm, [ProgramItem("leaf", cond_expr=expr)], mem, gx, ge, gm)
        assert pred.shape == (8, 4) and logits.shape == (8, 4, 4, 4)


def test_compound_lang_no_truncation_and_no_leakage():
    vocab = build_compound_char_vocab(extra=PHASE5_EXTRA_CHARS, split="train")
    v_idx = compound_vocab_dict(vocab)
    for ch in vocab[4:]:
        assert not (0x0370 <= ord(ch) <= 0x03FF), f"Greek char leaked into train vocab: {ch}"

    # Verify HELD-OUT wording never triggers truncation at max_len=512 (even with 16 chunk slots in context)
    rng = np.random.default_rng(7)
    mem_names = [f"ダミー{i}" for i in range(16)]
    samples = []
    test_specs = [
        CompoundRuleSpec((AtomLit(1, 0, REL_IN_1), AtomLit(5, 1, REL_OUT_ANY)), (OP_XOR,), 12),
        CompoundRuleSpec((AtomLit(17, 1, REL_IN_ANY), AtomLit(18, 1, REL_OUT_ANY)), (OP_AND,), 13),
        CompoundRuleSpec((AtomLit(3, 1, REL_SELF), AtomLit(7, 1, REL_SELF)), (OP_OR,), 10),
    ]
    for split in ("train", "heldout"):
        for sp in test_specs:
            _ = render_compound_clause(sp, split=split, rng=rng)
            samples.append((mem_names, render_compound_sequence([sp, sp], split=split, rng=rng)))
            samples.append((mem_names, render_chunk_plus_rule("αβγ", sp, chunk_first=True, split=split, rng=rng)))

    _, _, _, _, _, _, n_trunc = collate_memory_and_body(samples, v_idx, max_len=512, device=torch.device("cpu"))
    assert n_trunc == 0, f"Expected 0 truncations at max_len=512, got {n_trunc}"
