"""Phase 6 Task 6-3 unit tests: AbstractionRetriever gradients, permutation invariance, and solver smoke tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from config import ModelConfigV2
from env_graph.abstraction_world import NestedCondNode, apply_nested_cond_rule
from env_graph.compound_logic import AtomLit, CompoundRuleSpec, OP_AND, OP_OR, REL_SELF
from env_graph.concept_world import ATTR_STATE, sample_random_graph
from env_graph.rules import ID_RULE_IDS
from models.abstraction_library import SpontaneousAbstractionLibrary
from models.abstraction_reasoner import (
    AbstractedCompoundSolver,
    AbstractedMultiStepSolver,
    AbstractionRetriever,
)
from models.chunk_memory import DynamicChunkMemory
from models.compound_cond import CompoundLogicReasoner
from models.graph_common import graph_exact_accuracy
from models.multistep_wm import MultiStepWorkingMemory
from models.protomind_v2 import ProtoMindV2
from train_phase5_lang import precompute_crisp_atom_banks


def test_abstraction_retriever_grads_and_permutation_invariance():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    ret = AbstractionRetriever(d_model=128).to(dev)
    ret.train()

    sx = torch.randint(0, 4, (4, 4, 8, 4), device=dev)
    sy = torch.randint(0, 4, (4, 4, 8, 4), device=dev)
    se = torch.randint(0, 5, (4, 4, 8, 8), device=dev)
    sm = torch.ones((4, 4, 8), dtype=torch.bool, device=dev)

    md = torch.randn(6, 48, device=dev)
    mz = torch.randn(6, 128, device=dev)
    pf = torch.randn(6, 128, device=dev)
    pz = torch.randn(6, 64, device=dev)

    ep = ret.encode_episode(sx, sy, se, sm)
    sm_sc = ret.score_macros(ep["q_ep"], md, mz)
    sp_sc = ret.score_predicates(ep["q_ep"], pf, pz)
    loss = (
        sm_sc.pow(2).mean()
        + sp_sc.pow(2).mean()
        + ep["relay_logit"].pow(2).mean()
        + ep["relay_attr_logits"].pow(2).mean()
        + ep["relay_val_logits"].pow(2).mean()
    )
    loss.backward()
    for nm, p in ret.named_parameters():
        if nm in ("pair_enc.embed.proj.weight", "pair_enc.embed.proj.bias", "pair_enc.embed.norm.weight", "pair_enc.embed.norm.bias"):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {nm}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {nm}"

    # Permutation invariance over library slots (atol=1e-6)
    ret.eval()
    perm = torch.tensor([4, 1, 5, 0, 3, 2])
    with torch.no_grad():
        ep_e = ret.encode_episode(sx, sy, se, sm)
        s1 = ret.score_macros(ep_e["q_ep"], md, mz)
        s2 = ret.score_macros(ep_e["q_ep"], md[perm], mz[perm])
        assert torch.allclose(s1[:, perm], s2, atol=1e-6)
        p1 = ret.score_predicates(ep_e["q_ep"], pf, pz)
        p2 = ret.score_predicates(ep_e["q_ep"], pf[perm], pz[perm])
        assert torch.allclose(p1[:, perm], p2, atol=1e-6)


def test_abstracted_solvers_macro_and_predicate_smoke():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm_pl = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
    pm.load_state_dict(pm_pl["model_state"])
    pm.eval()

    wm_ck = torch.load("runs/p4_wm_v4_s42/best.pt", map_location=dev, weights_only=False)
    wm = MultiStepWorkingMemory(
        pm,
        n_proposer_layers=int(wm_ck.get("n_proposer_layers", 3)),
        n_critic_layers=2,
        k_attr=int(wm_ck.get("k_attr", 1)),
        k_slot=int(wm_ck.get("k_slot", 16)),
        n_slot_layers=int(wm_ck.get("n_slot_layers", 3)),
    ).to(dev)
    wm.proposer.load_state_dict(wm_ck["proposer_state"])
    wm.critic.load_state_dict(wm_ck["critic_state"])
    if "proc_c_bank" in wm_ck:
        wm.load_procedural_memory(wm_ck["proc_c_bank"], wm_ck["proc_a_bank"], wm_ck["proc_a_dom"])
    wm.eval()

    cond_ck = torch.load("runs/p5_cond_v2_s42/best.pt", map_location=dev, weights_only=False)
    reasoner = CompoundLogicReasoner(pm, n_slots=8, n_slot_layers=2).to(dev)
    reasoner.proposer.load_state_dict(cond_ck["proposer_state"])
    reasoner.load_procedural_memory(cond_ck["proc_c_bank"], cond_ck["proc_a_bank"])
    reasoner.eval()

    # 1. Macro solver smoke on 4-step composition [M_0, M_1]
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed=42, dev=dev)
    lib = SpontaneousAbstractionLibrary(probe_seed=6061, n_probe=16)
    mem = DynamicChunkMemory(d_model=128)
    d_m = torch.load("data_graph/phase6/meta_macros.pt", weights_only=True)["macros"]
    trajs = []
    for mi in range(2):
        r1, r2 = int(d_m[mi, 0].item()), int(d_m[mi, 1].item())
        z1 = torch.cat([c_bank[r1 // 14], a_bank[r1 % 14]], dim=-1).cpu()
        z2 = torch.cat([c_bank[r2 // 14], a_bank[r2 % 14]], dim=-1).cpu()
        for _ in range(5):
            trajs.append({"z_steps": [z1, z2], "err": 0.01, "is_contra": False})
    lib.consolidate_macros(pm, trajs, mem, min_freq=4)
    assert len(lib.macro_sigs) == 2

    t4 = torch.load("data_graph/phase6/test_4step_macro_id.pt", weights_only=True)
    idx_m01 = ((t4["macro_ids"][:, 0] == 0) & (t4["macro_ids"][:, 1] == 1)).nonzero(as_tuple=True)[0][:4]
    m_solver = AbstractedMultiStepSolver(wm, retriever=None)
    res_on = m_solver.solve(
        t4["support_x"][idx_m01].to(dev), t4["support_y"][idx_m01].to(dev),
        t4["support_edges"][idx_m01].to(dev), t4["support_mask"][idx_m01].to(dev),
        t4["query_x"][idx_m01].to(dev), t4["query_edges"][idx_m01].to(dev), t4["query_mask"][idx_m01].to(dev),
        lib=lib, chunk_mem=mem, max_macro_steps=3, use_abstraction=True,
    )
    acc_on = float(graph_exact_accuracy(res_on["query_pred"], t4["query_y"][idx_m01].to(dev), t4["query_mask"][idx_m01].to(dev)).mean().item())
    assert acc_on >= 0.75, f"4-step macro smoke failed: {acc_on}"

    # 2. Compound predicate solver smoke on K=3 fewshot
    mp = torch.load("data_graph/phase6/meta_preds.pt", weights_only=True)
    p0_expr = {
        "lits": [
            {"z_c": c_bank[int(mp["lit_c"][0, 0])], "neg": int(mp["lit_neg"][0, 0]), "rel_mode": int(mp["lit_rel"][0, 0])},
            {"z_c": c_bank[int(mp["lit_c"][0, 1])], "neg": int(mp["lit_neg"][0, 1]), "rel_mode": int(mp["lit_rel"][0, 1])},
        ],
        "ops": [int(mp["ops"][0])],
    }
    vex = [{ "expr": {**p0_expr, "z_a": a_bank[k % 4 + 4]}, "err": 0.01, "is_contra": False } for k in range(6)]
    lib.consolidate_predicates(pm, vex, c_bank, min_freq=4, min_distinct_actions=2)
    assert len(lib.predicates) == 1

    fs = torch.load("data_graph/phase6/test_fewshot_k3.pt", weights_only=True)
    idx_p0 = (fs["pred_id"] == 0).nonzero(as_tuple=True)[0][:4]
    c_solver = AbstractedCompoundSolver(reasoner, retriever=None)
    res_c = c_solver.solve(
        fs["support_x"][idx_p0].to(dev), fs["support_y"][idx_p0].to(dev),
        fs["support_edges"][idx_p0].to(dev), fs["support_mask"][idx_p0].to(dev),
        fs["query_x"][idx_p0].to(dev), fs["query_edges"][idx_p0].to(dev), fs["query_mask"][idx_p0].to(dev),
        lib=lib, use_abstraction=True,
    )
    acc_c = float(graph_exact_accuracy(res_c["query_pred"], fs["query_y"][idx_p0].to(dev), fs["query_mask"][idx_p0].to(dev)).mean().item())
    assert acc_c >= 0.75, f"Few-shot K=3 smoke failed: {acc_c}"
