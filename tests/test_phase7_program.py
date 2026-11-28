"""Phase 7 (Task 7-2) unit tests: BoardGuard, IfBranch, WhileLoop, cycle detection, and chunk memory."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from env_graph.algo_world import (
    GUARD_COUNT_GE2,
    GUARD_EXISTS,
    GUARD_FORALL,
    GUARD_NOT_EXISTS,
    GUARD_NOT_FIXED_POINT,
    _build_chain_loop_board,
    _force_graph_for_guard,
    eval_board_guard_gt,
)
from env_graph.concept_world import MAX_ENTITIES, MIN_ENTITIES, sample_random_graph
from env_graph.rules import apply_known_rule
from models.algo_program import (
    AlgoProgram,
    BoardGuard,
    IfBranch,
    WhileLoop,
    algo_program_to_item,
    eval_board_guard_neural,
    execute_algo_program,
    execute_items_neural,
)
from config import ModelConfigV2
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.protomind_v2 import ProtoMindV2


def _load_frozen_pm_s42(device: torch.device) -> ProtoMindV2:
    ckpt = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ckpt["model_config"]) if isinstance(ckpt["model_config"], dict) else ckpt["model_config"]
    pm = ProtoMindV2(cfg).to(device)
    pm.load_state_dict(ckpt["model_state"])
    pm.eval()
    return pm


@torch.no_grad()
def _extract_rule_vec(pm: ProtoMindV2, rng: np.random.Generator, rule_id: int, device: torch.device) -> torch.Tensor:
    sx_l, sy_l, se_l, sm_l = [], [], [], []
    tries = 0
    while len(sx_l) < 6 and tries < 200:
        tries += 1
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
        y = apply_known_rule(rule_id, g.nodes, g.edges, g.node_mask)
        if np.any(y != g.nodes):
            sx_l.append(g.nodes)
            sy_l.append(y)
            se_l.append(g.edges)
            sm_l.append(g.node_mask)
    sx = torch.from_numpy(np.stack(sx_l)).long().unsqueeze(0).to(device)
    sy = torch.from_numpy(np.stack(sy_l)).long().unsqueeze(0).to(device)
    se = torch.from_numpy(np.stack(se_l)).long().unsqueeze(0).to(device)
    sm = torch.from_numpy(np.stack(sm_l)).bool().unsqueeze(0).to(device)
    opm = pm(sx, sy, se, sm, sx[:, 0], se[:, 0], sm[:, 0], use_memory=False)
    bm = opm["hyp_errs"].argmin(dim=1)
    return opm["hyp_slots"][0, bm[0]].detach().cpu()


def test_board_guard_and_control_flow_execution() -> None:
    if not Path("runs/p2_full_protomind_sess_g15_s42/last.pt").exists():
        pytest.skip("Seed 42 ProtoMindV2 checkpoint missing")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm = _load_frozen_pm_s42(device)
    rng = np.random.default_rng(7071)

    # 1. BoardGuard neural vs GT on kind=1 (c_idx=2) across all 4 quantifiers
    z_kind1 = _extract_rule_vec(pm, rng, 2 * 14 + 0, device)[:64]
    for q in (GUARD_EXISTS, GUARD_FORALL, GUARD_COUNT_GE2, GUARD_NOT_EXISTS):
        hits = 0
        for want in (True, True, False, False):
            x, e, m = _force_graph_for_guard(rng, 2, q, want)
            gb, _ = eval_board_guard_neural(
                pm.world_predictor,
                torch.from_numpy(x).long().unsqueeze(0).to(device),
                torch.from_numpy(e).long().unsqueeze(0).to(device),
                torch.from_numpy(m).bool().unsqueeze(0).to(device),
                BoardGuard(quant=q, z_c=z_kind1),
            )
            assert bool(gb[0].item()) == eval_board_guard_gt(2, q, x, e, m)
            hits += 1
        assert hits == 4

    # 2. IfBranch execution via neural AST
    r_then = 1 * 14 + 0  # kind=0 -> set_state:0
    r_else = 1 * 14 + 2  # kind=0 -> set_state:2
    z_then = _extract_rule_vec(pm, rng, r_then, device)
    z_else = _extract_rule_vec(pm, rng, r_else, device)
    if_prog = AlgoProgram(
        root_kind="if_branch",
        if_node=IfBranch(
            guard=BoardGuard(quant=GUARD_EXISTS, z_c=z_kind1),
            then_items=[ProgramItem(kind="leaf", z=z_then)],
            else_items=[ProgramItem(kind="leaf", z=z_else)],
        ),
    )
    for want in (True, False):
        x, e, m = _force_graph_for_guard(rng, 2, GUARD_EXISTS, want)
        exp_y = apply_known_rule(r_then if want else r_else, x, e, m)
        out_y, tr, st = execute_algo_program(
            pm,
            torch.from_numpy(x).long().unsqueeze(0).to(device),
            torch.from_numpy(e).long().unsqueeze(0).to(device),
            torch.from_numpy(m).bool().unsqueeze(0).to(device),
            if_prog,
        )
        assert st == "OK" and tr[0]["kind"] == "if_branch"
        assert np.array_equal(out_y[0].cpu().numpy(), exp_y)

    # 3. WhileLoop extrapolation (6 iterations on N=8..10 chain)
    r_prop = 9 * 14 + 12  # in_edge=1 -> copy_in_tag
    z_prop = _extract_rule_vec(pm, rng, r_prop, device)
    x_c, e_c, m_c, y_c, _, _, _ = _build_chain_loop_board(rng, family=1, param=1, target_iters=6, board_n=10)
    wl_prog = AlgoProgram(
        root_kind="while_loop",
        while_node=WhileLoop(
            guard=BoardGuard(quant=GUARD_NOT_FIXED_POINT),
            body_items=[ProgramItem(kind="leaf", z=z_prop)],
            max_iter=10,
            stop_on_fixed_point=True,
        ),
    )
    out_w, tr_w, st_w = execute_algo_program(
        pm,
        torch.from_numpy(x_c).long().unsqueeze(0).to(device),
        torch.from_numpy(e_c).long().unsqueeze(0).to(device),
        torch.from_numpy(m_c).bool().unsqueeze(0).to(device),
        wl_prog,
    )
    assert st_w == "OK" and tr_w[0]["iters"][0] == 6
    assert np.array_equal(out_w[0].cpu().numpy(), y_c)

    # 4. MAX_ITER_HALT when capped at max_iter=2 on a 6-step chain
    _, _, st_cap = execute_algo_program(
        pm,
        torch.from_numpy(x_c).long().unsqueeze(0).to(device),
        torch.from_numpy(e_c).long().unsqueeze(0).to(device),
        torch.from_numpy(m_c).bool().unsqueeze(0).to(device),
        wl_prog,
        max_iter=2,
    )
    assert st_cap == "MAX_ITER_HALT"

    # 5. CYCLE_HALT on periodic rule `all -> shift_kind:1`
    z_cyc = _extract_rule_vec(pm, rng, 0 * 14 + 10, device)
    g_cyc = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
    cyc_prog = AlgoProgram(
        root_kind="while_loop",
        while_node=WhileLoop(
            guard=BoardGuard(quant=GUARD_NOT_FIXED_POINT),
            body_items=[ProgramItem(kind="leaf", z=z_cyc)],
            max_iter=10,
            stop_on_fixed_point=True,
        ),
    )
    _, _, st_cyc = execute_algo_program(
        pm,
        torch.from_numpy(g_cyc.nodes).long().unsqueeze(0).to(device),
        torch.from_numpy(g_cyc.edges).long().unsqueeze(0).to(device),
        torch.from_numpy(g_cyc.node_mask).bool().unsqueeze(0).to(device),
        cyc_prog,
    )
    assert st_cyc == "CYCLE_HALT"

    # 6. DynamicChunkMemory stores, recalls, and guards algo chunks against cycles
    mem = DynamicChunkMemory(d_model=128)
    ok_w, sid_if = mem.register_chunk("分岐手順", [algo_program_to_item(if_prog)], verify_err=0.0)
    assert ok_w and sid_if == 0
    trace = mem.concretize_trace(sid_if)
    assert trace["children"][0]["kind"] == "algo" and trace["children"][0]["root_kind"] == "if_branch"

    # Calling stored algo chunk via chunk_ref
    x_t, e_t, m_t = _force_graph_for_guard(rng, 2, GUARD_EXISTS, True)
    out_mem, _, st_mem = execute_items_neural(
        pm,
        torch.from_numpy(x_t).long().unsqueeze(0).to(device),
        torch.from_numpy(e_t).long().unsqueeze(0).to(device),
        torch.from_numpy(m_t).bool().unsqueeze(0).to(device),
        [ProgramItem(kind="chunk_ref", ref_slot_id=sid_if)],
        chunk_mem=mem,
    )
    assert st_mem == "OK"
    assert np.array_equal(out_mem[0].cpu().numpy(), apply_known_rule(r_then, x_t, e_t, m_t))

    # Cycle inside algo chunk overwrite is rejected
    self_ref_prog = AlgoProgram(
        root_kind="if_branch",
        if_node=IfBranch(
            guard=BoardGuard(quant=GUARD_EXISTS, z_c=z_kind1),
            then_items=[ProgramItem(kind="chunk_ref", ref_slot_id=sid_if)],
            else_items=[ProgramItem(kind="leaf", z=z_else)],
        ),
    )
    ok_cyc, _ = mem.register_chunk("分岐手順", [algo_program_to_item(self_ref_prog)], verify_err=0.0)
    assert not ok_cyc
