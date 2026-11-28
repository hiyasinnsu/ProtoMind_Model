"""Phase 7 (Task 7-2): Structured Control-Flow AST (`IfBranch`, `WhileLoop`, `AlgoProgram`) & Neural Executor.

Executes structured control flow over frozen `ProtoMindV2` world predictor + Phase 5/6
decoupled condition & action evaluators (`eval_tree_cond_expr_mask`, `eval_action_probs`,
`blend_mask_and_action`) with zero `rule_id` access, explicit cycle detection (`CYCLE_HALT`),
max-iteration halt (`MAX_ITER_HALT`), and `DynamicChunkMemory` integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from env_graph.algo_world import (
    GUARD_COUNT_GE2,
    GUARD_EXISTS,
    GUARD_FORALL,
    GUARD_NOT_EXISTS,
    GUARD_NOT_FIXED_POINT,
)
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.abstraction_library import _cond_mean_zc, _cond_only_clone, eval_tree_cond_expr_mask
from models.chunk_memory import (
    DynamicChunkMemory,
    ProgramItem,
    _clone_cond_expr,
    _expr_summary_vec,
)
from models.compound_cond import (
    blend_mask_and_action,
    encode_phi_q,
    eval_action_probs,
    eval_literal_soft,
)
from models.graph_common import predict_graph_from_logits
from models.protomind_v2 import ProtoMindV2


@dataclass
class BoardGuard:
    """Board-level quantifier guard over a node condition `cond_expr` or atomic `z_c`."""

    quant: int
    cond_expr: dict | None = None
    z_c: torch.Tensor | None = None
    neg: int = 0
    rel_mode: int = 0


@dataclass
class IfBranch:
    """Conditional execution node: `if guard(board): then_items else: else_items`."""

    guard: BoardGuard
    then_items: list[ProgramItem]
    else_items: list[ProgramItem]


@dataclass
class WhileLoop:
    """Iterative loop node with cycle detection and max-iteration safety."""

    guard: BoardGuard
    body_items: list[ProgramItem]
    max_iter: int = 10
    stop_on_fixed_point: bool = True


@dataclass
class AlgoProgram:
    """Root AST container for sequential or control-flow programs."""

    root_kind: Literal["seq", "if_branch", "while_loop"]
    items: list[ProgramItem] | None = None
    if_node: IfBranch | None = None
    while_node: WhileLoop | None = None


def _item_to_dict(it: ProgramItem) -> dict:
    d: dict = {"kind": it.kind}
    if it.z is not None:
        d["z"] = it.z.detach().clone()
    if it.ref_slot_id is not None:
        d["ref_slot_id"] = int(it.ref_slot_id)
    if it.cond_expr is not None:
        d["cond_expr"] = _clone_cond_expr(it.cond_expr)
    if it.algo_prog is not None:
        d["algo_prog"] = it.algo_prog
    return d


def _dict_to_item(d: dict) -> ProgramItem:
    return ProgramItem(
        kind=d["kind"],
        z=d.get("z").detach().clone() if isinstance(d.get("z"), torch.Tensor) else None,
        ref_slot_id=int(d["ref_slot_id"]) if d.get("ref_slot_id") is not None else None,
        cond_expr=_clone_cond_expr(d["cond_expr"]) if isinstance(d.get("cond_expr"), dict) else None,
        algo_prog=d.get("algo_prog"),
    )


def _guard_to_dict(g: BoardGuard) -> dict:
    out: dict = {"quant": int(g.quant), "neg": int(g.neg), "rel_mode": int(g.rel_mode)}
    if g.cond_expr is not None:
        out["cond_expr"] = _clone_cond_expr(g.cond_expr)
    if g.z_c is not None:
        out["z_c"] = g.z_c.detach().clone()
    return out


def _dict_to_guard(d: dict) -> BoardGuard:
    return BoardGuard(
        quant=int(d["quant"]),
        cond_expr=_clone_cond_expr(d["cond_expr"]) if isinstance(d.get("cond_expr"), dict) else None,
        z_c=d["z_c"].detach().clone() if isinstance(d.get("z_c"), torch.Tensor) else None,
        neg=int(d.get("neg", 0)),
        rel_mode=int(d.get("rel_mode", 0)),
    )


def serialize_algo_program(prog: AlgoProgram) -> dict:
    """Convert `AlgoProgram` to serializable dict suitable for `ProgramItem(kind='algo', algo_prog=...)`."""
    out: dict = {"root_kind": prog.root_kind}
    if prog.root_kind == "seq":
        out["items"] = [_item_to_dict(it) for it in (prog.items or [])]
    elif prog.root_kind == "if_branch":
        assert prog.if_node is not None
        out["guard"] = _guard_to_dict(prog.if_node.guard)
        out["then_items"] = [_item_to_dict(it) for it in prog.if_node.then_items]
        out["else_items"] = [_item_to_dict(it) for it in prog.if_node.else_items]
    elif prog.root_kind == "while_loop":
        assert prog.while_node is not None
        out["guard"] = _guard_to_dict(prog.while_node.guard)
        out["body_items"] = [_item_to_dict(it) for it in prog.while_node.body_items]
        out["max_iter"] = int(prog.while_node.max_iter)
        out["stop_on_fixed_point"] = bool(prog.while_node.stop_on_fixed_point)
    else:
        raise ValueError(f"Unknown root_kind={prog.root_kind}")
    return out


def deserialize_algo_program(d: dict) -> AlgoProgram:
    """Reconstruct `AlgoProgram` from dict created by `serialize_algo_program`."""
    rk = d["root_kind"]
    if rk == "seq":
        return AlgoProgram(root_kind="seq", items=[_dict_to_item(x) for x in d.get("items", [])])
    if rk == "if_branch":
        return AlgoProgram(
            root_kind="if_branch",
            if_node=IfBranch(
                guard=_dict_to_guard(d["guard"]),
                then_items=[_dict_to_item(x) for x in d.get("then_items", [])],
                else_items=[_dict_to_item(x) for x in d.get("else_items", [])],
            ),
        )
    if rk == "while_loop":
        return AlgoProgram(
            root_kind="while_loop",
            while_node=WhileLoop(
                guard=_dict_to_guard(d["guard"]),
                body_items=[_dict_to_item(x) for x in d.get("body_items", [])],
                max_iter=int(d.get("max_iter", 10)),
                stop_on_fixed_point=bool(d.get("stop_on_fixed_point", True)),
            ),
        )
    raise ValueError(f"Unknown root_kind={rk}")


def algo_program_to_item(prog: AlgoProgram) -> ProgramItem:
    """Wrap `AlgoProgram` as a `ProgramItem(kind='algo')` for `DynamicChunkMemory`."""
    d = serialize_algo_program(prog)
    return ProgramItem(kind="algo", algo_prog=d)


@torch.no_grad()
def eval_board_guard_neural(
    wp: nn.Module,
    x: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    guard: BoardGuard | dict,
    q_f: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate `BoardGuard` across batch `(B, N, 4)` -> `(guard_bool (B,), guard_prob (B,))`."""
    g = _dict_to_guard(guard) if isinstance(guard, dict) else guard
    B = x.shape[0]
    dev = x.device
    if g.quant == GUARD_NOT_FIXED_POINT:
        return torch.ones((B,), dtype=torch.bool, device=dev), torch.ones((B,), dtype=torch.float32, device=dev)

    if q_f is None:
        q_f = encode_phi_q(wp, x, edges, node_mask)
    if g.cond_expr is not None:
        m = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, g.cond_expr)
    elif g.z_c is not None:
        m = eval_literal_soft(
            wp,
            q_f,
            edges,
            node_mask,
            g.z_c.to(dev).unsqueeze(0).expand(B, -1),
            int(g.neg),
            int(g.rel_mode),
        )
    else:
        raise ValueError("BoardGuard requires `cond_expr` or `z_c` unless quant == GUARD_NOT_FIXED_POINT")

    mb = node_mask.bool()
    hit = (m > 0.5) & mb
    cnt = hit.sum(dim=-1)
    act = mb.sum(dim=-1)
    has_act = act > 0

    if g.quant == GUARD_EXISTS:
        prob = (m * mb.float()).amax(dim=-1)
        return (cnt >= 1) & has_act, prob
    if g.quant == GUARD_FORALL:
        m_masked = torch.where(mb, m, torch.ones_like(m))
        prob = m_masked.amin(dim=-1) * has_act.float()
        return ((hit | ~mb).all(dim=-1)) & has_act, prob
    if g.quant == GUARD_COUNT_GE2:
        top2 = torch.topk(m * mb.float(), k=min(2, m.shape[-1]), dim=-1).values
        prob = top2[..., -1] if top2.shape[-1] >= 2 else torch.zeros((B,), device=dev)
        return (cnt >= 2) & has_act, prob
    if g.quant == GUARD_NOT_EXISTS:
        prob = 1.0 - (m * mb.float()).amax(dim=-1)
        return (cnt == 0) & has_act, prob
    raise ValueError(f"Unknown BoardGuard quant={g.quant}")


@torch.no_grad()
def _exec_leaf_step(
    pm: ProtoMindV2,
    x: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    item: ProgramItem,
) -> torch.Tensor:
    """Execute one leaf `ProgramItem` (either 128D `z` or Phase 5/6 `cond_expr`) on `(B, N, 4)`."""
    wp = pm.world_predictor
    B = x.shape[0]
    dev = x.device
    if item.cond_expr is not None:
        q_f = encode_phi_q(wp, x, edges, node_mask)
        m_cond = eval_tree_cond_expr_mask(wp, q_f, edges, node_mask, item.cond_expr)
        if "z_a" in item.cond_expr:
            z_a = item.cond_expr["z_a"].to(dev).unsqueeze(0).expand(B, -1)
        elif item.z is not None:
            z_a = item.z[item.z.shape[-1] // 2 :].to(dev).unsqueeze(0).expand(B, -1)
        else:
            raise ValueError("Compound cond_expr leaf missing `z_a`")
        p_act = eval_action_probs(wp, x, edges, node_mask, z_a)
        lg = blend_mask_and_action(x, m_cond, p_act)
        return predict_graph_from_logits(lg, node_mask)

    assert item.z is not None
    zf = item.z.to(dev).unsqueeze(0).expand(B, -1)
    lg = wp(x, edges, node_mask, zf).view(B, x.shape[1], NUM_ATTRS, ATTR_CARD)
    return predict_graph_from_logits(lg, node_mask)


@torch.no_grad()
def execute_items_neural(
    pm: ProtoMindV2,
    x: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    items: list[ProgramItem],
    chunk_mem: DynamicChunkMemory | None = None,
    max_depth: int = 6,
    max_steps: int = 32,
    _depth: int = 0,
    _visiting: set[int] | None = None,
) -> tuple[torch.Tensor, list[dict], str]:
    """Execute an arbitrary list of `leaf`, `chunk_ref`, and `algo` `ProgramItem`s."""
    if _depth > max_depth:
        return x, [{"event": "depth_limit", "depth": _depth}], "MAX_ITER_HALT"
    cur = torch.where(node_mask.bool().unsqueeze(-1), x, 0).clone()
    trace: list[dict] = []
    visiting = set() if _visiting is None else set(_visiting)
    status = "OK"

    for it in items:
        if len(trace) >= max_steps:
            status = "MAX_ITER_HALT"
            break
        if it.kind == "leaf":
            cur = _exec_leaf_step(pm, cur, edges, node_mask, it)
            trace.append({"kind": "leaf"})
        elif it.kind == "chunk_ref":
            if chunk_mem is None or it.ref_slot_id is None:
                raise ValueError("chunk_ref execution requires `chunk_mem` and `ref_slot_id`")
            sid = int(it.ref_slot_id)
            if sid in visiting:
                return cur, trace + [{"kind": "cycle_chunk_ref", "slot_id": sid}], "CYCLE_HALT"
            if not (0 <= sid < len(chunk_mem.slots)):
                raise IndexError(f"Invalid ref_slot_id={sid}")
            visiting.add(sid)
            cur, sub_tr, sub_st = execute_items_neural(
                pm,
                cur,
                edges,
                node_mask,
                chunk_mem.slots[sid].program_items,
                chunk_mem=chunk_mem,
                max_depth=max_depth,
                max_steps=max_steps,
                _depth=_depth + 1,
                _visiting=visiting,
            )
            visiting.remove(sid)
            trace.append({"kind": "chunk_ref", "slot_id": sid, "name": chunk_mem.slots[sid].name, "children": sub_tr})
            if sub_st != "OK":
                status = sub_st
                break
        elif it.kind == "algo":
            assert it.algo_prog is not None
            prog = deserialize_algo_program(it.algo_prog)
            cur, sub_tr, sub_st = execute_algo_program(
                pm,
                cur,
                edges,
                node_mask,
                prog,
                chunk_mem=chunk_mem,
                max_depth=max_depth,
                _depth=_depth + 1,
            )
            trace.extend(sub_tr)
            if sub_st != "OK":
                status = sub_st
                break
        else:
            raise ValueError(f"Unknown ProgramItem kind={it.kind}")

    return cur, trace, status


@torch.no_grad()
def execute_algo_program(
    pm: ProtoMindV2,
    x: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    prog: AlgoProgram | dict,
    chunk_mem: DynamicChunkMemory | None = None,
    max_iter: int | None = None,
    max_depth: int = 6,
    _depth: int = 0,
) -> tuple[torch.Tensor, list[dict], str]:
    """Execute `AlgoProgram` (`seq`, `if_branch`, `while_loop`) on batched `(B, N, 4)` boards.

    Returns `(final_x, trace_list, overall_status)` where `overall_status` is one of
    `"OK"`, `"CYCLE_HALT"`, or `"MAX_ITER_HALT"`.
    """
    p = deserialize_algo_program(prog) if isinstance(prog, dict) else prog
    B = x.shape[0]
    m_b = node_mask.bool()
    cur = torch.where(m_b.unsqueeze(-1), x, 0).clone()

    if p.root_kind == "seq":
        return execute_items_neural(
            pm,
            cur,
            edges,
            m_b,
            p.items or [],
            chunk_mem=chunk_mem,
            max_depth=max_depth,
            _depth=_depth,
        )

    if p.root_kind == "if_branch":
        assert p.if_node is not None
        g_bool, g_prob = eval_board_guard_neural(pm.world_predictor, cur, edges, m_b, p.if_node.guard)
        out = cur.clone()
        traces: list[dict] = []
        status = "OK"
        # Batch True and False partitions separately for speed while keeping per-board routing exact
        idx_t = torch.nonzero(g_bool, as_tuple=False).reshape(-1)
        idx_f = torch.nonzero(~g_bool, as_tuple=False).reshape(-1)
        if len(idx_t) > 0 and p.if_node.then_items:
            y_t, tr_t, st_t = execute_items_neural(
                pm, cur[idx_t], edges[idx_t], m_b[idx_t], p.if_node.then_items, chunk_mem=chunk_mem, max_depth=max_depth, _depth=_depth + 1
            )
            out[idx_t] = y_t
            if st_t != "OK":
                status = st_t
            traces.append({"branch": "then", "count": int(len(idx_t)), "children": tr_t})
        if len(idx_f) > 0 and p.if_node.else_items:
            y_f, tr_f, st_f = execute_items_neural(
                pm, cur[idx_f], edges[idx_f], m_b[idx_f], p.if_node.else_items, chunk_mem=chunk_mem, max_depth=max_depth, _depth=_depth + 1
            )
            out[idx_f] = y_f
            if st_f != "OK" and status == "OK":
                status = st_f
            traces.append({"branch": "else", "count": int(len(idx_f)), "children": tr_f})
        return out, [
            {
                "kind": "if_branch",
                "guard_quant": int(p.if_node.guard.quant),
                "guard_probs": [round(float(v), 4) for v in g_prob.tolist()],
                "guard_bool": [bool(v) for v in g_bool.tolist()],
                "branches": traces,
            }
        ], status

    if p.root_kind == "while_loop":
        assert p.while_node is not None
        wn = p.while_node
        cap = int(max_iter if max_iter is not None else wn.max_iter)
        out = cur.clone()
        visited: list[set[bytes]] = [{out[b].detach().cpu().numpy().tobytes()} for b in range(B)]
        done = [False for _ in range(B)]
        b_status = ["OK" for _ in range(B)]
        b_iters = [0 for _ in range(B)]

        for _step in range(cap):
            active_idxs = [b for b in range(B) if not done[b]]
            if not active_idxs:
                break
            idx_t = torch.tensor(active_idxs, dtype=torch.long, device=out.device)
            if wn.guard.quant != GUARD_NOT_FIXED_POINT:
                g_b, _ = eval_board_guard_neural(pm.world_predictor, out[idx_t], edges[idx_t], m_b[idx_t], wn.guard)
                still = []
                for pos, b in enumerate(active_idxs):
                    if not bool(g_b[pos].item()):
                        done[b] = True
                        b_status[b] = "OK"
                    else:
                        still.append(b)
                if not still:
                    break
                idx_run = torch.tensor(still, dtype=torch.long, device=out.device)
            else:
                still = active_idxs
                idx_run = idx_t

            nxt, _, sub_st = execute_items_neural(
                pm,
                out[idx_run],
                edges[idx_run],
                m_b[idx_run],
                wn.body_items,
                chunk_mem=chunk_mem,
                max_depth=max_depth,
                _depth=_depth + 1,
            )
            if sub_st != "OK":
                for b in still:
                    done[b] = True
                    b_status[b] = sub_st
                break

            for pos, b in enumerate(still):
                cand = nxt[pos]
                if wn.stop_on_fixed_point and torch.equal(cand, out[b]):
                    done[b] = True
                    b_status[b] = "OK"
                    continue
                key = cand.detach().cpu().numpy().tobytes()
                if key in visited[b]:
                    done[b] = True
                    b_status[b] = "CYCLE_HALT"
                    b_iters[b] += 1
                    continue
                visited[b].add(key)
                out[b] = cand
                b_iters[b] += 1
                if wn.guard.quant != GUARD_NOT_FIXED_POINT:
                    gb_after, _ = eval_board_guard_neural(
                        pm.world_predictor, out[b : b + 1], edges[b : b + 1], m_b[b : b + 1], wn.guard
                    )
                    if not bool(gb_after[0].item()):
                        done[b] = True
                        b_status[b] = "OK"

        for b in range(B):
            if not done[b]:
                b_status[b] = "MAX_ITER_HALT"

        overall = "OK"
        if any(s == "CYCLE_HALT" for s in b_status):
            overall = "CYCLE_HALT"
        elif any(s == "MAX_ITER_HALT" for s in b_status):
            overall = "MAX_ITER_HALT"

        return out, [
            {
                "kind": "while_loop",
                "guard_quant": int(wn.guard.quant),
                "stop_on_fixed_point": bool(wn.stop_on_fixed_point),
                "iters": b_iters,
                "per_board_status": b_status,
            }
        ], overall

    raise ValueError(f"Unknown root_kind={p.root_kind}")
