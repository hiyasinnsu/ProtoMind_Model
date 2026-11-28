"""Phase 5 Milestone 5B (Task 5-6): End-to-end 4-turn integrated session evaluation & HTML trace.

Integrates across seeds 42, 43, 44 on both `test_id` and `test_comp_ood` (`N=200` sessions/seed):
- Frozen Phase 2 `ProtoMindV2` (`g15`)
- Milestone 5A `CompoundLogicReasoner` (`p5_cond_v2`, with behavioral medoids + `tau_contra`)
- Extended `DynamicChunkMemory` (`cond_expr` compound leaves, verified write gate, Level-2 `chunk_ref`, overwrite)
- Milestone 5B `CompoundSentenceToProgram` (`p5_lang_s{seed}`)

Outputs:
- `runs/p5_session_summary.json`
- `outputs/phase5_logic_trace.html` (minimal clean HTML report)
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.compound_language import PHASE5_EXTRA_CHARS, compound_vocab_dict, render_compound_clause
from env_graph.compound_logic import (
    AtomLit,
    CAT_AND,
    CAT_CONTRA,
    CAT_NAND,
    CAT_NOR,
    CAT_OR,
    CAT_REL_LOGIC,
    CAT_XOR,
    CompoundRuleSpec,
    OP_NAMES,
    REL_NAMES,
    apply_compound_rule,
)
from env_graph.concept_world import ATTR_CARD, ATTR_NAMES, NUM_ATTRS, sample_random_graph
from env_graph.language import rule_parts
from env_graph.rules import ALL_ACTIONS, ALL_CONDITIONS, ID_RULE_IDS
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import (
    CompoundLogicReasoner,
    blend_mask_and_action,
    encode_phi_q,
    eval_action_probs,
    eval_cond_expr_mask,
)
from models.compound_language import (
    CompoundSentenceToProgram,
    collate_memory_and_body,
    decode_compound_steps,
    execute_compound_program,
)
from models.graph_common import graph_ce_loss, graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from train import set_seed

GREEK_CHARS = [chr(0x03B1 + i) for i in range(24)]
SEEDS = (42, 43, 44)


def _rand_word(rng: np.random.Generator, pool: list[str], lo: int = 3, hi: int = 6) -> str:
    ln = int(rng.integers(lo, hi + 1))
    return "".join(pool[int(i)] for i in rng.integers(0, len(pool), ln))


def _load_reasoner(pm: ProtoMindV2, cond_ckpt: Path, dev: torch.device) -> tuple[CompoundLogicReasoner, float]:
    ck = torch.load(cond_ckpt, map_location=dev, weights_only=False)
    r = CompoundLogicReasoner(pm, n_slots=int(ck.get("n_slots", 8)), n_slot_layers=int(ck.get("n_slot_layers", 2))).to(dev)
    r.proposer.load_state_dict(ck["proposer_state"])
    r.load_procedural_memory(ck["proc_c_bank"], ck["proc_a_bank"])
    r.eval()
    return r, float(ck.get("tau_contra", 0.10))


def _load_lang(lang_ckpt: Path, dev: torch.device) -> tuple[CompoundSentenceToProgram, list[str], dict[str, int], int, torch.Tensor, torch.Tensor]:
    ck = torch.load(lang_ckpt, map_location=dev, weights_only=False)
    vocab = ck["vocab"]
    vocab_idx = compound_vocab_dict(vocab)
    max_len = int(ck.get("max_len", 512))
    enc = CompoundSentenceToProgram(
        vocab_size=len(vocab),
        d_model=int(ck.get("d_model", 128)),
        d_text=int(ck.get("d_text", 128)),
        n_bound_layers=int(ck.get("n_bound_layers", 2)),
        n_read_layers=int(ck.get("n_read_layers", 4)),
        n_heads=4,
        max_len=max_len,
        max_steps=int(ck.get("max_steps", 4)),
        rel_pos_max=int(ck.get("rel_pos_max", 16)),
    ).to(dev)
    enc.load_state_dict(ck["model_state"])
    enc.eval()
    return enc, vocab, vocab_idx, max_len, ck["c_bank"].to(dev), ck["a_bank"].to(dev)


@torch.no_grad()
def _solve_cond_batched(
    reasoner: CompoundLogicReasoner,
    ds: dict[str, torch.Tensor],
    indices: list[int],
    tau_contra: float,
    dev: torch.device,
    batch_size: int = 32,
) -> dict[str, torch.Tensor | list[dict]]:
    merged_t: dict[str, list[torch.Tensor]] = {}
    merged_exprs: list[dict] = []
    for s in range(0, len(indices), batch_size):
        b_idx = torch.tensor(indices[s : s + batch_size], dtype=torch.long)
        res = reasoner.solve(
            support_x=ds["support_x"][b_idx].to(dev),
            support_y=ds["support_y"][b_idx].to(dev),
            support_edges=ds["support_edges"][b_idx].to(dev),
            support_mask=ds["support_mask"][b_idx].to(dev),
            query_x=ds["query_x"][b_idx].to(dev),
            query_edges=ds["query_edges"][b_idx].to(dev),
            query_mask=ds["query_mask"][b_idx].to(dev),
            max_lits=2,
            tau_contra=tau_contra,
            use_proc_mem=True,
        )
        for k, v in res.items():
            if isinstance(v, torch.Tensor):
                merged_t.setdefault(k, []).append(v.cpu())
        merged_exprs.extend(res["best_exprs"])  # type: ignore[arg-type]
    out: dict[str, torch.Tensor | list[dict]] = {k: torch.cat(vs, dim=0) for k, vs in merged_t.items()}
    out["best_exprs"] = merged_exprs
    return out


def _ep_to_spec(ds: dict[str, torch.Tensor], ep_idx: int) -> CompoundRuleSpec:
    nl = int(ds["n_lits"][ep_idx].item())
    lits = tuple(
        AtomLit(int(ds["lit_c"][ep_idx, j].item()), int(ds["lit_neg"][ep_idx, j].item()), int(ds["lit_rel"][ep_idx, j].item()))
        for j in range(nl)
    )
    ops = tuple(int(ds["ops"][ep_idx, j].item()) for j in range(max(0, nl - 1)))
    return CompoundRuleSpec(lits=lits, ops=ops, a_idx=int(ds["a_idx"][ep_idx].item()))


def _describe_spec(spec: CompoundRuleSpec) -> str:
    l_strs = []
    for lt in spec.lits:
        cf, cp = ALL_CONDITIONS[lt.c_idx]
        c_s = f"{cf}({cp})" if cp is not None else cf
        if lt.rel_mode > 0:
            c_s = f"{REL_NAMES[lt.rel_mode]}({c_s})"
        if lt.neg:
            c_s = f"NOT({c_s})"
        l_strs.append(c_s)
    af, ap = ALL_ACTIONS[spec.a_idx]
    a_s = f"{af}({ap})" if ap is not None else af
    if len(l_strs) == 1:
        return f"IF {l_strs[0]} -> {a_s}"
    return f"IF ({l_strs[0]} {OP_NAMES[spec.ops[0]].upper()} {l_strs[1]}) -> {a_s}"


def _sample_seq_query(
    rng: np.random.Generator,
    specs: list[CompoundRuleSpec],
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    best: tuple | None = None
    for _ in range(35):
        g = sample_random_graph(rng)
        cur = g.nodes.copy()
        mids: list[np.ndarray] = []
        for sp in specs:
            cur = apply_compound_rule(sp, cur, g.edges, g.node_mask)
            mids.append(cur.copy())
        if not np.array_equal(cur, g.nodes):
            best = (g, cur, mids)
            break
    if best is None:
        g = sample_random_graph(rng)
        cur = g.nodes.copy()
        mids = []
        for sp in specs:
            cur = apply_compound_rule(sp, cur, g.edges, g.node_mask)
            mids.append(cur.copy())
        best = (g, cur, mids)
    g, y, mids = best
    return (
        torch.from_numpy(g.nodes).to(dev),
        torch.from_numpy(g.edges).to(dev),
        torch.from_numpy(g.node_mask).to(dev),
        torch.from_numpy(y).to(dev),
        mids,
    )


def _sample_seq_supports(
    rng: np.random.Generator,
    specs: list[CompoundRuleSpec],
    dev: torch.device,
    k_pairs: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, es, ms = [], [], [], []
    for _ in range(k_pairs):
        qx, qe, qm, qy, _ = _sample_seq_query(rng, specs, dev)
        xs.append(qx)
        ys.append(qy)
        es.append(qe)
        ms.append(qm)
    return torch.stack(xs), torch.stack(ys), torch.stack(es), torch.stack(ms)


@torch.no_grad()
def _verify_compound_items_err(
    pm: ProtoMindV2,
    items: list[ProgramItem],
    mem: DynamicChunkMemory,
    sx: torch.Tensor,
    sy: torch.Tensor,
    se: torch.Tensor,
    sm: torch.Tensor,
) -> float:
    wp = pm.world_predictor
    leaves: list[ProgramItem] = []
    for it in items:
        if it.kind == "chunk_ref":
            assert it.ref_slot_id is not None
            leaves.extend(mem.concretize_items(it.ref_slot_id))
        else:
            leaves.append(it)
    if not leaves:
        return 1e6
    cur = sx.clone()
    prev = cur
    last_lg: torch.Tensor | None = None
    for it in leaves:
        prev = cur
        if it.cond_expr is not None:
            za = it.cond_expr["z_a"].to(cur.device).unsqueeze(0).expand(cur.shape[0], -1)
            qf = encode_phi_q(wp, cur, se, sm.bool())
            cm = eval_cond_expr_mask(wp, qf, se, sm.bool(), it.cond_expr)
            pa = eval_action_probs(wp, cur, se, sm.bool(), za)
            last_lg = blend_mask_and_action(cur, cm, pa)
        elif it.z is not None:
            zf = it.z.to(cur.device).unsqueeze(0).expand(cur.shape[0], -1)
            last_lg = wp(cur, se, sm.bool(), zf).view(cur.shape[0], cur.shape[1], NUM_ATTRS, ATTR_CARD)
        else:
            return 1e6
        cur = last_lg.argmax(dim=-1)
    assert last_lg is not None
    return float(graph_ce_loss(last_lg, sy, prev, sm.bool(), change_weight=3.0).item())


def _build_distractors(rng: np.random.Generator, used: set[str], n_tot: int = 10) -> list[str]:
    out: list[str] = []
    while len(out) < n_tot:
        if rng.random() < 0.6:
            c = _rand_word(rng, GREEK_CHARS, 3, 6)
        else:
            r_d = int(ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))])
            p = rule_parts(r_d, 0, 0)[int(rng.integers(0, 2))]
            c = p[: min(5, len(p))]
        if c and c not in used:
            used.add(c)
            out.append(c)
    return out


@torch.no_grad()
def _parse_single(
    enc: CompoundSentenceToProgram,
    mem: DynamicChunkMemory,
    body: str,
    vocab_idx: dict[str, int],
    max_len: int,
    dev: torch.device,
) -> tuple[list[ProgramItem], int]:
    ids, codes, segs, grps, schs, mv, n_tr = collate_memory_and_body(
        [(mem.slot_names(), body)], vocab_idx, max_len, dev, dynamic_pad=True
    )
    out = enc(ids, codes, segs, grps, schs, mv)
    items = decode_compound_steps(out, ep_idx=0, chunk_mem=mem)
    return items, n_tr


def _board_rows(nodes: np.ndarray, mask: np.ndarray) -> list[list[int]]:
    return [nodes[i].tolist() for i in range(nodes.shape[0]) if bool(mask[i])]


@torch.no_grad()
def run_split_sessions(
    seed: int,
    split_name: str,
    pm: ProtoMindV2,
    reasoner: CompoundLogicReasoner,
    enc: CompoundSentenceToProgram,
    vocab_idx: dict[str, int],
    max_len: int,
    tau_contra: float,
    ds_split: dict[str, torch.Tensor],
    ds_contra: dict[str, torch.Tensor],
    n_sessions: int = 200,
    capture_traces: int = 0,
) -> tuple[dict[str, float], int, list[dict]]:
    dev = next(pm.parameters()).device
    rng = np.random.default_rng((750000 if split_name == "test_id" else 850000) + seed * 19)

    cmp_all = ((ds_split["is_contra"] == 0) & (ds_split["n_lits"] == 2)).nonzero(as_tuple=True)[0].tolist()
    all_solv = (ds_split["is_contra"] == 0).nonzero(as_tuple=True)[0].tolist()
    contra_all = (ds_contra["is_contra"] == 1).nonzero(as_tuple=True)[0].tolist()

    perm1 = rng.permutation(len(cmp_all)).tolist()
    perm2 = [(i + 97) % len(cmp_all) for i in perm1]
    perm4 = [(i + 193) % len(cmp_all) for i in perm1]
    idx_t1 = [cmp_all[i] for i in perm1[:n_sessions]]
    idx_n2 = [cmp_all[i] for i in perm2[:n_sessions]]
    idx_t4 = [cmp_all[i] for i in perm4[:n_sessions]]
    idx_po = [contra_all[i % len(contra_all)] for i in range(n_sessions)]

    c_t1 = _solve_cond_batched(reasoner, ds_split, idx_t1, tau_contra, dev)
    c_n2 = _solve_cond_batched(reasoner, ds_split, idx_n2, tau_contra, dev)
    c_t4 = _solve_cond_batched(reasoner, ds_split, idx_t4, tau_contra, dev)
    c_po = _solve_cond_batched(reasoner, ds_contra, idx_po, tau_contra, dev)

    dummy_expr = {
        "z_a": torch.zeros((64,)),
        "lits": [{"z_c": torch.zeros((64,)), "neg": 0, "rel_mode": 0}],
        "ops": [],
    }
    n_trunc = 0
    traces_out: list[dict] = []

    m: dict[str, list[float]] = {
        "turn1_cond_accepted": [],
        "turn1_cond_query_exact": [],
        "turn1_poison_reject": [],
        "turn2_greek_reuse_e2e": [],
        "turn2_greek_reuse_cond": [],
        "turn2_swap_both_e2e": [],
        "turn2_swap_both_cond": [],
        "turn2_no_body": [],
        "turn3_l2_accepted": [],
        "turn3_level2_3step_e2e": [],
        "turn3_level2_3step_cond": [],
        "turn4_overwrite_v2": [],
        "turn4_redef_override_e2e": [],
        "turn4_redef_override_cond": [],
        "turn4_l2_dynamic_prop_cond": [],
    }

    for i in range(n_sessions):
        ep1_idx = idx_t1[i]
        sp1 = _ep_to_spec(ds_split, ep1_idx)
        mem = DynamicChunkMemory(d_model=pm.d_model)
        n1 = _rand_word(rng, GREEK_CHARS, 3, 6)
        n2 = _rand_word(rng, GREEK_CHARS, 4, 6)
        while n2 == n1:
            n2 = _rand_word(rng, GREEK_CHARS, 4, 6)
        n_l2 = _rand_word(rng, GREEK_CHARS, 3, 6)
        while n_l2 in (n1, n2):
            n_l2 = _rand_word(rng, GREEK_CHARS, 3, 6)
        poison_name = _rand_word(rng, GREEK_CHARS, 3, 6)
        while poison_name in (n1, n2, n_l2):
            poison_name = _rand_word(rng, GREEK_CHARS, 3, 6)

        distractors = _build_distractors(rng, {n1, n2, n_l2, poison_name}, n_tot=10)
        k_bef = int(rng.integers(0, len(distractors) + 1))
        for dn in distractors[:k_bef]:
            mem.register_chunk(dn, [ProgramItem("leaf", cond_expr=dummy_expr)], verify_err=0.0)
        ok_t1, sid_n1 = mem.register_from_cond_result(n1, c_t1, ep_idx=i, tau_write=tau_contra)
        for dn in distractors[k_bef:]:
            mem.register_chunk(dn, [ProgramItem("leaf", cond_expr=dummy_expr)], verify_err=0.0)

        m["turn1_cond_accepted"].append(float(ok_t1))
        if ok_t1 and sid_n1 is not None:
            qx1 = ds_split["query_x"][ep1_idx].to(dev)
            qe1 = ds_split["query_edges"][ep1_idx].to(dev)
            qm1 = ds_split["query_mask"][ep1_idx].to(dev)
            qy1 = ds_split["query_y"][ep1_idx].to(dev)
            pred1, _, _ = execute_compound_program(pm, [ProgramItem("chunk_ref", ref_slot_id=sid_n1)], mem, qx1, qe1, qm1)
            q1_ok = float(graph_exact_accuracy(pred1.unsqueeze(0), qy1.unsqueeze(0), qm1.unsqueeze(0))[0].item())
        else:
            q1_ok = 0.0
        m["turn1_cond_query_exact"].append(q1_ok)

        po_ok, _ = mem.register_from_cond_result(poison_name, c_po, ep_idx=i, tau_write=tau_contra)
        poison_rejected = (not po_ok) and (poison_name not in mem.slot_names())
        m["turn1_poison_reject"].append(float(poison_rejected))

        # --- Turn 2: Zero-definition Greek reuse + 2nd compound Japanese rule + no_body + swap_both ---
        ep3_idx = all_solv[int(rng.integers(0, len(all_solv)))]
        sp3 = _ep_to_spec(ds_split, ep3_idx)
        # Canonicalize (neg1=1, neg2=0) on OP_AND to match CompoundLanguage renderer
        if len(sp3.lits) == 2 and sp3.ops[0] == 1 and sp3.lits[0].neg == 1 and sp3.lits[1].neg == 0:
            sp3 = CompoundRuleSpec((sp3.lits[1], sp3.lits[0]), sp3.ops, sp3.a_idx)
        sp3_txt = render_compound_clause(sp3, split="train", rng=rng, with_period=False)

        front = rng.random() < 0.7
        if front:
            body_t2 = f"{n1}をしてから、{sp3_txt}。"
            seq_t2 = [sp1, sp3]
        else:
            body_t2 = f"{sp3_txt}。次に{n1}を実行する。"
            seq_t2 = [sp3, sp1]
        items_t2, nt = _parse_single(enc, mem, body_t2, vocab_idx, max_len, dev)
        n_trunc += nt
        qx2, qe2, qm2, qy2, _ = _sample_seq_query(rng, seq_t2, dev)
        pred2, _, _ = execute_compound_program(pm, items_t2, mem, qx2, qe2, qm2)
        t2_ok = float(graph_exact_accuracy(pred2.unsqueeze(0), qy2.unsqueeze(0), qm2.unsqueeze(0))[0].item()) if ok_t1 else 0.0
        m["turn2_greek_reuse_e2e"].append(t2_ok)
        if q1_ok > 0.5:
            m["turn2_greek_reuse_cond"].append(t2_ok)

        items_nb, nt = _parse_single(enc, mem, "", vocab_idx, max_len, dev)
        n_trunc += nt
        pred_nb, _, _ = execute_compound_program(pm, items_nb, mem, qx2, qe2, qm2)
        nb_ok = float(graph_exact_accuracy(pred_nb.unsqueeze(0), qy2.unsqueeze(0), qm2.unsqueeze(0))[0].item())
        m["turn2_no_body"].append(nb_ok)

        ep_n2_idx = idx_n2[i]
        ok_n2, sid_n2 = mem.register_from_cond_result(n2, c_n2, ep_idx=i, tau_write=tau_contra)
        if ok_n2 and sid_n2 is not None:
            qxn2 = ds_split["query_x"][ep_n2_idx].to(dev)
            qen2 = ds_split["query_edges"][ep_n2_idx].to(dev)
            qmn2 = ds_split["query_mask"][ep_n2_idx].to(dev)
            qyn2 = ds_split["query_y"][ep_n2_idx].to(dev)
            pr_n2, _, _ = execute_compound_program(pm, [ProgramItem("chunk_ref", ref_slot_id=sid_n2)], mem, qxn2, qen2, qmn2)
            q2_ok = float(graph_exact_accuracy(pr_n2.unsqueeze(0), qyn2.unsqueeze(0), qmn2.unsqueeze(0))[0].item())
        else:
            q2_ok = 0.0

        if ok_t1 and ok_n2:
            it_s1, nt1 = _parse_single(enc, mem, f"{n1}を実行する。", vocab_idx, max_len, dev)
            it_s2, nt2 = _parse_single(enc, mem, f"{n2}を行う。", vocab_idx, max_len, dev)
            n_trunc += nt1 + nt2
            p_s1, _, _ = execute_compound_program(pm, it_s1, mem, qx1, qe1, qm1)
            p_s2, _, _ = execute_compound_program(pm, it_s2, mem, qxn2, qen2, qmn2)
            sb_ok = float(
                graph_exact_accuracy(p_s1.unsqueeze(0), qy1.unsqueeze(0), qm1.unsqueeze(0))[0].item() > 0.5
                and graph_exact_accuracy(p_s2.unsqueeze(0), qyn2.unsqueeze(0), qmn2.unsqueeze(0))[0].item() > 0.5
            )
        else:
            sb_ok = 0.0
        m["turn2_swap_both_e2e"].append(sb_ok)
        if q1_ok > 0.5 and q2_ok > 0.5:
            m["turn2_swap_both_cond"].append(sb_ok)

        # --- Turn 3: Level-2 compound chunk n_l2 = [n1, sp3] taught via language -> invoke n_l2 + sp4 (3 steps) ---
        l2_def_body = f"{n1}をしてから、{sp3_txt}。"
        l2_items, nt = _parse_single(enc, mem, l2_def_body, vocab_idx, max_len, dev)
        n_trunc += nt
        sx3, sy3, se3, sm3 = _sample_seq_supports(rng, [sp1, sp3], dev, k_pairs=3)
        ver_err_l2 = _verify_compound_items_err(pm, l2_items, mem, sx3, sy3, se3, sm3) if l2_items else 1e6
        ok_l2, _sid_l2 = mem.register_chunk(n_l2, l2_items, verify_err=ver_err_l2, tau_write=0.25)
        m["turn3_l2_accepted"].append(float(ok_l2))

        ep4r_idx = all_solv[int(rng.integers(0, len(all_solv)))]
        sp4 = _ep_to_spec(ds_split, ep4r_idx)
        if len(sp4.lits) == 2 and sp4.ops[0] == 1 and sp4.lits[0].neg == 1 and sp4.lits[1].neg == 0:
            sp4 = CompoundRuleSpec((sp4.lits[1], sp4.lits[0]), sp4.ops, sp4.a_idx)
        sp4_txt = render_compound_clause(sp4, split="train", rng=rng, with_period=False)
        l2_invoke_body = f"{n_l2}をしてから、{sp4_txt}。"
        items_t3, nt = _parse_single(enc, mem, l2_invoke_body, vocab_idx, max_len, dev)
        n_trunc += nt
        qx3, qe3, qm3, qy3, mids3 = _sample_seq_query(rng, [sp1, sp3, sp4], dev)
        if ok_l2:
            pred3, _, l2_trace = execute_compound_program(pm, items_t3, mem, qx3, qe3, qm3)
            t3_ok = float(graph_exact_accuracy(pred3.unsqueeze(0), qy3.unsqueeze(0), qm3.unsqueeze(0))[0].item())
        else:
            pred3, l2_trace, t3_ok = qx3, [], 0.0
        m["turn3_level2_3step_e2e"].append(t3_ok)
        if q1_ok > 0.5 and ok_l2:
            m["turn3_level2_3step_cond"].append(t3_ok)

        # --- Turn 4: Overwrite n1 with live new compound episode -> redef_override & dynamic n_l2 prop ---
        ep4_idx = idx_t4[i]
        sp_new = _ep_to_spec(ds_split, ep4_idx)
        ok_t4, sid_n1_new = mem.register_from_cond_result(n1, c_t4, ep_idx=i, tau_write=tau_contra)
        ver_now = mem.slots[sid_n1_new].version if (ok_t4 and sid_n1_new is not None) else (mem.slots[sid_n1].version if sid_n1 is not None else 0)
        m["turn4_overwrite_v2"].append(float(ok_t1 and ok_t4 and ver_now == 2))

        qx4 = ds_split["query_x"][ep4_idx].to(dev)
        qe4 = ds_split["query_edges"][ep4_idx].to(dev)
        qm4 = ds_split["query_mask"][ep4_idx].to(dev)
        qy4 = ds_split["query_y"][ep4_idx].to(dev)
        if ok_t4 and sid_n1_new is not None:
            pr4_c, _, _ = execute_compound_program(pm, [ProgramItem("chunk_ref", ref_slot_id=sid_n1_new)], mem, qx4, qe4, qm4)
            q4_c_ok = float(graph_exact_accuracy(pr4_c.unsqueeze(0), qy4.unsqueeze(0), qm4.unsqueeze(0))[0].item())
        else:
            q4_c_ok = 0.0

        it_t4, nt = _parse_single(enc, mem, f"{n1}を実行する。", vocab_idx, max_len, dev)
        n_trunc += nt
        pred4, _, _ = execute_compound_program(pm, it_t4, mem, qx4, qe4, qm4)
        t4_ok = float(graph_exact_accuracy(pred4.unsqueeze(0), qy4.unsqueeze(0), qm4.unsqueeze(0))[0].item()) if ok_t4 else 0.0
        m["turn4_redef_override_e2e"].append(t4_ok)
        if q4_c_ok > 0.5:
            m["turn4_redef_override_cond"].append(t4_ok)

        it_l2_after, nt = _parse_single(enc, mem, f"{n_l2}を行う。", vocab_idx, max_len, dev)
        n_trunc += nt
        qx4p, qe4p, qm4p, qy4p, _ = _sample_seq_query(rng, [sp_new, sp3], dev)
        if ok_l2 and ok_t4:
            pred4p, _, l2_after_trace = execute_compound_program(pm, it_l2_after, mem, qx4p, qe4p, qm4p)
            t4p_ok = float(graph_exact_accuracy(pred4p.unsqueeze(0), qy4p.unsqueeze(0), qm4p.unsqueeze(0))[0].item())
        else:
            l2_after_trace, t4p_ok = [], 0.0
        if q4_c_ok > 0.5 and ok_l2:
            m["turn4_l2_dynamic_prop_cond"].append(t4p_ok)

        if len(traces_out) < capture_traces and ok_t1 and ok_l2 and ok_t4 and t2_ok > 0.5 and t3_ok > 0.5 and t4_ok > 0.5 and poison_rejected:
            traces_out.append({
                "session_idx": i,
                "split": split_name,
                "n1": n1,
                "n_l2": n_l2,
                "poison_name": poison_name,
                "poison_err": round(float(c_po["best_err"][i].item()), 4),
                "poison_rejected": poison_rejected,
                "sp1_desc": _describe_spec(sp1),
                "turn2_body": body_t2,
                "turn2_exact": bool(t2_ok > 0.5),
                "turn3_def_body": l2_def_body,
                "turn3_invoke_body": l2_invoke_body,
                "turn3_concretize_trace": l2_trace,
                "turn3_exact": bool(t3_ok > 0.5),
                "turn3_before": _board_rows(qx3.cpu().numpy(), qm3.cpu().numpy()),
                "turn3_after": _board_rows(pred3.cpu().numpy(), qm3.cpu().numpy()),
                "turn3_gt": _board_rows(qy3.cpu().numpy(), qm3.cpu().numpy()),
                "sp_new_desc": _describe_spec(sp_new),
                "turn4_n1_version": ver_now,
                "turn4_l2_after_trace": l2_after_trace,
                "turn4_exact": bool(t4_ok > 0.5),
                "turn4_l2_prop_exact": bool(t4p_ok > 0.5),
            })

    summary = {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in m.items()}
    return summary, n_trunc, traces_out


def _render_board_table(rows: list[list[int]], title: str) -> str:
    hdr = "<tr><th>node</th>" + "".join(f"<th>{html.escape(ATTR_NAMES[a])}</th>" for a in range(NUM_ATTRS)) + "</tr>"
    body = "".join("<tr><td>" + str(idx) + "</td>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for idx, r in enumerate(rows))
    return f"<div class='tbl-box'><div class='tbl-cap'>{html.escape(title)}</div><table>{hdr}{body}</table></div>"


def _write_html_report(summary: dict, traces: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregate"]
    rows_html = []
    for k in agg["test_id"]:
        id_m, id_s = agg["test_id"][k]["mean"], agg["test_id"][k]["std"]
        co_m, co_s = agg["test_comp_ood"][k]["mean"], agg["test_comp_ood"][k]["std"]
        rows_html.append(f"<tr><td><code>{html.escape(k)}</code></td><td>{id_m:.4f} &plusmn; {id_s:.4f}</td><td>{co_m:.4f} &plusmn; {co_s:.4f}</td></tr>")

    blocks = []
    for t in traces:
        t3_json = html.escape(json.dumps(t["turn3_concretize_trace"], ensure_ascii=False, indent=2))
        t4_json = html.escape(json.dumps(t["turn4_l2_after_trace"], ensure_ascii=False, indent=2))
        boards = (
            "<div class='board-row'>"
            + _render_board_table(t["turn3_before"], "Turn 3 Before")
            + _render_board_table(t["turn3_after"], "Turn 3 Pred")
            + _render_board_table(t["turn3_gt"], "Turn 3 GT")
            + "</div>"
        )
        blocks.append(
            f"""<section class='card'>
<h3>Session #{t['session_idx']} ({html.escape(t['split'])})</h3>
<ul>
  <li><b>Turn 1</b>: Induced <code>{html.escape(t['n1'])}</code> for <code>{html.escape(t['sp1_desc'])}</code>.</li>
  <li><b>Poison Rejection</b>: Candidate <code>{html.escape(t['poison_name'])}</code> (err={t['poison_err']}) rejected = <b>{t['poison_rejected']}</b>.</li>
  <li><b>Turn 2</b>: <code>{html.escape(t['turn2_body'])}</code> &rarr; exact = <b>{t['turn2_exact']}</b>.</li>
  <li><b>Turn 3 (Level-2)</b>: <code>{html.escape(t['n_l2'])}</code> = <code>{html.escape(t['turn3_def_body'])}</code>; invoked <code>{html.escape(t['turn3_invoke_body'])}</code> &rarr; exact = <b>{t['turn3_exact']}</b>.</li>
  <li><b>Turn 4 (Belief Update)</b>: Overwrote <code>{html.escape(t['n1'])}</code> (v={t['turn4_n1_version']}) to <code>{html.escape(t['sp_new_desc'])}</code>; re-invoke = <b>{t['turn4_exact']}</b>; dynamic propagation = <b>{t['turn4_l2_prop_exact']}</b>.</li>
</ul>
{boards}
<details><summary>Turn 3 &amp; Turn 4 Trace (JSON)</summary><pre>{t3_json}</pre><pre>{t4_json}</pre></details>
</section>"""
        )

    doc = f"""<!doctype html>
<html lang="ja">
<head><meta charset="utf-8"><title>PROTO_MIND Phase 5 Session Trace</title>
<style>
  body {{ font-family: sans-serif; margin: 24px; background: #fff; color: #111; line-height: 1.5; }}
  table {{ border-collapse: collapse; margin: 8px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #bbb; padding: 4px 8px; text-align: left; }}
  th {{ background: #f3f3f3; }}
  pre {{ background: #f7f7f7; border: 1px solid #ddd; padding: 8px; overflow-x: auto; font-size: 12px; }}
  .card {{ border: 1px solid #ccc; padding: 12px 16px; margin: 14px 0; }}
  .board-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0; }}
  .tbl-box {{ min-width: 170px; }}
  .tbl-cap {{ font-weight: bold; font-size: 12px; }}
</style></head>
<body>
<h1>PROTO_MIND Phase 5 Compound Logic 4-Turn Session Report</h1>
<p>Seeds: {list(SEEDS)} | Truncation count: {summary['truncation_count']} | Peak VRAM: {summary['peak_vram_gb']} GB</p>
<table><tr><th>Metric</th><th>test_id (mean &plusmn; SD)</th><th>test_comp_ood (mean &plusmn; SD)</th></tr>{''.join(rows_html)}</table>
<h2>Representative 4-Turn Transcripts (Seed 42)</h2>
{''.join(blocks)}
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_id = torch.load("data_graph/phase5/test_id.pt", weights_only=True)
    ds_co = torch.load("data_graph/phase5/test_comp_ood.pt", weights_only=True)

    per_seed: dict[str, dict] = {}
    all_traces: list[dict] = []
    total_trunc = 0
    peak_vram = 0.0

    for seed in SEEDS:
        set_seed(seed)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        pm_pl = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location=dev, weights_only=False)
        pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
        pm.load_state_dict(pm_pl["model_state"])
        pm.eval()

        reasoner, tau_contra = _load_reasoner(pm, Path(f"runs/p5_cond_v2_s{seed}/best.pt"), dev)
        enc, _vocab, vocab_idx, max_len, _, _ = _load_lang(Path(f"runs/p5_lang_s{seed}/best.pt"), dev)

        cap = 3 if seed == 42 else 0
        id_m, nt1, tr_id = run_split_sessions(
            seed, "test_id", pm, reasoner, enc, vocab_idx, max_len, tau_contra, ds_id, ds_id,
            n_sessions=200, capture_traces=2 if cap else 0,
        )
        co_m, nt2, tr_co = run_split_sessions(
            seed, "test_comp_ood", pm, reasoner, enc, vocab_idx, max_len, tau_contra, ds_co, ds_id,
            n_sessions=200, capture_traces=1 if cap else 0,
        )
        total_trunc += nt1 + nt2
        if dev.type == "cuda":
            peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / 1024**3, 3))
        if seed == 42:
            all_traces.extend(tr_id[:2] + tr_co[:1])

        per_seed[str(seed)] = {"tau_contra": tau_contra, "test_id": id_m, "test_comp_ood": co_m}
        print(json.dumps({"seed": seed, **per_seed[str(seed)]}, ensure_ascii=False), flush=True)

    agg: dict[str, dict] = {}
    for split in ("test_id", "test_comp_ood"):
        agg[split] = {}
        for k in per_seed[str(SEEDS[0])][split]:
            vals = [per_seed[str(s)][split][k] for s in SEEDS]
            agg[split][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=0)), 4)}

    summary = {
        "seeds": list(SEEDS),
        "n_sessions_per_seed": 200,
        "truncation_count": total_trunc,
        "peak_vram_gb": peak_vram,
        "sec": round(time.time() - t0, 1),
        "per_seed": per_seed,
        "aggregate": agg,
    }
    Path("runs/p5_session_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_html_report(summary, all_traces, Path("outputs/phase5_logic_trace.html"))
    print(json.dumps({"aggregate": agg, "truncation_count": total_trunc, "peak_vram_gb": peak_vram}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
