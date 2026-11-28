"""Phase 4 Milestone 4B (Task 4-7): End-to-end 4-turn integrated session evaluation & HTML trace.

Integrates across seeds 42, 43, 44 on both `test_id` and `test_comp_ood` (`N=200` sessions/seed):
- Frozen Phase 2 `ProtoMindV2` (`g15`)
- Milestone 4A `MultiStepWorkingMemory` (`p4_wm_v4`, with procedural memory + `tau_contra`)
- `DynamicChunkMemory` (verified write gate, dynamic `chunk_ref` concretization, belief-update overwrite)
- Milestone 4B `SequentialSentenceToProgram` (`p4_lang_v7`)

Outputs:
- `runs/p4_session_summary.json` (per-seed and 3-seed mean ± SD metrics + Peak VRAM + truncation count)
- `outputs/phase4_wm_trace.html` (minimal clean HTML report with 3-seed tables & 3 full transcripts)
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
from env_graph.concept_world import ATTR_CARD, ATTR_NAMES, NUM_ATTRS, sample_random_graph
from env_graph.language import rule_parts, rule_sentences
from env_graph.multistep import apply_rule_sequence
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, decode_known_rule
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.graph_common import graph_ce_loss, graph_exact_accuracy
from models.multistep_wm import MultiStepWorkingMemory
from models.program_language import (
    SequentialSentenceToProgram,
    collate_memory_and_body,
    decode_program_steps,
    execute_leaf_program,
)
from models.protomind_v2 import ProtoMindV2
from train import set_seed

GREEK_CHARS = [chr(0x03B1 + i) for i in range(24)]
SEEDS = (42, 43, 44)


def _rand_word(rng: np.random.Generator, pool: list[str], lo: int = 3, hi: int = 6) -> str:
    ln = int(rng.integers(lo, hi + 1))
    return "".join(pool[int(i)] for i in rng.integers(0, len(pool), ln))


def _load_wm(pm: ProtoMindV2, wm_ckpt_path: Path, dev: torch.device) -> tuple[MultiStepWorkingMemory, float, int]:
    ck = torch.load(wm_ckpt_path, map_location=dev, weights_only=False)
    wm = MultiStepWorkingMemory(
        pm,
        n_proposer_layers=int(ck.get("n_proposer_layers", 3)),
        n_critic_layers=2,
        k_attr=int(ck.get("k_attr", 1)),
        k_slot=int(ck.get("k_slot", 16)),
        n_slot_layers=int(ck.get("n_slot_layers", 3)),
    ).to(dev)
    wm.proposer.load_state_dict(ck["proposer_state"])
    wm.critic.load_state_dict(ck["critic_state"])
    if "proc_c_bank" in ck and ck["proc_c_bank"].shape[0] > 0:
        wm.load_procedural_memory(ck["proc_c_bank"], ck["proc_a_bank"], ck["proc_a_dom"])
    wm.eval()
    tau_contra = float(ck.get("tau_contra", 0.35))
    beam_w = int(ck.get("beam_width", 4))
    return wm, tau_contra, beam_w


def _load_lang(lang_ckpt_path: Path, dev: torch.device) -> tuple[SequentialSentenceToProgram, list[str], dict[str, int], int]:
    ck = torch.load(lang_ckpt_path, map_location=dev, weights_only=False)
    vocab = ck["vocab"]
    vocab_idx = {ch: i for i, ch in enumerate(vocab)}
    max_len = int(ck.get("max_len", 512))
    enc = SequentialSentenceToProgram(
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
    return enc, vocab, vocab_idx, max_len


@torch.no_grad()
def _solve_batched(
    wm: MultiStepWorkingMemory,
    ds: dict[str, torch.Tensor],
    indices: list[int],
    beam_width: int,
    tau_contra: float,
    dev: torch.device,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    idx_t = torch.tensor(indices, dtype=torch.long)
    outs: list[dict[str, torch.Tensor]] = []
    for s in range(0, len(indices), batch_size):
        b_idx = idx_t[s : s + batch_size]
        res = wm.solve(
            support_x=ds["support_x"][b_idx].to(dev),
            support_y=ds["support_y"][b_idx].to(dev),
            support_edges=ds["support_edges"][b_idx].to(dev),
            support_mask=ds["support_mask"][b_idx].to(dev),
            query_x=ds["query_x"][b_idx].to(dev),
            query_edges=ds["query_edges"][b_idx].to(dev),
            query_mask=ds["query_mask"][b_idx].to(dev),
            max_steps=2,
            beam_width=beam_width,
            tau_contra=tau_contra,
            use_proc_mem=True,
        )
        outs.append({k: v.cpu() for k, v in res.items() if isinstance(v, torch.Tensor)})
    merged: dict[str, torch.Tensor] = {}
    for key in outs[0]:
        merged[key] = torch.cat([o[key] for o in outs], dim=0)
    return merged


def _sample_active_seq_query(
    rng: np.random.Generator,
    rules: list[int],
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    best: tuple | None = None
    for _ in range(30):
        g = sample_random_graph(rng)
        y, mids = apply_rule_sequence(rules, g.nodes, g.edges, g.node_mask)
        if not np.array_equal(y, g.nodes):
            best = (g, y, mids)
            break
    if best is None:
        g = sample_random_graph(rng)
        y, mids = apply_rule_sequence(rules, g.nodes, g.edges, g.node_mask)
        best = (g, y, mids)
    g, y, mids = best
    return (
        torch.from_numpy(g.nodes).to(dev),
        torch.from_numpy(g.edges).to(dev),
        torch.from_numpy(g.node_mask).to(dev),
        torch.from_numpy(y).to(dev),
        mids,
    )


def _sample_seq_support_pairs(
    rng: np.random.Generator,
    rules: list[int],
    dev: torch.device,
    k_pairs: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, es, ms = [], [], [], []
    for _ in range(k_pairs):
        qx, qe, qm, qy, _ = _sample_active_seq_query(rng, rules, dev)
        xs.append(qx)
        ys.append(qy)
        es.append(qe)
        ms.append(qm)
    return torch.stack(xs), torch.stack(ys), torch.stack(es), torch.stack(ms)


@torch.no_grad()
def _verify_leaves_err(
    pm: ProtoMindV2,
    sx: torch.Tensor,
    sy: torch.Tensor,
    se: torch.Tensor,
    sm: torch.Tensor,
    leaves: list[torch.Tensor],
) -> float:
    if not leaves:
        return 1e6
    cur = sx.clone()
    d = cur.shape[0]
    last_lg: torch.Tensor | None = None
    prev = cur
    for z in leaves:
        zf = z.unsqueeze(0).expand(d, -1).to(cur.device)
        last_lg = pm.world_predictor(cur, se, sm.bool(), zf).view(d, cur.shape[1], NUM_ATTRS, ATTR_CARD)
        prev = cur
        cur = last_lg.argmax(dim=-1)
    assert last_lg is not None
    return float(graph_ce_loss(last_lg, sy, prev, sm.bool(), change_weight=3.0).item())


def _board_rows(nodes: np.ndarray, mask: np.ndarray) -> list[list[int]]:
    return [nodes[i].tolist() for i in range(nodes.shape[0]) if bool(mask[i])]


def _build_distractors(rng: np.random.Generator, used: set[str], n_tot: int = 12) -> list[str]:
    out: list[str] = []
    while len(out) < n_tot:
        if rng.random() < 0.6:
            c = _rand_word(rng, GREEK_CHARS, 3, 7)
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
    enc: SequentialSentenceToProgram,
    mem: DynamicChunkMemory,
    body: str,
    vocab_idx: dict[str, int],
    max_len: int,
    dev: torch.device,
) -> tuple[list[torch.Tensor], list[ProgramItem], list[dict], int]:
    ids, codes, segs, grps, schs, mv, n_tr = collate_memory_and_body(
        [(mem.slot_names(), body)], vocab_idx, max_len, dev, dynamic_pad=True
    )
    out = enc(ids, codes, segs, grps, schs, mv)
    leaves, items, traces = decode_program_steps(out, mem, ep_idx=0)
    return leaves, items, traces, n_tr


@torch.no_grad()
def run_split_sessions(
    seed: int,
    split_name: str,
    pm: ProtoMindV2,
    wm: MultiStepWorkingMemory,
    enc: SequentialSentenceToProgram,
    vocab_idx: dict[str, int],
    max_len: int,
    tau_contra: float,
    beam_w: int,
    ds_split: dict[str, torch.Tensor],
    ds_contra: dict[str, torch.Tensor],
    n_sessions: int = 200,
    capture_traces: int = 0,
) -> tuple[dict[str, float], int, list[dict]]:
    dev = next(pm.parameters()).device
    rng = np.random.default_rng((700000 if split_name == "test_id" else 800000) + seed * 17)
    rule_pool = list(ID_RULE_IDS) if split_name == "test_id" else list(COMP_OOD_RULE_IDS)
    sents_by_rule = {r: rule_sentences(r, split="train") for r in rule_pool}

    step2_all = (ds_split["n_steps"] == 2).nonzero(as_tuple=True)[0].tolist()
    contra_all = (ds_contra["is_contra"] == 1).nonzero(as_tuple=True)[0].tolist()

    perm1 = rng.permutation(len(step2_all)).tolist()
    perm2 = [(i + 137) % len(step2_all) for i in perm1]
    perm4 = [(i + 263) % len(step2_all) for i in perm1]
    idx_t1 = [step2_all[i] for i in perm1[:n_sessions]]
    idx_n2 = [step2_all[i] for i in perm2[:n_sessions]]
    idx_t4 = [step2_all[i] for i in perm4[:n_sessions]]
    idx_po = [contra_all[i % len(contra_all)] for i in range(n_sessions)]

    wm_t1 = _solve_batched(wm, ds_split, idx_t1, beam_w, tau_contra, dev)
    wm_n2 = _solve_batched(wm, ds_split, idx_n2, beam_w, tau_contra, dev)
    wm_t4 = _solve_batched(wm, ds_split, idx_t4, beam_w, tau_contra, dev)
    wm_po = _solve_batched(wm, ds_contra, idx_po, beam_w, tau_contra, dev)

    dummy_z = torch.zeros((pm.d_model,))
    n_trunc = 0
    traces_out: list[dict] = []

    m = {
        "turn1_wm_accepted": [],
        "turn1_wm_query_exact": [],
        "turn1_poison_reject": [],
        "turn2_greek_reuse_e2e": [],
        "turn2_greek_reuse_cond": [],
        "turn2_swap_both_e2e": [],
        "turn2_swap_both_cond": [],
        "turn2_no_body": [],
        "turn3_l2_accepted": [],
        "turn3_level2_4step_e2e": [],
        "turn3_level2_4step_cond": [],
        "turn4_overwrite_v2": [],
        "turn4_redef_override_e2e": [],
        "turn4_redef_override_cond": [],
        "turn4_l2_dynamic_prop_cond": [],
    }

    for i in range(n_sessions):
        # --- Turn 1: Live 4A induction + verified write + distractors + poison rejection ---
        ep1_idx = idx_t1[i]
        r1, r2 = [int(x) for x in ds_split["rule_seq"][ep1_idx, :2].tolist()]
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

        distractors = _build_distractors(rng, {n1, n2, n_l2, poison_name}, n_tot=12)
        k_before = int(rng.integers(0, len(distractors) + 1))
        for dn in distractors[:k_before]:
            mem.register_chunk(dn, [ProgramItem("leaf", z=dummy_z)], verify_err=0.0)
        ok_t1, sid_n1 = mem.register_from_wm_result(n1, wm_t1, ep_idx=i, tau_write=tau_contra)
        for dn in distractors[k_before:]:
            mem.register_chunk(dn, [ProgramItem("leaf", z=dummy_z)], verify_err=0.0)

        m["turn1_wm_accepted"].append(float(ok_t1))
        if ok_t1 and sid_n1 is not None:
            qx1 = ds_split["query_x"][ep1_idx].to(dev)
            qe1 = ds_split["query_edges"][ep1_idx].to(dev)
            qm1 = ds_split["query_mask"][ep1_idx].to(dev)
            qy1 = ds_split["query_y"][ep1_idx].to(dev)
            leaves_n1 = [z.to(dev) for z in mem.concretize(sid_n1)]
            pred1 = execute_leaf_program(pm.world_predictor, qx1, qe1, qm1, leaves_n1)
            q1_ok = float(graph_exact_accuracy(pred1.unsqueeze(0), qy1.unsqueeze(0), qm1.unsqueeze(0))[0].item())
        else:
            q1_ok = 0.0
        m["turn1_wm_query_exact"].append(q1_ok)

        po_ok, _ = mem.register_from_wm_result(poison_name, wm_po, ep_idx=i, tau_write=tau_contra)
        poison_rejected = (not po_ok) and (poison_name not in mem.slot_names())
        m["turn1_poison_reject"].append(float(poison_rejected))

        # --- Turn 2: Zero-definition Greek reuse + no_body ---
        r3 = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
        r3_txt = sents_by_rule[r3][int(rng.integers(0, len(sents_by_rule[r3])))]
        r3_core = r3_txt[:-1] if r3_txt.endswith("。") else r3_txt
        front = rng.random() < 0.7
        if front:
            body_t2 = f"{n1}をしてから、{r3_txt}"
            seq_t2 = [r1, r2, r3]
        else:
            body_t2 = f"{r3_core}。次に、{n1}を実行する。"
            seq_t2 = [r3, r1, r2]
        leaves_t2, _, _, nt = _parse_single(enc, mem, body_t2, vocab_idx, max_len, dev)
        n_trunc += nt
        qx2, qe2, qm2, qy2, _ = _sample_active_seq_query(rng, seq_t2, dev)
        pred2 = execute_leaf_program(pm.world_predictor, qx2, qe2, qm2, leaves_t2)
        t2_ok = float(graph_exact_accuracy(pred2.unsqueeze(0), qy2.unsqueeze(0), qm2.unsqueeze(0))[0].item()) if ok_t1 else 0.0
        m["turn2_greek_reuse_e2e"].append(t2_ok)
        if q1_ok > 0.5:
            m["turn2_greek_reuse_cond"].append(t2_ok)

        leaves_nb, _, _, nt = _parse_single(enc, mem, "", vocab_idx, max_len, dev)
        n_trunc += nt
        pred_nb = execute_leaf_program(pm.world_predictor, qx2, qe2, qm2, leaves_nb)
        nb_ok = float(graph_exact_accuracy(pred_nb.unsqueeze(0), qy2.unsqueeze(0), qm2.unsqueeze(0))[0].item())
        m["turn2_no_body"].append(nb_ok)

        # Turn 2b: swap_both using live second 2-step Greek chunk `n2`
        ep_n2_idx = idx_n2[i]
        ok_n2, sid_n2 = mem.register_from_wm_result(n2, wm_n2, ep_idx=i, tau_write=tau_contra)
        if ok_n2 and sid_n2 is not None:
            qxn2 = ds_split["query_x"][ep_n2_idx].to(dev)
            qen2 = ds_split["query_edges"][ep_n2_idx].to(dev)
            qmn2 = ds_split["query_mask"][ep_n2_idx].to(dev)
            qyn2 = ds_split["query_y"][ep_n2_idx].to(dev)
            pr_n2_wm = execute_leaf_program(pm.world_predictor, qxn2, qen2, qmn2, [z.to(dev) for z in mem.concretize(sid_n2)])
            q2_wm_ok = float(graph_exact_accuracy(pr_n2_wm.unsqueeze(0), qyn2.unsqueeze(0), qmn2.unsqueeze(0))[0].item())
        else:
            q2_wm_ok = 0.0

        if ok_t1 and ok_n2:
            ls_s1, _, _, nt1 = _parse_single(enc, mem, f"{n1}を実行する。", vocab_idx, max_len, dev)
            ls_s2, _, _, nt2 = _parse_single(enc, mem, f"{n2}を行う。", vocab_idx, max_len, dev)
            n_trunc += nt1 + nt2
            p_s1 = execute_leaf_program(pm.world_predictor, qx1, qe1, qm1, ls_s1)
            p_s2 = execute_leaf_program(pm.world_predictor, qxn2, qen2, qmn2, ls_s2)
            sb_ok = float(
                graph_exact_accuracy(p_s1.unsqueeze(0), qy1.unsqueeze(0), qm1.unsqueeze(0))[0].item() > 0.5
                and graph_exact_accuracy(p_s2.unsqueeze(0), qyn2.unsqueeze(0), qmn2.unsqueeze(0))[0].item() > 0.5
            )
        else:
            sb_ok = 0.0
        m["turn2_swap_both_e2e"].append(sb_ok)
        if q1_ok > 0.5 and q2_wm_ok > 0.5:
            m["turn2_swap_both_cond"].append(sb_ok)

        # --- Turn 3: Level-2 composition n_l2 = [n1, r3] taught via language -> invoke n_l2 + r4 (4 steps) ---
        l2_def_body = f"{n1}をしてから、{r3_txt}"
        l2_leaves, l2_items_raw, _, nt = _parse_single(enc, mem, l2_def_body, vocab_idx, max_len, dev)
        n_trunc += nt
        l2_items = [
            ProgramItem(kind=it.kind, z=it.z.detach().cpu() if it.z is not None else None, ref_slot_id=it.ref_slot_id)
            for it in l2_items_raw
        ]
        sx3, sy3, se3, sm3 = _sample_seq_support_pairs(rng, [r1, r2, r3], dev, k_pairs=2)
        ver_err_l2 = _verify_leaves_err(pm, sx3, sy3, se3, sm3, l2_leaves)
        ok_l2, sid_l2 = mem.register_chunk(n_l2, l2_items, verify_err=ver_err_l2, tau_write=0.35)
        m["turn3_l2_accepted"].append(float(ok_l2))

        r4 = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
        r4_txt = sents_by_rule[r4][int(rng.integers(0, len(sents_by_rule[r4])))]
        l2_invoke_body = f"{n_l2}をしてから、{r4_txt}"
        leaves_t3, _, l2_trace, nt = _parse_single(enc, mem, l2_invoke_body, vocab_idx, max_len, dev)
        n_trunc += nt
        qx3, qe3, qm3, qy3, mids3 = _sample_active_seq_query(rng, [r1, r2, r3, r4], dev)
        pred3 = execute_leaf_program(pm.world_predictor, qx3, qe3, qm3, leaves_t3) if ok_l2 else qx3
        t3_ok = float(graph_exact_accuracy(pred3.unsqueeze(0), qy3.unsqueeze(0), qm3.unsqueeze(0))[0].item()) if ok_l2 else 0.0
        m["turn3_level2_4step_e2e"].append(t3_ok)
        if q1_ok > 0.5 and ok_l2:
            m["turn3_level2_4step_cond"].append(t3_ok)

        # --- Turn 4: Overwrite n1 with new verified 2-step examples -> re-invoke n1 & dynamic n_l2 ---
        ep4_idx = idx_t4[i]
        r5, r6 = [int(x) for x in ds_split["rule_seq"][ep4_idx, :2].tolist()]
        ok_t4, sid_n1_new = mem.register_from_wm_result(n1, wm_t4, ep_idx=i, tau_write=tau_contra)
        ver_now = mem.slots[sid_n1_new].version if (ok_t4 and sid_n1_new is not None) else (mem.slots[sid_n1].version if sid_n1 is not None else 0)
        m["turn4_overwrite_v2"].append(float(ok_t1 and ok_t4 and ver_now == 2))

        qx4 = ds_split["query_x"][ep4_idx].to(dev)
        qe4 = ds_split["query_edges"][ep4_idx].to(dev)
        qm4 = ds_split["query_mask"][ep4_idx].to(dev)
        qy4 = ds_split["query_y"][ep4_idx].to(dev)
        if ok_t4 and sid_n1_new is not None:
            pr_t4_wm = execute_leaf_program(pm.world_predictor, qx4, qe4, qm4, [z.to(dev) for z in mem.concretize(sid_n1_new)])
            q4_wm_ok = float(graph_exact_accuracy(pr_t4_wm.unsqueeze(0), qy4.unsqueeze(0), qm4.unsqueeze(0))[0].item())
        else:
            q4_wm_ok = 0.0

        leaves_t4, _, _, nt = _parse_single(enc, mem, f"{n1}を実行する。", vocab_idx, max_len, dev)
        n_trunc += nt
        pred4 = execute_leaf_program(pm.world_predictor, qx4, qe4, qm4, leaves_t4)
        t4_ok = float(graph_exact_accuracy(pred4.unsqueeze(0), qy4.unsqueeze(0), qm4.unsqueeze(0))[0].item()) if ok_t4 else 0.0
        m["turn4_redef_override_e2e"].append(t4_ok)
        if q4_wm_ok > 0.5:
            m["turn4_redef_override_cond"].append(t4_ok)

        # Dynamic propagation through n_l2 -> now expands (r5, r6, r3) without retraining/re-defining n_l2
        leaves_l2_after, _, l2_after_trace, nt = _parse_single(enc, mem, f"{n_l2}を行う。", vocab_idx, max_len, dev)
        n_trunc += nt
        qx4p, qe4p, qm4p, qy4p, _ = _sample_active_seq_query(rng, [r5, r6, r3], dev)
        pred4p = execute_leaf_program(pm.world_predictor, qx4p, qe4p, qm4p, leaves_l2_after) if (ok_l2 and ok_t4) else qx4p
        t4p_ok = float(graph_exact_accuracy(pred4p.unsqueeze(0), qy4p.unsqueeze(0), qm4p.unsqueeze(0))[0].item()) if (ok_l2 and ok_t4) else 0.0
        if q4_wm_ok > 0.5 and ok_l2:
            m["turn4_l2_dynamic_prop_cond"].append(t4p_ok)

        if len(traces_out) < capture_traces and ok_t1 and ok_l2 and ok_t4 and t3_ok > 0.5 and t4_ok > 0.5 and poison_rejected:
            traces_out.append({
                "session_idx": i,
                "split": split_name,
                "n1": n1,
                "n2": n2,
                "n_l2": n_l2,
                "poison_name": poison_name,
                "rules_t1": [r1, r2],
                "rules_t1_desc": [f"c={decode_known_rule(r)['cond_family']}({decode_known_rule(r)['cond_param']}) -> a={decode_known_rule(r)['action_family']}({decode_known_rule(r)['action_param']})" for r in (r1, r2)],
                "poison_rejected": poison_rejected,
                "poison_err": round(float(wm_po["best_err"][i].item()), 4),
                "turn2_body": body_t2,
                "turn2_exact": bool(t2_ok > 0.5),
                "turn3_def_body": l2_def_body,
                "turn3_invoke_body": l2_invoke_body,
                "turn3_concretize_trace": l2_trace,
                "turn3_exact": bool(t3_ok > 0.5),
                "turn3_before": _board_rows(qx3.cpu().numpy(), qm3.cpu().numpy()),
                "turn3_mid2": _board_rows(mids3[1], qm3.cpu().numpy()),
                "turn3_after": _board_rows(pred3.cpu().numpy(), qm3.cpu().numpy()),
                "turn3_gt": _board_rows(qy3.cpu().numpy(), qm3.cpu().numpy()),
                "turn4_new_rules": [r5, r6],
                "turn4_n1_version": ver_now,
                "turn4_l2_after_trace": l2_after_trace,
                "turn4_exact": bool(t4_ok > 0.5),
                "turn4_l2_prop_exact": bool(t4p_ok > 0.5),
            })

    summary = {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in m.items()}
    return summary, n_trunc, traces_out


def _render_board_table(rows: list[list[int]], title: str) -> str:
    hdr = "<tr><th>node</th>" + "".join(f"<th>{html.escape(ATTR_NAMES[a])}</th>" for a in range(NUM_ATTRS)) + "</tr>"
    body = "".join(
        "<tr><td>" + str(idx) + "</td>" + "".join(f"<td>{val}</td>" for val in r) + "</tr>"
        for idx, r in enumerate(rows)
    )
    return f"<div class='tbl-box'><div class='tbl-cap'>{html.escape(title)}</div><table>{hdr}{body}</table></div>"


def _write_html_report(summary: dict, traces: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregate"]
    metric_keys = list(agg["test_id"].keys())
    rows_html = []
    for k in metric_keys:
        id_m, id_s = agg["test_id"][k]["mean"], agg["test_id"][k]["std"]
        co_m, co_s = agg["test_comp_ood"][k]["mean"], agg["test_comp_ood"][k]["std"]
        rows_html.append(
            f"<tr><td><code>{html.escape(k)}</code></td>"
            f"<td>{id_m:.4f} &plusmn; {id_s:.4f}</td>"
            f"<td>{co_m:.4f} &plusmn; {co_s:.4f}</td></tr>"
        )

    trace_blocks = []
    for t in traces:
        t_json = html.escape(json.dumps(t["turn3_concretize_trace"], ensure_ascii=False, indent=2))
        t4_json = html.escape(json.dumps(t["turn4_l2_after_trace"], ensure_ascii=False, indent=2))
        boards = (
            "<div class='board-row'>"
            + _render_board_table(t["turn3_before"], "Turn 3 Before")
            + _render_board_table(t["turn3_mid2"], "Turn 3 Mid (Step 2)")
            + _render_board_table(t["turn3_after"], "Turn 3 Pred (Step 4)")
            + _render_board_table(t["turn3_gt"], "Turn 3 GT (Step 4)")
            + "</div>"
        )
        trace_blocks.append(
            f"""<section class='card'>
<h3>Session #{t['session_idx']} ({html.escape(t['split'])})</h3>
<ul>
  <li><b>Turn 1</b>: Learned 2-step chunk <code>{html.escape(t['n1'])}</code> for rules {t['rules_t1']} ({html.escape('; '.join(t['rules_t1_desc']))}).</li>
  <li><b>Poison Rejection</b>: Candidate <code>{html.escape(t['poison_name'])}</code> (CONTRADICTORY, err={t['poison_err']}) rejected = <b>{t['poison_rejected']}</b>.</li>
  <li><b>Turn 2</b>: Prompt <code>{html.escape(t['turn2_body'])}</code> &rarr; 3-step exact = <b>{t['turn2_exact']}</b>.</li>
  <li><b>Turn 3 (Level-2)</b>: Taught <code>{html.escape(t['n_l2'])}</code> = <code>{html.escape(t['turn3_def_body'])}</code>; invoked <code>{html.escape(t['turn3_invoke_body'])}</code> &rarr; 4-step exact = <b>{t['turn3_exact']}</b>.</li>
  <li><b>Turn 4 (Belief Update)</b>: Overwrote <code>{html.escape(t['n1'])}</code> to rules {t['turn4_new_rules']} (version = <b>{t['turn4_n1_version']}</b>); re-invoke exact = <b>{t['turn4_exact']}</b>; dynamic <code>{html.escape(t['n_l2'])}</code> propagation exact = <b>{t['turn4_l2_prop_exact']}</b>.</li>
</ul>
{boards}
<details><summary>Turn 3 concretize_trace &amp; Turn 4 dynamic propagation trace (JSON)</summary>
<pre>{t_json}</pre>
<pre>{t4_json}</pre>
</details>
</section>"""
        )

    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>PROTO_MIND Phase 4 End-to-End Trace</title>
<style>
  body {{ font-family: sans-serif; margin: 24px; background: #fff; color: #111; line-height: 1.5; }}
  h1, h2, h3 {{ margin: 16px 0 8px; }}
  table {{ border-collapse: collapse; margin: 8px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #bbb; padding: 4px 8px; text-align: left; }}
  th {{ background: #f3f3f3; }}
  pre {{ background: #f7f7f7; border: 1px solid #ddd; padding: 8px; overflow-x: auto; font-size: 12px; }}
  .card {{ border: 1px solid #ccc; padding: 12px 16px; margin: 14px 0; }}
  .board-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0; }}
  .tbl-box {{ min-width: 170px; }}
  .tbl-cap {{ font-weight: bold; font-size: 12px; margin-bottom: 2px; }}
</style>
</head>
<body>
<h1>PROTO_MIND Phase 4 End-to-End 4-Turn Session Report</h1>
<p>Seeds: {list(SEEDS)} | Truncation count: {summary['truncation_count']} | Peak VRAM: {summary['peak_vram_gb']} GB</p>
<h2>3-Seed Aggregate (N=200 sessions/seed/split)</h2>
<table>
<tr><th>Metric</th><th>test_id (mean &plusmn; SD)</th><th>test_comp_ood (mean &plusmn; SD)</th></tr>
{''.join(rows_html)}
</table>
<h2>Representative 4-Turn Transcripts (Seed 42)</h2>
{''.join(trace_blocks)}
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_id = torch.load("data_graph/phase4/test_id.pt", weights_only=True)
    ds_co = torch.load("data_graph/phase4/test_comp_ood.pt", weights_only=True)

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

        wm, tau_contra, beam_w = _load_wm(pm, Path(f"runs/p4_wm_v4_s{seed}/best.pt"), dev)
        enc, _vocab, vocab_idx, max_len = _load_lang(Path(f"runs/p4_lang_v7_s{seed}/best.pt"), dev)

        cap = 3 if seed == 42 else 0
        id_m, nt1, tr_id = run_split_sessions(
            seed, "test_id", pm, wm, enc, vocab_idx, max_len, tau_contra, beam_w, ds_id, ds_id,
            n_sessions=200, capture_traces=2 if cap else 0,
        )
        co_m, nt2, tr_co = run_split_sessions(
            seed, "test_comp_ood", pm, wm, enc, vocab_idx, max_len, tau_contra, beam_w, ds_co, ds_id,
            n_sessions=200, capture_traces=1 if cap else 0,
        )
        total_trunc += nt1 + nt2
        if dev.type == "cuda":
            peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / 1024**3, 3))
        if seed == 42:
            all_traces.extend(tr_id[:2] + tr_co[:1])

        per_seed[str(seed)] = {
            "tau_contra": tau_contra,
            "test_id": id_m,
            "test_comp_ood": co_m,
        }
        print(json.dumps({"seed": seed, **per_seed[str(seed)]}, ensure_ascii=False), flush=True)

    agg: dict[str, dict] = {}
    for split in ("test_id", "test_comp_ood"):
        agg[split] = {}
        for k in per_seed[str(SEEDS[0])][split]:
            vals = [per_seed[str(s)][split][k] for s in SEEDS]
            agg[split][k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
            }

    summary = {
        "seeds": list(SEEDS),
        "n_sessions_per_seed": 200,
        "truncation_count": total_trunc,
        "peak_vram_gb": peak_vram,
        "sec": round(time.time() - t0, 1),
        "per_seed": per_seed,
        "aggregate": agg,
    }
    Path("runs/p4_session_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_html_report(summary, all_traces, Path("outputs/phase4_wm_trace.html"))
    print(json.dumps({"aggregate": agg, "truncation_count": total_trunc, "peak_vram_gb": peak_vram}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
