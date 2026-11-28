"""Phase 5 Milestone 5B (Task 5-5): Train & evaluate `CompoundSentenceToProgram`.

Trains pure-neural compositional multi-step compound-logic language understanding against frozen
Phase 2 `g15` (`ProtoMindV2`) on non-OOD compound rules (`!is_comp_ood_spec`), `split="train"`
Japanese phrasing, and synthetic PUA/non-Greek chunk names.
Zero regex, zero dictionary parsing, zero Greek/HELDOUT/COMP_OOD leakage.

Run:
  EVAL_TEST=0 python -X utf8 train_phase5_lang.py runs/p2_full_protomind_sess_g15_s42/last.pt 42 28 runs/p5_lang_s42
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.compound_language import (
    CLAUSE_FRAMES,
    PHASE5_EXTRA_CHARS,
    build_compound_char_vocab,
    compound_vocab_dict,
    render_action_clause,
    render_compound_clause,
)
from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_SINGLE,
    OP_XOR,
    REL_SELF,
    _sample_spec_for_category,
    apply_compound_rule,
    eval_all_actions_np,
    eval_all_atomic_masks,
    is_comp_ood_spec,
)
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS, sample_random_graph
from env_graph.language import rule_parts
from env_graph.rules import ID_RULE_IDS, NUM_ACTIONS, apply_known_rule
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import (
    blend_mask_and_action,
    combine_logic_masks_soft,
    encode_phi_q,
    eval_action_probs,
    eval_atomic_cond_mask_from_qf,
    eval_literal_soft,
)
from models.compound_language import (
    STEP_CHUNK,
    STEP_DIRECT,
    STEP_EMPTY,
    CompoundSentenceToProgram,
    collate_memory_and_body,
    decode_compound_steps,
    execute_compound_program,
)
from models.graph_common import graph_ce_loss, graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed

PUA_CHARS = [chr(0xE000 + i) for i in range(64)]
GREEK_CHARS = [chr(0x03B1 + i) for i in range(24)]

CHUNK_SOLO_VERBS = ("{n}を実行する。", "{n}を行う。", "『{n}』を実行する。", "『{n}』を行う。")
CHUNK_JOIN_VERBS = (
    "{n}をしてから、",
    "{n}のあとで、",
    "{n}を実行してから、",
    "{n}を行い、次に",
    "まず『{n}』をしてから、",
    "最初に『{n}』を行い、次に",
    "『{n}』を実行してから、",
)
PRIM_CONNECTORS = ("。次に、", "。それから、", "。あとで、", "、次に", "、それから")

ALL_LANG_CATS: tuple[str, ...] = (
    "single",
    "neg",
    "rel",
    "and",
    "and_not",
    "nor",
    "or",
    "nand",
    "xor",
    "rel_logic",
)


def _rand_word(rng: np.random.Generator, pool: list[str], lo: int = 3, hi: int = 7) -> str:
    ln = int(rng.integers(lo, hi + 1))
    return "".join(pool[int(i)] for i in rng.integers(0, len(pool), ln))


@torch.no_grad()
def precompute_crisp_atom_banks(
    pm: ProtoMindV2,
    seed: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select crisp `(c_exec_bank [20, 64], a_exec_bank [14, 64])` from `ID_RULE_IDS` ONLY."""
    rng = np.random.default_rng(seed + 19001)
    probe = [sample_random_graph(rng) for _ in range(16)]
    px = torch.from_numpy(np.stack([g.nodes for g in probe])).to(dev)
    pe = torch.from_numpy(np.stack([g.edges for g in probe])).to(dev)
    pmask = torch.from_numpy(np.stack([g.node_mask for g in probe])).bool().to(dev)
    qf = encode_phi_q(pm.world_predictor, px, pe, pmask)

    c_cands: dict[int, list[torch.Tensor]] = {c: [] for c in range(20)}
    a_cands: dict[int, list[torch.Tensor]] = {a: [] for a in range(14)}
    for r in ID_RULE_IDS:
        c_i, a_i = r // NUM_ACTIONS, r % NUM_ACTIONS
        if len(c_cands[c_i]) >= 6 and len(a_cands[a_i]) >= 6:
            continue
        gs_r = [sample_random_graph(rng) for _ in range(4)]
        sx = torch.from_numpy(np.stack([g.nodes for g in gs_r])).unsqueeze(0).to(dev)
        sy = torch.from_numpy(np.stack([apply_known_rule(r, g.nodes, g.edges, g.node_mask) for g in gs_r])).unsqueeze(0).to(dev)
        se = torch.from_numpy(np.stack([g.edges for g in gs_r])).unsqueeze(0).to(dev)
        sm = torch.from_numpy(np.stack([g.node_mask for g in gs_r])).unsqueeze(0).bool().to(dev)
        opm = pm(sx, sy, se, sm, sx[:, 0], se[:, 0], sm[:, 0], use_memory=False)
        bm = opm["hyp_errs"].argmin(dim=1)
        err = float(opm["hyp_errs"][0, bm[0]].item())
        if err < 0.025 or len(c_cands[c_i]) == 0 or len(a_cands[a_i]) == 0:
            zb = opm["hyp_slots"][0, bm[0]]
            c_cands[c_i].append(zb[:64])
            a_cands[a_i].append(zb[64:])

    gt_c = [torch.from_numpy(np.stack([eval_all_atomic_masks(g.nodes, g.edges, g.node_mask)[ci] for g in probe])).to(dev) for ci in range(20)]
    gt_a = [torch.from_numpy(np.stack([eval_all_actions_np(g.nodes, g.edges, g.node_mask)[ai] for g in probe])).to(dev) for ai in range(14)]

    c_bank = torch.stack([
        max(
            c_cands[ci],
            key=lambda z: float(
                ((eval_atomic_cond_mask_from_qf(pm.world_predictor, qf, pmask, z.unsqueeze(0).expand(len(probe), -1)) > 0.5)[pmask] == gt_c[ci][pmask]).float().mean().item()
            ),
        )
        for ci in range(20)
    ])
    a_bank = torch.stack([
        max(
            a_cands[ai],
            key=lambda z: float(
                (eval_action_probs(pm.world_predictor, px, pe, pmask, z.unsqueeze(0).expand(len(probe), -1)).argmax(-1)[pmask] == gt_a[ai][pmask]).float().mean().item()
            ),
        )
        for ai in range(14)
    ])
    return c_bank, a_bank


def _sample_spec_lang_cat(rng: np.random.Generator, cat: str, want_ood: bool) -> CompoundRuleSpec:
    if cat == "and_not":
        while True:
            sp = _sample_spec_for_category(rng, "and", want_ood)
            if sp.lits[0].neg == sp.lits[1].neg:
                # Ensure exactly one negated literal for and_not
                l0 = AtomLit(sp.lits[0].c_idx, 0, REL_SELF)
                l1 = AtomLit(sp.lits[1].c_idx, 1, REL_SELF)
                sp2 = CompoundRuleSpec((l0, l1), (OP_AND,), sp.a_idx)
                if is_comp_ood_spec(sp2) == want_ood:
                    return sp2
            elif sp.lits[0].neg == 1 and sp.lits[1].neg == 0:
                return CompoundRuleSpec((sp.lits[1], sp.lits[0]), (OP_AND,), sp.a_idx)
            else:
                return sp
    sp = _sample_spec_for_category(rng, cat, want_ood)
    # Canonicalize OP_AND with (1, 0) -> (0, 1) so text p1/p2 matches lits[0]/lits[1]
    if len(sp.lits) == 2 and sp.ops[0] == OP_AND and sp.lits[0].neg == 1 and sp.lits[1].neg == 0:
        return CompoundRuleSpec((sp.lits[1], sp.lits[0]), sp.ops, sp.a_idx)
    return sp


def _sample_compound_active_board(
    rng: np.random.Generator,
    spec: CompoundRuleSpec,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = sample_random_graph(rng)
    y_np = apply_compound_rule(spec, g.nodes, g.edges, g.node_mask)
    for _ in range(15):
        if not np.array_equal(y_np, g.nodes):
            break
        g = sample_random_graph(rng)
        y_np = apply_compound_rule(spec, g.nodes, g.edges, g.node_mask)
    return (
        torch.from_numpy(g.nodes).to(dev),
        torch.from_numpy(g.edges).to(dev),
        torch.from_numpy(g.node_mask).to(dev),
        torch.from_numpy(y_np).to(dev),
    )


def _sample_train_distractor(rng: np.random.Generator, id_rules: tuple[int, ...], train_chunks: list[str], used: set[str]) -> str:
    for _ in range(40):
        u = rng.random()
        if u < 0.45:
            cand = _rand_word(rng, PUA_CHARS, 3, 9)
        elif u < 0.70 and train_chunks:
            base = train_chunks[int(rng.integers(0, len(train_chunks)))]
            cand = base[: min(2, len(base))] + _rand_word(rng, PUA_CHARS, 2, 5)
        else:
            r_d = id_rules[int(rng.integers(0, len(id_rules)))]
            part = rule_parts(r_d, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[int(rng.integers(0, 2))]
            sub_len = min(len(part), int(rng.integers(3, 6)))
            start = int(rng.integers(0, max(1, len(part) - sub_len + 1)))
            cand = part[start : start + sub_len]
            if len(cand) < 3:
                cand = part[: min(5, len(part))]
        if cand and cand not in used:
            return cand
    return _rand_word(rng, PUA_CHARS, 6, 10)


def _format_body_with_starts(clauses: list[tuple[str, str]], rng: np.random.Generator) -> tuple[str, list[int]]:
    if not clauses:
        return "", []
    if len(clauses) == 1 and clauses[0][0] == "chunk":
        return CHUNK_SOLO_VERBS[int(rng.integers(0, len(CHUNK_SOLO_VERBS)))].format(n=clauses[0][1]), []

    pieces: list[str] = []
    starts: list[int] = []
    cur_len = 0
    for idx, (kind, val) in enumerate(clauses):
        if idx >= 1:
            starts.append(cur_len)
        is_last = idx == len(clauses) - 1
        if kind == "chunk":
            if is_last:
                tail_choices = ("次に{n}を実行する。", "あとで{n}を行う。", "次に『{n}』を実行する。", "あとで『{n}』を行う。")
                seg = tail_choices[int(rng.integers(0, len(tail_choices)))].format(n=val)
            else:
                seg = CHUNK_JOIN_VERBS[int(rng.integers(0, len(CHUNK_JOIN_VERBS)))].format(n=val)
        else:
            core = val[:-1] if val.endswith("。") else val
            if is_last:
                seg = core + "。"
            else:
                seg = core + PRIM_CONNECTORS[int(rng.integers(0, len(PRIM_CONNECTORS)))]
        pieces.append(seg)
        cur_len += len(seg)
    return "".join(pieces), starts


def _render_half_masked_clause(
    spec: CompoundRuleSpec,
    mode: str,
    rng: np.random.Generator,
    jp_noise_pool: list[str],
) -> str:
    if mode == "cond_only":
        full = render_compound_clause(spec, split="train", rng=rng, with_period=False)
        # Replace actual rendered action phrase at end with Japanese gibberish
        for a_i in (0, 1):
            ap = render_action_clause(spec.a_idx, a_i)
            if full.endswith(ap):
                noise_a = _rand_word(rng, jp_noise_pool, 6, 14) + "する"
                return full[: -len(ap)] + noise_a
        return full
    # act_only: keep real action, put noise in condition noun
    noise_c = _rand_word(rng, jp_noise_pool, 5, 11) + "のもの"
    act = render_action_clause(spec.a_idx, int(rng.integers(0, 2)))
    f_i = int(rng.integers(0, 2))
    return CLAUSE_FRAMES["pos"][f_i].format(s1=noise_c, act=act)


def _sample_train_batch(
    rng: np.random.Generator,
    batch_size: int,
    max_steps: int,
    jp_noise_pool: list[str],
) -> tuple[list[tuple[list[str], str]], list[list[tuple[str, object]]], list[int], list[list[int]]]:
    inputs: list[tuple[list[str], str]] = []
    targets: list[list[tuple[str, object]]] = []
    n_cl_list: list[int] = []
    starts_list: list[list[int]] = []

    for _ in range(batch_size):
        u = rng.random()
        if u < 0.05:
            pattern: list[str] = []
        elif u < 0.30:
            pattern = ["comp"]
        elif u < 0.56:
            pattern = ["comp", "comp"]
        elif u < 0.68:
            pattern = ["chunk"]
        elif u < 0.90:
            choices = [["chunk", "comp"], ["comp", "chunk"], ["chunk", "chunk"]]
            pattern = choices[int(rng.integers(0, len(choices)))]
        else:
            choices3 = [["chunk", "comp", "comp"], ["comp", "chunk", "comp"], ["comp", "comp", "chunk"]]
            pattern = choices3[int(rng.integers(0, len(choices3)))]

        n_slots = int(rng.integers(8, 16))
        n_c_used = pattern.count("chunk")
        used_names: set[str] = set()
        active_chunks: list[str] = []
        for _c in range(n_c_used):
            for _t in range(20):
                nm = _rand_word(rng, PUA_CHARS, 3, 7)
                if nm not in used_names:
                    used_names.add(nm)
                    active_chunks.append(nm)
                    break

        mem_names = list(active_chunks)
        while len(mem_names) < n_slots:
            dn = _sample_train_distractor(rng, ID_RULE_IDS, active_chunks, used_names)
            used_names.add(dn)
            mem_names.append(dn)
        perm = rng.permutation(len(mem_names))
        mem_names = [mem_names[int(i)] for i in perm]
        name_to_slot = {nm: idx for idx, nm in enumerate(mem_names)}

        clauses: list[tuple[str, str]] = []
        tgt_seq: list[tuple[str, object]] = []
        c_ptr = 0
        for pt in pattern:
            if pt == "chunk":
                nm = active_chunks[c_ptr]
                c_ptr += 1
                clauses.append(("chunk", nm))
                tgt_seq.append(("chunk", name_to_slot[nm]))
            else:
                cat = ALL_LANG_CATS[int(rng.integers(0, len(ALL_LANG_CATS)))]
                spec = _sample_spec_lang_cat(rng, cat, want_ood=False)
                hu = rng.random()
                if hu < 0.74:
                    txt = render_compound_clause(spec, split="train", rng=rng, with_period=False)
                    clauses.append(("comp", txt))
                    tgt_seq.append(("full", spec))
                elif hu < 0.87:
                    txt = _render_half_masked_clause(spec, "cond_only", rng, jp_noise_pool)
                    clauses.append(("comp", txt))
                    tgt_seq.append(("cond_only", spec))
                else:
                    txt = _render_half_masked_clause(spec, "act_only", rng, jp_noise_pool)
                    clauses.append(("comp", txt))
                    tgt_seq.append(("act_only", spec))

        body, starts = _format_body_with_starts(clauses, rng)
        inputs.append((mem_names, body))
        targets.append(tgt_seq)
        n_cl_list.append(len(tgt_seq))
        starts_list.append(starts)

    return inputs, targets, n_cl_list, starts_list


def _spec_to_cond_expr(spec: CompoundRuleSpec, c_bank: torch.Tensor, a_bank: torch.Tensor) -> dict:
    return {
        "z_a": a_bank[spec.a_idx].detach().clone(),
        "lits": [{"z_c": c_bank[lt.c_idx].detach().clone(), "neg": int(lt.neg), "rel_mode": int(lt.rel_mode)} for lt in spec.lits],
        "ops": list(spec.ops),
    }


@torch.no_grad()
def _evaluate_modes(
    enc: CompoundSentenceToProgram,
    pm: ProtoMindV2,
    c_bank: torch.Tensor,
    a_bank: torch.Tensor,
    vocab_idx: dict[str, int],
    want_ood: bool,
    word_split: str,
    seed_offset: int,
    n_episodes: int,
    max_len: int,
    dev: torch.device,
) -> tuple[dict[str, float], int]:
    enc.eval()
    rng = np.random.default_rng(seed_offset)
    n_trunc = 0
    results: dict[str, list[float]] = {
        "comp_lang": [],
        "chunk_reuse_greek": [],
        "swap_both": [],
        "redef_override": [],
        "no_body": [],
    }
    cat_accs: dict[str, list[float]] = {c: [] for c in ALL_LANG_CATS}

    def _sample_query(specs: list[CompoundRuleSpec]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        for _ in range(30):
            g = sample_random_graph(rng)
            y = g.nodes.copy()
            for sp in specs:
                y = apply_compound_rule(sp, y, g.edges, g.node_mask)
            if not np.array_equal(y, g.nodes):
                return (
                    torch.from_numpy(g.nodes).to(dev),
                    torch.from_numpy(g.edges).to(dev),
                    torch.from_numpy(g.node_mask).to(dev),
                    torch.from_numpy(y).to(dev),
                )
        g = sample_random_graph(rng)
        y = g.nodes.copy()
        for sp in specs:
            y = apply_compound_rule(sp, y, g.edges, g.node_mask)
        return (
            torch.from_numpy(g.nodes).to(dev),
            torch.from_numpy(g.edges).to(dev),
            torch.from_numpy(g.node_mask).to(dev),
            torch.from_numpy(y).to(dev),
        )

    def _build_distractors(used: set[str], n_tot: int = 10) -> list[str]:
        out: list[str] = []
        while len(out) < n_tot:
            if rng.random() < 0.6:
                c = _rand_word(rng, GREEK_CHARS, 3, 6)
            else:
                r_d = ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))]
                p = rule_parts(r_d, 0, 0)[int(rng.integers(0, 2))]
                c = p[: min(5, len(p))]
            if c not in used:
                used.add(c)
                out.append(c)
        return out

    def _run_batch(b_in: list[tuple[list[str], str]], mems: list[DynamicChunkMemory], q_list: list[tuple[torch.Tensor, ...]]) -> list[float]:
        nonlocal n_trunc
        ids, codes, segs, grps, schs, mv, nt = collate_memory_and_body(b_in, vocab_idx, max_len, dev, dynamic_pad=True)
        n_trunc += nt
        out = enc(ids, codes, segs, grps, schs, mv)
        accs: list[float] = []
        for i in range(len(b_in)):
            qx, qe, qm, qy = q_list[i]
            items = decode_compound_steps(out, ep_idx=i, chunk_mem=mems[i])
            pred, _, _ = execute_compound_program(pm, items, mems[i], qx, qe, qm)
            accs.append(float(graph_exact_accuracy(pred.unsqueeze(0), qy.unsqueeze(0), qm.unsqueeze(0))[0].item()))
        return accs

    # On test_comp_ood, keep `single` and `neg` on OOD (cond, act) combinations or COMP_OOD categories
    eval_cats = ALL_LANG_CATS if not want_ood else ("rel", "and", "and_not", "nor", "or", "nand", "xor", "rel_logic")
    BS = 32

    # 1. comp_lang (balanced across compound categories, 1-step & 2-step)
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in, b_mem, b_q, b_cat = [], [], [], []
        for k_ep in range(cur_n):
            cat = eval_cats[(start + k_ep) % len(eval_cats)]
            n_st = 1 if rng.random() < 0.55 else 2
            sp1 = _sample_spec_lang_cat(rng, cat, want_ood=want_ood)
            specs = [sp1]
            if n_st == 2:
                cat2 = eval_cats[int(rng.integers(0, len(eval_cats)))]
                specs.append(_sample_spec_lang_cat(rng, cat2, want_ood=want_ood))
            clauses = [("comp", render_compound_clause(sp, split=word_split, rng=rng, with_period=False)) for sp in specs]
            body, _ = _format_body_with_starts(clauses, rng)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            for nm in _build_distractors(set(), 10):
                mem.register_chunk(nm, [ProgramItem("leaf", cond_expr=_spec_to_cond_expr(sp1, c_bank, a_bank))], verify_err=0.0)
            b_in.append((mem.slot_names(), body))
            b_mem.append(mem)
            b_q.append(_sample_query(specs))
            b_cat.append(cat)
        accs = _run_batch(b_in, b_mem, b_q)
        results["comp_lang"].extend(accs)
        for c_nm, a_val in zip(b_cat, accs):
            cat_accs[c_nm].append(a_val)

    # 2. chunk_reuse_greek: [chunk α (compound rule), comp rule2] -> zero-definition Greek chunk + compound seq
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in, b_mem, b_q = [], [], []
        for k_ep in range(cur_n):
            c1 = eval_cats[(start + k_ep) % len(eval_cats)]
            c2 = eval_cats[int(rng.integers(0, len(eval_cats)))]
            sp1 = _sample_spec_lang_cat(rng, c1, want_ood=want_ood)
            sp2 = _sample_spec_lang_cat(rng, c2, want_ood=want_ood)
            nm = _rand_word(rng, GREEK_CHARS, 3, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            all_nm = [nm] + _build_distractors({nm}, 10)
            for idx_p in rng.permutation(len(all_nm)).tolist():
                cur_nm = all_nm[idx_p]
                sp_cur = sp1 if cur_nm == nm else _sample_spec_lang_cat(rng, "and", want_ood=False)
                mem.register_chunk(cur_nm, [ProgramItem("leaf", cond_expr=_spec_to_cond_expr(sp_cur, c_bank, a_bank))], verify_err=0.0)
            sp2_txt = render_compound_clause(sp2, split=word_split, rng=rng, with_period=False)
            seq_c = [("chunk", nm), ("comp", sp2_txt)] if rng.random() < 0.6 else [("comp", sp2_txt), ("chunk", nm)]
            specs_ord = [sp1, sp2] if seq_c[0][0] == "chunk" else [sp2, sp1]
            body, _ = _format_body_with_starts(seq_c, rng)
            b_in.append((mem.slot_names(), body))
            b_mem.append(mem)
            b_q.append(_sample_query(specs_ord))
        results["chunk_reuse_greek"].extend(_run_batch(b_in, b_mem, b_q))

    # 3. swap_both
    n_swap = min(150, n_episodes)
    for start in range(0, n_swap, BS):
        cur_n = min(BS, n_swap - start)
        b_in1, b_in2, b_mem, b_q1, b_q2 = [], [], [], [], []
        for _ in range(cur_n):
            c1 = eval_cats[int(rng.integers(0, len(eval_cats)))]
            c2 = eval_cats[int(rng.integers(0, len(eval_cats)))]
            sp1 = _sample_spec_lang_cat(rng, c1, want_ood=want_ood)
            sp2 = _sample_spec_lang_cat(rng, c2, want_ood=want_ood)
            while sp2 == sp1:
                sp2 = _sample_spec_lang_cat(rng, c2, want_ood=want_ood)
            n1 = _rand_word(rng, GREEK_CHARS, 4, 6)
            n2 = _rand_word(rng, GREEK_CHARS, 4, 6)
            while n2 == n1:
                n2 = _rand_word(rng, GREEK_CHARS, 4, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            all_nm = [n1, n2] + _build_distractors({n1, n2}, 10)
            for idx_p in rng.permutation(len(all_nm)).tolist():
                cur_nm = all_nm[idx_p]
                sp_cur = sp1 if cur_nm == n1 else (sp2 if cur_nm == n2 else _sample_spec_lang_cat(rng, "or", want_ood=False))
                mem.register_chunk(cur_nm, [ProgramItem("leaf", cond_expr=_spec_to_cond_expr(sp_cur, c_bank, a_bank))], verify_err=0.0)
            b1, _ = _format_body_with_starts([("chunk", n1)], rng)
            b2, _ = _format_body_with_starts([("chunk", n2)], rng)
            b_in1.append((mem.slot_names(), b1))
            b_in2.append((mem.slot_names(), b2))
            b_mem.append(mem)
            qx, qe, qm, qy1 = _sample_query([sp1])
            qy2_np = apply_compound_rule(sp2, qx.cpu().numpy(), qe.cpu().numpy(), qm.cpu().numpy().astype(bool))
            b_q1.append((qx, qe, qm, qy1))
            b_q2.append((qx, qe, qm, torch.from_numpy(qy2_np).to(dev)))
        a1 = _run_batch(b_in1, b_mem, b_q1)
        a2 = _run_batch(b_in2, b_mem, b_q2)
        results["swap_both"].extend([float(x > 0.5 and y > 0.5) for x, y in zip(a1, a2)])

    # 4. redef_override & no_body
    for start in range(0, n_swap, BS):
        cur_n = min(BS, n_swap - start)
        b_in_r, b_mem_r, b_q_r = [], [], []
        b_in_n, b_mem_n, b_q_n = [], [], []
        for _ in range(cur_n):
            c1 = eval_cats[int(rng.integers(0, len(eval_cats)))]
            c2 = eval_cats[int(rng.integers(0, len(eval_cats)))]
            sp_old = _sample_spec_lang_cat(rng, c1, want_ood=want_ood)
            sp_new = _sample_spec_lang_cat(rng, c2, want_ood=want_ood)
            while sp_new == sp_old:
                sp_new = _sample_spec_lang_cat(rng, c2, want_ood=want_ood)
            nm = _rand_word(rng, GREEK_CHARS, 4, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            for dn in _build_distractors({nm}, 10):
                mem.register_chunk(dn, [ProgramItem("leaf", cond_expr=_spec_to_cond_expr(sp_old, c_bank, a_bank))], verify_err=0.0)
            mem.register_chunk(nm, [ProgramItem("leaf", cond_expr=_spec_to_cond_expr(sp_old, c_bank, a_bank))], verify_err=0.0)
            mem.register_chunk(nm, [ProgramItem("leaf", cond_expr=_spec_to_cond_expr(sp_new, c_bank, a_bank))], verify_err=0.0)
            br, _ = _format_body_with_starts([("chunk", nm)], rng)
            b_in_r.append((mem.slot_names(), br))
            b_mem_r.append(mem)
            b_q_r.append(_sample_query([sp_new]))

            b_in_n.append((mem.slot_names(), ""))
            b_mem_n.append(mem)
            b_q_n.append(_sample_query([sp_new]))
        results["redef_override"].extend(_run_batch(b_in_r, b_mem_r, b_q_r))
        results["no_body"].extend(_run_batch(b_in_n, b_mem_n, b_q_n))

    enc.train()
    metrics = {k: round(float(np.mean(v)), 4) for k, v in results.items()}
    for c_nm, vals in cat_accs.items():
        if vals:
            metrics[f"cat_{c_nm}"] = round(float(np.mean(vals)), 4)
    return metrics, n_trunc


def main() -> None:
    ck = sys.argv[1]
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 28
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(f"runs/p5_lang_s{seed}")
    eval_test = os.environ.get("EVAL_TEST") == "1"
    eval_ckpt = os.environ.get("EVAL_CKPT")

    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pm_pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
    pm.load_state_dict(pm_pl["model_state"])
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    wp = pm.world_predictor

    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed=seed, dev=dev)

    vocab = build_compound_char_vocab(extra=PHASE5_EXTRA_CHARS, split="train")
    vocab_idx = compound_vocab_dict(vocab)
    jp_noise_pool = [ch for ch in vocab[4:] if ch not in "『』。、はがのをにて"]
    MAXL = 512
    MAX_STEPS = 4

    enc = CompoundSentenceToProgram(
        vocab_size=len(vocab),
        d_model=pm.d_model,
        d_text=128,
        n_bound_layers=2,
        n_read_layers=4,
        n_heads=4,
        max_len=MAXL,
        max_steps=MAX_STEPS,
        rel_pos_max=16,
    ).to(dev)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if eval_ckpt:
        epochs = 0

    base_lr = 8e-4
    eta_min = 3e-5
    flat_ep = 16
    opt = torch.optim.AdamW(enc.parameters(), lr=base_lr, weight_decay=0.01)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx + 1 <= flat_ep or epochs <= flat_ep:
            return 1.0
        progress = min(1.0, max(0.0, (ep_idx + 1 - flat_ep) / max(1, epochs - flat_ep)))
        min_ratio = eta_min / base_lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    rng = np.random.default_rng(seed + 505)
    BS = 32
    STEPS_PER_EP = 180
    best_score = -1.0
    hist: list[dict] = []
    total_train_trunc = 0

    for ep in range(1, epochs + 1):
        enc.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tot_loss = 0.0

        for _step in range(STEPS_PER_EP):
            inputs, targets, n_cl, starts_list = _sample_train_batch(rng, BS, MAX_STEPS, jp_noise_pool)
            ids, codes, segs, grps, schs, mv, n_tr = collate_memory_and_body(inputs, vocab_idx, MAXL, dev, dynamic_pad=True)
            total_train_trunc += n_tr

            out = enc(ids, codes, segs, grps, schs, mv)

            # 1. Step mode CE (EMPTY=0, DIRECT=1, CHUNK=2) for t <= n_cl
            t_idx = torch.arange(MAX_STEPS, device=dev).unsqueeze(0).expand(BS, MAX_STEPS)
            n_cl_t = torch.tensor(n_cl, dtype=torch.long, device=dev).unsqueeze(1)
            mode_active = t_idx <= n_cl_t
            mode_tgt = torch.full((BS, MAX_STEPS), STEP_EMPTY, dtype=torch.long, device=dev)

            ptr_mask = torch.zeros((BS, MAX_STEPS), dtype=torch.bool, device=dev)
            ptr_tgt = torch.zeros((BS, MAX_STEPS), dtype=torch.long, device=dev)

            dir_cond_rows: list[tuple[int, int, CompoundRuleSpec, str]] = []
            dir_act_rows: list[tuple[int, int, CompoundRuleSpec, str]] = []
            ce_items: list[tuple[int, int, CompoundRuleSpec, str]] = []

            for bi in range(BS):
                for t, (kind, val) in enumerate(targets[bi]):
                    if kind == "chunk":
                        mode_tgt[bi, t] = STEP_CHUNK
                        ptr_mask[bi, t] = True
                        ptr_tgt[bi, t] = int(val)
                    else:
                        assert isinstance(val, CompoundRuleSpec)
                        mode_tgt[bi, t] = STEP_DIRECT
                        if kind in ("full", "cond_only"):
                            dir_cond_rows.append((bi, t, val, kind))
                        if kind in ("full", "act_only"):
                            dir_act_rows.append((bi, t, val, kind))
                        ce_items.append((bi, t, val, kind))

            l_mode = F.cross_entropy(out["step_mode_logits"][mode_active], mode_tgt[mode_active])
            l_ptr = F.cross_entropy(out["chunk_ptr_logits"][ptr_mask], ptr_tgt[ptr_mask]) if bool(ptr_mask.any()) else torch.zeros((), device=dev)

            # 2. Disentangled action loss
            if dir_act_rows:
                abis = torch.tensor([x[0] for x in dir_act_rows], device=dev)
                ats = torch.tensor([x[1] for x in dir_act_rows], device=dev)
                aids = torch.tensor([x[2].a_idx for x in dir_act_rows], device=dev)
                l_act_cos = (1.0 - F.cosine_similarity(out["z_a_pred"][abis, ats], a_bank[aids], dim=-1)).mean()
            else:
                l_act_cos = torch.zeros((), device=dev)

            # 3. Structured compound condition losses (op, lit1, lit2)
            if dir_cond_rows:
                cbis = torch.tensor([x[0] for x in dir_cond_rows], device=dev)
                cts = torch.tensor([x[1] for x in dir_cond_rows], device=dev)
                specs_c = [x[2] for x in dir_cond_rows]
                op_tgt = torch.tensor([sp.ops[0] if sp.ops else OP_SINGLE for sp in specs_c], dtype=torch.long, device=dev)
                l_op = F.cross_entropy(out["op_logits"][cbis, cts], op_tgt)

                c1_idx = torch.tensor([sp.lits[0].c_idx for sp in specs_c], dtype=torch.long, device=dev)
                neg1_tgt = torch.tensor([float(sp.lits[0].neg) for sp in specs_c], device=dev)
                rel1_tgt = torch.tensor([sp.lits[0].rel_mode for sp in specs_c], dtype=torch.long, device=dev)
                l_lit1 = (
                    (1.0 - F.cosine_similarity(out["lit1_z_c"][cbis, cts], c_bank[c1_idx], dim=-1)).mean()
                    + 0.4 * F.binary_cross_entropy_with_logits(out["lit1_neg_logit"][cbis, cts], neg1_tgt)
                    + 0.4 * F.cross_entropy(out["lit1_rel_logits"][cbis, cts], rel1_tgt)
                )

                two_idx = [j for j, sp in enumerate(specs_c) if len(sp.lits) >= 2]
                if two_idx:
                    tw = torch.tensor(two_idx, dtype=torch.long, device=dev)
                    tbis, tts = cbis[tw], cts[tw]
                    c2_idx = torch.tensor([specs_c[j].lits[1].c_idx for j in two_idx], dtype=torch.long, device=dev)
                    neg2_tgt = torch.tensor([float(specs_c[j].lits[1].neg) for j in two_idx], device=dev)
                    rel2_tgt = torch.tensor([specs_c[j].lits[1].rel_mode for j in two_idx], dtype=torch.long, device=dev)
                    l_lit2 = (
                        (1.0 - F.cosine_similarity(out["lit2_z_c"][tbis, tts], c_bank[c2_idx], dim=-1)).mean()
                        + 0.4 * F.binary_cross_entropy_with_logits(out["lit2_neg_logit"][tbis, tts], neg2_tgt)
                        + 0.4 * F.cross_entropy(out["lit2_rel_logits"][tbis, tts], rel2_tgt)
                    )
                else:
                    l_lit2 = torch.zeros((), device=dev)
            else:
                l_op = torch.zeros((), device=dev)
                l_lit1 = torch.zeros((), device=dev)
                l_lit2 = torch.zeros((), device=dev)

            # 4. End-to-end differentiable execution CE through frozen world_predictor
            if ce_items:
                gxs, ges, gms, gys = [], [], [], []
                m1_list, m2_list, op_p_list, za_list = [], [], [], []
                for bi, t, sp, mode in ce_items:
                    gx_k, ge_k, gm_k, gy_k = _sample_compound_active_board(rng, sp, dev)
                    gxs.append(gx_k)
                    ges.append(ge_k)
                    gms.append(gm_k)
                    gys.append(gy_k)
                gx_b = torch.stack(gxs)
                ge_b = torch.stack(ges)
                gm_b = torch.stack(gms).bool()
                gy_b = torch.stack(gys)
                with torch.no_grad():
                    qf_b = encode_phi_q(wp, gx_b, ge_b, gm_b)

                M_ce = len(ce_items)
                zc1_b = torch.stack([
                    out["lit1_z_c"][bi, t] if md != "act_only" else c_bank[sp.lits[0].c_idx]
                    for bi, t, sp, md in ce_items
                ])
                neg1_b = torch.stack([
                    torch.sigmoid(out["lit1_neg_logit"][bi, t]) if md != "act_only" else torch.tensor(float(sp.lits[0].neg), device=dev)
                    for bi, t, sp, md in ce_items
                ])
                rel1_b = torch.stack([
                    F.softmax(out["lit1_rel_logits"][bi, t], dim=-1)
                    if md != "act_only"
                    else F.one_hot(torch.tensor(sp.lits[0].rel_mode, device=dev), num_classes=11).float()
                    for bi, t, sp, md in ce_items
                ])
                m1_b = eval_literal_soft(wp, qf_b, ge_b, gm_b, zc1_b, neg1_b, rel1_b)

                zc2_b = torch.stack([
                    (out["lit2_z_c"][bi, t] if len(sp.lits) >= 2 else out["lit1_z_c"][bi, t])
                    if md != "act_only"
                    else c_bank[sp.lits[1].c_idx if len(sp.lits) >= 2 else sp.lits[0].c_idx]
                    for bi, t, sp, md in ce_items
                ])
                neg2_b = torch.stack([
                    (torch.sigmoid(out["lit2_neg_logit"][bi, t]) if len(sp.lits) >= 2 else torch.sigmoid(out["lit1_neg_logit"][bi, t]))
                    if md != "act_only"
                    else torch.tensor(float(sp.lits[1].neg if len(sp.lits) >= 2 else sp.lits[0].neg), device=dev)
                    for bi, t, sp, md in ce_items
                ])
                rel2_b = torch.stack([
                    (F.softmax(out["lit2_rel_logits"][bi, t], dim=-1) if len(sp.lits) >= 2 else F.softmax(out["lit1_rel_logits"][bi, t], dim=-1))
                    if md != "act_only"
                    else F.one_hot(torch.tensor(sp.lits[1].rel_mode if len(sp.lits) >= 2 else sp.lits[0].rel_mode, device=dev), num_classes=11).float()
                    for bi, t, sp, md in ce_items
                ])
                m2_b = eval_literal_soft(wp, qf_b, ge_b, gm_b, zc2_b, neg2_b, rel2_b)

                op_b = torch.stack([
                    F.softmax(out["op_logits"][bi, t], dim=-1)
                    if md != "act_only"
                    else F.one_hot(torch.tensor(sp.ops[0] if sp.ops else OP_SINGLE, device=dev), num_classes=4).float()
                    for bi, t, sp, md in ce_items
                ])
                m_comb = combine_logic_masks_soft(m1_b, m2_b, op_b, gm_b)

                za_b = torch.stack([
                    out["z_a_pred"][bi, t] if md != "cond_only" else a_bank[sp.a_idx]
                    for bi, t, sp, md in ce_items
                ])
                p_act = eval_action_probs(wp, gx_b, ge_b, gm_b, za_b)
                lg_e2e = blend_mask_and_action(gx_b, m_comb, p_act)
                l_ce = graph_ce_loss(lg_e2e, gy_b, gx_b, gm_b, change_weight=3.0)
            else:
                l_ce = torch.zeros((), device=dev)

            # 5. Exact clause boundary loss
            body_mask = (ids != 0) & (segs == 1)
            bound_tgt = torch.zeros_like(out["bound_logits"])
            for bi in range(BS):
                b_pos = body_mask[bi].nonzero(as_tuple=True)[0]
                if len(b_pos) > 0:
                    body_start = int(b_pos[0].item())
                    for c_off in starts_list[bi]:
                        if body_start + c_off < ids.shape[1]:
                            bound_tgt[bi, body_start + c_off] = 1.0
            l_bound_bce = F.binary_cross_entropy_with_logits(
                out["bound_logits"][body_mask],
                bound_tgt[body_mask],
                pos_weight=torch.tensor(20.0, device=dev),
            )
            tgt_bounds = (n_cl_t.squeeze(1) - 1).clamp(min=0).float()
            l_bound_cnt = 0.1 * F.mse_loss(out["bound_count"], tgt_bounds)

            loss = (
                0.7 * l_mode
                + 1.0 * l_ptr
                + 0.6 * l_act_cos
                + 0.5 * l_op
                + 0.6 * l_lit1
                + 0.6 * l_lit2
                + 1.0 * l_ce
                + 1.0 * l_bound_bce
                + l_bound_cnt
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss)

        sched.step()
        if ep in (16, 22) or ep == epochs:
            vm, n_val_tr = _evaluate_modes(
                enc, pm, c_bank, a_bank, vocab_idx,
                want_ood=False, word_split="train",
                seed_offset=95000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
            )
            score = (
                0.30 * vm["comp_lang"]
                + 0.25 * vm["chunk_reuse_greek"]
                + 0.20 * vm["swap_both"]
                + 0.20 * vm["redef_override"]
                - 0.50 * max(0.0, vm["no_body"] - 0.05)
            )
            peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0
            row = {
                "ep": ep,
                "loss": round(tot_loss / STEPS_PER_EP, 4),
                "score": round(score, 4),
                "truncation_count": n_val_tr + total_train_trunc,
                "peak_vram_gb": peak_gb,
                **vm,
            }
            hist.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if score > best_score:
                best_score = score
                atomic_save_checkpoint({
                    "version": "p5_lang_v1",
                    "teacher": ck,
                    "seed": seed,
                    "epoch": ep,
                    "vocab": vocab,
                    "max_len": MAXL,
                    "max_steps": MAX_STEPS,
                    "d_model": pm.d_model,
                    "d_text": 128,
                    "n_bound_layers": 2,
                    "n_read_layers": 4,
                    "rel_pos_max": 16,
                    "model_state": enc.state_dict(),
                    "c_bank": c_bank.cpu(),
                    "a_bank": a_bank.cpu(),
                    "val_metrics": vm,
                }, out_dir / "best.pt")

    if not eval_ckpt:
        atomic_save_checkpoint({
            "version": "p5_lang_v1",
            "teacher": ck,
            "seed": seed,
            "epoch": epochs,
            "vocab": vocab,
            "max_len": MAXL,
            "max_steps": MAX_STEPS,
            "d_model": pm.d_model,
            "d_text": 128,
            "n_bound_layers": 2,
            "n_read_layers": 4,
            "rel_pos_max": 16,
            "model_state": enc.state_dict(),
            "c_bank": c_bank.cpu(),
            "a_bank": a_bank.cpu(),
        }, out_dir / "last.pt")

    best_pl = torch.load(eval_ckpt if eval_ckpt else (out_dir / "best.pt"), map_location=dev, weights_only=False)
    enc.load_state_dict(best_pl["model_state"])
    val_best, val_trunc = _evaluate_modes(
        enc, pm, c_bank, a_bank, vocab_idx,
        want_ood=False, word_split="train",
        seed_offset=95000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
    )
    res: dict = {
        "version": "p5_lang_v1",
        "seed": seed,
        "teacher": ck,
        "params": sum(p.numel() for p in enc.parameters()),
        "best_epoch": best_pl.get("epoch"),
        "truncation_count": val_trunc + total_train_trunc,
        "sec": round(time.time() - t0, 1),
        "hist": hist,
        "val_best": val_best,
    }
    if eval_test:
        test_id, t1 = _evaluate_modes(
            enc, pm, c_bank, a_bank, vocab_idx,
            want_ood=False, word_split="train",
            seed_offset=115000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
        )
        test_comp, t2 = _evaluate_modes(
            enc, pm, c_bank, a_bank, vocab_idx,
            want_ood=True, word_split="train",
            seed_offset=125000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
        )
        res["test_id"] = test_id
        res["test_comp_ood"] = test_comp
        res["truncation_count"] = int(res["truncation_count"]) + t1 + t2

    print(json.dumps(res, ensure_ascii=False), flush=True)
    out_json = out_dir / ("eval_test.json" if eval_ckpt else "result.json")
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    main()
