"""Phase 4 Milestone 4B (Task 4-6): Train & evaluate `SequentialSentenceToProgram`.

Trains pure-neural compositional multi-step language understanding against frozen Phase 2 `g15`
(`ProtoMindV2`) on `ID_RULE_IDS` (`split="train"` wording + synthetic non-Greek chunk names +
hard overlapping distractor slots). Zero regex, zero dictionary parsing, zero Comp-OOD rule/heldout
leakage. Calibrated `val` gate runs with `EVAL_TEST=0`; `EVAL_TEST=1` evaluates `test_id` & `test_comp_ood`.

Run:
  EVAL_TEST=0 python -X utf8 train_phase4_lang.py runs/p2_full_protomind_sess_g15_s42/last.pt 42 35 runs/p4_lang_s42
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
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS, sample_random_graph
from env_graph.language import (
    JOINERS,
    build_char_vocab,
    rule_parts,
    rule_sentences,
)
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, NUM_ACTIONS, NUM_KNOWN_RULES, apply_known_rule
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.graph_common import graph_ce_loss, graph_exact_accuracy, predict_graph_from_logits
from models.multistep_wm import MultiStepWorkingMemory
from models.program_language import (
    PHASE4_EXTRA_CHARS,
    SequentialSentenceToProgram,
    collate_memory_and_body,
    decode_program_steps,
    execute_leaf_program,
)
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed

PUA_CHARS = [chr(0xE000 + i) for i in range(64)]
GREEK_CHARS = [chr(0x03B1 + i) for i in range(24)]

CHUNK_SOLO_VERBS = ("{n}を実行する。", "{n}を行う。")
CHUNK_JOIN_VERBS = ("{n}をしてから、", "{n}のあとで、", "{n}を実行してから、", "{n}を行い、次に")
PRIM_CONNECTORS = ("。次に、", "。それから、", "。あとで、", "、次に", "、それから")


def _cos_dist_factorized(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dh = pred.shape[-1] // 2
    return (
        0.5 * (1.0 - F.cosine_similarity(pred[..., :dh], target[..., :dh], dim=-1))
        + 0.5 * (1.0 - F.cosine_similarity(pred[..., dh:], target[..., dh:], dim=-1))
    )


def _rand_word(rng: np.random.Generator, pool: list[str], lo: int = 3, hi: int = 8) -> str:
    ln = int(rng.integers(lo, hi + 1))
    return "".join(pool[int(i)] for i in rng.integers(0, len(pool), ln))


def _sample_rule_active_board(
    rng: np.random.Generator,
    rule_id: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a random board for `rule_id` (resampling up to 10x for non-noop) -> `(gx, ge, gm, gy)`."""
    g = sample_random_graph(rng)
    y_np = apply_known_rule(rule_id, g.nodes, g.edges, g.node_mask)
    for _ in range(9):
        if not np.array_equal(y_np, g.nodes):
            break
        g = sample_random_graph(rng)
        y_np = apply_known_rule(rule_id, g.nodes, g.edges, g.node_mask)
    return (
        torch.from_numpy(g.nodes).to(dev),
        torch.from_numpy(g.edges).to(dev),
        torch.from_numpy(g.node_mask).to(dev),
        torch.from_numpy(y_np).to(dev),
    )


@torch.no_grad()
def _precompute_rule_teachers(
    pm: ProtoMindV2,
    wm: MultiStepWorkingMemory,
    seed: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute canonical factorized `z_dir_bank` (`z_win` mean) and crisp `z_exec_bank` for rules 0..279."""
    rng = np.random.default_rng(seed + 10007)
    D = wm.d_model
    z_dir_bank = torch.zeros((NUM_KNOWN_RULES, D), device=dev)
    z_exec_bank = torch.zeros((NUM_KNOWN_RULES, D), device=dev)
    M_EP = 8
    M_EX = 4
    K = 4
    N = 8
    for r in range(NUM_KNOWN_RULES):
        sx = torch.zeros((M_EP, K, N, NUM_ATTRS), dtype=torch.long, device=dev)
        sy = torch.zeros((M_EP, K, N, NUM_ATTRS), dtype=torch.long, device=dev)
        se = torch.zeros((M_EP, K, N, N), dtype=torch.long, device=dev)
        sm = torch.zeros((M_EP, K, N), dtype=torch.bool, device=dev)
        for m in range(M_EP):
            for k in range(K):
                g = sample_random_graph(rng)
                for _ in range(20):
                    y_np = apply_known_rule(r, g.nodes, g.edges, g.node_mask)
                    if not np.array_equal(y_np, g.nodes):
                        break
                    g = sample_random_graph(rng)
                sx[m, k] = torch.from_numpy(g.nodes)
                sy[m, k] = torch.from_numpy(apply_known_rule(r, g.nodes, g.edges, g.node_mask))
                se[m, k] = torch.from_numpy(g.edges)
                sm[m, k] = torch.from_numpy(g.node_mask)
        o = pm(sx, sy, se, sm, sx[:, 0], se[:, 0], sm[:, 0], use_memory=False)
        z_dir_bank[r] = o["z_win"].mean(dim=0)
        zr, serr, _ = wm.solve_one_step(sx[:M_EX], sy[:M_EX], se[:M_EX], sm[:M_EX])
        z_exec_bank[r] = zr[int(serr.argmin().item())]
    return z_dir_bank, z_exec_bank


def _sample_train_distractor(rng: np.random.Generator, id_rules: list[int], train_chunks: list[str], used: set[str]) -> str:
    """Sample hard overlapping non-Greek distractors (PUA, partial-match prefixes, or train Japanese chunks)."""
    for _ in range(40):
        u = rng.random()
        if u < 0.45:
            cand = _rand_word(rng, PUA_CHARS, 3, 9)
        elif u < 0.70 and train_chunks:
            base = train_chunks[int(rng.integers(0, len(train_chunks)))]
            # Share a 1-2 char prefix/suffix overlap to harden CharMatch discrimination
            prefix = base[: min(2, len(base))]
            cand = prefix + _rand_word(rng, PUA_CHARS, 2, 5)
        else:
            # Japanese snippet from train templates (tests full-slot coverage f4 vs partial substring in body)
            r_d = id_rules[int(rng.integers(0, len(id_rules)))]
            part = rule_parts(r_d, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[int(rng.integers(0, 2))]
            sub_len = min(len(part), int(rng.integers(3, 6)))
            start = int(rng.integers(0, max(1, len(part) - sub_len + 1)))
            cand = part[start : start + sub_len] + _rand_word(rng, ["作業", "手順", "操作", "A", "B", "1", "2"], 1, 2) if False else part[start : start + sub_len]
            if len(cand) < 3:
                cand = part[: min(5, len(part))]
        if cand and cand not in used:
            return cand
    return _rand_word(rng, PUA_CHARS, 6, 10)


def _format_sequence_body_with_starts(clauses: list[tuple[str, str]], rng: np.random.Generator) -> tuple[str, list[int]]:
    """Render clauses into sequential Japanese and return `(text, clause_start_offsets_for_idx>=1)`."""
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
            seg = (CHUNK_SOLO_VERBS if is_last else CHUNK_JOIN_VERBS)[int(rng.integers(0, 2 if is_last else len(CHUNK_JOIN_VERBS)))].format(n=val)
        else:
            core = val[:-1] if val.endswith("。") else val
            if is_last:
                seg = core + "。"
            else:
                conn = PRIM_CONNECTORS[int(rng.integers(0, len(PRIM_CONNECTORS)))]
                seg = core + conn
        pieces.append(seg)
        cur_len += len(seg)
    return "".join(pieces), starts


def _format_sequence_body(clauses: list[tuple[str, str]], rng: np.random.Generator) -> str:
    """Render `(kind in {'prim','chunk'}, text_without_period_or_name)` into natural sequential Japanese."""
    body, _ = _format_sequence_body_with_starts(clauses, rng)
    return body


def _sample_train_batch(
    rng: np.random.Generator,
    batch_size: int,
    id_rules: list[int],
    id_sents_train: dict[int, list[str]],
    max_steps: int,
    jp_noise_pool: list[str] | None = None,
) -> tuple[list[tuple[list[str], str]], list[list[tuple[str, int]]], list[int], list[list[int]]]:
    """Build synthetic multi-step language batch with strictly `ID_RULE_IDS` + non-Greek memory slots."""
    inputs: list[tuple[list[str], str]] = []
    targets: list[list[tuple[str, int]]] = []  # ("prim", rule_id) or ("chunk", slot_idx)
    n_clauses_list: list[int] = []
    starts_list: list[list[int]] = []

    for _ in range(batch_size):
        u = rng.random()
        if u < 0.05:
            pattern = []  # empty body -> halt at t=0
        elif u < 0.10:
            pattern = ["prim"]
        elif u < 0.45:
            ln = 2 if rng.random() < 0.55 else 3
            pattern = ["prim"] * ln
        elif u < 0.60:
            pattern = ["chunk"]
        elif u < 0.82:
            choices = [["chunk", "prim"], ["prim", "chunk"], ["chunk", "chunk"]]
            pattern = choices[int(rng.integers(0, len(choices)))]
        else:
            choices3 = [
                ["chunk", "prim", "prim"],
                ["prim", "chunk", "prim"],
                ["prim", "prim", "chunk"],
                ["chunk", "chunk", "prim"],
            ]
            pattern = choices3[int(rng.integers(0, len(choices3)))]

        n_slots = int(rng.integers(8, 17))
        n_c_used = pattern.count("chunk")
        used_names: set[str] = set()
        active_chunk_names: list[str] = []
        for _c in range(n_c_used):
            for _t in range(20):
                pool = PUA_CHARS
                nm = _rand_word(rng, pool, 3, 7)
                if nm not in used_names:
                    used_names.add(nm)
                    active_chunk_names.append(nm)
                    break

        mem_names = list(active_chunk_names)
        while len(mem_names) < n_slots:
            dn = _sample_train_distractor(rng, id_rules, active_chunk_names, used_names)
            used_names.add(dn)
            mem_names.append(dn)
        perm = rng.permutation(len(mem_names))
        mem_names = [mem_names[int(i)] for i in perm]
        name_to_slot = {nm: idx for idx, nm in enumerate(mem_names)}

        clauses: list[tuple[str, str]] = []
        tgt_seq: list[tuple[str, int]] = []
        c_ptr = 0
        for p_type in pattern:
            if p_type == "chunk":
                nm = active_chunk_names[c_ptr]
                c_ptr += 1
                clauses.append(("chunk", nm))
                tgt_seq.append(("chunk", name_to_slot[nm]))
            else:
                r = id_rules[int(rng.integers(0, len(id_rules)))]
                hu = rng.random()
                if hu < 0.70:
                    sents = id_sents_train[r]
                    txt = sents[int(rng.integers(0, len(sents)))]
                    clauses.append(("prim", txt))
                    tgt_seq.append(("prim", r))
                elif hu < 0.85:
                    c_phr, _ = rule_parts(r, int(rng.integers(0, 2)), int(rng.integers(0, 2)))
                    use_jp = bool(jp_noise_pool) and rng.random() < 0.5
                    noise_a = _rand_word(rng, jp_noise_pool, 6, 16) if use_jp else _rand_word(rng, PUA_CHARS, 4, 12)
                    joiner = JOINERS[int(rng.integers(0, 2))]
                    clauses.append(("prim", joiner.format(c=c_phr, a=noise_a)))
                    tgt_seq.append(("prim_cond_only", r))
                else:
                    _, a_phr = rule_parts(r, int(rng.integers(0, 2)), int(rng.integers(0, 2)))
                    use_jp = bool(jp_noise_pool) and rng.random() < 0.5
                    noise_c = (_rand_word(rng, jp_noise_pool, 4, 12) if use_jp else _rand_word(rng, PUA_CHARS, 4, 10)) + "は"
                    joiner = JOINERS[int(rng.integers(0, 2))]
                    clauses.append(("prim", joiner.format(c=noise_c, a=a_phr)))
                    tgt_seq.append(("prim_act_only", r))

        body, starts = _format_sequence_body_with_starts(clauses, rng)
        inputs.append((mem_names, body))
        targets.append(tgt_seq)
        n_clauses_list.append(len(tgt_seq))
        starts_list.append(starts)

    return inputs, targets, n_clauses_list, starts_list


@torch.no_grad()
def _evaluate_modes(
    enc: SequentialSentenceToProgram,
    pm: ProtoMindV2,
    z_bank: torch.Tensor,
    vocab_idx: dict[str, int],
    rule_pool: list[int],
    sents_by_rule: dict[int, list[str]],
    seed_offset: int,
    n_episodes: int,
    max_len: int,
    dev: torch.device,
) -> tuple[dict[str, float], int]:
    """Deterministic anti-shortcut evaluation across all Milestone 4B behavioral modes."""
    enc.eval()
    rng = np.random.default_rng(seed_offset)
    n_trunc = 0
    results: dict[str, list[float]] = {
        "lang_seq_23": [],
        "chunk_reuse_greek": [],
        "chunk_level2_4step": [],
        "swap_both": [],
        "redef_override": [],
        "no_body": [],
    }

    def _pick_rules(k: int) -> list[int]:
        return [rule_pool[int(rng.integers(0, len(rule_pool)))] for _ in range(k)]

    def _sample_changed_query(rules_flat: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        for _ in range(30):
            g = sample_random_graph(rng)
            y = g.nodes.copy()
            for r in rules_flat:
                y = apply_known_rule(r, y, g.edges, g.node_mask)
            if not np.array_equal(y, g.nodes):
                return (
                    torch.from_numpy(g.nodes).to(dev),
                    torch.from_numpy(g.edges).to(dev),
                    torch.from_numpy(g.node_mask).to(dev),
                    torch.from_numpy(y).to(dev),
                )
        g = sample_random_graph(rng)
        y = g.nodes.copy()
        for r in rules_flat:
            y = apply_known_rule(r, y, g.edges, g.node_mask)
        return (
            torch.from_numpy(g.nodes).to(dev),
            torch.from_numpy(g.edges).to(dev),
            torch.from_numpy(g.node_mask).to(dev),
            torch.from_numpy(y).to(dev),
        )

    def _build_distractors(used: set[str], n_tot: int = 12) -> list[str]:
        out: list[str] = []
        while len(out) < n_tot:
            if rng.random() < 0.6:
                c = _rand_word(rng, GREEK_CHARS, 3, 7)
            else:
                r_d = ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))]
                p = rule_parts(r_d, 0, 0)[int(rng.integers(0, 2))]
                c = p[: min(5, len(p))]
            if c not in used:
                used.add(c)
                out.append(c)
        return out

    def _run_batch(batch_inputs: list[tuple[list[str], str]], mems: list[DynamicChunkMemory], q_tuples: list[tuple[torch.Tensor, ...]]) -> list[float]:
        nonlocal n_trunc
        ids, codes, segs, grps, schs, mv, nt = collate_memory_and_body(batch_inputs, vocab_idx, max_len, dev, dynamic_pad=True)
        n_trunc += nt
        out = enc(ids, codes, segs, grps, schs, mv)
        accs: list[float] = []
        for i in range(len(batch_inputs)):
            qx, qe, qm, qy = q_tuples[i]
            leaves, _, _ = decode_program_steps(out, mems[i], ep_idx=i)
            q_pred = execute_leaf_program(pm.world_predictor, qx, qe, qm, leaves)
            acc = float(graph_exact_accuracy(q_pred.unsqueeze(0), qy.unsqueeze(0), qm.unsqueeze(0))[0].item())
            accs.append(acc)
        return accs

    BS = 32
    # 1. lang_seq_23 (2-3 pure-primitive clauses with distractor memory)
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in, b_mem, b_q = [], [], []
        for _ in range(cur_n):
            k = 2 if rng.random() < 0.5 else 3
            rs = _pick_rules(k)
            clauses = [("prim", sents_by_rule[r][int(rng.integers(0, len(sents_by_rule[r])))]) for r in rs]
            mem = DynamicChunkMemory(d_model=pm.d_model)
            for nm in _build_distractors(set(), 12):
                mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[ID_RULE_IDS[0]])], verify_err=0.0)
            b_in.append((mem.slot_names(), _format_sequence_body(clauses, rng)))
            b_mem.append(mem)
            b_q.append(_sample_changed_query(rs))
        results["lang_seq_23"].extend(_run_batch(b_in, b_mem, b_q))

    # 2. chunk_reuse_greek: Turn 2 Greek chunk (2 leaves) + 1 primitive -> 3-step exact match
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in, b_mem, b_q = [], [], []
        for _ in range(cur_n):
            rs = _pick_rules(3)
            c_name = _rand_word(rng, GREEK_CHARS, 3, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            d_names = _build_distractors({c_name}, 12)
            names = [c_name] + d_names
            perm = rng.permutation(len(names))
            for idx_p in perm.tolist():
                nm = names[idx_p]
                if nm == c_name:
                    mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[rs[0]]), ProgramItem("leaf", z=z_bank[rs[1]])], verify_err=0.0)
                else:
                    mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[ID_RULE_IDS[0]])], verify_err=0.0)
            r3_txt = sents_by_rule[rs[2]][int(rng.integers(0, len(sents_by_rule[rs[2]])))]
            clauses = [("chunk", c_name), ("prim", r3_txt)] if rng.random() < 0.7 else [("prim", r3_txt), ("chunk", c_name)]
            rs_exec = rs if clauses[0][0] == "chunk" else [rs[2], rs[0], rs[1]]
            b_in.append((mem.slot_names(), _format_sequence_body(clauses, rng)))
            b_mem.append(mem)
            b_q.append(_sample_changed_query(rs_exec))
        results["chunk_reuse_greek"].extend(_run_batch(b_in, b_mem, b_q))

    # 3. chunk_level2_4step: δζ = [αβγ, r3] + r4 -> 4-step concretize rollout
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in, b_mem, b_q = [], [], []
        for _ in range(cur_n):
            rs = _pick_rules(4)
            n_l1 = _rand_word(rng, GREEK_CHARS, 3, 6)
            n_l2 = _rand_word(rng, GREEK_CHARS, 3, 6)
            while n_l2 == n_l1:
                n_l2 = _rand_word(rng, GREEK_CHARS, 3, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            for nm in _build_distractors({n_l1, n_l2}, 6):
                mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[ID_RULE_IDS[0]])], verify_err=0.0)
            _, s_l1 = mem.register_chunk(n_l1, [ProgramItem("leaf", z=z_bank[rs[0]]), ProgramItem("leaf", z=z_bank[rs[1]])], verify_err=0.0)
            mem.register_chunk(n_l2, [ProgramItem("chunk_ref", ref_slot_id=s_l1), ProgramItem("leaf", z=z_bank[rs[2]])], verify_err=0.0)
            for nm in _build_distractors(set(mem.slot_names()), 6):
                mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[ID_RULE_IDS[0]])], verify_err=0.0)
            r4_txt = sents_by_rule[rs[3]][int(rng.integers(0, len(sents_by_rule[rs[3]])))]
            body = _format_sequence_body([("chunk", n_l2), ("prim", r4_txt)], rng)
            b_in.append((mem.slot_names(), body))
            b_mem.append(mem)
            b_q.append(_sample_changed_query(rs))
        results["chunk_level2_4step"].extend(_run_batch(b_in, b_mem, b_q))

    # 4. swap_both: fixed 14-slot memory containing n1 and n2; test both bodies on same query
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in1, b_in2, b_mem, b_q1, b_q2 = [], [], [], [], []
        for _ in range(cur_n):
            rs1 = _pick_rules(2)
            rs2 = _pick_rules(2)
            while rs2 == rs1:
                rs2 = _pick_rules(2)
            n1 = _rand_word(rng, GREEK_CHARS, 4, 6)
            n2 = _rand_word(rng, GREEK_CHARS, 4, 6)
            while n2 == n1:
                n2 = _rand_word(rng, GREEK_CHARS, 4, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            all_nm = [n1, n2] + _build_distractors({n1, n2}, 12)
            for idx_p in rng.permutation(len(all_nm)).tolist():
                nm = all_nm[idx_p]
                if nm == n1:
                    mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[rs1[0]]), ProgramItem("leaf", z=z_bank[rs1[1]])], verify_err=0.0)
                elif nm == n2:
                    mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[rs2[0]]), ProgramItem("leaf", z=z_bank[rs2[1]])], verify_err=0.0)
                else:
                    mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[ID_RULE_IDS[0]])], verify_err=0.0)
            names = mem.slot_names()
            b_in1.append((names, _format_sequence_body([("chunk", n1)], rng)))
            b_in2.append((names, _format_sequence_body([("chunk", n2)], rng)))
            b_mem.append(mem)
            qx, qe, qm, qy1 = _sample_changed_query(rs1)
            qy2_np = qx.cpu().numpy()
            for r in rs2:
                qy2_np = apply_known_rule(r, qy2_np, qe.cpu().numpy(), qm.cpu().numpy().astype(bool))
            b_q1.append((qx, qe, qm, qy1))
            b_q2.append((qx, qe, qm, torch.from_numpy(qy2_np).to(dev)))
        a1 = _run_batch(b_in1, b_mem, b_q1)
        a2 = _run_batch(b_in2, b_mem, b_q2)
        results["swap_both"].extend([float(x > 0.5 and y > 0.5) for x, y in zip(a1, a2)])

    # 5. redef_override & no_body
    for start in range(0, n_episodes, BS):
        cur_n = min(BS, n_episodes - start)
        b_in_r, b_mem_r, b_q_r = [], [], []
        b_in_n, b_mem_n, b_q_n = [], [], []
        for _ in range(cur_n):
            rs_old = _pick_rules(2)
            rs_new = _pick_rules(2)
            while rs_new == rs_old:
                rs_new = _pick_rules(2)
            nm = _rand_word(rng, GREEK_CHARS, 4, 6)
            mem = DynamicChunkMemory(d_model=pm.d_model)
            for dn in _build_distractors({nm}, 13):
                mem.register_chunk(dn, [ProgramItem("leaf", z=z_bank[ID_RULE_IDS[0]])], verify_err=0.0)
            mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[rs_old[0]]), ProgramItem("leaf", z=z_bank[rs_old[1]])], verify_err=0.0)
            mem.register_chunk(nm, [ProgramItem("leaf", z=z_bank[rs_new[0]]), ProgramItem("leaf", z=z_bank[rs_new[1]])], verify_err=0.0)
            b_in_r.append((mem.slot_names(), _format_sequence_body([("chunk", nm)], rng)))
            b_mem_r.append(mem)
            b_q_r.append(_sample_changed_query(rs_new))

            b_in_n.append((mem.slot_names(), ""))
            b_mem_n.append(mem)
            b_q_n.append(_sample_changed_query(rs_new))
        results["redef_override"].extend(_run_batch(b_in_r, b_mem_r, b_q_r))
        results["no_body"].extend(_run_batch(b_in_n, b_mem_n, b_q_n))

    # 6. Compositional disentanglement diagnostics on 1-clause empty-memory sentences (zero leakage)
    diag_items = [([], sents_by_rule[r][0]) for r in rule_pool]
    d_ids, d_codes, d_segs, d_grps, d_schs, d_mv, d_nt = collate_memory_and_body(
        diag_items, vocab_idx, max_len, dev, dynamic_pad=True
    )
    n_trunc += d_nt
    d_out = enc(d_ids, d_codes, d_segs, d_grps, d_schs, d_mv)
    zp = d_out["z_pred"][:, 0, :]
    half = zp.shape[-1] // 2
    zn_c = F.normalize(zp[:, :half], dim=-1)
    zn_a = F.normalize(zp[:, half:], dim=-1)
    sim_c = zn_c @ zn_c.T
    sim_a = zn_a @ zn_a.T
    same_cond_cos, same_act_cos = [], []
    n_pool = len(rule_pool)
    for i in range(n_pool):
        ci, ai = rule_pool[i] // NUM_ACTIONS, rule_pool[i] % NUM_ACTIONS
        for j in range(i + 1, n_pool):
            cj, aj = rule_pool[j] // NUM_ACTIONS, rule_pool[j] % NUM_ACTIONS
            if ci == cj:
                same_cond_cos.append(float(sim_c[i, j].item()))
            if ai == aj:
                same_act_cos.append(float(sim_a[i, j].item()))

    pua_items = [([], rule_parts(r, 0, 0)[0] + "\uE001\uE002\uE003\uE004\uE005\uE006。") for r in rule_pool]
    p_ids, p_codes, p_segs, p_grps, p_schs, p_mv, p_nt = collate_memory_and_body(
        pua_items, vocab_idx, max_len, dev, dynamic_pad=True
    )
    n_trunc += p_nt
    p_out = enc(p_ids, p_codes, p_segs, p_grps, p_schs, p_mv)
    zp_pua = p_out["z_pred"][:, 0, :half]
    pua_cond_cos = float(F.cosine_similarity(zp[:, :half], zp_pua, dim=-1).mean().item())

    jp_items = [([], rule_parts(r, 0, 0)[0] + "種類1つ進状態2タグ3。") for r in rule_pool]
    j_ids, j_codes, j_segs, j_grps, j_schs, j_mv, j_nt = collate_memory_and_body(
        jp_items, vocab_idx, max_len, dev, dynamic_pad=True
    )
    n_trunc += j_nt
    j_out = enc(j_ids, j_codes, j_segs, j_grps, j_schs, j_mv)
    zp_jp = j_out["z_pred"][:, 0, :half]
    jp_noise_cond_cos = float(F.cosine_similarity(zp[:, :half], zp_jp, dim=-1).mean().item())

    enc.train()
    metrics = {k: round(float(np.mean(v)), 4) for k, v in results.items()}
    metrics["same_cond_cos"] = round(float(np.mean(same_cond_cos)) if same_cond_cos else 0.0, 4)
    metrics["same_act_cos"] = round(float(np.mean(same_act_cos)) if same_act_cos else 0.0, 4)
    metrics["pua_cond_cos"] = round(pua_cond_cos, 4)
    metrics["jp_noise_cond_cos"] = round(jp_noise_cond_cos, 4)
    return metrics, n_trunc


def main() -> None:
    ck = sys.argv[1]
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 35
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(f"runs/p4_lang_v7_s{seed}")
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

    wm_tmp = MultiStepWorkingMemory(pm).to(dev)
    wm_tmp.eval()
    z_dir_bank, z_exec_bank = _precompute_rule_teachers(pm, wm_tmp, seed=seed, dev=dev)
    del wm_tmp

    vocab = build_char_vocab(split="train", extra=PHASE4_EXTRA_CHARS)
    vocab_idx = {ch: i for i, ch in enumerate(vocab)}
    jp_noise_pool = [ch for ch in vocab[4:] if ch not in "『』。、は"]
    MAXL = 512
    MAX_STEPS = 4

    enc = SequentialSentenceToProgram(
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

    id_sents_train = {r: rule_sentences(r, split="train") for r in ID_RULE_IDS}
    id_sents_all = {r: rule_sentences(r, split="train") for r in ID_RULE_IDS}
    comp_sents_eval = {r: rule_sentences(r, split="train") for r in COMP_OOD_RULE_IDS}

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if eval_ckpt:
        epochs = 0

    base_lr = 8e-4
    eta_min = 3e-5
    flat_ep = 20
    opt = torch.optim.AdamW(enc.parameters(), lr=base_lr, weight_decay=0.01)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx + 1 <= flat_ep or epochs <= flat_ep:
            return 1.0
        progress = min(1.0, max(0.0, (ep_idx + 1 - flat_ep) / max(1, epochs - flat_ep)))
        min_ratio = eta_min / base_lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    rng = np.random.default_rng(seed + 101)
    BS = 32
    STEPS_PER_EP = 150
    best_score = -1.0
    hist: list[dict] = []
    total_train_trunc = 0
    d_half = pm.d_model // 2

    for ep in range(1, epochs + 1):
        enc.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tot_loss = 0.0

        for _step in range(STEPS_PER_EP):
            inputs, targets, n_cl, starts_list = _sample_train_batch(
                rng, BS, ID_RULE_IDS, id_sents_train, MAX_STEPS, jp_noise_pool=jp_noise_pool
            )
            ids, codes, segs, grps, schs, mv, n_tr = collate_memory_and_body(inputs, vocab_idx, MAXL, dev, dynamic_pad=True)
            total_train_trunc += n_tr

            out = enc(ids, codes, segs, grps, schs, mv)

            # Halt loss: 0 for t < n_cl, 1 for t == n_cl, masked for t > n_cl
            t_idx = torch.arange(MAX_STEPS, device=dev).unsqueeze(0).expand(BS, MAX_STEPS)
            n_cl_t = torch.tensor(n_cl, dtype=torch.long, device=dev).unsqueeze(1)
            halt_active = t_idx <= n_cl_t
            halt_tgt = (t_idx == n_cl_t).float()
            l_halt = F.binary_cross_entropy_with_logits(
                out["halt_logits"][halt_active], halt_tgt[halt_active]
            )

            # Active step type + pointer + disentangled cosine + per-step grounded CE (full + half-masked)
            active_step = t_idx < n_cl_t
            is_chunk_tgt = torch.zeros((BS, MAX_STEPS), device=dev)
            cond_mask = torch.zeros((BS, MAX_STEPS), dtype=torch.bool, device=dev)
            act_mask = torch.zeros((BS, MAX_STEPS), dtype=torch.bool, device=dev)
            chunk_mask = torch.zeros((BS, MAX_STEPS), dtype=torch.bool, device=dev)
            z_tgt = torch.zeros((BS, MAX_STEPS, pm.d_model), device=dev)
            ptr_tgt = torch.zeros((BS, MAX_STEPS), dtype=torch.long, device=dev)
            ce_items: list[tuple[int, int, int, str]] = []

            for bi in range(BS):
                for t, (kind, val) in enumerate(targets[bi]):
                    if kind == "chunk":
                        is_chunk_tgt[bi, t] = 1.0
                        chunk_mask[bi, t] = True
                        ptr_tgt[bi, t] = val
                    elif kind == "prim":
                        cond_mask[bi, t] = True
                        act_mask[bi, t] = True
                        z_tgt[bi, t] = z_dir_bank[val]
                        ce_items.append((bi, t, val, "full"))
                    elif kind == "prim_cond_only":
                        cond_mask[bi, t] = True
                        z_tgt[bi, t] = z_dir_bank[val]
                        ce_items.append((bi, t, val, "cond_only"))
                    else:  # prim_act_only
                        act_mask[bi, t] = True
                        z_tgt[bi, t] = z_dir_bank[val]
                        ce_items.append((bi, t, val, "act_only"))

            l_type = (
                F.binary_cross_entropy_with_logits(out["is_chunk_logits"][active_step], is_chunk_tgt[active_step])
                if bool(active_step.any())
                else torch.zeros((), device=dev)
            )
            l_ptr = (
                F.cross_entropy(out["ptr_logits"][chunk_mask], ptr_tgt[chunk_mask])
                if bool(chunk_mask.any())
                else torch.zeros((), device=dev)
            )

            l_cos_c = (
                (1.0 - F.cosine_similarity(out["z_pred"][cond_mask][..., :d_half], z_tgt[cond_mask][..., :d_half], dim=-1)).mean()
                if bool(cond_mask.any())
                else torch.zeros((), device=dev)
            )
            l_cos_a = (
                (1.0 - F.cosine_similarity(out["z_pred"][act_mask][..., d_half:], z_tgt[act_mask][..., d_half:], dim=-1)).mean()
                if bool(act_mask.any())
                else torch.zeros((), device=dev)
            )

            if ce_items:
                gxs, ges, gms, gys, z_ce_list = [], [], [], [], []
                for bi, t, r_val, mode in ce_items:
                    gx_k, ge_k, gm_k, gy_k = _sample_rule_active_board(rng, r_val, dev)
                    gxs.append(gx_k)
                    ges.append(ge_k)
                    gms.append(gm_k)
                    gys.append(gy_k)
                    zp_bt = out["z_pred"][bi, t]
                    if mode == "full":
                        z_ce_list.append(zp_bt)
                    elif mode == "cond_only":
                        z_ce_list.append(torch.cat([zp_bt[:d_half], z_exec_bank[r_val, d_half:].detach()], dim=-1))
                    else:  # act_only
                        z_ce_list.append(torch.cat([z_exec_bank[r_val, :d_half].detach(), zp_bt[d_half:]], dim=-1))
                gx_act = torch.stack(gxs)
                ge_act = torch.stack(ges)
                gm_act = torch.stack(gms)
                gy_act = torch.stack(gys)
                zp_act = torch.stack(z_ce_list)
                lg_act = pm.world_predictor(gx_act, ge_act, gm_act, zp_act).view(len(ce_items), gx_act.shape[1], NUM_ATTRS, ATTR_CARD)
                l_ce = graph_ce_loss(lg_act, gy_act, gx_act, gm_act, change_weight=3.0)
            else:
                l_ce = torch.zeros((), device=dev)

            l_prim = 0.5 * l_cos_c + 0.5 * l_cos_a + 1.0 * l_ce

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
            loss = l_prim + 1.0 * l_ptr + 0.5 * l_type + 0.5 * l_halt + 1.0 * l_bound_bce + l_bound_cnt
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss)

        sched.step()
        if ep in (20, 30) or ep == epochs:
            vm, n_val_tr = _evaluate_modes(
                enc, pm, z_exec_bank, vocab_idx, ID_RULE_IDS, id_sents_all,
                seed_offset=90000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
            )
            score = (
                0.25 * vm["lang_seq_23"]
                + 0.25 * vm["chunk_reuse_greek"]
                + 0.20 * vm["chunk_level2_4step"]
                + 0.15 * vm["swap_both"]
                + 0.15 * vm["redef_override"]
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
                    "version": "p4_lang_v7",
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
                    "val_metrics": vm,
                }, out_dir / "best.pt")

    if not eval_ckpt:
        atomic_save_checkpoint({
            "version": "p4_lang_v7",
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
        }, out_dir / "last.pt")

    best_pl = torch.load(eval_ckpt if eval_ckpt else (out_dir / "best.pt"), map_location=dev, weights_only=False)
    enc.load_state_dict(best_pl["model_state"])
    val_best, val_trunc = _evaluate_modes(
        enc, pm, z_exec_bank, vocab_idx, ID_RULE_IDS, id_sents_all,
        seed_offset=90000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
    )
    res: dict = {
        "version": "p4_lang_v7",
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
            enc, pm, z_exec_bank, vocab_idx, ID_RULE_IDS, id_sents_all,
            seed_offset=110000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
        )
        test_comp, t2 = _evaluate_modes(
            enc, pm, z_exec_bank, vocab_idx, COMP_OOD_RULE_IDS, comp_sents_eval,
            seed_offset=120000 + seed * 10, n_episodes=200, max_len=MAXL, dev=dev,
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
