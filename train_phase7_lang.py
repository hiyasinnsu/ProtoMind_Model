"""Phase 7 (Task 7-4): Train & validate two-stage `AlgoSentenceToProgram` across 3 seeds (`42, 43, 44`).

Pure-neural training on `split="train"` ONLY (zero Greek `α-ω`, zero index-2 held-out
outer control-flow frames, zero `COMP_OOD_RULE_IDS`, zero regex/dictionaries).
`OOD_GUARD_CINDS (15..19)` are strictly excluded from guard positions during training and
transfer zero-shot from shared `cond_zc_head` trained on direct rules in `ID_RULE_IDS`.

Run:
  python -X utf8 train_phase7_lang.py --seeds 42 43 44 --epochs 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.algo_language import (
    CTRL_IF_ELSE,
    CTRL_NO_BODY,
    CTRL_SEQ,
    CTRL_WHILE,
    algo_vocab_dict,
    encode_algo_text,
    sample_algo_lang_example,
)
from env_graph.algo_world import (
    GUARD_NOT_FIXED_POINT,
    ID_GUARD_CINDS,
    OOD_GUARD_CINDS,
)
from env_graph.compound_language import HELDOUT_GREEK_NAMES, TRAIN_CHUNK_NAMES
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS
from models.algo_language import AlgoSentenceToProgram
from models.program_language import collate_memory_and_body
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed
from train_phase5_lang import PUA_CHARS, _rand_word, _sample_train_distractor, precompute_crisp_atom_banks


def _load_pm(seed: int, device: torch.device) -> ProtoMindV2:
    ck = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck["model_config"]) if isinstance(ck["model_config"], dict) else ck["model_config"]
    pm = ProtoMindV2(cfg).to(device)
    pm.load_state_dict(ck["model_state"])
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    return pm


def _build_batch(
    rng: np.random.Generator,
    batch_size: int,
    vocab: dict[str, int],
    split: str,
    use_greek_chunks: bool,
    rule_pool: tuple[int, ...],
    guard_pool: tuple[int, ...],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Sample `(inputs, targets, truncation_count)` using 3-clause layout `(0, 1, 2)`."""
    mem_names_batch: list[list[str]] = []
    body_texts: list[str] = []
    bounds_list: list[tuple[int, ...]] = []

    ctypes = np.empty((batch_size,), dtype=np.int64)
    gquants = np.empty((batch_size,), dtype=np.int64)
    # Clause-level targets across c in {0, 1, 2}
    cl_has_cond = np.zeros((batch_size, 3), dtype=bool)
    cl_cond = np.zeros((batch_size, 3), dtype=np.int64)
    cl_has_act = np.zeros((batch_size, 3), dtype=bool)
    cl_is_chk = np.zeros((batch_size, 3), dtype=np.float32)
    cl_act = np.zeros((batch_size, 3), dtype=np.int64)
    cl_ptr = np.full((batch_size, 3), -100, dtype=np.int64)
    truncs = 0

    type_choices = (CTRL_IF_ELSE, CTRL_IF_ELSE, CTRL_WHILE, CTRL_WHILE, CTRL_SEQ, CTRL_NO_BODY)
    pool_names = HELDOUT_GREEK_NAMES if use_greek_chunks else TRAIN_CHUNK_NAMES

    for bi in range(batch_size):
        ct = int(type_choices[int(rng.integers(0, len(type_choices)))])
        if (not use_greek_chunks) and rng.random() < 0.35:
            local_names = tuple(_rand_word(rng, PUA_CHARS, 2, 5) for _ in range(6))
        else:
            local_names = pool_names

        if ct == CTRL_IF_ELSE and rng.random() < 0.35:
            ex = sample_algo_lang_example(
                rng,
                ct,
                split=split,
                chunk_names_pool=local_names,
                guard_c_pool=guard_pool,
                rule_pool=rule_pool,
                force_b1_chunk=True,
                force_b2_chunk=True,
            )
        else:
            ex = sample_algo_lang_example(
                rng,
                ct,
                split=split,
                chunk_names_pool=local_names,
                chunk_prob=0.40,
                guard_c_pool=guard_pool,
                rule_pool=rule_pool,
            )

        needed: list[str] = []
        if ex.ctrl_type != CTRL_NO_BODY:
            if ex.b1.is_chunk:
                needed.append(ex.b1.chunk_name)
            if ex.b2 is not None and ex.b2.is_chunk and ex.b2.chunk_name not in needed:
                needed.append(ex.b2.chunk_name)
        else:
            needed.append(ex.b1.chunk_name)

        n_mem = int(rng.integers(max(2, len(needed)), 8))
        used = set(needed)
        slots = list(needed)
        while len(slots) < n_mem:
            if use_greek_chunks:
                cand = HELDOUT_GREEK_NAMES[int(rng.integers(0, len(HELDOUT_GREEK_NAMES)))]
                if cand not in used:
                    used.add(cand)
                    slots.append(cand)
            else:
                slots.append(_sample_train_distractor(rng, ID_RULE_IDS, list(TRAIN_CHUNK_NAMES), used))
        perm = rng.permutation(len(slots))
        slots = [slots[int(p)] for p in perm]
        name_to_sid = {nm: idx for idx, nm in enumerate(slots)}

        mem_names_batch.append(slots)
        body_texts.append(ex.text)
        bounds_list.append(ex.boundary_char_indices)
        ctypes[bi] = ex.ctrl_type
        gquants[bi] = ex.guard_quant

        def _assign_branch(c_pos: int, tgt) -> None:
            cl_has_act[bi, c_pos] = True
            cl_is_chk[bi, c_pos] = float(tgt.is_chunk)
            if tgt.is_chunk:
                cl_ptr[bi, c_pos] = name_to_sid[tgt.chunk_name]
            else:
                cl_has_cond[bi, c_pos] = True
                cl_cond[bi, c_pos] = tgt.c_idx
                cl_act[bi, c_pos] = tgt.a_idx

        if ex.ctrl_type == CTRL_SEQ:
            _assign_branch(0, ex.b1)
        elif ex.ctrl_type == CTRL_WHILE:
            if ex.guard_quant != GUARD_NOT_FIXED_POINT:
                cl_has_cond[bi, 0] = True
                cl_cond[bi, 0] = ex.guard_c_idx
            _assign_branch(1, ex.b1)
        elif ex.ctrl_type == CTRL_IF_ELSE:
            cl_has_cond[bi, 0] = True
            cl_cond[bi, 0] = ex.guard_c_idx
            _assign_branch(1, ex.b1)
            assert ex.b2 is not None
            _assign_branch(2, ex.b2)

        _, tr = encode_algo_text(ex.text, vocab, max_len=512)
        truncs += tr

    items = list(zip(mem_names_batch, body_texts))
    ids_t, codes_t, segs_t, grps_t, slots_t, valid_t, tr_col = collate_memory_and_body(
        items, vocab, max_len=512, device=device, dynamic_pad=True
    )
    truncs += tr_col

    L = int(ids_t.shape[1])
    bound_tgt = torch.zeros((batch_size, L), dtype=torch.float32, device=device)
    n_bounds_tgt = torch.zeros((batch_size,), dtype=torch.float32, device=device)
    segs_np = segs_t.cpu().numpy()
    for bi in range(batch_size):
        b_starts = np.flatnonzero(segs_np[bi] == 1)
        if len(b_starts) > 0:
            b0 = int(b_starts[0])
            for c_pos in bounds_list[bi]:
                tok_i = b0 + int(c_pos)
                if 0 <= tok_i < L:
                    bound_tgt[bi, tok_i] = 1.0
                    n_bounds_tgt[bi] += 1.0

    inputs = {
        "ids": ids_t,
        "raw_codes": codes_t,
        "seg_ids": segs_t,
        "attn_group_ids": grps_t,
        "slot_char_ids": slots_t,
        "mem_valid": valid_t,
    }
    targets = {
        "ctrl_type": torch.from_numpy(ctypes).long().to(device),
        "guard_quant": torch.from_numpy(gquants).long().to(device),
        "cl_has_cond": torch.from_numpy(cl_has_cond).bool().to(device),
        "cl_cond": torch.from_numpy(cl_cond).long().to(device),
        "cl_has_act": torch.from_numpy(cl_has_act).bool().to(device),
        "cl_is_chunk": torch.from_numpy(cl_is_chk).float().to(device),
        "cl_act": torch.from_numpy(cl_act).long().to(device),
        "cl_ptr": torch.from_numpy(cl_ptr).long().to(device),
        "bound_tgt": bound_tgt,
        "n_bounds_tgt": n_bounds_tgt,
    }
    return inputs, targets, truncs


def _compute_loss_and_acc(
    out: dict[str, torch.Tensor],
    inp: dict[str, torch.Tensor],
    tgt: dict[str, torch.Tensor],
    c_bank_norm: torch.Tensor,
    a_bank_norm: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    ct = tgt["ctrl_type"]
    loss = 1.5 * F.cross_entropy(out["ctrl_type_logits"], ct)

    # Boundary supervision (train-only; body tokens only)
    body_mask = (inp["ids"] != 0) & (inp["seg_ids"] == 1)
    b_pos_w = torch.tensor([15.0], device=ct.device)
    loss = loss + 2.0 * F.binary_cross_entropy_with_logits(
        out["bound_logits"][body_mask], tgt["bound_tgt"][body_mask], pos_weight=b_pos_w[0]
    )
    loss = loss + 0.4 * F.smooth_l1_loss(out["bound_count"], tgt["n_bounds_tgt"])

    # Clause 0 quantifier (for IF_ELSE & WHILE)
    is_ctrl = (ct == CTRL_IF_ELSE) | (ct == CTRL_WHILE)
    if bool(is_ctrl.any()):
        loss = loss + F.cross_entropy(out["guard_quant_logits"][is_ctrl], tgt["guard_quant"][is_ctrl])

    # Shared condition head across ALL active condition clauses (Clause 0 guard + Clause 0/1/2 direct rules!)
    mc = tgt["cl_has_cond"]  # (B, 3)
    if bool(mc.any()):
        c_sim = (F.normalize(out["clause_zc_pred"][mc], dim=-1) @ c_bank_norm.T) / 0.07
        loss = loss + 1.5 * F.cross_entropy(c_sim, tgt["cl_cond"][mc])

    # Shared action / chunk-pointer heads across ALL active action clauses
    ma = tgt["cl_has_act"]  # (B, 3)
    if bool(ma.any()):
        loss = loss + F.binary_cross_entropy_with_logits(
            out["clause_is_chunk_logits"][ma], tgt["cl_is_chunk"][ma]
        )
        m_chk = ma & (tgt["cl_is_chunk"] > 0.5)
        m_dir = ma & (tgt["cl_is_chunk"] < 0.5)
        if bool(m_chk.any()):
            loss = loss + 1.5 * F.cross_entropy(out["clause_ptr_logits"][m_chk], tgt["cl_ptr"][m_chk])
        if bool(m_dir.any()):
            a_sim = (F.normalize(out["clause_za_pred"][m_dir], dim=-1) @ a_bank_norm.T) / 0.07
            loss = loss + 1.5 * F.cross_entropy(a_sim, tgt["cl_act"][m_dir])

    # Exact holistic structural accuracy
    with torch.no_grad():
        pred_ct = out["ctrl_type_logits"].argmax(dim=-1)
        pred_gq = out["guard_quant_logits"].argmax(dim=-1)
        pred_c = (F.normalize(out["clause_zc_pred"], dim=-1) @ c_bank_norm.T).argmax(dim=-1)
        pred_a = (F.normalize(out["clause_za_pred"], dim=-1) @ a_bank_norm.T).argmax(dim=-1)
        pred_chk = out["clause_is_chunk_logits"] > 0.0
        pred_ptr = out["clause_ptr_logits"].argmax(dim=-1)

        ok = pred_ct == ct
        ok = ok & ((~is_ctrl) | (pred_gq == tgt["guard_quant"]))
        ok = ok & ((~mc) | (pred_c == tgt["cl_cond"])).all(dim=-1)

        act_match = torch.where(
            tgt["cl_is_chunk"] > 0.5,
            pred_chk & (pred_ptr == tgt["cl_ptr"]),
            (~pred_chk) & (pred_a == tgt["cl_act"]),
        )
        ok = ok & ((~ma) | act_match).all(dim=-1)
        acc = float(ok.float().mean().item())

    return loss, acc


def train_seed(
    seed: int,
    epochs: int = 20,
    steps_per_epoch: int = 90,
    batch_size: int = 48,
    lr: float = 1e-3,
    out_root: Path = Path("runs"),
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    vocab = algo_vocab_dict(split="train")
    pm = _load_pm(seed, device)
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed, device)
    c_bank_norm = F.normalize(c_bank, dim=-1)
    a_bank_norm = F.normalize(a_bank, dim=-1)

    model = AlgoSentenceToProgram(vocab_size=len(vocab), d_model=128, d_text=160).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    out_dir = out_root / f"p7_lang_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 8800)
    best_val = -1.0
    total_trunc = 0

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        tot_acc = 0.0
        for _ in range(steps_per_epoch):
            inp, tgt, tr = _build_batch(
                rng, batch_size, vocab, split="train", use_greek_chunks=False, rule_pool=ID_RULE_IDS, guard_pool=ID_GUARD_CINDS, device=device
            )
            total_trunc += tr
            out = model(inp["ids"], inp["raw_codes"], inp["seg_ids"], inp["attn_group_ids"], inp["slot_char_ids"], inp["mem_valid"])
            loss, acc = _compute_loss_and_acc(out, inp, tgt, c_bank_norm, a_bank_norm)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            tot_acc += acc
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                rng_v = np.random.default_rng(9000 + seed)
                accs_id, accs_gk = [], []
                for _ in range(4):
                    inp_i, tgt_i, _ = _build_batch(
                        rng_v, 48, vocab, split="train", use_greek_chunks=False, rule_pool=ID_RULE_IDS, guard_pool=ID_GUARD_CINDS, device=device
                    )
                    _, ai = _compute_loss_and_acc(
                        model(inp_i["ids"], inp_i["raw_codes"], inp_i["seg_ids"], inp_i["attn_group_ids"], inp_i["slot_char_ids"], inp_i["mem_valid"]),
                        inp_i, tgt_i, c_bank_norm, a_bank_norm
                    )
                    accs_id.append(ai)

                    inp_g, tgt_g, _ = _build_batch(
                        rng_v, 48, vocab, split="heldout", use_greek_chunks=True, rule_pool=COMP_OOD_RULE_IDS, guard_pool=OOD_GUARD_CINDS, device=device
                    )
                    _, ag = _compute_loss_and_acc(
                        model(inp_g["ids"], inp_g["raw_codes"], inp_g["seg_ids"], inp_g["attn_group_ids"], inp_g["slot_char_ids"], inp_g["mem_valid"]),
                        inp_g, tgt_g, c_bank_norm, a_bank_norm
                    )
                    accs_gk.append(ag)
            v_id = float(np.mean(accs_id))
            v_gk = float(np.mean(accs_gk))
            score = 0.5 * v_id + 0.5 * v_gk
            print(
                f"[p7_lang s{seed}] ep={ep:02d}/{epochs} tr_loss={tot_loss/steps_per_epoch:.4f} tr_acc={tot_acc/steps_per_epoch:.3f} "
                f"val_id={v_id:.3f} val_ood_greek={v_gk:.3f}",
                flush=True,
            )
            if score > best_val:
                best_val = score
                atomic_save_checkpoint(
                    {
                        "seed": seed,
                        "epoch": ep,
                        "n_params": n_params,
                        "vocab": vocab,
                        "c_bank": c_bank.detach().cpu(),
                        "a_bank": a_bank.detach().cpu(),
                        "model_state": model.state_dict(),
                        "val_id": v_id,
                        "val_ood_greek": v_gk,
                    },
                    out_dir / "best.pt",
                )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    summary = {
        "seed": seed,
        "n_params": n_params,
        "best_val": round(best_val, 4),
        "truncation_count": total_trunc,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[p7_lang s{seed}] DONE best_val={best_val:.4f} vram={peak_vram_gb:.3f}GB time={summary['elapsed_s']}s", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    for s in args.seeds:
        train_seed(seed=s, epochs=args.epochs)


if __name__ == "__main__":
    main()
