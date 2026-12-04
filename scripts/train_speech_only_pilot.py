"""Experiment B: Train a ~30M Speech-Only Pointer-Copy ProtoMindLM from scratch.

Two-phase curriculum with explicit multilingual balancing (AGENTS.md Maximum Principle 3):
- Phase B1: Context-grounded speech pretraining (60% JA / 40% EN across everyday + epistemic dialogues;
  50% grounded with extracted content-span copy bank, 50% ungrounded fluency).
- Phase B2: End-to-end WorkingDesk + ThoughtBox alignment on stage4_examples_v6_1.pt
  with the explicit 35% chat / 45% grounded / 20% unknown mix + 0.35 history drop + 0.25 distractor.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.char_lm import DOC_SEP, TURN_A, TURN_B  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ConceptRegistry, ProtoMindCore  # noqa: E402
from models.thought_lm import (  # noqa: E402
    ProtoMindLM,
    ThoughtBoxEmbedder,
    WorkspaceProjector,
)
from models.unified_agent import UnsupervisedLanguageStats, WorkspaceExtractor  # noqa: E402
from scripts.train_pointer_copy_stage4 import (  # noqa: E402
    BUCKET_MIX_WEIGHTS,
    _stop_and_ws_sets,
    apply_batch_metacog,
    build_balanced_buckets,
    collate_pointer_copy_tensors,
    evaluate_pointer_copy_val,
    sample_from_buckets,
)
from train_stage4_dialogue import (  # noqa: E402
    _compute_slot_vecs,
    collate_stage4_batch,
)


def _load_dialogues_for_b1(
    path: Path,
    *,
    max_docs: int = 4000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load multi-turn dialogue examples split into JA and EN lists."""
    if not path.exists():
        return [], []
    by_doc: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            txt = str(rec.get("text", "")).strip()
            if not txt:
                continue
            did = str(rec.get("doc_id", ""))
            trn = int(rec.get("turn", 0))
            spk = str(rec.get("speaker", "0"))
            by_doc[did].append((trn, spk, txt))

    rng = random.Random(seed)
    doc_keys = list(by_doc.keys())
    if len(doc_keys) > max_docs:
        doc_keys = rng.sample(doc_keys, max_docs)

    ja_items: list[dict[str, Any]] = []
    en_items: list[dict[str, Any]] = []
    for dk in doc_keys:
        turns = sorted(by_doc[dk], key=lambda x: x[0])
        if len(turns) < 2:
            continue
        # Keep trailing window up to 4 turns ending with a non-empty reply
        win = turns[-4:]
        is_en = all(t[2].isascii() for t in win)
        row = {"turns": [(int(t[1] != "0"), t[2]) for t in win]}
        if is_en:
            en_items.append(row)
        else:
            ja_items.append(row)
    return ja_items, en_items


def _tokenize_b1_pool(
    rows: list[dict[str, Any]],
    vocab: MinimalSubstitutionTokenizer,
    extractor: WorkspaceExtractor,
    stop_ids: set[int],
    ws_ids: set[int],
    ctx: int,
) -> list[dict[str, Any]]:
    t_a = vocab.stoi.get(TURN_A, 0)
    t_b = vocab.stoi.get(TURN_B, 0)
    nl_ids = vocab.encode("\n")
    out: list[dict[str, Any]] = []
    for row in rows:
        turns = row["turns"]
        if len(turns) < 2:
            continue
        prompt_ids: list[int] = []
        for idx, (spk, txt) in enumerate(turns[:-1]):
            tag = t_b if (idx % 2 == 1 and spk == 1) else t_a
            prompt_ids.append(tag)
            prompt_ids.extend(vocab.encode(txt))
        prompt_ids.append(t_b)
        reply_txt = turns[-1][1]
        reply_ids = vocab.encode(reply_txt) + nl_ids
        if not reply_ids or len(prompt_ids) + len(reply_ids) < 6:
            continue
        full = (prompt_ids + reply_ids)[-ctx:]
        r_keep = min(len(reply_ids), max(1, len(full) - 1))
        mask = [0] * (len(full) - r_keep) + [1] * r_keep

        ctoks = extractor._content_tokens_for_registry(reply_txt)
        copy_ids: list[int] = []
        seen: set[int] = set()
        for ct in ctoks[:6]:
            for v in (ct, " " + ct):
                for tid in vocab.encode(v):
                    if tid in stop_ids or tid in ws_ids or tid in seen:
                        continue
                    seen.add(int(tid))
                    copy_ids.append(int(tid))
                    if len(copy_ids) >= 24:
                        break
        out.append({"ids": full, "mask": mask, "copy_ids": copy_ids})
    return out


def _collate_b1(
    items: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    rng: random.Random,
    *,
    grounded_prob: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(items)
    T = max(2, max(len(it["ids"]) for it in items))
    x = torch.full((B, T), pad_id, dtype=torch.long)
    m = torch.zeros((B, T), dtype=torch.bool)
    chosen_copies: list[list[int]] = []
    for b, it in enumerate(items):
        s = it["ids"]
        mk = it["mask"]
        x[b, :len(s)] = torch.tensor(s, dtype=torch.long)
        m[b, :len(mk)] = torch.tensor(mk, dtype=torch.bool)
        if it["copy_ids"] and rng.random() < grounded_prob:
            chosen_copies.append(it["copy_ids"])
        else:
            chosen_copies.append([])
    M = max(1, max((len(c) for c in chosen_copies), default=0))
    c_ids = torch.full((B, M), pad_id, dtype=torch.long)
    c_mask = torch.zeros((B, M), dtype=torch.bool)
    for b, c in enumerate(chosen_copies):
        if c:
            c_ids[b, :len(c)] = torch.tensor(c, dtype=torch.long)
            c_mask[b, :len(c)] = True
    return x.to(device), m.to(device), c_ids.to(device), c_mask.to(device)


@torch.no_grad()
def _eval_b1(
    lm: ProtoMindLM,
    ja_val: list[dict[str, Any]],
    en_val: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    lm.eval()
    rng = random.Random(77)
    out: dict[str, Any] = {}
    for name, pool in (("ja", ja_val), ("en", en_val)):
        if not pool:
            continue
        losses: list[float] = []
        g_copy: list[float] = []
        g_non: list[float] = []
        for _ in range(8):
            pick = [rng.choice(pool) for _ in range(min(12, len(pool)))]
            x, m, ci, cm = _collate_b1(pick, pad_id, device, rng, grounded_prob=0.5)
            l_val, aux = lm.loss(x, m, copy_ids=ci, copy_mask=cm, return_aux=True)
            losses.append(float(l_val.item()))
            if aux["copy_gate_on_copyable"] is not None:
                g_copy.append(float(aux["copy_gate_on_copyable"]))
            if aux["copy_gate_on_noncopyable"] is not None:
                g_non.append(float(aux["copy_gate_on_noncopyable"]))
        out[f"{name}_val_loss"] = round(sum(losses) / len(losses), 4)
        out[f"{name}_gate_copyable"] = round(sum(g_copy) / len(g_copy), 4) if g_copy else None
        out[f"{name}_gate_noncopyable"] = round(sum(g_non) / len(g_non), 4) if g_non else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment B: ~30M Speech-Only Pointer-Copy LM from scratch.")
    ap.add_argument("--vocab-from", default="runs/stage4_pm_v5_5d")
    ap.add_argument("--out-dir", default="runs/stage7_pm_v7_1_speech30m")
    ap.add_argument("--data-dir", default="data_jpn_v2")
    ap.add_argument("--data-cache", default="data_jpn_v2/stage4_examples_v6_1.pt")
    ap.add_argument("--d-model", type=int, default=416)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=1152)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--n-prefix", type=int, default=10)
    ap.add_argument("--pointer-copy-dim", type=int, default=192)
    ap.add_argument("--b1-steps", type=int, default=1600)
    ap.add_argument("--b2-steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--b1-lr", type=float, default=6e-4)
    ap.add_argument("--b2-lr", type=float, default=3e-4)
    ap.add_argument("--factual-drop-prob", type=float, default=0.35)
    ap.add_argument("--distractor-prob", type=float, default=0.25)
    ap.add_argument("--copy-sup-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    src_dir = ROOT / args.vocab_from
    data_dir = ROOT / args.data_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = MinimalSubstitutionTokenizer.load(src_dir / "dynamic_unit_tokenizer.json")
    lang_stats = UnsupervisedLanguageStats.load(src_dir / "lang_stats.json")
    tree_p = ROOT / "runs" / "first_step" / "branching_tree_f24_dev_all.json"
    tree = GrowingUnitTree.load(tree_p) if tree_p.exists() else GrowingUnitTree()
    stop_ids, ws_ids = _stop_and_ws_sets(vocab)
    pad_id = vocab.stoi.get(DOC_SEP, 0)

    lm = ProtoMindLM(
        len(vocab),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ctx=args.ctx,
        dropout=0.05,
        n_prefix=args.n_prefix,
        arch="modern",
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        use_pointer_copy=True,
        pointer_copy_dim=args.pointer_copy_dim,
    ).to(dev)
    embedder = ThoughtBoxEmbedder(
        d_model=args.d_model, n_prefix=args.n_prefix, slot_separated=True, desk_mode=True
    ).to(dev)
    projector = WorkspaceProjector(d_model=args.d_model).to(dev)
    metacog = MetacognitiveController(d_model=args.d_model, calibrated_init=False).to(dev)

    n_lm_params = int(sum(p.numel() for p in lm.parameters()))
    n_head_params = int(sum(p.numel() for p in embedder.parameters()) + sum(p.numel() for p in projector.parameters()))
    print(
        f"Speech-only pilot (~30M): lm_params={n_lm_params:,} emb+proj={n_head_params:,} total={n_lm_params + n_head_params:,}",
        flush=True,
    )

    # ---------------- Phase B1: Context-Grounded Speech Pretraining ----------------
    b1_ja_raw: list[dict[str, Any]] = []
    b1_en_raw: list[dict[str, Any]] = []
    for fname in (
        "natural_everyday_train.jsonl",
        "natural_topic_chat_train.jsonl",
        "natural_epistemic_train.jsonl",
        "diverse_epistemic_train.jsonl",
        "multiturn_epistemic_v61_train.jsonl",
        "soda_en_chat_train.jsonl",
    ):
        j_rows, e_rows = _load_dialogues_for_b1(data_dir / fname, max_docs=3500, seed=args.seed)
        b1_ja_raw.extend(j_rows)
        b1_en_raw.extend(e_rows)

    b1_ja_val_raw: list[dict[str, Any]] = []
    b1_en_val_raw: list[dict[str, Any]] = []
    for fname in (
        "natural_everyday_heldout.jsonl",
        "natural_topic_chat_heldout.jsonl",
        "natural_epistemic_heldout.jsonl",
        "diverse_epistemic_heldout.jsonl",
        "soda_en_chat_heldout.jsonl",
    ):
        j_rows, e_rows = _load_dialogues_for_b1(data_dir / fname, max_docs=250, seed=args.seed + 1)
        b1_ja_val_raw.extend(j_rows)
        b1_en_val_raw.extend(e_rows)

    ext = WorkspaceExtractor(lang_stats, tree, ConceptRegistry(), tokenizer=vocab)
    b1_ja_train = _tokenize_b1_pool(b1_ja_raw, vocab, ext, stop_ids, ws_ids, args.ctx)
    b1_en_train = _tokenize_b1_pool(b1_en_raw, vocab, ext, stop_ids, ws_ids, args.ctx)
    b1_ja_val = _tokenize_b1_pool(b1_ja_val_raw, vocab, ext, stop_ids, ws_ids, args.ctx)
    b1_en_val = _tokenize_b1_pool(b1_en_val_raw, vocab, ext, stop_ids, ws_ids, args.ctx)
    print(
        f"Phase B1 pools (explicit 60% JA / 40% EN): "
        f"train(ja={len(b1_ja_train)}, en={len(b1_en_train)}), val(ja={len(b1_ja_val)}, en={len(b1_en_val)})",
        flush=True,
    )

    opt_b1 = torch.optim.AdamW(lm.parameters(), lr=args.b1_lr, betas=(0.9, 0.95), weight_decay=0.01)
    tokens_seen_b1 = 0
    t_b1 = time.time()
    b1_val_hist: list[dict[str, Any]] = []
    b1_eval0 = _eval_b1(lm, b1_ja_val, b1_en_val, pad_id, dev)
    b1_eval0["step"] = 0
    b1_val_hist.append(b1_eval0)
    print(f"[B1 step 0] {b1_eval0}", flush=True)

    for step in range(1, args.b1_steps + 1):
        lm.train()
        warm = min(1.0, step / max(1, min(120, args.b1_steps // 6)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, args.b1_steps))))
        cur_lr = args.b1_lr * warm * (0.12 + 0.88 * cos_f)
        for pg in opt_b1.param_groups:
            pg["lr"] = cur_lr

        opt_b1.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            pick: list[dict[str, Any]] = []
            for _b in range(args.batch):
                use_ja = (rng.random() < 0.60 and bool(b1_ja_train)) or (not b1_en_train)
                pick.append(rng.choice(b1_ja_train if use_ja else b1_en_train))
            x, m, ci, cm = _collate_b1(pick, pad_id, dev, rng, grounded_prob=0.50)
            tokens_seen_b1 += int(x.numel())
            l_val = lm.loss(
                x, m, copy_ids=ci, copy_mask=cm, copy_supervision_weight=args.copy_sup_weight
            ) / float(args.grad_accum)
            l_val.backward()
            step_loss += float(l_val.item())

        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt_b1.step()

        if step == 1 or step % 400 == 0 or step == args.b1_steps:
            ev = _eval_b1(lm, b1_ja_val, b1_en_val, pad_id, dev)
            ev["step"] = step
            ev["train_loss"] = round(step_loss, 4)
            ev["tokens_seen"] = tokens_seen_b1
            ev["tok_per_sec"] = round(tokens_seen_b1 / max(0.1, time.time() - t_b1), 1)
            b1_val_hist.append(ev)
            print(f"[B1 step {step}] {ev}", flush=True)

    b1_elapsed = round(time.time() - t_b1, 1)

    # ---------------- Phase B2: WorkingDesk + ThoughtBox Alignment ----------------
    t_b2 = time.time()
    cached = torch.load(ROOT / args.data_cache, map_location="cpu", weights_only=False)
    train_buckets, train_counts = build_balanced_buckets(
        cached["train_ex"], vocab, stop_ids, ws_ids, max_seq_len=min(192, args.ctx), max_copy=32
    )
    val_buckets, val_counts = build_balanced_buckets(
        cached["val_ex"], vocab, stop_ids, ws_ids, max_seq_len=min(192, args.ctx), max_copy=32
    )
    del cached

    ptr_params = list(lm.pointer_copy.parameters()) + list(lm.prefix_pos.parameters()) + list(embedder.parameters()) + list(projector.parameters())
    ptr_id_set = {id(p) for p in ptr_params}
    trunk_params = [p for p in lm.parameters() if id(p) not in ptr_id_set]
    opt_b2 = torch.optim.AdamW(
        [
            {"params": ptr_params, "lr": args.b2_lr, "base_lr": args.b2_lr, "weight_decay": 0.01},
            {"params": trunk_params, "lr": args.b2_lr * 0.35, "base_lr": args.b2_lr * 0.35, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    use_tok_slots = bool(getattr(embedder, "token_slots", False))
    n_ent_s = int(getattr(embedder, "n_ent_slots", 4))
    n_el_s = int(getattr(embedder, "n_el_slots", 4))

    b2_val_hist: list[dict[str, Any]] = []
    v0 = evaluate_pointer_copy_val(
        lm, embedder, projector, metacog, val_buckets, pad_id, args.ctx, dev, enable_mc=False
    )
    v0["step"] = 0
    b2_val_hist.append(v0)
    print(f"[B2 step 0] {v0}", flush=True)

    best_score = v0.get("val_loss_grounded_drop", 10.0) + 0.5 * v0.get("val_loss_chat_full", 10.0)
    best_state = {
        "lm": {k: v.detach().cpu().clone() for k, v in lm.state_dict().items()},
        "embedder": {k: v.detach().cpu().clone() for k, v in embedder.state_dict().items()},
        "projector": {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()},
    }

    for step in range(1, args.b2_steps + 1):
        lm.train()
        embedder.train()
        projector.train()
        warm = min(1.0, step / max(1, min(100, args.b2_steps // 6)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, args.b2_steps))))
        scale = warm * (0.15 + 0.85 * cos_f)
        for pg in opt_b2.param_groups:
            pg["lr"] = float(pg["base_lr"]) * scale

        opt_b2.zero_grad(set_to_none=True)
        tot_l = 0.0
        for _ in range(args.grad_accum):
            items = sample_from_buckets(train_buckets, BUCKET_MIX_WEIGHTS, args.batch, rng)
            c_ids, c_mask = collate_pointer_copy_tensors(items, pad_id, dev)
            batch = collate_stage4_batch(
                items,
                pad_id,
                args.ctx,
                dev,
                drop_prob=args.factual_drop_prob,
                rng=rng,
                distractor_prob=args.distractor_prob,
                desk_mode=True,
            )
            h_u = lm.encode_hidden(batch["u_ids"])
            sp = projector.soft_thought_inputs(h_u, attention_mask=batch["u_mask"], tau=1.0, hard=True)
            ent_vec, has_ent, el_vec, has_el = _compute_slot_vecs(
                lm, batch, token_slots=use_tok_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
            )
            pref = embedder(
                batch["desk_sig"],
                batch["act_id"],
                batch["desk_pol_idx"],
                sp["concept_vec"],
                entity_vec=ent_vec,
                element_vec=el_vec,
                unk_kind_ids=batch["desk_unk_kind"],
                has_entity=has_ent,
                has_element=has_el,
            )
            lm_l, _aux = lm.loss(
                batch["x"],
                batch["loss_mask"],
                thought_prefix=pref,
                copy_ids=c_ids,
                copy_mask=c_mask,
                copy_supervision_weight=args.copy_sup_weight,
                return_aux=True,
            )
            ws_align = F.cross_entropy(sp["act_logits"], batch["act_id"]) + F.cross_entropy(
                sp["pol_logits"], batch["pol_idx"]
            )
            loss = (lm_l + 0.05 * ws_align) / float(args.grad_accum)
            loss.backward()
            tot_l += float(lm_l.item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(list(embedder.parameters()) + list(projector.parameters()), 1.0)
        opt_b2.step()

        if step % 300 == 0 or step == args.b2_steps:
            vs = evaluate_pointer_copy_val(
                lm, embedder, projector, metacog, val_buckets, pad_id, args.ctx, dev, enable_mc=False
            )
            vs["step"] = step
            vs["train_loss"] = round(tot_l, 4)
            b2_val_hist.append(vs)
            print(f"[B2 step {step}] {vs}", flush=True)
            cur_score = vs.get("val_loss_grounded_drop", 10.0) + 0.5 * vs.get("val_loss_chat_full", 10.0)
            if cur_score < best_score:
                best_score = cur_score
                best_state = {
                    "lm": {k: v.detach().cpu().clone() for k, v in lm.state_dict().items()},
                    "embedder": {k: v.detach().cpu().clone() for k, v in embedder.state_dict().items()},
                    "projector": {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()},
                }

    lm.load_state_dict(best_state["lm"])
    embedder.load_state_dict(best_state["embedder"])
    projector.load_state_dict(best_state["projector"])

    # Save complete UnifiedProtoMindChat checkpoint
    vocab.save(out_dir / "dynamic_unit_tokenizer.json")
    lang_stats.save(out_dir / "lang_stats.json")
    (out_dir / "model_config.json").write_text(
        json.dumps({**lm.config(), "model_type": "protomind", "tokenizer": "dynamic_unit"}, indent=1),
        encoding="utf-8",
    )
    torch.save(lm.state_dict(), out_dir / "model.pt")
    torch.save(embedder.state_dict(), out_dir / "embedder.pt")
    torch.save(projector.state_dict(), out_dir / "projector.pt")
    torch.save(metacog.state_dict(), out_dir / "metacog.pt")
    core = ProtoMindCore()
    core.save(out_dir / "core")

    peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 2) if dev.type == "cuda" else 0.0
    train_log = {
        "experiment": "B_speech_only_30m_pilot",
        "vocab_from": args.vocab_from,
        "out_dir": args.out_dir,
        "lm_params": n_lm_params,
        "total_params": n_lm_params + n_head_params,
        "peak_vram_gb": peak_gb,
        "elapsed_total_sec": round(time.time() - t0, 1),
        "phase_b1": {
            "steps": args.b1_steps,
            "ja_weight": 0.60,
            "en_weight": 0.40,
            "grounded_copy_prob": 0.50,
            "tokens_seen": tokens_seen_b1,
            "elapsed_sec": b1_elapsed,
            "tokens_per_sec": round(tokens_seen_b1 / max(0.1, b1_elapsed), 1),
            "val_history": b1_val_hist,
            "final_val": b1_val_hist[-1],
        },
        "phase_b2": {
            "steps": args.b2_steps,
            "mix_weights": BUCKET_MIX_WEIGHTS,
            "train_bucket_counts": train_counts,
            "val_bucket_counts": val_counts,
            "factual_drop_prob": args.factual_drop_prob,
            "distractor_prob": args.distractor_prob,
            "copy_sup_weight": args.copy_sup_weight,
            "elapsed_sec": round(time.time() - t_b2, 1),
            "val_history": b2_val_hist,
            "final_val": b2_val_hist[-1],
        },
    }
    (out_dir / "train_speech_only_log.json").write_text(
        json.dumps(train_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved 30M speech-only pilot to {out_dir} in {train_log['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
