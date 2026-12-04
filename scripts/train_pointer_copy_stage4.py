"""Train Pointer-Generator Copy Head + WorkingDesk conditioning on existing 113M/563M checkpoints (Experiment A).

Adheres strictly to AGENTS.md & docs/principles.md:
- Zero ad-hoc lexical/char/language rules in PointerCopyHead or copy-bank construction.
- Intentional, explicitly logged mix across everyday chat (35%), desk-grounded (45%),
  and empty-desk unknown (20%) with balanced JA & EN representation.
- Monitors per-bucket validation losses and `copy_gate_on_copyable` vs `copy_gate_on_noncopyable`
  to catch overfitting or gate collapse early.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.char_lm import DOC_SEP, TURN_A, TURN_B  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import (  # noqa: E402
    DESK_ANSWER,
    DESK_CONFLICT,
    DESK_EMPTY,
    DESK_INQUIRY,
    DESK_REVISED,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
)
from models.thought_lm import (  # noqa: E402
    ProtoMindLM,
    ThoughtBoxEmbedder,
    WorkspaceProjector,
)
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from train_stage4_dialogue import (  # noqa: E402
    _compute_slot_vecs,
    collate_stage4_batch,
)

FACTUAL_STATES = (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED)
ACTIVE_DESK_SIGS = (DESK_ANSWER, DESK_CONFLICT, DESK_REVISED)
CHAT_JA_SOURCES = ("natural_topic_chat", "natural_everyday", "real_persona_chat", "nucc")
GROUNDED_SOURCES = (
    "multiturn_epistemic_v61",
    "diverse_epistemic",
    "developmental_metacog",
    "grounded_epistemic",
    "natural_epistemic",
    "jmultiwoz",
)
UNKNOWN_SOURCES = (
    "epistemic_synth",
    "natural_epistemic",
    "diverse_epistemic",
    "multiturn_epistemic_v61",
    "developmental_metacog",
    "grounded_epistemic",
)


def _stop_and_ws_sets(vocab: Any) -> tuple[set[int], set[int]]:
    stop_ids = {vocab.stoi[t] for t in (TURN_A, TURN_B, DOC_SEP) if hasattr(vocab, "stoi") and t in vocab.stoi}
    stop_ids.update(vocab.encode("\n"))
    ws_ids: set[int] = set()
    if hasattr(vocab, "token_bytes"):
        n_sp = getattr(vocab, "n_special", 0)
        for i, b in enumerate(vocab.token_bytes):
            if i < n_sp:
                continue
            if b == b"\n":
                stop_ids.add(i)
            elif b and b.strip() == b"":
                ws_ids.add(i)
    return stop_ids, ws_ids


def _expand_copy_ids_from_item(
    item: dict,
    vocab: Any,
    stop_ids: set[int],
    ws_ids: set[int],
    max_copy: int = 32,
) -> list[int]:
    """Decode raw slot token IDs and re-encode phrase + leading-space variants uniformly."""
    raw_groups = [
        list(item.get("desk_ent_ids") or ()),
        list(item.get("desk_el_ids") or ()),
    ]
    if not any(raw_groups):
        raw_groups = [list(item.get("ent_ids") or ()), list(item.get("el_ids") or ())]

    variants: list[str] = []
    seen_str: set[str] = set()
    for grp in raw_groups:
        if not grp:
            continue
        surf = vocab.decode(grp).strip()
        if not surf or surf in ("?", "IS_A"):
            continue
        parts = [surf] + ([w for w in surf.split() if w] if " " in surf else [])
        for part in parts:
            cp = part.strip()
            if not cp or cp in ("?", "IS_A"):
                continue
            for v in (cp, " " + cp):
                if v not in seen_str:
                    seen_str.add(v)
                    variants.append(v)

    out: list[int] = []
    seen_ids: set[int] = set()
    for v in variants:
        for tid in vocab.encode(v):
            if tid in stop_ids or tid in ws_ids or tid in seen_ids:
                continue
            seen_ids.add(int(tid))
            out.append(int(tid))
            if len(out) >= max_copy:
                return out
    return out


def _is_ascii_utterance(item: dict, vocab: Any) -> bool:
    s = vocab.decode(item.get("u_ids", ())[:24]).strip()
    return bool(s) and s.isascii()


def _truncate_item(it: dict, max_seq_len: int) -> dict:
    if max_seq_len <= 0:
        return it
    cp = dict(it)
    for k_ids, k_m in (("ids_full", "mask_full"), ("ids_drop", "mask_drop")):
        if len(cp[k_ids]) > max_seq_len:
            cp[k_ids] = list(cp[k_ids][-max_seq_len:])
            cp[k_m] = list(cp[k_m][-max_seq_len:])
    return cp


def build_balanced_buckets(
    ex_dict: dict[str, list[dict]],
    vocab: Any,
    stop_ids: set[int],
    ws_ids: set[int],
    *,
    max_seq_len: int = 192,
    max_copy: int = 32,
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Partition examples into intentional chat (JA/EN), grounded (JA/EN), and unknown (JA/EN) buckets."""
    buckets: dict[str, list[dict]] = {
        "chat_ja": [],
        "chat_en": [],
        "grounded_ja": [],
        "grounded_en": [],
        "unknown_ja": [],
        "unknown_en": [],
    }
    for src in CHAT_JA_SOURCES:
        for it in ex_dict.get(src, ()):
            if int(it.get("desk_sig", DESK_EMPTY)) == DESK_EMPTY and int(it["state_id"]) in (STATE_ACCEPT, STATE_SOCIAL):
                row = _truncate_item(it, max_seq_len)
                row["_ptr_copy_ids"] = []
                buckets["chat_ja"].append(row)

    for it in ex_dict.get("soda_en_chat", ()):
        if int(it.get("desk_sig", DESK_EMPTY)) == DESK_EMPTY and int(it["state_id"]) in (STATE_ACCEPT, STATE_SOCIAL):
            row = _truncate_item(it, max_seq_len)
            row["_ptr_copy_ids"] = []
            buckets["chat_en"].append(row)

    # Grounded epistemic items (keep jmultiwoz capped so rich multi-turn epistemic dominates)
    jmulti_grd = 0
    for src in GROUNDED_SOURCES:
        for it in ex_dict.get(src, ()):
            ds = int(it.get("desk_sig", DESK_EMPTY))
            st = int(it["state_id"])
            if ds in ACTIVE_DESK_SIGS and st in FACTUAL_STATES:
                if src == "jmultiwoz":
                    if jmulti_grd >= 800:
                        continue
                    jmulti_grd += 1
                cids = _expand_copy_ids_from_item(it, vocab, stop_ids, ws_ids, max_copy=max_copy)
                if not cids:
                    continue
                row = _truncate_item(it, max_seq_len)
                row["_ptr_copy_ids"] = cids
                if _is_ascii_utterance(row, vocab):
                    buckets["grounded_en"].append(row)
                else:
                    buckets["grounded_ja"].append(row)

    for src in UNKNOWN_SOURCES:
        for it in ex_dict.get(src, ()):
            ds = int(it.get("desk_sig", DESK_EMPTY))
            st = int(it["state_id"])
            if st == STATE_UNKNOWN and ds in (DESK_EMPTY, DESK_INQUIRY):
                row = _truncate_item(it, max_seq_len)
                row["_ptr_copy_ids"] = []
                if _is_ascii_utterance(row, vocab):
                    buckets["unknown_en"].append(row)
                else:
                    buckets["unknown_ja"].append(row)

    # Also allow unknown English items from soda_en_chat inquiry if unknown_en is small
    if len(buckets["unknown_en"]) < 200:
        for it in ex_dict.get("soda_en_chat", ()):
            if int(it["state_id"]) == STATE_UNKNOWN and bool(it.get("is_question", False)):
                row = _truncate_item(it, max_seq_len)
                row["_ptr_copy_ids"] = []
                buckets["unknown_en"].append(row)
                if len(buckets["unknown_en"]) >= 600:
                    break

    counts = {k: len(v) for k, v in buckets.items()}
    return buckets, counts


BUCKET_MIX_WEIGHTS: dict[str, float] = {
    "chat_ja": 0.245,       # 35% chat total (70% JA, 30% EN)
    "chat_en": 0.105,
    "grounded_ja": 0.225,   # 45% grounded total (50% JA, 50% EN)
    "grounded_en": 0.225,
    "unknown_ja": 0.120,    # 20% unknown total (60% JA, 40% EN)
    "unknown_en": 0.080,
}


def collate_pointer_copy_tensors(
    items: list[dict],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(items)
    max_m = max(1, max((len(it.get("_ptr_copy_ids") or ()) for it in items), default=0))
    c_ids = torch.full((B, max_m), pad_id, dtype=torch.long)
    c_mask = torch.zeros((B, max_m), dtype=torch.bool)
    for b, it in enumerate(items):
        seq = it.get("_ptr_copy_ids") or []
        if seq:
            c_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            c_mask[b, :len(seq)] = True
    return c_ids.to(device), c_mask.to(device)


def sample_from_buckets(
    buckets: dict[str, list[dict]],
    weights: dict[str, float],
    batch_size: int,
    rng: random.Random,
) -> list[dict]:
    avail = [k for k, w in weights.items() if w > 0 and buckets.get(k)]
    probs = [weights[k] for k in avail]
    chosen = rng.choices(avail, weights=probs, k=batch_size)
    return [rng.choice(buckets[k]) for k in chosen]


def apply_batch_metacog(
    pref_t: torch.Tensor,
    b_dict: dict[str, torch.Tensor],
    metacog: MetacognitiveController,
    enable_mc: bool,
) -> torch.Tensor:
    if not enable_mc and abs(float(metacog.calibration_scale.item())) <= 1e-8:
        return pref_t
    active_m = (b_dict["desk_sig"] != DESK_EMPTY).view(-1, 1, 1).to(pref_t.dtype)
    cal = metacog.calibration_vector_batch(b_dict["tension_vec"], b_dict["prov_vec"]).to(pref_t.dtype) * active_m
    out_p = pref_t.clone()
    k_s = min(2, out_p.size(1))
    out_p[:, :k_s, :] = out_p[:, :k_s, :] + cal
    return out_p


@torch.no_grad()
def evaluate_pointer_copy_val(
    lm: ProtoMindLM,
    embedder: ThoughtBoxEmbedder,
    projector: WorkspaceProjector,
    metacog: MetacognitiveController,
    val_buckets: dict[str, list[dict]],
    pad_id: int,
    ctx: int,
    device: torch.device,
    *,
    enable_mc: bool,
    n_batches_per_group: int = 8,
    batch_size: int = 8,
) -> dict[str, Any]:
    lm.eval()
    embedder.eval()
    projector.eval()
    vrng = random.Random(20261203)
    use_tok_slots = bool(getattr(embedder, "token_slots", False))
    n_ent_s = int(getattr(embedder, "n_ent_slots", 4))
    n_el_s = int(getattr(embedder, "n_el_slots", 4))

    groups = {
        "chat": ("chat_ja", "chat_en"),
        "grounded": ("grounded_ja", "grounded_en"),
        "unknown": ("unknown_ja", "unknown_en"),
    }
    res: dict[str, Any] = {}
    all_copyable: list[float] = []
    all_noncopy: list[float] = []
    all_cf_diffs: list[float] = []

    for gname, bkeys in groups.items():
        pool = [it for bk in bkeys for it in val_buckets.get(bk, ())]
        if not pool:
            continue
        losses_full: list[float] = []
        losses_drop: list[float] = []
        for _ in range(n_batches_per_group):
            pick = [vrng.choice(pool) for _ in range(min(batch_size, len(pool)))]
            c_ids, c_mask = collate_pointer_copy_tensors(pick, pad_id, device)
            for drop_p, acc_list in ((0.0, losses_full), (1.0, losses_drop)):
                bh = collate_stage4_batch(
                    pick, pad_id, ctx, device, drop_prob=drop_p, rng=vrng, preserve_states=(), desk_mode=True
                )
                hu = lm.encode_hidden(bh["u_ids"])
                sp = projector.soft_thought_inputs(hu, attention_mask=bh["u_mask"], tau=1.0, hard=True)
                ent_vec, has_ent, el_vec, has_el = _compute_slot_vecs(
                    lm, bh, token_slots=use_tok_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
                )
                pref = apply_batch_metacog(
                    embedder(
                        bh["desk_sig"], bh["act_id"], bh["desk_pol_idx"], sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=bh["desk_unk_kind"],
                        has_entity=has_ent, has_element=has_el,
                    ),
                    bh,
                    metacog,
                    enable_mc,
                )
                loss_t, aux = lm.loss(
                    bh["x"],
                    bh["loss_mask"],
                    thought_prefix=pref,
                    copy_ids=c_ids,
                    copy_mask=c_mask,
                    return_aux=True,
                )
                acc_list.append(float(loss_t.item()))
                if gname == "grounded" and drop_p == 1.0:
                    if aux["copy_gate_on_copyable"] is not None:
                        all_copyable.append(float(aux["copy_gate_on_copyable"]))
                    if aux["copy_gate_on_noncopyable"] is not None:
                        all_noncopy.append(float(aux["copy_gate_on_noncopyable"]))
                    swapped_sig = torch.full_like(bh["desk_sig"], DESK_EMPTY)
                    pref_swap = embedder(
                        swapped_sig, bh["act_id"], torch.ones_like(bh["desk_pol_idx"]), sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=torch.zeros_like(bh["desk_unk_kind"]),
                        has_entity=torch.zeros_like(has_ent), has_element=torch.zeros_like(has_el),
                    )
                    h_orig = lm.encode_hidden(bh["x"][:, :-1], thought_prefix=pref)
                    h_swap = lm.encode_hidden(bh["x"][:, :-1], thought_prefix=pref_swap)
                    lp_orig, _ = lm.compute_log_probs_with_copy(h_orig, copy_ids=c_ids, copy_mask=c_mask)
                    lp_swap, _ = lm.compute_log_probs_with_copy(h_swap, copy_ids=None, copy_mask=None)
                    m_tgt = bh["loss_mask"][:, 1:].unsqueeze(-1).float()
                    diff = ((lp_orig - lp_swap).abs() * m_tgt).sum() / m_tgt.sum().clamp_min(1.0) / lp_orig.shape[-1]
                    all_cf_diffs.append(float(diff.item()))

        res[f"val_loss_{gname}_full"] = round(sum(losses_full) / len(losses_full), 4)
        res[f"val_loss_{gname}_drop"] = round(sum(losses_drop) / len(losses_drop), 4)

    res["copy_gate_on_copyable"] = round(sum(all_copyable) / len(all_copyable), 4) if all_copyable else None
    res["copy_gate_on_noncopyable"] = round(sum(all_noncopy) / len(all_noncopy), 4) if all_noncopy else None
    res["grounded_cf_logp_diff"] = round(sum(all_cf_diffs) / len(all_cf_diffs), 4) if all_cf_diffs else None
    return res


def save_pointer_copy_checkpoint(
    out_dir: Path,
    init_dir: Path,
    vocab: Any,
    lm: ProtoMindLM,
    embedder: ThoughtBoxEmbedder,
    projector: WorkspaceProjector,
    metacog: MetacognitiveController,
    train_log: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(out_dir / "dynamic_unit_tokenizer.json")
    cfg = {**lm.config(), "model_type": "protomind", "tokenizer": "dynamic_unit"}
    (out_dir / "model_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    torch.save(lm.state_dict(), out_dir / "model.pt")
    torch.save(embedder.state_dict(), out_dir / "embedder.pt")
    torch.save(projector.state_dict(), out_dir / "projector.pt")
    torch.save(metacog.state_dict(), out_dir / "metacog.pt")
    for fname in (
        "lang_stats.json",
        "neural_extractor.pt",
        "neural_extractor_config.json",
        "concept_jepa.pt",
        "concept_jepa_config.json",
    ):
        src_p = init_dir / fname
        if src_p.exists():
            shutil.copy2(src_p, out_dir / fname)
    core_src = init_dir / "core"
    core_dst = out_dir / "core"
    if core_src.exists() and not core_dst.exists():
        shutil.copytree(core_src, core_dst)
    (out_dir / "train_pointer_copy_log.json").write_text(
        json.dumps(train_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Pointer-Copy Head on existing 113M or 563M checkpoints.")
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-cache", default="data_jpn_v2/stage4_examples_v6_1.pt")
    ap.add_argument("--train-mode", choices=("head_only", "top2"), default="head_only")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lm-lr", type=float, default=5e-5)
    ap.add_argument("--factual-drop-prob", type=float, default=0.35)
    ap.add_argument("--distractor-prob", type=float, default=0.25)
    ap.add_argument("--copy-sup-weight", type=float, default=0.25)
    ap.add_argument("--pointer-copy-dim", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=192)
    ap.add_argument("--max-copy", type=int, default=32)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--val-batches", type=int, default=6)
    ap.add_argument("--val-batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    init_dir = ROOT / args.init_from
    out_dir = ROOT / args.out_dir
    vocab = MinimalSubstitutionTokenizer.load(init_dir / "dynamic_unit_tokenizer.json")
    cfg = json.loads((init_dir / "model_config.json").read_text(encoding="utf-8"))
    lm = ProtoMindLM.from_config(
        len(vocab),
        cfg,
        use_pointer_copy=True,
        pointer_copy_dim=int(args.pointer_copy_dim),
        grad_checkpoint=bool(args.grad_checkpoint),
    ).to(dev)
    missing, unexpected = lm.load_state_dict(
        torch.load(init_dir / "model.pt", map_location=dev, weights_only=True),
        strict=False,
    )
    print(f"Loaded LM from {args.init_from} | missing={missing} | unexpected={unexpected}", flush=True)

    embedder = ThoughtBoxEmbedder.from_state_dict(
        torch.load(init_dir / "embedder.pt", map_location=dev, weights_only=True),
        d_model=cfg["d_model"],
        n_prefix=cfg.get("n_prefix", 4),
    ).to(dev)
    projector = WorkspaceProjector(d_model=cfg["d_model"]).to(dev)
    if (init_dir / "projector.pt").exists():
        projector.load_state_dict(torch.load(init_dir / "projector.pt", map_location=dev, weights_only=True))
    metacog = MetacognitiveController(d_model=cfg["d_model"], calibrated_init=False).to(dev)
    enable_mc = (init_dir / "metacog.pt").exists()
    if enable_mc:
        metacog.load_state_dict(torch.load(init_dir / "metacog.pt", map_location=dev, weights_only=True), strict=False)

    # Freeze LM trunk; selectively unfreeze top 2 blocks + norm if train_mode == 'top2'
    for p in lm.parameters():
        p.requires_grad_(False)
    head_params: list[torch.nn.Parameter] = []
    assert lm.pointer_copy is not None
    for p in lm.pointer_copy.parameters():
        p.requires_grad_(True)
        head_params.append(p)
    if hasattr(lm, "prefix_pos"):
        for p in lm.prefix_pos.parameters():
            p.requires_grad_(True)
            head_params.append(p)
    for mod in (embedder, projector):
        for p in mod.parameters():
            p.requires_grad_(True)
            head_params.append(p)

    top_params: list[torch.nn.Parameter] = []
    if args.train_mode == "top2":
        for blk in list(lm.blocks)[-2:]:
            for p in blk.parameters():
                p.requires_grad_(True)
                top_params.append(p)
        for p in lm.norm.parameters():
            p.requires_grad_(True)
            top_params.append(p)

    n_total = sum(p.numel() for p in lm.parameters()) + sum(p.numel() for p in embedder.parameters()) + sum(p.numel() for p in projector.parameters())
    n_train = sum(p.numel() for p in head_params) + sum(p.numel() for p in top_params)
    print(f"Params: total={n_total:,} trainable={n_train:,} (mode={args.train_mode})", flush=True)

    param_groups = [{"params": head_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01}]
    if top_params:
        param_groups.append({"params": top_params, "lr": args.lm_lr, "base_lr": args.lm_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    cached = torch.load(ROOT / args.data_cache, map_location="cpu", weights_only=False)
    stop_ids, ws_ids = _stop_and_ws_sets(vocab)
    pad_id = vocab.stoi.get(DOC_SEP, 0)
    train_buckets, train_counts = build_balanced_buckets(
        cached["train_ex"], vocab, stop_ids, ws_ids, max_seq_len=args.max_seq_len, max_copy=args.max_copy
    )
    val_buckets, val_counts = build_balanced_buckets(
        cached["val_ex"], vocab, stop_ids, ws_ids, max_seq_len=args.max_seq_len, max_copy=args.max_copy
    )
    del cached
    print(f"Train buckets: {train_counts}", flush=True)
    print(f"Val buckets:   {val_counts}", flush=True)
    print(f"Mix weights:   {BUCKET_MIX_WEIGHTS}", flush=True)

    use_tok_slots = bool(getattr(embedder, "token_slots", False))
    n_ent_s = int(getattr(embedder, "n_ent_slots", 4))
    n_el_s = int(getattr(embedder, "n_el_slots", 4))
    ctx = int(cfg["ctx"])

    val_history: list[dict[str, Any]] = []
    v0 = evaluate_pointer_copy_val(
        lm, embedder, projector, metacog, val_buckets, pad_id, ctx, dev,
        enable_mc=enable_mc, n_batches_per_group=args.val_batches, batch_size=args.val_batch,
    )
    v0["step"] = 0
    val_history.append(v0)
    print(f"[step 0] {v0}", flush=True)

    # Track best balanced score (grounded drop loss + chat full loss)
    best_score = v0.get("val_loss_grounded_drop", 10.0) + 0.5 * v0.get("val_loss_chat_full", 10.0)
    best_state: dict[str, Any] = {
        "lm": {k: v.detach().cpu().clone() for k, v in lm.state_dict().items()},
        "embedder": {k: v.detach().cpu().clone() for k, v in embedder.state_dict().items()},
        "projector": {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()},
    }

    step_logs: list[dict[str, Any]] = []
    for step in range(1, args.steps + 1):
        lm.train()
        embedder.train()
        projector.train()

        warm = min(1.0, step / max(1, min(80, args.steps // 5)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, args.steps))))
        lr_scale = warm * (0.15 + 0.85 * cos_f)
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_scale

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        copyable_vals: list[float] = []
        noncopy_vals: list[float] = []

        for _ in range(args.grad_accum):
            items = sample_from_buckets(train_buckets, BUCKET_MIX_WEIGHTS, args.batch, rng)
            c_ids, c_mask = collate_pointer_copy_tensors(items, pad_id, dev)
            batch = collate_stage4_batch(
                items,
                pad_id,
                ctx,
                dev,
                drop_prob=args.factual_drop_prob,
                rng=rng,
                distractor_prob=args.distractor_prob,
                desk_mode=True,
            )
            with torch.no_grad() if args.train_mode == "head_only" else torch.enable_grad():
                h_u = lm.encode_hidden(batch["u_ids"])
            sp = projector.soft_thought_inputs(h_u, attention_mask=batch["u_mask"], tau=1.0, hard=True)
            ent_vec, has_ent, el_vec, has_el = _compute_slot_vecs(
                lm, batch, token_slots=use_tok_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
            )
            pref = apply_batch_metacog(
                embedder(
                    batch["desk_sig"],
                    batch["act_id"],
                    batch["desk_pol_idx"],
                    sp["concept_vec"],
                    entity_vec=ent_vec,
                    element_vec=el_vec,
                    unk_kind_ids=batch["desk_unk_kind"],
                    has_entity=has_ent,
                    has_element=has_el,
                ),
                batch,
                metacog,
                enable_mc,
            )
            lm_loss, aux = lm.loss(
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
            loss = (lm_loss + 0.05 * ws_align) / float(args.grad_accum)
            loss.backward()
            tot_loss += float(lm_loss.item()) / float(args.grad_accum)
            if aux["copy_gate_on_copyable"] is not None:
                copyable_vals.append(float(aux["copy_gate_on_copyable"]))
            if aux["copy_gate_on_noncopyable"] is not None:
                noncopy_vals.append(float(aux["copy_gate_on_noncopyable"]))

        torch.nn.utils.clip_grad_norm_(head_params + top_params, 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            gc_c = round(sum(copyable_vals) / len(copyable_vals), 4) if copyable_vals else None
            gc_nc = round(sum(noncopy_vals) / len(noncopy_vals), 4) if noncopy_vals else None
            peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 2) if dev.type == "cuda" else 0.0
            rec = {
                "step": step,
                "train_loss": round(tot_loss, 4),
                "copy_gate_copyable": gc_c,
                "copy_gate_noncopyable": gc_nc,
                "peak_vram_gb": peak_gb,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            step_logs.append(rec)
            print(
                f"step {step:4d}/{args.steps} loss={rec['train_loss']:.4f} "
                f"gate_copy={gc_c} gate_non={gc_nc} vram={peak_gb}GB ({rec['elapsed_sec']}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vs = evaluate_pointer_copy_val(
                lm, embedder, projector, metacog, val_buckets, pad_id, ctx, dev,
                enable_mc=enable_mc, n_batches_per_group=args.val_batches, batch_size=args.val_batch,
            )
            vs["step"] = step
            val_history.append(vs)
            print(f"[eval step {step}] {vs}", flush=True)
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
    peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 2) if dev.type == "cuda" else 0.0
    train_log = {
        "init_from": args.init_from,
        "out_dir": args.out_dir,
        "train_mode": args.train_mode,
        "steps": args.steps,
        "batch_effective": args.batch * args.grad_accum,
        "lr": args.lr,
        "lm_lr": args.lm_lr if args.train_mode == "top2" else 0.0,
        "factual_drop_prob": args.factual_drop_prob,
        "distractor_prob": args.distractor_prob,
        "copy_sup_weight": args.copy_sup_weight,
        "mix_weights": BUCKET_MIX_WEIGHTS,
        "train_bucket_counts": train_counts,
        "val_bucket_counts": val_counts,
        "total_params": n_total,
        "trainable_params": n_train,
        "peak_vram_gb": peak_gb,
        "elapsed_sec": round(time.time() - t0, 1),
        "val_history": val_history,
        "final_val": val_history[-1],
        "step_logs": step_logs,
    }
    save_pointer_copy_checkpoint(out_dir, init_dir, vocab, lm, embedder, projector, metacog, train_log)
    print(f"Saved Pointer-Copy checkpoint to {out_dir} in {train_log['elapsed_sec']}s (peak VRAM {peak_gb} GB)", flush=True)


if __name__ == "__main__":
    main()
