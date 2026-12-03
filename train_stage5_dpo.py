"""Stage 5 Direct Preference Optimization (DPO) conditioned on WorkingDesk.

Features:
- Loads a Stage 4 `UnifiedProtoMindChat` checkpoint and keeps frozen `ref_lm`,
  `embedder`, and `projector` so DPO updates stay faithfully anchored to the
  learned `WorkingDesk` `thought_prefix` representation.
- Strict programmatic epoch guard (`args.epochs <= args.max_epochs`, default 4.0)
  aborts immediately with `ValueError` before training if exceeded.
- Light SFT anchor (`sft_weight * nll_chosen`) preserves everyday fluency.
- Saves a complete `UnifiedProtoMindChat.load()`-compatible checkpoint.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.char_lm import DOC_SEP, CharVocab  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import DESK_EMPTY, UNKNOWN_NONE  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unit_tokenizer import UnitTokenizer  # noqa: E402


def verify_dpo_epoch_budget(epochs: float, max_epochs: float = 4.0) -> None:
    if epochs <= 0.0:
        raise ValueError(f"DPO epochs must be > 0, got {epochs}")
    if epochs > max_epochs + 1e-6:
        raise ValueError(f"DPO epoch budget exceeded: {epochs:.3f} > max_epochs={max_epochs:.3f}")


def _collate_dpo_branch(
    items: list[dict],
    comp_key: str,
    pad_id: int,
    ctx: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `(prompt_ids + item[comp_key])` cropped to `ctx + 1` and boolean mask on completion tokens."""
    seqs: list[list[int]] = []
    masks: list[list[bool]] = []
    max_total = ctx + 1
    for it in items:
        pr = [int(t) for t in it["prompt_ids"]]
        cp = [int(t) for t in it[comp_key]]
        # Keep full completion if possible by trimming earliest prompt context
        if len(pr) + len(cp) > max_total:
            keep_pr = max(1, max_total - len(cp))
            pr = pr[-keep_pr:]
            cp = cp[: max_total - len(pr)]
        seqs.append(pr + cp)
        masks.append(([False] * len(pr)) + ([True] * len(cp)))

    T = max(2, max(len(s) for s in seqs))
    B = len(items)
    x = torch.full((B, T), pad_id, dtype=torch.long, device=device)
    m = torch.zeros((B, T), dtype=torch.bool, device=device)
    for b, (s, mk) in enumerate(zip(seqs, masks)):
        x[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        m[b, : len(mk)] = torch.tensor(mk, dtype=torch.bool, device=device)
    return x, m


def _collate_desk_inputs(items: list[dict], pad_id: int, ctx: int, device: torch.device) -> dict[str, torch.Tensor]:
    B = len(items)
    u_len = max(1, min(ctx, max(len(it.get("u_ids", ())) for it in items)))
    ent_len = max(1, max((len(it.get("desk_ent_ids", ())) for it in items), default=0))
    el_len = max(1, max((len(it.get("desk_el_ids", ())) for it in items), default=0))

    u_ids = torch.full((B, u_len), pad_id, dtype=torch.long, device=device)
    u_mask = torch.zeros((B, u_len), dtype=torch.bool, device=device)
    desk_sig = torch.zeros(B, dtype=torch.long, device=device)
    act_id = torch.zeros(B, dtype=torch.long, device=device)
    pol_idx = torch.ones(B, dtype=torch.long, device=device)
    unk_kind = torch.zeros(B, dtype=torch.long, device=device)
    ent_ids = torch.full((B, ent_len), pad_id, dtype=torch.long, device=device)
    ent_mask = torch.zeros((B, ent_len), dtype=torch.bool, device=device)
    el_ids = torch.full((B, el_len), pad_id, dtype=torch.long, device=device)
    el_mask = torch.zeros((B, el_len), dtype=torch.bool, device=device)

    for b, it in enumerate(items):
        ui = [int(x) for x in it.get("u_ids", ())[:u_len]]
        if ui:
            u_ids[b, : len(ui)] = torch.tensor(ui, dtype=torch.long, device=device)
            u_mask[b, : len(ui)] = True
        desk_sig[b] = int(it.get("desk_sig", DESK_EMPTY))
        act_id[b] = int(it.get("act_id", 0))
        pol_idx[b] = int(it.get("desk_pol_idx", 1))
        unk_kind[b] = int(it.get("desk_unk_kind", UNKNOWN_NONE))
        ei = [int(x) for x in it.get("desk_ent_ids", ())[:ent_len]]
        if ei:
            ent_ids[b, : len(ei)] = torch.tensor(ei, dtype=torch.long, device=device)
            ent_mask[b, : len(ei)] = True
        li = [int(x) for x in it.get("desk_el_ids", ())[:el_len]]
        if li:
            el_ids[b, : len(li)] = torch.tensor(li, dtype=torch.long, device=device)
            el_mask[b, : len(li)] = True

    return {
        "u_ids": u_ids,
        "u_mask": u_mask,
        "desk_sig": desk_sig,
        "act_id": act_id,
        "pol_idx": pol_idx,
        "unk_kind": unk_kind,
        "ent_ids": ent_ids,
        "ent_mask": ent_mask,
        "el_ids": el_ids,
        "el_mask": el_mask,
        "is_epistemic": torch.tensor(
            [bool(it.get("is_epistemic", int(it.get("desk_sig", DESK_EMPTY)) != DESK_EMPTY)) for it in items],
            dtype=torch.bool,
            device=device,
        ),
        "is_repeat_neg": torch.tensor(
            [it.get("principle") == "no_sycophancy_or_repetition" for it in items],
            dtype=torch.bool,
            device=device,
        ),
    }


def _sequence_logp_and_nll(
    lm: ProtoMindLM,
    x: torch.Tensor,
    comp_mask: torch.Tensor,
    thought_prefix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(sum_logp_over_completion, mean_nll_over_completion)` per batch item."""
    logits = lm(x[:, :-1], thought_prefix=thought_prefix)
    tgt = x[:, 1:]
    m = comp_mask[:, 1:].to(logits.dtype)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    sum_lp = (tok_lp * m).sum(dim=-1)
    tok_cnt = m.sum(dim=-1).clamp_min(1.0)
    mean_nll = -sum_lp / tok_cnt
    return sum_lp, mean_nll


@torch.no_grad()
def _build_thought_prefix(
    ref_lm: ProtoMindLM,
    embedder: ThoughtBoxEmbedder,
    projector: WorkspaceProjector,
    desk_batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    h_u = ref_lm.encode_hidden(desk_batch["u_ids"])
    sp = projector.soft_thought_inputs(h_u, attention_mask=desk_batch["u_mask"], tau=1.0, hard=True)
    use_tok = bool(getattr(embedder, "token_slots", False))
    n_ent = int(getattr(embedder, "n_ent_slots", 4))
    n_el = int(getattr(embedder, "n_el_slots", 4))
    if use_tok:
        ent_v, has_ent = ref_lm.slot_token_embeddings(desk_batch["ent_ids"], desk_batch["ent_mask"], max_slots=n_ent)
        el_v, has_el = ref_lm.slot_token_embeddings(desk_batch["el_ids"], desk_batch["el_mask"], max_slots=n_el)
    else:
        ent_v, has_ent = ref_lm.pool_slot_embeddings(desk_batch["ent_ids"], desk_batch["ent_mask"])
        el_v, has_el = ref_lm.pool_slot_embeddings(desk_batch["el_ids"], desk_batch["el_mask"])
    return embedder(
        desk_batch["desk_sig"],
        desk_batch["act_id"],
        desk_batch["pol_idx"],
        sp["concept_vec"],
        entity_vec=ent_v,
        element_vec=el_v,
        unk_kind_ids=desk_batch["unk_kind"],
        has_entity=has_ent,
        has_element=has_el,
    )


def run_stage5_dpo(args: argparse.Namespace) -> dict:
    verify_dpo_epoch_budget(float(args.epochs), float(args.max_epochs))
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_dir = ROOT / args.init_from
    if (init_dir / "dynamic_unit_tokenizer.json").exists():
        vocab: MinimalSubstitutionTokenizer | UnitTokenizer | CharVocab = MinimalSubstitutionTokenizer.load(
            init_dir / "dynamic_unit_tokenizer.json"
        )
    elif (init_dir / "unit_tokenizer.json").exists():
        vocab = UnitTokenizer.load(init_dir / "unit_tokenizer.json")
    else:
        vocab = CharVocab(json.loads((init_dir / "vocab.json").read_text(encoding="utf-8")))

    cfg = json.loads((init_dir / "model_config.json").read_text(encoding="utf-8"))
    lm_sd = torch.load(init_dir / "model.pt", map_location=dev, weights_only=True)
    policy_lm = ProtoMindLM.from_config(len(vocab), cfg, grad_checkpoint=bool(args.grad_checkpoint)).to(dev)
    policy_lm.load_state_dict(lm_sd)

    ref_lm = ProtoMindLM.from_config(len(vocab), cfg, grad_checkpoint=False).to(dev)
    ref_lm.load_state_dict(lm_sd)
    ref_lm.eval()
    for p in ref_lm.parameters():
        p.requires_grad_(False)

    embedder = ThoughtBoxEmbedder.from_state_dict(
        torch.load(init_dir / "embedder.pt", map_location=dev, weights_only=True),
        d_model=cfg["d_model"],
        n_prefix=cfg.get("n_prefix", 10),
    ).to(dev).eval()
    projector = WorkspaceProjector(d_model=cfg["d_model"]).to(dev).eval()
    projector.load_state_dict(torch.load(init_dir / "projector.pt", map_location=dev, weights_only=True))
    for p in list(embedder.parameters()) + list(projector.parameters()):
        p.requires_grad_(False)

    pairs_obj = torch.load(ROOT / args.pairs, map_location="cpu", weights_only=False)
    train_pairs: list[dict] = list(pairs_obj["train_pairs"])
    val_pairs: list[dict] = list(pairs_obj.get("val_pairs", []))
    if not train_pairs:
        raise RuntimeError("No training pairs in DPO dataset")

    batch_size = min(int(args.batch), len(train_pairs))
    steps_per_epoch = max(1, len(train_pairs) // batch_size)
    total_steps = max(1, int(round(steps_per_epoch * float(args.epochs))))
    if args.steps > 0:
        eff_epochs = (int(args.steps) * batch_size) / max(1, len(train_pairs))
        verify_dpo_epoch_budget(eff_epochs, float(args.max_epochs))
        total_steps = int(args.steps)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("vocab.json", "unit_tokenizer.json", "dynamic_unit_tokenizer.json", "lang_stats.json"):
        if (init_dir / fn).exists():
            shutil.copy2(init_dir / fn, out_dir / fn)
    (out_dir / "model_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    opt = torch.optim.AdamW(policy_lm.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    use_bf16 = bool(getattr(args, "bf16", False) and dev.type == "cuda")
    use_fp16 = bool(getattr(args, "fp16", False) and dev.type == "cuda" and not use_bf16)
    amp_enabled = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    pad_id = int(vocab.stoi.get(DOC_SEP, 0))
    ctx = int(cfg["ctx"])

    loss_type = str(getattr(args, "loss_type", "ipo")).lower()
    target_margin = 1.0 / (2.0 * max(1e-4, float(args.beta)))

    @torch.no_grad()
    def eval_dpo() -> dict:
        if not val_pairs:
            return {"val_dpo_loss": 0.0, "val_dpo_acc": 0.0, "val_margin": 0.0, "val_chosen_nll": 0.0}
        policy_lm.eval()
        ep_losses, ep_accs, ep_margins, all_nlls = [], [], [], []
        fb_losses, fb_accs, fb_margins = [], [], []
        for start in range(0, min(len(val_pairs), batch_size * 8), batch_size):
            batch_items = val_pairs[start : start + batch_size]
            desk_b = _collate_desk_inputs(batch_items, pad_id, ctx, dev)
            xc, mc = _collate_dpo_branch(batch_items, "chosen_ids", pad_id, ctx, dev)
            xr, mr = _collate_dpo_branch(batch_items, "rejected_ids", pad_id, ctx, dev)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                pref = _build_thought_prefix(ref_lm, embedder, projector, desk_b)
                pi_c, nll_c = _sequence_logp_and_nll(policy_lm, xc, mc, pref)
                pi_r, _ = _sequence_logp_and_nll(policy_lm, xr, mr, pref)
                ref_c, _ = _sequence_logp_and_nll(ref_lm, xc, mc, pref)
                ref_r, _ = _sequence_logp_and_nll(ref_lm, xr, mr, pref)
            delta = (pi_c - ref_c) - (pi_r - ref_r)
            dpo_l = (delta - target_margin) ** 2 if loss_type == "ipo" else -F.logsigmoid(args.beta * delta)
            ep_mask = desk_b["is_epistemic"]
            if ep_mask.any():
                ep_losses.extend(dpo_l[ep_mask].tolist())
                ep_accs.extend((delta[ep_mask] > 0).float().tolist())
                ep_margins.extend(delta[ep_mask].tolist())
            fb_losses.extend(dpo_l.tolist())
            fb_accs.extend((delta > 0).float().tolist())
            fb_margins.extend(delta.tolist())
            all_nlls.extend(nll_c.tolist())
        use_l = ep_losses if ep_losses else fb_losses
        use_a = ep_accs if ep_accs else fb_accs
        use_m = ep_margins if ep_margins else fb_margins
        return {
            "val_dpo_loss": round(sum(use_l) / max(1, len(use_l)), 4),
            "val_dpo_acc": round(sum(use_a) / max(1, len(use_a)), 4),
            "val_margin": round(sum(use_m) / max(1, len(use_m)), 4),
            "val_chosen_nll": round(sum(all_nlls) / max(1, len(all_nlls)), 4),
        }

    init_ev = eval_dpo()
    best_score = float("inf")
    log: list[dict] = []
    idx_order: list[int] = []
    cursor = 0

    for step in range(1, total_steps + 1):
        if cursor + batch_size > len(idx_order):
            idx_order = list(range(len(train_pairs)))
            rng.shuffle(idx_order)
            cursor = 0
        batch_items = [train_pairs[i] for i in idx_order[cursor : cursor + batch_size]]
        cursor += batch_size

        policy_lm.train()
        opt.zero_grad(set_to_none=True)
        desk_b = _collate_desk_inputs(batch_items, pad_id, ctx, dev)
        xc, mc = _collate_dpo_branch(batch_items, "chosen_ids", pad_id, ctx, dev)
        xr, mr = _collate_dpo_branch(batch_items, "rejected_ids", pad_id, ctx, dev)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            pref = _build_thought_prefix(ref_lm, embedder, projector, desk_b)
            pi_c, nll_c = _sequence_logp_and_nll(policy_lm, xc, mc, pref)
            pi_r, _ = _sequence_logp_and_nll(policy_lm, xr, mr, pref)
            with torch.no_grad():
                ref_c, _ = _sequence_logp_and_nll(ref_lm, xc, mc, pref)
                ref_r, _ = _sequence_logp_and_nll(ref_lm, xr, mr, pref)
            delta = (pi_c - ref_c) - (pi_r - ref_r)
            per_dpo = (delta - target_margin) ** 2 if loss_type == "ipo" else -F.logsigmoid(args.beta * delta)
            w_dpo = torch.where(
                desk_b["is_epistemic"],
                torch.ones_like(per_dpo),
                torch.where(desk_b["is_repeat_neg"], torch.full_like(per_dpo, 0.20), torch.zeros_like(per_dpo)),
            )
            w_sum = w_dpo.sum()
            dpo_loss = (per_dpo * w_dpo).sum() / w_sum.clamp_min(1.0) if float(w_sum.item()) > 0.0 else per_dpo.new_zeros(())
            sft_loss = nll_c.mean()
            total_loss = dpo_loss + float(args.sft_weight) * sft_loss

        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(policy_lm.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == total_steps:
            ev = eval_dpo()
            row = {
                "step": step,
                "train_dpo": round(float(dpo_loss.item()), 4),
                "train_sft": round(float(sft_loss.item()), 4),
                "train_acc": round(float((delta > 0).float().mean().item()), 4),
                **ev,
                "sec": round(time.time() - t0, 1),
            }
            log.append(row)
            print(
                f"[stage5-dpo] step {step}/{total_steps} tr_dpo={row['train_dpo']:.4f} "
                f"val_dpo={row['val_dpo_loss']:.4f} val_acc={row['val_dpo_acc']:.3f} "
                f"margin={row['val_margin']:.4f} nll={row['val_chosen_nll']:.4f} {row['sec']}s",
                flush=True,
            )
            sel = row["val_dpo_loss"] + 0.1 * row["val_chosen_nll"]
            nll_ok = (not val_pairs) or (row["val_chosen_nll"] <= init_ev["val_chosen_nll"] + 0.10)
            if (sel < best_score and nll_ok) or not (out_dir / "model.pt").exists():
                if nll_ok:
                    best_score = sel
                torch.save(policy_lm.state_dict(), out_dir / "model.pt")
                torch.save(embedder.state_dict(), out_dir / "embedder.pt")
                torch.save(projector.state_dict(), out_dir / "projector.pt")

    if not (out_dir / "model.pt").exists():
        torch.save(policy_lm.state_dict(), out_dir / "model.pt")
        torch.save(embedder.state_dict(), out_dir / "embedder.pt")
        torch.save(projector.state_dict(), out_dir / "projector.pt")

    eff_epochs = round((total_steps * batch_size) / max(1, len(train_pairs)), 3)
    info = {
        "mode": "stage5_dpo",
        "init_from": str(args.init_from),
        "pairs": str(args.pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "steps": total_steps,
        "batch": batch_size,
        "effective_epochs": eff_epochs,
        "max_epochs": float(args.max_epochs),
        "loss_type": loss_type,
        "beta": float(args.beta),
        "sft_weight": float(args.sft_weight),
        "lr": float(args.lr),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "sec": round(time.time() - t0, 1),
        "log": log,
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE stage5_dpo", info["sec"], "sec", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5 WorkingDesk-conditioned DPO")
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-epochs", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--loss-type", default="ipo", choices=("ipo", "dpo"))
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--sft-weight", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    run_stage5_dpo(args)


if __name__ == "__main__":
    main()
