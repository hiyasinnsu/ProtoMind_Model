"""Training script for ProtoMindV1 and BaselineTransformer."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ModelConfig, ModelConfigV15, TrainConfig, TrainConfigV15
from env.generator import META_AMBIGUOUS, META_CONTRADICTORY, META_SOLVABLE
from models.baseline_rel import BaselineRelTransformer
from models.baseline_transformer import BaselineTransformer
from models.common import grid_ce_loss, predict_grid_from_logits
from models.protomind import ProtoMindV1
from models.protomind_v15 import ProtoMindV15


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(pt_path: Path) -> TensorDataset:
    data = torch.load(pt_path, map_location="cpu", weights_only=True)
    return TensorDataset(
        data["examples_x"],
        data["examples_y"],
        data["query_x"],
        data["query_y"],
        data["alt_query_y"],
        data["meta_label"],
    )


def compute_protomind_loss(
    out: dict[str, object],
    examples_x: torch.Tensor,
    examples_y: torch.Tensor,
    query_x: torch.Tensor,
    query_y: torch.Tensor,
    alt_query_y: torch.Tensor,
    meta_label: torch.Tensor,
    tcfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute deep-supervised ProtoMind loss with MCL + JSD symmetry breaking on AMBIGUOUS."""
    del examples_x, examples_y
    step_outputs: list[dict[str, torch.Tensor]] = out["step_outputs"]  # type: ignore[assignment]
    T = len(step_outputs)
    B = meta_label.shape[0]
    M = step_outputs[0]["hyp_weights"].shape[1]
    device = meta_label.device

    solv_mask = meta_label == META_SOLVABLE
    amb_mask = meta_label == META_AMBIGUOUS
    valid_ex_mask = meta_label != META_CONTRADICTORY
    valid_q_denom = max(1, int((solv_mask | amb_mask).sum().item()))

    step_weights = torch.arange(1, T + 1, device=device, dtype=torch.float32)
    step_weights = step_weights / step_weights.sum()

    eye_m = torch.eye(M, device=device, dtype=torch.float32)
    pair_diag_inf = eye_m.unsqueeze(0) * 1e9  # (1, M, M)

    total_loss = torch.zeros((), device=device)
    last_stats: dict[str, float] = {}

    for t_idx, st in enumerate(step_outputs):
        w_t = step_weights[t_idx]

        # 1. Verification loss (SOLVABLE + AMBIGUOUS only; never CONTRADICTORY)
        ver_err = st["verify_err"]  # (B, M)
        per_sample_ver = 0.5 * ver_err.mean(dim=-1) + 0.5 * ver_err.min(dim=-1).values
        if valid_ex_mask.any():
            l_verify = per_sample_ver[valid_ex_mask].mean()
        else:
            l_verify = torch.zeros((), device=device)

        # 2. Query loss
        hyp_logits = st["hyp_logits"]  # (lc, ls, lz) each (B, M, 25, C)
        qx_exp = query_x.unsqueeze(1).expand(B, M, 5, 5, 3)
        qy1_exp = query_y.unsqueeze(1).expand(B, M, 5, 5, 3)
        qy2_exp = alt_query_y.unsqueeze(1).expand(B, M, 5, 5, 3)
        unchg_w = float(getattr(tcfg, "unchg_obj_weight", 1.0))

        d1 = grid_ce_loss(
            hyp_logits, qy1_exp, input_grid=qx_exp, change_weight=tcfg.change_weight, unchg_obj_weight=unchg_w, reduction="none"
        )  # (B, M)
        d2 = grid_ce_loss(
            hyp_logits, qy2_exp, input_grid=qx_exp, change_weight=tcfg.change_weight, unchg_obj_weight=unchg_w, reduction="none"
        )  # (B, M)
        l_mix = grid_ce_loss(
            st["logits"], query_y, input_grid=query_x, change_weight=tcfg.change_weight, unchg_obj_weight=unchg_w, reduction="none"
        )  # (B,)

        l_query = torch.zeros((), device=device)
        if solv_mask.any():
            hw = st["hyp_weights"][solv_mask]
            d1_s = d1[solv_mask]
            l_solv = 0.5 * l_mix[solv_mask] + 0.25 * (hw * d1_s).sum(dim=-1) + 0.25 * d1_s.mean(dim=-1)
            l_query = l_query + l_solv.sum() / valid_q_denom

        if amb_mask.any():
            d1_a = d1[amb_mask]  # (Ba, M)
            d2_a = d2[amb_mask]  # (Ba, M)
            # Multiple Choice Learning: best distinct pair (m1 != m2) covering both valid outputs
            pair_cost = d1_a.unsqueeze(2) + d2_a.unsqueeze(1) + pair_diag_inf
            best_pair = 0.5 * pair_cost.amin(dim=(1, 2))
            nearest_each = torch.minimum(d1_a, d2_a).mean(dim=-1)
            l_amb = 0.7 * best_pair + 0.3 * nearest_each
            l_query = l_query + l_amb.sum() / valid_q_denom

        # 3. Output probability space symmetry-breaking (JSD margin on AMBIGUOUS, consistency on SOLVABLE)
        l_jsd = torch.zeros((), device=device)
        if amb_mask.any():
            l_jsd_amb = F.relu(tcfg.jsd_margin - st["js_max"][amb_mask]).mean()
            l_jsd = l_jsd + tcfg.jsd_margin_weight * l_jsd_amb
        if solv_mask.any():
            l_jsd_solv = (st["js_mean"][solv_mask] + 0.5 * st["js_max"][solv_mask]).mean()
            l_jsd = l_jsd + tcfg.jsd_solv_weight * l_jsd_solv

        # 4. Metacognitive classification loss
        l_meta = F.cross_entropy(st["meta_logits"], meta_label)

        # 5. Halting readiness signal (light auxiliary supervision)
        halt_target = ((meta_label == META_SOLVABLE) & (st["min_ver_err"].detach() < 0.35)).to(torch.float32)
        l_halt = F.binary_cross_entropy_with_logits(st["halt_logit"], halt_target)

        # 6. Hypothesis slot vector diversity regularizer
        h_norm = F.normalize(st["hyp_slots"], p=2, dim=-1)
        sim = torch.bmm(h_norm, h_norm.transpose(1, 2))  # (B, M, M)
        off_diag = sim * (1.0 - eye_m.unsqueeze(0))
        l_div_per = off_diag.square().sum(dim=(1, 2)) / max(1, M * (M - 1))
        if amb_mask.any():
            l_div = 0.7 * l_div_per[amb_mask].mean() + 0.3 * l_div_per.mean()
        else:
            l_div = l_div_per.mean()

        step_loss = (
            tcfg.verify_weight * l_verify
            + tcfg.query_weight * l_query
            + l_jsd
            + tcfg.meta_weight * l_meta
            + 0.05 * l_halt
            + tcfg.div_weight * l_div
        )
        total_loss = total_loss + w_t * step_loss

        if t_idx == T - 1:
            last_stats = {
                "l_verify": float(l_verify.item()),
                "l_query": float(l_query.item()),
                "l_meta": float(l_meta.item()),
                "l_jsd": float(l_jsd.item()),
                "l_div": float(l_div.item()),
            }

    return total_loss, last_stats


def compute_baseline_loss(
    out: dict[str, torch.Tensor],
    query_x: torch.Tensor,
    query_y: torch.Tensor,
    meta_label: torch.Tensor,
    tcfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    solv_mask = meta_label == META_SOLVABLE
    l_meta = F.cross_entropy(out["meta_logits"], meta_label)
    if solv_mask.any():
        unchg_w = float(getattr(tcfg, "unchg_obj_weight", 1.0))
        l_q = grid_ce_loss(
            out["logits"],
            query_y,
            input_grid=query_x,
            change_weight=tcfg.change_weight,
            unchg_obj_weight=unchg_w,
            reduction="none",
        )
        l_query = l_q[solv_mask].mean()
    else:
        l_query = torch.zeros((), device=meta_label.device)

    total = tcfg.query_weight * l_query + tcfg.meta_weight * l_meta
    return total, {
        "l_verify": 0.0,
        "l_query": float(l_query.item()),
        "l_meta": float(l_meta.item()),
        "l_jsd": 0.0,
        "l_div": 0.0,
    }


@torch.no_grad()
def eval_validation(
    model: nn.Module,
    model_type: str,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    solv_exact = 0
    solv_total = 0
    meta_correct = 0
    meta_total = 0
    js_solv_sum = 0.0
    js_amb_sum = 0.0
    jsmax_solv_sum = 0.0
    jsmax_amb_sum = 0.0
    amb_total = 0

    for ex_x, ex_y, qx, qy, _, meta in loader:
        ex_x = ex_x.to(device)
        ex_y = ex_y.to(device)
        qx = qx.to(device)
        qy = qy.to(device)
        meta = meta.to(device)

        out = model(ex_x, ex_y, qx)
        pred_grid = predict_grid_from_logits(out["logits"])
        meta_pred = out["meta_logits"].argmax(dim=-1)

        meta_correct += int((meta_pred == meta).sum().item())
        meta_total += int(meta.numel())

        solv_m = meta == META_SOLVABLE
        is_proto = model_type in ("protomind", "protomind_v15")
        if solv_m.any():
            exact = (pred_grid[solv_m] == qy[solv_m].long()).all(dim=(-3, -2, -1))
            solv_exact += int(exact.sum().item())
            solv_total += int(solv_m.sum().item())
            if is_proto:
                js_solv_sum += float(out["js_mean"][solv_m].sum().item())
                jsmax_solv_sum += float(out["js_max"][solv_m].sum().item())

        amb_m = meta == META_AMBIGUOUS
        if amb_m.any() and is_proto:
            js_amb_sum += float(out["js_mean"][amb_m].sum().item())
            jsmax_amb_sum += float(out["js_max"][amb_m].sum().item())
            amb_total += int(amb_m.sum().item())

    solv_acc = solv_exact / max(1, solv_total)
    meta_acc = meta_correct / max(1, meta_total)
    is_proto = model_type in ("protomind", "protomind_v15")
    return {
        "val_solv_exact": solv_acc,
        "val_meta_acc": meta_acc,
        "val_score": 0.5 * solv_acc + 0.5 * meta_acc,
        "val_js_solv": js_solv_sum / max(1, solv_total) if is_proto else 0.0,
        "val_js_amb": js_amb_sum / max(1, amb_total) if is_proto else 0.0,
        "val_jsmax_solv": jsmax_solv_sum / max(1, solv_total) if is_proto else 0.0,
        "val_jsmax_amb": jsmax_amb_sum / max(1, amb_total) if is_proto else 0.0,
    }


def build_model(
    model_type: str,
    mcfg: ModelConfig | ModelConfigV15,
    tcfg: TrainConfig | TrainConfigV15,
) -> nn.Module:
    if model_type == "protomind":
        return ProtoMindV1(
            d_model=mcfg.d_model,
            n_heads=mcfg.n_heads,
            num_fact_slots=mcfg.num_fact_slots,
            num_hyp_slots=mcfg.num_hyp_slots,
            num_thinking_steps=mcfg.num_thinking_steps,
            grad_steps=mcfg.grad_steps,
            predictor_layers=mcfg.predictor_layers,
            predictor_d_ff=mcfg.predictor_d_ff,
            relational_layers=mcfg.relational_layers,
            relational_d_ff=mcfg.relational_d_ff,
            verify_temp=mcfg.verify_temp,
            dropout=mcfg.dropout,
            change_weight=tcfg.change_weight,
        )
    if model_type == "baseline":
        return BaselineTransformer(
            d_model=mcfg.d_model,
            n_heads=mcfg.n_heads,
            n_layers=mcfg.baseline_layers,
            d_ff=mcfg.baseline_d_ff,
            dropout=mcfg.dropout,
        )
    if model_type == "protomind_v15":
        return ProtoMindV15(
            d_model=mcfg.d_model,
            n_heads=mcfg.n_heads,
            num_fact_slots=mcfg.num_fact_slots,
            num_hyp_slots=mcfg.num_hyp_slots,
            num_thinking_steps=mcfg.num_thinking_steps,
            grad_steps=mcfg.grad_steps,
            predictor_d_ff=mcfg.predictor_d_ff,
            relational_layers=mcfg.relational_layers,
            relational_d_ff=mcfg.relational_d_ff,
            edge_rank=mcfg.edge_rank,
            verify_temp=mcfg.verify_temp,
            verify_temp_pred=mcfg.verify_temp_pred,
            dropout=mcfg.dropout,
            change_weight=tcfg.change_weight,
            unchg_obj_weight=float(getattr(tcfg, "unchg_obj_weight", 1.0)),
        )
    if model_type == "baseline_rel":
        return BaselineRelTransformer(
            d_model=mcfg.d_model,
            n_heads=mcfg.n_heads,
            n_layers=mcfg.baseline_rel_layers,
            d_ff=mcfg.baseline_rel_d_ff,
            edge_rank=mcfg.edge_rank,
            dropout=mcfg.dropout,
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def atomic_save_checkpoint(state: dict, path: Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ProtoMind or Baseline models")
    parser.add_argument(
        "--model",
        choices=["protomind", "baseline", "protomind_v15", "baseline_rel"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--grad-steps", type=int, default=None)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    is_v15 = args.model in ("protomind_v15", "baseline_rel")
    default_mcfg = ModelConfigV15() if is_v15 else ModelConfig()
    default_tcfg = TrainConfigV15() if is_v15 else TrainConfig()

    epochs = default_tcfg.epochs if args.epochs is None else args.epochs
    batch_size = default_tcfg.batch_size if args.batch_size is None else args.batch_size
    lr = default_tcfg.lr if args.lr is None else args.lr
    steps = default_mcfg.num_thinking_steps if args.steps is None else args.steps
    grad_steps = default_mcfg.grad_steps if args.grad_steps is None else args.grad_steps

    set_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    if is_v15:
        mcfg = ModelConfigV15(num_thinking_steps=steps, grad_steps=grad_steps)
        tcfg = TrainConfigV15(batch_size=batch_size, epochs=epochs, lr=lr)
    else:
        mcfg = ModelConfig(num_thinking_steps=steps, grad_steps=grad_steps)
        tcfg = TrainConfig(batch_size=batch_size, epochs=epochs, lr=lr)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = load_dataset(data_dir / "train.pt")
    val_ds = load_dataset(data_dir / "val_id.pt")
    train_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=train_gen, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(args.model, mcfg, tcfg).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg.weight_decay)
    warmup_epochs = int(getattr(tcfg, "warmup_epochs", 0))
    epoch_cooldown_sec = float(getattr(tcfg, "epoch_cooldown_sec", 0.0))
    if warmup_epochs > 0:
        steps_per_epoch = max(1, len(train_loader))
        total_sched_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = max(1, warmup_epochs * steps_per_epoch)

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return max(0.1, float(step_idx + 1) / float(warmup_steps))
            prog = float(step_idx - warmup_steps) / float(max(1, total_sched_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    step_rng = np.random.default_rng(args.seed)

    best_score = -1.0
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"Start training model={args.model} seed={args.seed} params={param_count:,} "
        f"device={device} bs={batch_size} epochs={epochs} lr={lr} T={steps} grad_steps={grad_steps}"
    )

    is_proto = args.model in ("protomind", "protomind_v15")

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        stat_acc = {"l_verify": 0.0, "l_query": 0.0, "l_meta": 0.0, "l_jsd": 0.0, "l_div": 0.0}

        for ex_x, ex_y, qx, qy, alt_qy, meta in train_loader:
            ex_x = ex_x.to(device)
            ex_y = ex_y.to(device)
            qx = qx.to(device)
            qy = qy.to(device)
            alt_qy = alt_qy.to(device)
            meta = meta.to(device)

            optimizer.zero_grad(set_to_none=True)
            if args.model == "protomind_v15":
                choices = mcfg.train_steps_choices
                step_t = int(choices[int(step_rng.integers(len(choices)))])
                out = model(ex_x, ex_y, qx, steps=step_t)
            else:
                out = model(ex_x, ex_y, qx)
            if is_proto:
                loss, st = compute_protomind_loss(out, ex_x, ex_y, qx, qy, alt_qy, meta, tcfg)
            else:
                loss, st = compute_baseline_loss(out, qx, qy, meta, tcfg)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss encountered at epoch {epoch}")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            optimizer.step()
            if warmup_epochs > 0:
                scheduler.step()

            loss_sum += float(loss.item())
            n_batches += 1
            for k in stat_acc:
                stat_acc[k] += st[k]

        if warmup_epochs == 0:
            scheduler.step()
        val_metrics = eval_validation(model, args.model, val_loader, device)
        ep_sec = time.perf_counter() - ep_t0

        if device.type == "cuda":
            torch.cuda.empty_cache()
        if epoch_cooldown_sec > 0.0 and epoch < epochs:
            time.sleep(epoch_cooldown_sec)

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, n_batches),
            **{k: v / max(1, n_batches) for k, v in stat_acc.items()},
            **val_metrics,
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": round(ep_sec, 2),
        }
        history.append(row)

        ckpt = {
            "model_type": args.model,
            "seed": args.seed,
            "epoch": epoch,
            "model_config": mcfg.__dict__,
            "train_config": tcfg.__dict__,
            "model_state": model.state_dict(),
            "val_metrics": val_metrics,
            "param_count": param_count,
        }
        atomic_save_checkpoint(ckpt, out_dir / "latest.pt")
        if val_metrics["val_score"] > best_score:
            best_score = val_metrics["val_score"]
            atomic_save_checkpoint(ckpt, out_dir / "best.pt")

        print(
            f"[ep {epoch:02d}/{epochs:02d}] loss={row['train_loss']:.4f} "
            f"(q={row['l_query']:.3f} m={row['l_meta']:.3f} v={row['l_verify']:.3f} j={row['l_jsd']:.3f}) "
            f"val_solv={row['val_solv_exact']:.4f} val_meta={row['val_meta_acc']:.4f} "
            f"js(s/a)={row['val_js_solv']:.3f}/{row['val_js_amb']:.3f} "
            f"jsmax(s/a)={row['val_jsmax_solv']:.3f}/{row['val_jsmax_amb']:.3f} ({ep_sec:.1f}s)"
        )

    total_sec = time.perf_counter() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    summary = {
        "model_type": args.model,
        "seed": args.seed,
        "epochs": epochs,
        "param_count": param_count,
        "best_val_score": best_score,
        "total_seconds": round(total_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Finished in {total_sec:.1f}s, best_val_score={best_score:.4f}, peak_vram={peak_vram_gb:.3f}GB")


if __name__ == "__main__":
    main()
