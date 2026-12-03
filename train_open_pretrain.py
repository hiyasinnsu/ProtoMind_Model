"""Scalable staged pretrainer combining open `.bin` (`uint16`) shards + local `.pt` buckets.

Design features:
- Gemini-style staged curriculum + slight Chinchilla over-train support with a
  strict programmatic epoch guard (`verify_epoch_budget(..., max_epochs=4.0)`).
- Supports Modern ProtoMindLM (RoPE + RMSNorm + SwiGLU + GQA + SDPA + grad checkpointing)
  as well as Legacy ProtoMindLM.
- Resumable (`checkpoint_latest.pt` / `--resume-from`) + optional `torch.compile`.
- Per-source validation loss tracking across both open and local heldout sources.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.thought_lm import ProtoMindLM  # noqa: E402


def allocate_stage_steps(total_steps: int, fractions: list[float]) -> list[int]:
    """Allocate integer step counts summing to `total_steps` cleanly."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    f_sum = sum(fractions)
    if f_sum <= 0.0:
        raise ValueError("Stage fractions must sum to > 0")
    norm = [f / f_sum for f in fractions]
    raw = [total_steps * f for f in norm]
    steps = [max(1, int(math.floor(x))) for x in raw]
    # Adjust largest remainder if total doesn't match (rare when tiny total_steps)
    diff = total_steps - sum(steps)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - math.floor(raw[i]), reverse=(diff > 0))
    idx = 0
    while diff != 0:
        pos = order[idx % len(order)]
        if diff > 0:
            steps[pos] += 1
            diff -= 1
        elif steps[pos] > 1:
            steps[pos] -= 1
            diff += 1
        idx += 1
    return steps


def verify_epoch_budget(
    curriculum: dict,
    source_tokens: dict[str, int],
    *,
    max_epochs: float = 4.0,
    total_steps_override: int | None = None,
    tokens_per_step_override: int | None = None,
) -> dict[str, float]:
    """Verify every weighted source in `curriculum` stays at or below `max_epochs` reuse."""
    total_steps = int(total_steps_override or curriculum["total_steps"])
    tok_per_step = int(tokens_per_step_override or curriculum["tokens_per_step"])
    stages = curriculum.get("stages", [])
    if not stages:
        raise ValueError("Curriculum contains no stages")

    st_steps = allocate_stage_steps(total_steps, [float(s["fraction"]) for s in stages])
    allocated: dict[str, float] = {k: 0.0 for k in source_tokens}

    for st, n_steps in zip(stages, st_steps):
        weights = {str(k): float(v) for k, v in st.get("weights", {}).items() if float(v) > 0.0}
        missing = [k for k in weights if k not in source_tokens or int(source_tokens[k]) <= 0]
        if missing:
            raise ValueError(f"Curriculum stage {st.get('name', '?')!r} references missing/empty sources: {missing}")
        w_sum = sum(weights.values())
        if w_sum <= 0.0:
            raise ValueError(f"Curriculum stage {st.get('name', '?')!r} has zero weight sum")
        stage_toks = float(n_steps * tok_per_step)
        for src, w in weights.items():
            allocated[src] += stage_toks * (w / w_sum)

    epochs: dict[str, float] = {}
    violations: dict[str, float] = {}
    for src, tok_used in allocated.items():
        if tok_used <= 0.0:
            epochs[src] = 0.0
            continue
        ep = tok_used / float(source_tokens[src])
        epochs[src] = round(ep, 4)
        if ep > max_epochs + 1e-6:
            violations[src] = round(ep, 4)

    if violations:
        raise ValueError(
            f"Epoch budget exceeded (> {max_epochs} epochs) for sources: {violations}"
        )
    return epochs


def _total_system_ram_bytes() -> int:
    """Return physical system RAM in bytes across Linux/macOS/Windows."""
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        if os.name == "nt":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys)
    except Exception:
        pass
    return 8 * (1024 ** 3)


class HybridDataPool:
    """Unified sampler across open `.bin` (RAM or memmap `uint16`) shards and local `.pt` buckets."""

    def __init__(
        self,
        *,
        open_dir: Path | None,
        local_buckets_pt: Path | None,
        split: str = "train",
        seed: int = 20261128,
        preload_ram: bool = True,
    ) -> None:
        self.np_rng = np.random.default_rng(seed)
        self.open_shards: dict[str, np.ndarray] = {}
        self.local_buckets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._pin_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        if open_dir is not None:
            man_path = open_dir / "open_manifest.json"
            if not man_path.exists():
                raise FileNotFoundError(f"Missing open manifest: {man_path}")
            man = json.loads(man_path.read_text(encoding="utf-8"))
            key_file = "train_file" if split == "train" else "val_file"
            pending: list[tuple[str, Path]] = []
            total_bytes = 0
            for src, meta in man.get("sources", {}).items():
                fp = open_dir / meta[key_file]
                if fp.exists() and fp.stat().st_size > 0:
                    pending.append((src, fp))
                    total_bytes += int(fp.stat().st_size)
            sys_ram = _total_system_ram_bytes()
            ram_cap = (16 * (1024 ** 3)) if sys_ram >= (32 * (1024 ** 3)) else (4 * (1024 ** 3))
            ram_cap = min(ram_cap, int(sys_ram * 0.45))
            use_ram = bool(preload_ram and total_bytes < ram_cap)
            for src, fp in pending:
                if use_ram:
                    self.open_shards[src] = np.fromfile(fp, dtype=np.uint16)
                else:
                    self.open_shards[src] = np.memmap(fp, dtype=np.uint16, mode="r")

        if local_buckets_pt is not None and local_buckets_pt.exists():
            bk = torch.load(local_buckets_pt, map_location="cpu", weights_only=False)
            bdict = bk["train_buckets" if split == "train" else "val_buckets"]
            for src, pair in bdict.items():
                if pair[0].numel() > 0:
                    self.local_buckets[src] = pair

    def source_tokens(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for k, mm in self.open_shards.items():
            out[k] = int(mm.shape[0])
        for k, (_, mask) in self.local_buckets.items():
            out[k] = int(mask.sum().item())
        return out

    def _sample_source_cpu(self, src: str, batch_size: int, ctx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = ctx + 1
        tok_range = np.arange(seq_len, dtype=np.int64)[None, :]
        if src in self.open_shards:
            mm = self.open_shards[src]
            n = int(mm.shape[0])
            if n <= seq_len:
                reps = int(math.ceil((seq_len + 2) / max(1, n)))
                tiled = np.tile(np.asarray(mm, dtype=np.int32), reps)
                starts = self.np_rng.integers(0, len(tiled) - seq_len, size=batch_size, dtype=np.int64)
                arr = tiled[starts[:, None] + tok_range]
            else:
                starts = self.np_rng.integers(0, n - seq_len, size=batch_size, dtype=np.int64)
                arr = mm[starts[:, None] + tok_range].astype(np.int32)
            x = torch.from_numpy(arr)
            m = torch.ones_like(x, dtype=torch.bool)
            return x, m

        if src in self.local_buckets:
            seqs, masks = self.local_buckets[src]
            if seqs.dim() == 1:
                n = int(seqs.shape[0])
                if n <= seq_len:
                    reps = int(math.ceil((seq_len + 2) / max(1, n)))
                    seqs = seqs.repeat(reps)
                    masks = masks.repeat(reps)
                    n = int(seqs.shape[0])
                starts = self.np_rng.integers(0, n - seq_len, size=batch_size, dtype=np.int64)
                offs = torch.from_numpy(starts[:, None] + tok_range)
                return seqs[offs].to(torch.int32), masks[offs].bool()

            n_rows, row_len = seqs.shape
            if row_len >= seq_len:
                idx = torch.from_numpy(self.np_rng.integers(0, n_rows, size=batch_size, dtype=np.int64))
                return seqs[idx, :seq_len].to(torch.int32), masks[idx, :seq_len].bool()
            reps = int(math.ceil(seq_len / row_len))
            idx = torch.from_numpy(self.np_rng.integers(0, n_rows, size=batch_size * reps, dtype=np.int64))
            return seqs[idx].view(batch_size, reps * row_len)[:, :seq_len].to(torch.int32), masks[idx].view(batch_size, reps * row_len)[:, :seq_len].bool()

        raise KeyError(f"Source {src!r} not found in open shards or local buckets")

    def _to_device_batch(self, x_cpu: torch.Tensor, m_cpu: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device.type == "cuda":
            key = (int(x_cpu.shape[0]), int(x_cpu.shape[1]))
            cached = self._pin_cache.get(key)
            if cached is None:
                pin_x = torch.empty(key, dtype=torch.int32, pin_memory=True)
                pin_m = torch.empty(key, dtype=torch.bool, pin_memory=True)
                cached = (pin_x, pin_m)
                self._pin_cache[key] = cached
            pin_x, pin_m = cached
            pin_x.copy_(x_cpu)
            pin_m.copy_(m_cpu)
            return pin_x.to(device, non_blocking=True).long(), pin_m.to(device, non_blocking=True)
        return x_cpu.to(device=device, dtype=torch.long), m_cpu.to(device=device, dtype=torch.bool)

    def sample_source(
        self, src: str, batch_size: int, ctx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, m = self._sample_source_cpu(src, batch_size, ctx)
        return self._to_device_batch(x, m, device)

    def sample_mixed_batch(
        self,
        weights: dict[str, float],
        batch_size: int,
        ctx: int,
        device: torch.device,
        py_rng: random.Random,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        avail = [(k, float(v)) for k, v in weights.items() if float(v) > 0.0 and (k in self.open_shards or k in self.local_buckets)]
        if not avail:
            raise RuntimeError("No available sources for stage weights")
        keys = [k for k, _ in avail]
        probs = [w for _, w in avail]
        chosen = py_rng.choices(keys, weights=probs, k=batch_size)
        counts: dict[str, int] = {}
        for k in chosen:
            counts[k] = counts.get(k, 0) + 1
        xs, ms = [], []
        for k, cnt in counts.items():
            xk, mk = self._sample_source_cpu(k, cnt, ctx)
            xs.append(xk)
            ms.append(mk)
        x_all = torch.cat(xs, dim=0)
        m_all = torch.cat(ms, dim=0)
        perm = torch.randperm(x_all.shape[0])
        return self._to_device_batch(x_all[perm], m_all[perm], device)


def _unwrap(model: torch.nn.Module) -> ProtoMindLM:
    return getattr(model, "_orig_mod", model)  # type: ignore[return-value]


def _pack_opt_state_bf16(opt_sd: dict) -> dict:
    """Serialize AdamW exp_avg/exp_avg_sq as bfloat16 on CPU while keeping step tensors in fp32."""
    state_out = {}
    for k, st_d in opt_sd.get("state", {}).items():
        if not isinstance(st_d, dict):
            state_out[k] = st_d
            continue
        nd = {}
        for sk, sv in st_d.items():
            if torch.is_tensor(sv) and sk in ("exp_avg", "exp_avg_sq") and sv.is_floating_point():
                nd[sk] = sv.detach().to(dtype=torch.bfloat16, device="cpu")
            elif torch.is_tensor(sv):
                nd[sk] = sv.detach().cpu()
            else:
                nd[sk] = sv
        state_out[k] = nd
    return {"state": state_out, "param_groups": opt_sd.get("param_groups", [])}


def _unpack_opt_state_bf16(opt_sd: dict, device: torch.device) -> dict:
    """Restore bfloat16 AdamW moments back to float32 on `device` while keeping scalar step tensors on CPU."""
    state_out = {}
    for k, st_d in opt_sd.get("state", {}).items():
        if not isinstance(st_d, dict):
            state_out[k] = st_d
            continue
        nd = {}
        for sk, sv in st_d.items():
            if torch.is_tensor(sv) and sk in ("exp_avg", "exp_avg_sq"):
                nd[sk] = sv.to(dtype=torch.float32, device=device)
            elif torch.is_tensor(sv):
                nd[sk] = sv.detach().cpu() if sk == "step" else sv.to(device=device)
            else:
                nd[sk] = sv
        state_out[k] = nd
    return {"state": state_out, "param_groups": opt_sd.get("param_groups", [])}


def _head_slice_ce(hs: torch.Tensor, head_weight: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(F.linear(hs, head_weight), ts, reduction="none")


def _chunked_head_ce_loss(
    head_weight: torch.Tensor,
    h: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor | None,
    chunk_tokens: int = 8192,
    head_ce_fn=_head_slice_ce,
    recompute_head: bool = True,
) -> torch.Tensor:
    """Compute exact masked LM cross-entropy without materializing full `(B, T, V)` logits."""
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = tgt.reshape(-1)
    n_tok = h_flat.shape[0]
    m_flat = None if mask is None else mask[:, 1:].reshape(-1)

    total_loss = h.new_zeros((), dtype=torch.float32)
    denom = float(n_tok) if m_flat is None else m_flat.to(torch.float32).sum().clamp_min(1.0)
    use_ckpt = bool(recompute_head and torch.is_grad_enabled() and h_flat.requires_grad)

    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        hs = h_flat[start:end]
        ts = t_flat[start:end]
        if use_ckpt:
            per = _grad_checkpoint(head_ce_fn, hs, head_weight, ts, use_reentrant=False)
        else:
            per = head_ce_fn(hs, head_weight, ts)
        if m_flat is not None:
            per = per * m_flat[start:end].to(per.dtype)
        total_loss = total_loss + per.float().sum()
    return total_loss / denom


def _masked_ce_loss(
    model: torch.nn.Module,
    head_weight: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor | None,
    chunk_tokens: int = 8192,
    head_ce_fn=_head_slice_ce,
    recompute_head: bool = True,
) -> torch.Tensor:
    h = model(x[:, :-1], return_hidden=True)
    return _chunked_head_ce_loss(
        head_weight,
        h,
        x[:, 1:],
        mask,
        chunk_tokens=chunk_tokens,
        head_ce_fn=head_ce_fn,
        recompute_head=recompute_head,
    )


@torch.no_grad()
def evaluate_per_source(
    model: torch.nn.Module,
    val_pool: HybridDataPool,
    sources: list[str],
    ctx: int,
    eval_batch: int,
    eval_batches_per_source: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    head_w = _unwrap(model).head.weight
    out: dict[str, float] = {}
    for src in sources:
        if src not in val_pool.open_shards and src not in val_pool.local_buckets:
            continue
        tot_loss = 0.0
        for _ in range(eval_batches_per_source):
            xb, mb = val_pool.sample_source(src, eval_batch, ctx, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss_v = _masked_ce_loss(model, head_w, xb, mb)
            tot_loss += float(loss_v.item())
        out[src] = round(tot_loss / max(1, eval_batches_per_source), 4)
    return out


def run_open_pretrain(args: argparse.Namespace) -> dict:
    t0 = time.time()
    torch.manual_seed(args.seed)
    py_rng = random.Random(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok_path = ROOT / args.tokenizer
    tok = MinimalSubstitutionTokenizer.load(tok_path)
    curriculum = json.loads((ROOT / args.curriculum).read_text(encoding="utf-8"))

    open_dir = (ROOT / args.open_dir) if args.open_dir else None
    local_buckets = (ROOT / args.local_buckets) if args.local_buckets else None

    train_pool = HybridDataPool(open_dir=open_dir, local_buckets_pt=local_buckets, split="train", seed=args.seed)
    val_pool = HybridDataPool(open_dir=open_dir, local_buckets_pt=local_buckets, split="val", seed=args.seed + 1)

    total_steps = int(args.steps or curriculum["total_steps"])
    micro_batch = int(args.micro_batch)
    grad_accum = int(args.grad_accum)
    ctx = int(args.ctx)
    tokens_per_step = micro_batch * grad_accum * ctx
    if args.verify_only:
        tokens_per_step = int(args.tokens_per_step_check or curriculum.get("tokens_per_step", tokens_per_step))

    source_tokens = train_pool.source_tokens()
    max_ep = float(args.max_epochs)
    projected_epochs = verify_epoch_budget(
        curriculum,
        source_tokens,
        max_epochs=max_ep,
        total_steps_override=total_steps,
        tokens_per_step_override=tokens_per_step,
    )
    print(f"[open-pretrain] Verified epoch budget (<= {max_ep} ep): {projected_epochs}", flush=True)
    if args.verify_only:
        return {"projected_epochs": projected_epochs, "source_tokens": source_tokens}

    resume_path = (ROOT / args.resume_from) if getattr(args, "resume_from", "") else None
    init_expand_dir = (ROOT / args.init_expand_from) if getattr(args, "init_expand_from", "") else None
    if (resume_path is None or not resume_path.exists()) and init_expand_dir is not None and init_expand_dir.exists():
        src_cfg = json.loads((init_expand_dir / "model_config.json").read_text(encoding="utf-8"))
        src_model = ProtoMindLM.from_config(len(tok), src_cfg).to(dev)
        src_model.load_state_dict(torch.load(init_expand_dir / "model.pt", map_location=dev, weights_only=True))
        base_model = ProtoMindLM.expand_modern_depth(src_model, int(args.n_layers))
        base_model.set_grad_checkpoint(bool(args.grad_checkpoint))
        del src_model
        print(
            f"[open-pretrain] Initialized via expand_modern_depth from {init_expand_dir} "
            f"({src_cfg.get('n_layers')} -> {args.n_layers} layers)",
            flush=True,
        )
    else:
        base_model = ProtoMindLM(
            len(tok),
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            ctx=ctx,
            dropout=args.dropout,
            n_prefix=args.n_prefix,
            arch=args.arch,
            n_kv_heads=args.n_kv_heads,
            d_ff=args.d_ff,
            rope_theta=args.rope_theta,
            grad_checkpoint=args.grad_checkpoint,
        ).to(dev)
    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"[open-pretrain] Model arch={args.arch} params={total_params:,} ctx={ctx}", flush=True)

    decay_params = [p for p in base_model.parameters() if p.dim() >= 2]
    no_decay_params = [p for p in base_model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tok_path, out_dir / "dynamic_unit_tokenizer.json")
    if args.lang_stats and (ROOT / args.lang_stats).exists():
        shutil.copy2(ROOT / args.lang_stats, out_dir / "lang_stats.json")
    (out_dir / "model_config.json").write_text(
        json.dumps(
            {
                **base_model.config(),
                "model_type": "protomind",
                "tokenizer": "dynamic_unit_32k",
                "total_params": total_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    start_step = 1
    best_val = float("inf")
    log: list[dict] = []
    if args.resume_from:
        ckpt_path = ROOT / args.resume_from
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ckpt["model"])
        opt.load_state_dict(_unpack_opt_state_bf16(ckpt["optimizer"], dev))
        start_step = int(ckpt["step"]) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        log = list(ckpt.get("log", []))
        print(f"[open-pretrain] Resumed from {ckpt_path} at step {start_step}/{total_steps}", flush=True)

    train_model: torch.nn.Module = base_model
    head_ce_fn = _head_slice_ce
    if args.compile and dev.type == "cuda":
        train_model = torch.compile(base_model)
        head_ce_fn = torch.compile(_head_slice_ce)

    vram_bytes = torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else 0
    recompute_head = bool(args.grad_checkpoint or vram_bytes < (68 * (1024 ** 3)))

    stages = curriculum["stages"]
    stage_steps = allocate_stage_steps(total_steps, [float(s["fraction"]) for s in stages])
    step_to_stage: list[dict] = []
    for st, cnt in zip(stages, stage_steps):
        step_to_stage.extend([st] * cnt)

    use_bf16 = bool(args.bf16 and dev.type == "cuda")
    val_sources = sorted(set(k for st in stages for k in st["weights"].keys()))
    min_lr = args.lr * 0.10

    def _lr_at(step_idx: int) -> float:
        if step_idx <= args.warmup_steps:
            return args.lr * (step_idx / max(1, args.warmup_steps))
        progress = min(1.0, (step_idx - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    max_sess_steps = int(getattr(args, "max_session_steps", 0) or 0)
    max_sess_secs = float(getattr(args, "max_session_seconds", 0.0) or 0.0)
    chunk_tokens = int(getattr(args, "chunk_tokens", 8192) or 8192)
    partial_stop = False
    last_step = start_step - 1
    t_post_compile: float | None = None

    for step in range(start_step, total_steps + 1):
        train_model.train()
        st = step_to_stage[step - 1]
        cur_lr = _lr_at(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(grad_accum):
            xb, mb = train_pool.sample_mixed_batch(st["weights"], micro_batch, ctx, dev, py_rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = _masked_ce_loss(
                    train_model,
                    base_model.head.weight,
                    xb,
                    mb,
                    chunk_tokens=chunk_tokens,
                    head_ce_fn=head_ce_fn,
                    recompute_head=recompute_head,
                ) / grad_accum
            loss.backward()
            step_loss_t = step_loss_t + loss.detach().float()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
        last_step = step

        if step == start_step + 20 and t_post_compile is not None:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt20 = max(1e-6, time.time() - t_post_compile)
            s_per_step = dt20 / 20.0
            tok_per_s = (20.0 * tokens_per_step) / dt20
            max_vram = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0
            print(
                f"[open-pretrain] perf-check step {step}/{total_steps} s/step={s_per_step:.3f} "
                f"tok/s={tok_per_s:,.0f} vram_gb={max_vram:.2f}",
                flush=True,
            )

        hit_step_cap = max_sess_steps > 0 and (step - start_step + 1) >= max_sess_steps and step < total_steps
        hit_time_cap = max_sess_secs > 0.0 and (time.time() - t0) >= max_sess_secs and step < total_steps
        hit_session_cap = hit_step_cap or hit_time_cap
        if step == start_step or step % args.eval_every == 0 or step == total_steps or hit_session_cap:
            per_src = evaluate_per_source(
                base_model, val_pool, val_sources, ctx,
                min(micro_batch, 16), args.eval_batches, dev, use_bf16,
            )
            w_num = 0.0
            w_den = 0.0
            for src_k, src_v in per_src.items():
                wk = float(st["weights"].get(src_k, 0.0))
                if wk > 0.0:
                    w_num += wk * src_v
                    w_den += wk
            agg_val = w_num / w_den if w_den > 0.0 else (sum(per_src.values()) / max(1, len(per_src)))
            row = {
                "step": step,
                "stage": st["name"],
                "lr": round(cur_lr, 8),
                "train_loss": round(float(step_loss_t.item()), 4),
                "val_loss": round(agg_val, 4),
                "per_source_val": per_src,
                "tokens_seen": int(step * tokens_per_step),
                "sec": round(time.time() - t0, 1),
            }
            log.append(row)
            print(
                f"[open-pretrain] step {step}/{total_steps} [{st['name']}] "
                f"tr={row['train_loss']:.4f} val={row['val_loss']:.4f} lr={cur_lr:.2e} {row['sec']}s",
                flush=True,
            )
            if agg_val < best_val:
                best_val = agg_val
                tmp_best = out_dir / "model.pt.tmp"
                torch.save(base_model.state_dict(), tmp_best)
                os.replace(tmp_best, out_dir / "model.pt")
        if step == start_step:
            if dev.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(dev)
            t_post_compile = time.time()

        if (args.save_every > 0 and (step % args.save_every == 0 or step == total_steps)) or hit_session_cap:
            tmp_ckpt = out_dir / "checkpoint_latest.pt.tmp"
            torch.save(
                {
                    "step": step,
                    "model": {k: v.detach().cpu() for k, v in base_model.state_dict().items()},
                    "optimizer": _pack_opt_state_bf16(opt.state_dict()),
                    "best_val": best_val,
                    "log": log,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, out_dir / "checkpoint_latest.pt")
            tmp_meta = out_dir / "checkpoint_meta.json.tmp"
            tmp_meta.write_text(
                json.dumps(
                    {
                        "step": step,
                        "best_val": round(best_val, 6),
                        "size": (out_dir / "checkpoint_latest.pt").stat().st_size,
                        "saved_at": round(time.time(), 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(tmp_meta, out_dir / "checkpoint_meta.json")
        if hit_session_cap:
            partial_stop = True
            print(f"[open-pretrain] Reached session cap at step {step}/{total_steps}; checkpoint saved.", flush=True)
            break

    if not (out_dir / "model.pt").exists():
        tmp_best = out_dir / "model.pt.tmp"
        torch.save(base_model.state_dict(), tmp_best)
        os.replace(tmp_best, out_dir / "model.pt")

    completed_steps = max(0, last_step)
    total_tokens_seen = completed_steps * tokens_per_step
    info = {
        "mode": "open_pretrain",
        "arch": args.arch,
        "total_params": total_params,
        "total_steps": total_steps,
        "completed_step": completed_steps,
        "partial": partial_stop,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": total_tokens_seen,
        "tokens_per_param": round(total_tokens_seen / max(1, total_params), 2),
        "projected_epochs": projected_epochs,
        "best_val": round(best_val, 4),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "compiled": bool(args.compile),
        "grad_checkpoint": bool(args.grad_checkpoint),
        "sec": round(time.time() - t0, 1),
        "log": log,
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE open_pretrain", info["sec"], "sec", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable hybrid open + local pretrainer")
    ap.add_argument("--curriculum", required=True)
    ap.add_argument("--tokenizer", default="data_jpn_v2/dynamic_unit_tokenizer_v5_32k.json")
    ap.add_argument("--lang-stats", default="data_jpn_v2/lang_stats_v5_32k.json")
    ap.add_argument("--open-dir", default="data_open_v1")
    ap.add_argument("--local-buckets", default="data_jpn_v2/buckets_v5_32k.pt")
    ap.add_argument("--out", default="runs/stage2_pm_v5_5")
    ap.add_argument("--arch", default="modern", choices=("legacy", "modern"))
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-layers", type=int, default=14)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--n-kv-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--rope-theta", type=float, default=10000.0)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--n-prefix", type=int, default=10)
    ap.add_argument("--steps", type=int, default=0, help="Override curriculum total_steps if > 0")
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--max-epochs", type=float, default=4.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--init-expand-from", default="", help="Initialize via expand_modern_depth from smaller Stage 2 dir")
    ap.add_argument("--max-session-steps", type=int, default=0, help="Stop cleanly after N steps with checkpoint (0=all)")
    ap.add_argument("--max-session-seconds", type=float, default=0.0, help="Stop cleanly after T elapsed seconds with checkpoint")
    ap.add_argument("--chunk-tokens", type=int, default=8192, help="LM head CE chunk size in tokens")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--tokens-per-step-check", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()
    run_open_pretrain(args)


if __name__ == "__main__":
    main()
