"""Train detachable SpeechRealizer LoRA on ProtoMindLM."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.atomic_matcher import LoRAAdapter  # noqa: E402
from models.speech_realizer import (  # noqa: E402
    SpeechInput,
    SpeechRealizer,
    load_speech_realizer,
    save_speech_realizer,
    speech_lm_loss,
)
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402


def load_rows(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stratify_dev_by_pair(
    rows: list[dict[str, Any]], *, frac: float = 0.12, seed: int = 20261207
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split train/dev atomically over both `pair_id` and `entity.casefold()` via union-find."""
    n = len(rows)
    if n == 0:
        return [], []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_gid: dict[str, int] = {}
    seen_pid: dict[str, int] = {}
    seen_ent: dict[str, int] = {}
    for idx, r in enumerate(rows):
        gid = str(r.get("group_id") or "").strip()
        if gid:
            if gid in seen_gid:
                _union(seen_gid[gid], idx)
            else:
                seen_gid[gid] = idx
            continue
        pid = str(r.get("pair_id") or "").strip()
        if pid:
            if pid in seen_pid:
                _union(seen_pid[pid], idx)
            else:
                seen_pid[pid] = idx
        ent = str(r.get("entity") or "").strip().casefold()
        if ent:
            if ent in seen_ent:
                _union(seen_ent[ent], idx)
            else:
                seen_ent[ent] = idx

    groups: dict[int, list[dict[str, Any]]] = {}
    for idx, r in enumerate(rows):
        groups.setdefault(_find(idx), []).append(r)

    buckets: dict[tuple[str, str], list[int]] = {}
    for root_id, grp in groups.items():
        r0 = grp[0]
        key = (str(r0.get("lang", "")), str(r0.get("state", "")))
        buckets.setdefault(key, []).append(root_id)

    rng = random.Random(seed)
    dev_roots: set[int] = set()
    for _, rids in sorted(buckets.items()):
        r_shuf = list(rids)
        rng.shuffle(r_shuf)
        n_take = max(1, int(round(len(r_shuf) * frac)))
        if len(r_shuf) > 1 and n_take >= len(r_shuf):
            n_take = len(r_shuf) - 1
        dev_roots.update(r_shuf[:n_take])

    train_rows = [r for idx, r in enumerate(rows) if _find(idx) not in dev_roots]
    dev_rows = [r for idx, r in enumerate(rows) if _find(idx) in dev_roots]
    return train_rows, dev_rows


def _is_structurally_faithful(r: dict[str, Any], pred: str, max_new: int, tok_len: int) -> bool:
    """Language-independent structural check for dev checkpoint selection (no eval word lists)."""
    if not pred or "\n" in pred or tok_len + 1 > max_new:
        return False
    st = str(r.get("state", "")).strip()
    uk = str(r.get("unknown_kind", "none") or "none").strip() or "none"
    has_q = ("?" in pred) or ("？" in pred)
    if st == "UNKNOWN":
        if uk in ("none", "missing_property", "invalid_inference", "distinct_identity"):
            return not has_q
        if uk == "missing_condition":
            return has_q
        if uk == "subtype_inquiry":
            ans = str(r.get("answer_entity", "")).strip()
            return has_q and (not ans or ans.casefold() in pred.casefold())
        if uk == "unresolved_difference":
            ans = str(r.get("answer_entity", "")).strip()
            ev = str(r.get("evidence", "")).strip()
            if ans and ev:
                return has_q and (ans.casefold() in pred.casefold())
    if st in ("KNOWN", "DERIVED", "CONFLICT", "REVISED"):
        return not has_q
    return True


def _build_seq(
    inp: SpeechInput,
    r: dict[str, Any],
    *,
    pol_override: int | None = None,
    state_override: str | None = None,
    uk_override: str | None = None,
    ev_override: str | None = None,
) -> tuple[list[int], list[int]]:
    pol_val = int(r["polarity"]) if pol_override is None else int(pol_override)
    st_val = str(r["state"]) if state_override is None else str(state_override)
    uk_val = r.get("unknown_kind", "none") if uk_override is None else str(uk_override)
    ev_val = r.get("evidence", "") if ev_override is None else str(ev_override)
    p = inp.prompt_from_fields(
        question=r["question"],
        state=st_val,
        polarity=pol_val,
        unknown_kind=uk_val,
        source_frame=r.get("source_frame", "direct"),
        entity=r.get("entity", ""),
        answer_entity=r.get("answer_entity", ""),
        trait=r.get("trait", ""),
        evidence=ev_val,
    )
    t = inp.target(r["reply"])
    return p, t


def _per_example_mean_nll(
    lm: nn.Module,
    adapter: LoRAAdapter,
    seqs: Sequence[tuple[list[int], list[int]]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Token-mean NLL of each target under its prompt, with gradients (for the counterfactual state contrast)."""
    full = [p + t for p, t in seqs]
    T = max(len(s) for s in full)
    x = torch.zeros((len(full), T), dtype=torch.long, device=device)
    m = torch.zeros((len(full), T), dtype=torch.bool, device=device)
    for i, ((p, _t), s) in enumerate(zip(seqs, full)):
        x[i, : len(s)] = torch.tensor(s, device=device)
        m[i, len(p) : len(s)] = True
    with adapter.active(lm), torch.autocast(
        device.type, dtype=amp_dtype, enabled=amp_dtype is not None and device.type == "cuda"
    ):
        logits = lm(x[:, :-1])
    tok = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
    mk = m[:, 1:].float()
    return (tok * mk).sum(1) / mk.sum(1).clamp_min(1.0)


def _state_counterfactual(r: dict[str, Any], rng: random.Random, unknown_kinds: Sequence[str]) -> dict[str, Any]:
    """Same fields and reply, epistemic state swapped across the answer / not-answered boundary.

    Used only as the negative side of the state contrast: the realizer should find the reply more likely under the
    state it was written for than under the swapped one. No new reply text is written.
    """
    st = str(r.get("state", "")).strip().upper()
    pol = int(r.get("polarity", 0))
    if st in ("KNOWN", "DERIVED") and pol in (1, -1):
        return {"state_override": "UNKNOWN", "pol_override": 0, "uk_override": rng.choice(list(unknown_kinds))}
    return {"state_override": rng.choice(["KNOWN", "DERIVED"]), "pol_override": rng.choice([1, -1]), "uk_override": "none"}


def _scheduled_lr(
    step_idx: int,
    total_steps: int,
    base_lr: float,
    schedule: str = "constant",
    warmup_frac: float = 0.08,
    min_ratio: float = 0.10,
) -> float:
    """Compute optimizer step LR for 0-based `step_idx` with linear warmup + cosine decay."""
    if schedule != "cosine" or total_steps <= 1:
        return float(base_lr)
    warmup_steps = max(1, min(total_steps - 1, int(round(total_steps * warmup_frac))))
    if step_idx < warmup_steps:
        return float(base_lr) * float(step_idx + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, float(step_idx + 1 - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (min_ratio + (1.0 - min_ratio) * decay)


@torch.no_grad()
def _per_example_nlls(
    sr: SpeechRealizer,
    seqs: Sequence[tuple[list[int], list[int]]],
    *,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 16,
) -> list[tuple[float, int]]:
    out: list[tuple[float, int]] = []
    sr.adapter.eval()
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i : i + batch_size]
        full = [p + t for p, t in batch]
        max_len = max(len(s) for s in full)
        x = torch.zeros((len(full), max_len), dtype=torch.long, device=sr.device)
        m = torch.zeros((len(full), max_len), dtype=torch.bool, device=sr.device)
        for row_i, ((p, _t), s) in enumerate(zip(batch, full)):
            x[row_i, : len(s)] = torch.tensor(s, device=sr.device)
            m[row_i, len(p) : len(s)] = True
        with sr.adapter.active(sr.lm), torch.autocast(
            sr.device.type, dtype=amp_dtype, enabled=amp_dtype is not None and sr.device.type == "cuda"
        ):
            logits = sr.lm(x[:, :-1])
        tgt = x[:, 1:]
        mask = m[:, 1:]
        tok_losses = (
            F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
            * mask.float()
        )
        row_sums = tok_losses.sum(dim=1).tolist()
        row_cnts = mask.sum(dim=1).tolist()
        out.extend((float(ls), int(cn)) for ls, cn in zip(row_sums, row_cnts))
    return out


@torch.no_grad()
def evaluate(
    sr: SpeechRealizer,
    rows: list[dict[str, Any]],
    *,
    limit: int = 200,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    sr.adapter.eval()
    if limit > 0 and limit < len(rows):
        rng_sub = random.Random(20261211)
        idx_pick = sorted(rng_sub.sample(range(len(rows)), limit))
        sub = [rows[i] for i in idx_pick]
    else:
        sub = rows
    seqs = [_build_seq(sr.inp, r) for r in sub]

    row_nlls = _per_example_nlls(sr, seqs, amp_dtype=amp_dtype)
    total_nll = sum(ls for ls, _ in row_nlls)
    total_tok = sum(cn for _, cn in row_nlls)
    mean_nll = total_nll / max(1, total_tok)

    bucket_nll_acc: dict[str, list[float]] = {}
    source_nll_acc: dict[str, list[float]] = {}
    pol_indices = [idx for idx, r in enumerate(sub) if int(r.get("polarity", 0)) in (1, -1)]
    flip_seqs = [_build_seq(sr.inp, sub[idx], pol_override=-int(sub[idx]["polarity"])) for idx in pol_indices]
    flip_nlls = _per_example_nlls(sr, flip_seqs, amp_dtype=amp_dtype) if flip_seqs else []
    pol_flip_hits = 0
    pol_margins: list[float] = []
    for idx, (f_sum, f_cnt) in zip(pol_indices, flip_nlls):
        t_sum, t_cnt = row_nlls[idx]
        t_mean = t_sum / max(1, t_cnt)
        f_mean = f_sum / max(1, f_cnt)
        if t_mean < f_mean:
            pol_flip_hits += 1
        pol_margins.append(f_mean - t_mean)

    # State-flip counterfactual sensitivity (preserving original `evidence` so EV removal never confounds S/P flip)
    st_flip_indices: list[int] = []
    st_flip_seqs: list[tuple[list[int], list[int]]] = []
    for idx, r in enumerate(sub):
        st_s = str(r.get("state", "")).strip()
        uk_s = str(r.get("unknown_kind") or "none").strip() or "none"
        ev_s = str(r.get("evidence") or "").strip()
        if st_s == "UNKNOWN" and uk_s in ("none", "missing_property") and not ev_s:
            st_flip_indices.append(idx)
            st_flip_seqs.append(
                _build_seq(sr.inp, r, pol_override=-1, state_override="KNOWN", uk_override="none")
            )
        elif st_s in ("KNOWN", "DERIVED") and int(r.get("polarity", 0)) == -1:
            st_flip_indices.append(idx)
            st_flip_seqs.append(
                _build_seq(
                    sr.inp, r, pol_override=0, state_override="UNKNOWN", uk_override="missing_property"
                )
            )
    st_flip_nlls = _per_example_nlls(sr, st_flip_seqs, amp_dtype=amp_dtype) if st_flip_seqs else []
    st_flip_hits = 0
    st_margins: list[float] = []
    for idx, (f_sum, f_cnt) in zip(st_flip_indices, st_flip_nlls):
        t_sum, t_cnt = row_nlls[idx]
        t_mean = t_sum / max(1, t_cnt)
        f_mean = f_sum / max(1, f_cnt)
        if t_mean < f_mean:
            st_flip_hits += 1
        st_margins.append(f_mean - t_mean)

    tok_lens: list[int] = []
    within_max = 0
    non_empty = 0
    struct_ok = 0
    same_ea_n = 0
    bucket_counts: dict[str, list[int]] = {}
    preds_by_pair: dict[str, list[tuple[dict[str, Any], str]]] = {}
    samples: list[dict[str, Any]] = []
    for r, (r_sum, r_cnt) in zip(sub, row_nlls):
        pred = sr.generate_from_fields(
            question=r["question"],
            state=r["state"],
            polarity=int(r["polarity"]),
            unknown_kind=r.get("unknown_kind", "none"),
            source_frame=r.get("source_frame", "direct"),
            entity=r.get("entity", ""),
            answer_entity=r.get("answer_entity", ""),
            trait=r.get("trait", ""),
            evidence=r.get("evidence", ""),
        )
        if pred:
            non_empty += 1
        t_ids = sr.vocab.encode(pred)
        tok_lens.append(len(t_ids))
        if "\n" not in pred and len(t_ids) + 1 <= sr.max_new:
            within_max += 1
        st_ok = _is_structurally_faithful(r, pred, sr.max_new, len(t_ids))
        if st_ok:
            struct_ok += 1
        ent_s = str(r.get("entity", "") or "").strip()
        ans_s = str(r.get("answer_entity", "") or "").strip()
        if ent_s and ans_s and ent_s.casefold() == ans_s.casefold():
            same_ea_n += 1
        bkey = f"{r.get('lang', '')}|{r.get('state', '')}|{r.get('unknown_kind', 'none') or 'none'}"
        bn = bucket_nll_acc.setdefault(bkey, [0.0, 0.0])
        bn[0] += r_sum
        bn[1] += r_cnt
        src_k = str(r.get("source") or "unknown").strip() or "unknown"
        sn = source_nll_acc.setdefault(src_k, [0.0, 0.0])
        sn[0] += r_sum
        sn[1] += r_cnt
        bc = bucket_counts.setdefault(bkey, [0, 0])
        bc[1] += 1
        if st_ok:
            bc[0] += 1
        pid = r.get("pair_id")
        if pid:
            preds_by_pair.setdefault(str(pid), []).append((r, pred))
        if len(samples) < 16:
            samples.append(
                {
                    "lang": r.get("lang"),
                    "state": r["state"],
                    "polarity": r["polarity"],
                    "unknown_kind": r.get("unknown_kind", "none"),
                    "gold": r["reply"],
                    "pred": pred,
                }
            )

    pair_tracked = 0
    pair_total = 0
    for _, grp in preds_by_pair.items():
        if len(grp) < 2:
            continue
        pair_total += 1
        distinct = {p.strip().lower() for _, p in grp if p.strip()}
        if len(distinct) >= 2 and all(p.strip() for _, p in grp):
            pair_tracked += 1

    n = max(1, len(sub))
    by_bucket_struct = {
        k: {"k": kc, "n": nc, "rate": round(kc / max(1, nc), 4)}
        for k, (kc, nc) in sorted(bucket_counts.items())
    }
    by_bucket_nll = {
        k: round(ls / max(1.0, cn), 4)
        for k, (ls, cn) in sorted(bucket_nll_acc.items())
    }
    by_source_nll = {
        k: round(ls / max(1.0, cn), 4)
        for k, (ls, cn) in sorted(source_nll_acc.items())
    }
    pol_n = len(pol_indices)
    st_n = len(st_flip_indices)
    return {
        "n": len(sub),
        "dev_nll": round(mean_nll, 4),
        "ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "dev_struct_rate": round(struct_ok / n, 4),
        "pol_flip_acc": round(pol_flip_hits / pol_n, 4) if pol_n else None,
        "pol_flip_margin": round(sum(pol_margins) / pol_n, 4) if pol_n else None,
        "pol_flip_n": pol_n,
        "state_flip_acc": round(st_flip_hits / st_n, 4) if st_n else None,
        "state_flip_margin": round(sum(st_margins) / st_n, 4) if st_n else None,
        "state_flip_n": st_n,
        "same_ea_rate": round(same_ea_n / n, 4),
        "non_empty_rate": round(non_empty / n, 4),
        "within_max_len_rate": round(within_max / n, 4),
        "mean_pred_tokens": round(sum(tok_lens) / n, 2),
        "pair_track_rate": round(pair_tracked / pair_total, 4) if pair_total else None,
        "pair_tracked_k": pair_tracked,
        "pair_total_n": pair_total,
        "by_bucket_struct": by_bucket_struct,
        "by_bucket_nll": by_bucket_nll,
        "by_source_nll": by_source_nll,
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/stage8_pm_v7_2_s2c")
    ap.add_argument("--out-dir", default="runs/speech_realizer_v1")
    ap.add_argument("--data", default="data_jpn_v2/speech_realizer_v1_core.jsonl")
    ap.add_argument("--layers", default="2,3,4,5,6,7,8,9,10")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--warmup-frac", type=float, default=0.08)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every-eval", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--dev-frac", type=float, default=0.12)
    ap.add_argument("--dev-limit", type=int, default=200)
    ap.add_argument("--max-out", type=int, default=40)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--max-wall-sec", type=float, default=3000.0)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--state-contrast", type=float, default=0.0,
                    help="weight of the counterfactual state-contrast hinge (0 = off)")
    ap.add_argument("--state-contrast-margin", type=float, default=0.3,
                    help="required token-mean NLL gap between the swapped-state and the true-state prompt")
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    agent = UnifiedProtoMindChat.load(args.model_dir, device=dev)
    lm, vocab = agent.lm.eval(), agent.vocab
    for p in lm.parameters():
        p.requires_grad_(False)
    del agent

    if args.init_from:
        sr_init = load_speech_realizer(args.init_from, lm, vocab, dev)
        adapter = sr_init.adapter
    else:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        adapter = LoRAAdapter(lm, layers, r=args.r, alpha=args.alpha, dropout=args.dropout).to(dev)
    sr = SpeechRealizer(lm, vocab, adapter, dev, max_new=args.max_out, version=args.version)

    raw_rows = load_rows([p.strip() for p in args.data.split(",") if p.strip()])
    ctx = int(getattr(lm, "ctx", 512))
    all_rows: list[dict[str, Any]] = []
    dropped_long = 0
    for r in raw_rows:
        rep_clean = str(r.get("reply", "")).split("\n", 1)[0].strip()
        raw_len = len(vocab.encode(rep_clean)) + 1 if rep_clean else 1
        p_ids, t_ids = _build_seq(sr.inp, r)
        if raw_len > args.max_out or len(p_ids) + len(t_ids) > ctx:
            dropped_long += 1
            continue
        all_rows.append(r)

    train_rows, dev_rows = stratify_dev_by_pair(all_rows, frac=args.dev_frac, seed=args.seed)

    inp = sr.inp
    train_seqs = [_build_seq(inp, r) for r in train_rows]
    sc_rng = random.Random(args.seed + 7)
    uk_kinds = sorted({str(r.get("unknown_kind") or "none") for r in train_rows if str(r.get("state", "")).upper() == "UNKNOWN"} - {"none"}) or ["missing_property"]
    cf_seqs = [_build_seq(inp, r, **_state_counterfactual(r, sc_rng, uk_kinds)) for r in train_rows] if args.state_contrast > 0 else []
    n_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    print(
        f"trainable {n_trainable:,} | train={len(train_rows)} dev={len(dev_rows)} "
        f"dropped_long={dropped_long}/{len(raw_rows)} version={args.version} amp={amp_dtype} ({time.time() - t0:.1f}s)"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    grad_accum = max(1, int(args.grad_accum))
    batches_per_epoch = math.ceil(len(train_seqs) / args.batch)
    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)

    best_nll = float("inf")
    best_struct = -1.0
    best_pol_flip_acc: float | None = None
    best_pol_flip_margin: float | None = None
    best_state_flip_acc: float | None = None
    best_state_flip_margin: float | None = None
    best_by_bucket: dict[str, Any] = {}
    best_by_bucket_nll: dict[str, float] = {}
    best_by_source_nll: dict[str, float] = {}
    best_score: tuple[float, float, float, float] = (-1.0, -1.0, -1.0, float("-inf"))
    history: list[dict[str, Any]] = []
    step = 0
    loss_acc = 0.0
    loss_n = 0
    stopped_early = False

    for ep in range(args.epochs):
        order = list(range(len(train_seqs)))
        random.shuffle(order)
        for mb_start in range(0, len(order), args.batch * grad_accum):
            macro_idx = [
                order[j : j + args.batch]
                for j in range(mb_start, min(len(order), mb_start + args.batch * grad_accum), args.batch)
            ]
            macro_batches = [[train_seqs[k] for k in ks] for ks in macro_idx]
            macro_tok = 0
            for b in macro_batches:
                for p_ids, t_ids in b:
                    macro_tok += max(0, len(p_ids) + len(t_ids) - max(len(p_ids), 1))
            macro_tok = max(1, macro_tok)

            opt.zero_grad(set_to_none=True)
            step_sum = 0.0
            step_tok = 0
            adapter.train()
            for b, ks in zip(macro_batches, macro_idx):
                loss_sum, tok_n = speech_lm_loss(lm, adapter, b, dev, amp_dtype=amp_dtype, reduction="sum")
                (loss_sum / float(macro_tok)).backward()
                step_sum += float(loss_sum.item())
                step_tok += int(tok_n)
                if args.state_contrast > 0:
                    nll_t = _per_example_mean_nll(lm, adapter, b, dev, amp_dtype=amp_dtype)
                    nll_c = _per_example_mean_nll(lm, adapter, [cf_seqs[k] for k in ks], dev, amp_dtype=amp_dtype)
                    hinge = F.relu(args.state_contrast_margin - (nll_c - nll_t)).mean()
                    (args.state_contrast * hinge / float(len(macro_batches))).backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.max_grad_norm)
            cur_lr = _scheduled_lr(step, total_steps, args.lr, args.lr_schedule, args.warmup_frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            step += 1
            loss_acc += step_sum / max(1, step_tok)
            loss_n += 1

            wall_hit = (args.max_wall_sec > 0.0) and ((time.time() - t0) >= float(args.max_wall_sec))
            if args.log_every > 0 and (step % args.log_every == 0) and (step % args.eval_every != 0) and not wall_hit:
                tr_loss_now = loss_acc / max(1, loss_n)
                print(
                    f"[{step}/{total_steps}] ep={ep + 1} lr={cur_lr:.2e} train_loss={tr_loss_now:.4f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
            if step % args.eval_every == 0 or step == total_steps or wall_hit:
                res = evaluate(sr, dev_rows, limit=args.dev_limit, amp_dtype=amp_dtype)
                tr_loss = loss_acc / max(1, loss_n)
                loss_acc, loss_n = 0.0, 0
                rec = {
                    "step": step,
                    "epoch": ep + 1,
                    "lr": round(cur_lr, 8),
                    "train_loss": round(tr_loss, 4),
                    "dev_nll": res["dev_nll"],
                    "ppl": res["ppl"],
                    "dev_struct_rate": res["dev_struct_rate"],
                    "pol_flip_acc": res["pol_flip_acc"],
                    "pol_flip_margin": res["pol_flip_margin"],
                    "state_flip_acc": res["state_flip_acc"],
                    "state_flip_margin": res["state_flip_margin"],
                    "same_ea_rate": res["same_ea_rate"],
                    "non_empty_rate": res["non_empty_rate"],
                    "within_max_len_rate": res["within_max_len_rate"],
                    "mean_pred_tokens": res["mean_pred_tokens"],
                    "pair_track_rate": res["pair_track_rate"],
                    "by_bucket_struct": res["by_bucket_struct"],
                    "by_bucket_nll": res["by_bucket_nll"],
                    "by_source_nll": res["by_source_nll"],
                }
                history.append(rec)
                print(
                    f"[{step}/{total_steps}] loss={tr_loss:.4f} lr={cur_lr:.2e} dev_nll={res['dev_nll']:.4f} "
                    f"struct={res['dev_struct_rate']:.4f} pol_flip={res['pol_flip_acc']} "
                    f"(+{res['pol_flip_margin']}) st_flip={res['state_flip_acc']} (+{res['state_flip_margin']}) "
                    f"ppl={res['ppl']:.3f} pair={res['pair_track_rate']} "
                    f"len={res['mean_pred_tokens']} ({time.time() - t0:.0f}s)"
                )
                pol_score = round(res["pol_flip_acc"], 2) if res["pol_flip_acc"] is not None else 1.0
                st_score = round(res["state_flip_acc"], 2) if res["state_flip_acc"] is not None else 1.0
                score_key = (round(res["dev_struct_rate"], 2), pol_score, st_score, -res["dev_nll"])
                if args.save_every_eval:
                    save_speech_realizer(
                        out_dir / f"ckpt_step_{step}.pt",
                        adapter,
                        extra={
                            "step": step,
                            "version": args.version,
                            "max_new": args.max_out,
                            "dev_nll": res["dev_nll"],
                            "dev_struct_rate": res["dev_struct_rate"],
                            "pol_flip_acc": res["pol_flip_acc"],
                            "pol_flip_margin": res["pol_flip_margin"],
                            "state_flip_acc": res["state_flip_acc"],
                            "state_flip_margin": res["state_flip_margin"],
                        },
                    )
                if score_key > best_score:
                    best_score = score_key
                    best_nll = res["dev_nll"]
                    best_struct = res["dev_struct_rate"]
                    best_pol_flip_acc = res["pol_flip_acc"]
                    best_pol_flip_margin = res["pol_flip_margin"]
                    best_state_flip_acc = res["state_flip_acc"]
                    best_state_flip_margin = res["state_flip_margin"]
                    best_by_bucket = res["by_bucket_struct"]
                    best_by_bucket_nll = res["by_bucket_nll"]
                    best_by_source_nll = res["by_source_nll"]
                    save_speech_realizer(
                        out_dir / "speech_realizer.pt",
                        adapter,
                        extra={
                            "step": step,
                            "version": args.version,
                            "max_new": args.max_out,
                            "dev_nll": best_nll,
                            "dev_struct_rate": best_struct,
                            "pol_flip_acc": best_pol_flip_acc,
                            "pol_flip_margin": best_pol_flip_margin,
                            "state_flip_acc": best_state_flip_acc,
                            "state_flip_margin": best_state_flip_margin,
                        },
                    )
                    (out_dir / "dev_samples.json").write_text(
                        json.dumps(res["samples"], indent=1, ensure_ascii=False), encoding="utf-8"
                    )
                if wall_hit:
                    stopped_early = True
                    print(f"[max-wall-sec] Stopping cleanly at step {step} after {time.time() - t0:.1f}s", flush=True)
                    break
        if stopped_early:
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "trainable": n_trainable,
                "best_dev_nll": best_nll,
                "best_dev_struct_rate": best_struct,
                "best_pol_flip_acc": best_pol_flip_acc,
                "best_pol_flip_margin": best_pol_flip_margin,
                "best_state_flip_acc": best_state_flip_acc,
                "best_state_flip_margin": best_state_flip_margin,
                "best_by_bucket_struct": best_by_bucket,
                "best_by_bucket_nll": best_by_bucket_nll,
                "best_by_source_nll": best_by_source_nll,
                "stopped_early_wall": stopped_early,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"DONE best_struct={best_struct:.4f} best_dev_nll={best_nll:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
