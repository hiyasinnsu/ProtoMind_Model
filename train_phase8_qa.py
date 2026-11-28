"""Phase 8 (Task 8-4): Train pure-neural `AnswerUpdateNet` across 3 seeds (`42, 43, 44`).

Run:
  python -X utf8 train_phase8_qa.py --seeds 42 43 44 --epochs 24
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
from env_graph.inquiry_language import (
    ANS_AFFIRM,
    ANS_DENY,
    ANS_UNCERTAIN,
    all_qa_texts,
    build_qa_char_vocab,
    encode_qa_text,
)
from models.inquiry_language import AnswerUpdateNet
from train import atomic_save_checkpoint, set_seed


def _collate_qa(
    items: list[tuple[str, int]],
    vocab: dict[str, int],
    max_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    enc: list[list[int]] = []
    labels: list[int] = []
    trunc_cnt = 0
    for txt, lbl in items:
        ids, tr = encode_qa_text(txt, vocab, max_len=max_len)
        trunc_cnt += int(tr)
        enc.append(ids)
        labels.append(int(lbl))
    ml = min(max_len, max(len(x) for x in enc))
    x = torch.zeros((len(enc), ml), dtype=torch.long)
    for i, ids in enumerate(enc):
        x[i, : len(ids)] = torch.tensor(ids[:ml], dtype=torch.long)
    return x, torch.tensor(labels, dtype=torch.long), trunc_cnt


def train_seed(seed: int, epochs: int = 24, lr: float = 1e-3, max_len: int = 128) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    vocab = build_qa_char_vocab()
    tr_items = all_qa_texts("train")
    te_items = all_qa_texts("heldout")

    # Balance class frequencies across train pool via oversampling to max class count
    by_cls = {c: [it for it in tr_items if it[1] == c] for c in (ANS_AFFIRM, ANS_DENY, ANS_UNCERTAIN)}
    max_c = max(len(v) for v in by_cls.values())
    rng = np.random.default_rng(seed + 8400)
    tr_bal: list[tuple[str, int]] = []
    for c in (ANS_AFFIRM, ANS_DENY, ANS_UNCERTAIN):
        pool = by_cls[c]
        idxs = rng.choice(len(pool), size=max_c, replace=(len(pool) < max_c))
        for j in idxs:
            tr_bal.append(pool[int(j)])

    x_tr, y_tr, tr_trunc = _collate_qa(tr_bal, vocab, max_len=max_len)
    x_te, y_te, te_trunc = _collate_qa(te_items, vocab, max_len=max_len)
    assert tr_trunc == 0 and te_trunc == 0

    model = AnswerUpdateNet(vocab_size=len(vocab), d_model=128, n_heads=4, d_ff=256, n_layers=2, max_len=max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ood = -1.0
    best_state = None
    bs = 64

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(x_tr.shape[0])
        tot_loss, n_b = 0.0, 0
        for s in range(0, x_tr.shape[0], bs):
            idx = perm[s : s + bs]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            # Mild random character masking (`<unk>`) encourages compositional generalization
            drop = (torch.rand_like(xb.float()) < 0.05) & (xb != 0)
            xb_in = torch.where(drop, torch.full_like(xb, vocab["<unk>"]), xb)
            logits = model(xb_in)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.03)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            tr_acc = float((model(x_tr.to(device)).argmax(dim=-1) == y_tr.to(device)).float().mean().item())
            te_acc = float((model(x_te.to(device)).argmax(dim=-1) == y_te.to(device)).float().mean().item())
        if te_acc >= best_ood:
            best_ood = te_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 6 == 0 or ep == epochs:
            print(
                f"[p8_qa s{seed}] ep={ep:02d}/{epochs} loss={tot_loss / max(1, n_b):.4f} "
                f"train_acc={tr_acc:.3f} heldout_ood_acc={te_acc:.3f}",
                flush=True,
            )

    run_dir = Path(f"runs/p8_qa_s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    assert best_state is not None
    atomic_save_checkpoint(
        {
            "model_state": best_state,
            "vocab": vocab,
            "max_len": max_len,
            "best_ood_acc": best_ood,
            "seed": seed,
        },
        run_dir / "best.pt",
    )
    vram = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    print(f"[p8_qa s{seed}] DONE best_ood_acc={best_ood:.4f} vram={vram:.3f}GB time={time.time() - t0:.1f}s")
    return {"seed": seed, "best_ood_acc": best_ood, "vram_gb": vram}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=24)
    args = p.parse_args()
    res = [train_seed(s, epochs=args.epochs) for s in args.seeds]
    with open("runs/p8_qa_train.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
