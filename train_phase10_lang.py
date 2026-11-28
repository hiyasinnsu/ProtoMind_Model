"""Phase 10 (Task 10-3): Train `SituationLangAbstractor` (`42, 43, 44`) on verbose/noisy Japanese.

Run:
  python -X utf8 train_phase10_lang.py --seeds 42 43 44 --epochs 35
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.situation_language import build_situation_char_vocab, encode_situation_text, sample_situation_sentences
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.protomind_v2 import ProtoMindV2
from models.situation_language import SituationLangAbstractor
from models.version_space import VersionSpaceEngine
from train import atomic_save_checkpoint, set_seed


def _contrastive_align(q: torch.Tensor, bank: torch.Tensor, target_idx: torch.Tensor, temp: float = 0.08) -> torch.Tensor:
    return F.cross_entropy((q @ bank.T) / temp, target_idx)


def train_seed(seed: int, epochs: int = 35, lr: float = 1e-3, bs: int = 64) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck9 = torch.load(f"runs/p9_memory_s{seed}/best.pt", map_location="cpu", weights_only=False)
    enc = MemoryCoordEncoder().to(device).eval()
    enc.load_state_dict(ck9["model_state"])
    mem = AssociativeMemorySpace(vs, enc)

    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    assert mem._M_coord is not None and mem._M_pre is not None and mem._M_delta is not None and mem._M_struct is not None
    M_coord = mem._M_coord.detach()
    M_pre = mem._M_pre.detach()
    M_del = mem._M_delta.detach()
    M_str = mem._M_struct.detach()

    max_len = 128
    vocab = build_situation_char_vocab(max_len=max_len)

    tr_recs: list[tuple[list[int], int]] = []
    te_recs: list[tuple[list[int], int]] = []
    for i in range(n_base):
        for s in sample_situation_sentences(spec, i, split="train"):
            ids, tr = encode_situation_text(s, vocab, max_len=max_len)
            assert not tr and vocab["<unk>"] not in ids, f"Train vocab/len violation on {s}"
            tr_recs.append((ids, i))
        for sh in sample_situation_sentences(spec, i, split="heldout"):
            ids_h, tr_h = encode_situation_text(sh, vocab, max_len=max_len)
            assert not tr_h and vocab["<unk>"] not in ids_h, f"Heldout unk/trunc violation on {sh}"
            te_recs.append((ids_h, i))

    def _collate(recs: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(r[0]) for r in recs)
        x = torch.zeros((len(recs), ml), dtype=torch.long)
        y = torch.tensor([r[1] for r in recs], dtype=torch.long)
        for j, (ids, _) in enumerate(recs):
            x[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return x, y

    x_tr, y_tr = _collate(tr_recs)
    x_te, y_te = _collate(te_recs)

    model = SituationLangAbstractor(vocab_size=len(vocab), max_len=max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_top5 = -1.0
    best_state = None
    N = x_tr.shape[0]

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        tot_loss, n_b = 0.0, 0
        for s in range(0, N, bs):
            idx = perm[s : s + bs]
            xb = x_tr[idx].to(device)
            mb = y_tr[idx].to(device)
            out = model(xb)
            loss = (
                _contrastive_align(out["coord"], M_coord, mb, temp=0.07)
                + 0.4 * _contrastive_align(out["e_pre"], M_pre, mb, temp=0.08)
                + 0.4 * _contrastive_align(out["e_delta"], M_del, mb, temp=0.08)
                + 0.2 * _contrastive_align(out["e_struct"], M_str, mb, temp=0.10)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            te_out = model(x_te.to(device))
            sims = te_out["coord"] @ M_coord.T
            top5 = sims.topk(5, dim=-1).indices
            top5_acc = float((top5 == y_te.to(device).unsqueeze(-1)).any(dim=-1).float().mean().item())
            top1_acc = float((top5[:, 0] == y_te.to(device)).float().mean().item())
        if top5_acc > best_top5:
            best_top5 = top5_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs):
            print(f"[p10_lang s{seed}] ep={ep:02d}/{epochs} loss={tot_loss / max(1, n_b):.4f} held_top1={top1_acc:.4f} top5={top5_acc:.4f}")

    assert best_state is not None
    vram_gb = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
    out_dir = Path(f"runs/p10_lang_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_checkpoint(
        {"model_state": best_state, "vocab": vocab, "max_len": max_len, "heldout_top5": best_top5, "seed": seed},
        out_dir / "best.pt",
    )
    print(f"[p10_lang s{seed}] DONE in {time.time() - t0:.1f}s | best_top5={best_top5:.4f} | Peak VRAM={vram_gb:.3f}GB")
    return {"seed": seed, "heldout_top5": best_top5, "peak_vram_gb": vram_gb}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args()
    for s in args.seeds:
        train_seed(s, epochs=args.epochs)


if __name__ == "__main__":
    main()
