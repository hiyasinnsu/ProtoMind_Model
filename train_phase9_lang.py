"""Phase 9 (Task 9-3): Train `JapaneseAssocEncoder` aligned to frozen `MemoryCoordEncoder` (`42, 43, 44`).

Run:
  python -X utf8 train_phase9_lang.py --seeds 42 43 44 --epochs 35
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
from env_graph.assoc_language import all_entry_sentences, build_assoc_char_vocab, encode_assoc_text, sample_fuzzy_cue
from models.assoc_language import JapaneseAssocEncoder
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine
from train import atomic_save_checkpoint, set_seed


def _contrastive_align(q: torch.Tensor, bank: torch.Tensor, target_idx: torch.Tensor, temp: float = 0.08) -> torch.Tensor:
    logits = (q @ bank.T) / temp
    return F.cross_entropy(logits, target_idx)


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

    vocab = build_assoc_char_vocab()
    max_len = 128
    rng = np.random.default_rng(seed + 9300)

    # Build train pairs STRICTLY over base memories & `split="train"` phrasings
    tr_records: list[tuple[list[int], int, int]] = []  # (ids, mem_idx, cue_type: 0=full, 1=cond, 2=act)
    te_records: list[tuple[list[int], int]] = []
    for i in range(n_base):
        for s in all_entry_sentences(spec, i, split="train"):
            ids, tr = encode_assoc_text(s, vocab, max_len=max_len)
            assert not tr and vocab["<unk>"] not in ids
            tr_records.append((ids, i, 0))
        if int(spec["kind"][i].item()) == 0:
            r_gt = int(spec["gt_atomic_rule"][i].item())
            c_gt, a_gt = r_gt // 14, r_gt % 14
            for _ in range(3):
                ftxt, fkind = sample_fuzzy_cue(rng, c_gt, a_gt, split="train")
                ids_f, tr_f = encode_assoc_text(ftxt, vocab, max_len=max_len)
                assert not tr_f and vocab["<unk>"] not in ids_f
                tr_records.append((ids_f, i, 1 if fkind == "cond" else 2))
        for s_h in all_entry_sentences(spec, i, split="heldout"):
            ids_h, tr_h = encode_assoc_text(s_h, vocab, max_len=max_len)
            assert not tr_h and vocab["<unk>"] not in ids_h
            te_records.append((ids_h, i))

    def _collate(recs: list[tuple[list[int], int, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ml = max(len(r[0]) for r in recs)
        x = torch.zeros((len(recs), ml), dtype=torch.long)
        y_m = torch.tensor([r[1] for r in recs], dtype=torch.long)
        y_c = torch.tensor([r[2] for r in recs], dtype=torch.long)
        for j, (ids, _, _) in enumerate(recs):
            x[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return x, y_m, y_c

    x_tr, ym_tr, yc_tr = _collate(tr_records)
    x_te, ym_te, _ = _collate([(ids, m, 0) for ids, m in te_records])

    model = JapaneseAssocEncoder(vocab_size=len(vocab), max_len=max_len).to(device)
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
            mb = ym_tr[idx].to(device)
            cb = yc_tr[idx].to(device)

            out = model(xb)
            l_cue = F.cross_entropy(out["cue_logits"], cb)

            full_m = cb == 0
            cond_m = cb == 1
            act_m = cb == 2

            loss = 0.4 * l_cue
            if full_m.any():
                l_c = _contrastive_align(out["coord"][full_m], M_coord, mb[full_m], temp=0.07)
                l_cos = (1.0 - (out["coord"][full_m] * M_coord[mb[full_m]]).sum(dim=-1)).mean()
                l_p = (1.0 - (out["e_pre"][full_m] * M_pre[mb[full_m]]).sum(dim=-1)).mean()
                l_d = (1.0 - (out["e_delta"][full_m] * M_del[mb[full_m]]).sum(dim=-1)).mean()
                l_s = (1.0 - (out["e_struct"][full_m] * M_str[mb[full_m]]).sum(dim=-1)).mean()
                loss = loss + l_c + 0.5 * (l_cos + l_p + l_d + l_s)
            if cond_m.any():
                loss = loss + 0.8 * (1.0 - (out["e_pre"][cond_m] * M_pre[mb[cond_m]]).sum(dim=-1)).mean()
            if act_m.any():
                loss = loss + 0.8 * (1.0 - (out["e_delta"][act_m] * M_del[mb[act_m]]).sum(dim=-1)).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            eo = model(x_te.to(device))
            sims = eo["coord"] @ M_coord.T
            top5 = torch.topk(sims, k=5, dim=-1).indices
            t5_acc = float((top5 == ym_te.to(device).unsqueeze(-1)).any(dim=-1).float().mean().item())
            t1_acc = float((top5[:, 0] == ym_te.to(device)).float().mean().item())
        if t5_acc + 0.3 * t1_acc > best_top5:
            best_top5 = t5_acc + 0.3 * t1_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 7 == 0 or ep == epochs:
            print(
                f"[p9_lang s{seed}] ep={ep:02d}/{epochs} loss={tot_loss / max(1, n_b):.4f} "
                f"heldout_top1={t1_acc:.3f} heldout_top5={t5_acc:.3f}",
                flush=True,
            )

    run_dir = Path(f"runs/p9_lang_s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    assert best_state is not None
    atomic_save_checkpoint(
        {"model_state": best_state, "vocab": vocab, "max_len": max_len, "seed": seed},
        run_dir / "best.pt",
    )
    vram = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    print(f"[p9_lang s{seed}] DONE vram={vram:.3f}GB time={time.time() - t0:.1f}s")
    return {"seed": seed, "best_score": best_top5, "vram_gb": vram}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args()
    res = [train_seed(s, epochs=args.epochs) for s in args.seeds]
    with open("runs/p9_lang_train.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
