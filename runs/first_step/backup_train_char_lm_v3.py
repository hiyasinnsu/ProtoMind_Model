"""First step (docs/evaluations/first_step_segmentation.md): grow the character-level language model on a given amount of
learning text, then measure segmentation and alternation (analysis/first_step_segmentation.py).

Learning text: data_jpn_llm_g3/corpus.jsonl, roles 大人 / 本文 only (the child's utterances are not taken as language to
absorb). Lines are shuffled once (seed 20261126); a smaller amount is a prefix of a larger one.
--sources all (default from 2026-11-27): every source, as it is. --sources nospace: only the sources without spaces
(CHILDES with the transcribers' spaces removed, TinyStories, Aozora, NUCC); the runs up to 2026-11-27 (c*, b_c*, f24_*,
b24_*) used this. Leaving out the DeepSeek conversations because their picture-book spacing could disturb the measuring
was a case split by source that hid messy input (rules: no ad hoc case splitting, omnivorous); it was dropped.

Run:  python train_char_lm.py --chars 300000 --out runs/first_step/c0.3M
      python train_char_lm.py --chars 300000 --out runs/first_step/b0.3M --reverse   (reads every line backwards)

--reverse (2026-11-27): the same model reading each line from its end to its start. Its uncertainty shows where a
boundary is seen from the right (what comes before "ない" varies), which the forward model cannot see when the right
side is predictable ("とば" is almost always followed by "ない").
If runs/first_step/pool_lines.txt and val.txt exist (written by --write-cache), they are used instead of reading the
corpus (same lines, same order); this is how the Colab VM gets the text without the whole corpus.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.char_lm import CharLM, CharVocab  # noqa: E402

DATA = ROOT / "data_jpn_llm_g3"
SOURCE_SETS = {"nospace": {"childes", "tinystories", "aozora_g1", "aozora_g2", "aozora_g3", "nucc"}, "all": None}
ROLES = {"大人", "本文"}


def pool_lines(path: Path, *, seed: int | None, sources: str = "all") -> list[str]:
    keep = SOURCE_SETS[sources]
    lines = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if (keep is None or r["source"] in keep) and r["role"] in ROLES and r["text"]:
                lines.append(r["text"])
    if seed is not None:
        random.Random(seed).shuffle(lines)
    return lines


def take(lines: list[str], chars: int) -> list[str]:
    out, n = [], 0
    for l in lines:
        if n >= chars:
            break
        out.append(l)
        n += len(l) + 1
    return out


CACHE = ROOT / "runs" / "first_step"


def cache_path(sources: str) -> Path:
    """pool_lines.txt is the cache of the runs up to 2026-11-27 (nospace); the cache of every source is pool_lines_all.txt."""
    return CACHE / ("pool_lines.txt" if sources == "nospace" else f"pool_lines_{sources}.txt")


def val_text(n_chars: int = 200_000) -> str:
    if (CACHE / "val.txt").exists():
        return (CACHE / "val.txt").read_text(encoding="utf-8")
    rows = []
    with open(DATA / "heldout.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r["source"] in ("tinystories", "nucc") and r["role"] in ROLES:
                rows.append(r["text"])
    random.Random(1).shuffle(rows)
    return "\n".join(take(rows, n_chars))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--write-cache", action="store_true")
    ap.add_argument("--sources", default="all", choices=sorted(SOURCE_SETS))
    args = ap.parse_args()
    cache = cache_path(args.sources)
    if args.write_cache:
        cache.write_text("\n".join(pool_lines(DATA / "corpus.jsonl", seed=20261126, sources=args.sources)), encoding="utf-8")
        (CACHE / "val.txt").write_text(val_text(), encoding="utf-8")
        return
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if cache.exists():
        allines = cache.read_text(encoding="utf-8").split("\n")
    else:
        allines = pool_lines(DATA / "corpus.jsonl", seed=20261126, sources=args.sources)
    vocab = CharVocab(list(set("".join(allines))) + ["\n"])
    lines = take(allines, args.chars)
    rev = (lambda t: "\n".join(l[::-1] for l in t.split("\n"))) if args.reverse else (lambda t: t)
    text = rev("\n".join(lines)) + "\n"
    data = torch.tensor(vocab.encode(text), dtype=torch.long)
    vdata = torch.tensor(vocab.encode(rev(val_text())), dtype=torch.long)
    model = CharLM(len(vocab)).to(dev)
    ctx = model.ctx
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))
    g = torch.Generator().manual_seed(args.seed)

    def batch(src: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
        ix = torch.randint(0, len(src) - ctx - 1, (n,), generator=gen)
        return torch.stack([src[i:i + ctx + 1] for i in ix]).to(dev)

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        vg = torch.Generator().manual_seed(7)
        ls = [model.loss(batch(vdata, 64, vg)).item() for _ in range(20)]
        model.train()
        return sum(ls) / len(ls)

    info = {"sources": args.sources, "reverse": args.reverse, "chars_requested": args.chars, "chars": len(text), "lines": len(lines), "vocab": len(vocab),
            "params": sum(p.numel() for p in model.parameters()), "steps": args.steps, "batch": args.batch, "ctx": ctx,
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "log": []}
    best, t0, t_blk = float("inf"), time.time(), time.time()
    model.train()
    for s in range(args.steps):
        for pg in opt.param_groups:
            pg["lr"] = args.lr * sched(s)
        loss = model.loss(batch(data, args.batch, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (s + 1) % 1000 == 0:
            info.setdefault("sec_per_1000", []).append(round(time.time() - t_blk, 1))
            t_blk = time.time()
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            vl = val_loss()
            info["log"].append({"step": s + 1, "train": round(loss.item(), 4), "val": round(vl, 4)})
            print(f"{s + 1} 学習 {loss.item():.3f} 検証 {vl:.3f}  {time.time() - t0:.0f}s", flush=True)
            if vl < best:
                best = vl
                info["best_step"], info["best_val"] = s + 1, round(vl, 4)
                torch.save(model.state_dict(), out / "model.pt")
    info["sec"] = round(time.time() - t0)
    (out / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
    (out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "log"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
