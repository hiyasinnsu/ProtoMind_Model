"""Grow the causal ProtoMindLM / CharLM in two modes:

1. Legacy flat mode (--chars): runs on raw lines in dev or mixed order (kept for full backward compatibility).
2. Developmental curriculum mode (--curriculum docs/curriculum_v2.json):
   - Stages progress child -> school -> general_reading -> adult_dialogue (Rule 16).
   - Supports both `--tokenizer char` (CharVocab) and `--tokenizer unit` (self-learned 8192 lossless byte BPE).
   - Streams documents cleanly in O(1) memory, stores tensors as int32 to handle 85M+ tokens comfortably.
   - Packs dialogue turns with anonymous speaker-change markers (TURN_A / TURN_B) using neutral schema
     (`kind`, `speaker`, `train_loss`) with full fallback for legacy `role` JSONL files.
   - Samples strictly by explicit stage weights (NEVER raw byte length) and logs per-source val losses.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.branching_units import GrowingUnitTree  # noqa: E402
from models.char_lm import DOC_SEP, SPECIAL_TOKENS, TURN_A, TURN_B, CharLM, CharVocab  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.thought_lm import ProtoMindLM  # noqa: E402
from models.unit_tokenizer import UnitTokenizer  # noqa: E402

DATA = ROOT / "data_jpn_llm_g3"
SOURCE_SETS = {"nospace": {"childes", "tinystories", "aozora_g1", "aozora_g2", "aozora_g3", "nucc"}, "all": None}
ROLES = {"大人", "本文"}
CACHE = ROOT / "runs" / "first_step"


def pool_lines(path: Path, *, seed: int | None, sources: str = "all") -> list[str]:
    keep = SOURCE_SETS[sources]
    lines = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if (keep is None or r["source"] in keep) and r.get("role", "本文") in ROLES and r["text"]:
                lines.append(r["text"])
    if seed is not None:
        random.Random(seed).shuffle(lines)
    return lines


def dev_lines(path: Path, *, sources: str = "all") -> list[str]:
    keep = SOURCE_SETS[sources]
    out = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if (keep is None or r["source"] in keep) and r.get("role", "本文") in ROLES and r["text"]:
                out.append(r["text"])
    return out


def take(lines: list[str], chars: int) -> list[str]:
    out, n = [], 0
    for l in lines:
        if n >= chars:
            break
        out.append(l)
        n += len(l) + 1
    return out


def cache_path(sources: str, order: str = "mixed") -> Path:
    if sources == "nospace" and order == "mixed":
        return CACHE / "pool_lines.txt"
    return CACHE / f"pool_lines_{sources}{'_dev' if order == 'dev' else ''}.txt"


def val_text(n_chars: int = 200_000) -> str:
    if (CACHE / "val.txt").exists():
        return (CACHE / "val.txt").read_text(encoding="utf-8")
    rows = []
    with open(DATA / "heldout.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r["source"] in ("tinystories", "nucc") and r.get("role", "本文") in ROLES:
                rows.append(r["text"])
    random.Random(1).shuffle(rows)
    return "\n".join(take(rows, n_chars))


def _is_reading_row(r: dict) -> bool:
    if "kind" in r:
        return r["kind"] == "reading"
    return r.get("role", "本文") == "本文"


def _row_train_loss(r: dict, source: str) -> int:
    if "train_loss" in r:
        return 1 if r["train_loss"] else 0
    role = r.get("role", "")
    return 0 if (source == "childes" and role in ("子ども", "ほかの子ども")) else 1


def _encode_doc(
    turns: list[dict],
    source: str,
    vocab: CharVocab | UnitTokenizer | MinimalSubstitutionTokenizer,
    *,
    reverse: bool,
) -> tuple[list[int], list[int]]:
    """Pack one document into token IDs and a 0/1 loss mask (neutral & legacy schema compatible)."""
    ids: list[int] = []
    masks: list[int] = []
    seq = list(reversed(turns)) if reverse else turns
    prev_speaker = None
    turn_flag = 0
    for r in seq:
        text = r["text"]
        if not text:
            continue
        if _is_reading_row(r):
            s = (text[::-1] if reverse else text) + "\n"
            t_ids = vocab.encode(s)
            ids.extend(t_ids)
            masks.extend([1] * len(t_ids))
            continue
        sp = str(r.get("speaker") or r.get("role") or "0")
        if prev_speaker is None or sp != prev_speaker:
            turn_flag = 1 - turn_flag
            prev_speaker = sp
            marker = TURN_A if turn_flag == 0 else TURN_B
            if marker in vocab.stoi:
                ids.append(vocab.stoi[marker])
                masks.append(1)
        body = (text[::-1] if reverse else text) + "\n"
        t_ids = vocab.encode(body)
        train_turn = _row_train_loss(r, source)
        ids.extend(t_ids)
        masks.extend([train_turn] * len(t_ids))
    if DOC_SEP in vocab.stoi:
        ids.append(vocab.stoi[DOC_SEP])
        masks.append(0)
    return ids, masks


def _resolve_root_path(p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (ROOT / pp)


def _discover_extra_jsonl(data_dir: Path, split: str) -> list[tuple[Path, str]]:
    """Discover standalone `<name>_{split}.jsonl` files in `data_dir` and read their `source` tag."""
    out: list[tuple[Path, str]] = []
    if not data_dir.exists():
        return out
    suffix = f"_{split}.jsonl"
    for p in sorted(data_dir.glob(f"*{suffix}")):
        src = p.stem[:-len(f"_{split}")]
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        if r.get("source"):
                            src = str(r["source"])
                    except json.JSONDecodeError:
                        pass
                    break
        out.append((p, src))
    return out


def _stream_jsonl_docs(
    path: Path,
    vocab: CharVocab | UnitTokenizer | MinimalSubstitutionTokenizer,
    *,
    reverse: bool,
    split_childes: bool,
    bucket_ids: dict[str, list[int]],
    bucket_masks: dict[str, list[int]],
    childes_docs: list[list[dict]],
    skip_sources: set[str] | None = None,
) -> None:
    cur_src: str | None = None
    cur_doc_id: str | None = None
    cur_turns: list[dict] = []

    def _flush() -> None:
        if not cur_turns or cur_src is None:
            return
        if skip_sources and cur_src in skip_sources:
            return
        if split_childes and cur_src == "childes":
            childes_docs.append(list(cur_turns))
            return
        i_d, m_d = _encode_doc(cur_turns, cur_src, vocab, reverse=reverse)
        if i_d:
            bucket_ids.setdefault(cur_src, []).extend(i_d)
            bucket_masks.setdefault(cur_src, []).extend(m_d)

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("text"):
                continue
            src = str(r.get("source", ""))
            did = str(r.get("doc_id") or r.get("doc") or "0")
            if cur_src is None:
                cur_src, cur_doc_id = src, did
            elif src != cur_src or did != cur_doc_id:
                _flush()
                cur_turns.clear()
                cur_src, cur_doc_id = src, did
            cur_turns.append(r)
    _flush()


def build_curriculum_buckets(
    path: Path,
    vocab: CharVocab | UnitTokenizer | MinimalSubstitutionTokenizer | None = None,
    *,
    split_childes: bool = True,
    reverse: bool = False,
    tokenizer_mode: str = "char",
    vocab_size: int = 8192,
    tree: GrowingUnitTree | None = None,
) -> tuple[CharVocab | UnitTokenizer | MinimalSubstitutionTokenizer, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Stream corpus/heldout JSONL (plus standalone split JSONLs) into per-bucket tensors."""
    data_dir = path.parent
    split = "heldout" if "heldout" in path.stem else "train"
    extra_files = _discover_extra_jsonl(data_dir, split)

    if vocab is None:
        if tokenizer_mode in ("unit", "dynamic_unit"):
            # Balanced sample across all sources (main + standalone JSONLs, max 25k lines/source)
            by_src: dict[str, list[str]] = {}
            for src_path in [path] + [ep for ep, _ in extra_files]:
                if not src_path.exists():
                    continue
                with open(src_path, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        src = str(r.get("source", ""))
                        txt = r.get("text", "").strip()
                        if txt:
                            lst = by_src.setdefault(src, [])
                            if len(lst) < 25000:
                                lst.append(txt)
            sample_texts = [t for lst in by_src.values() for t in lst]
            if tokenizer_mode == "dynamic_unit":
                vocab = MinimalSubstitutionTokenizer.fit(
                    sample_texts,
                    vocab_size=vocab_size,
                    max_unique_chunks=250_000,
                    max_piece_bytes=18,
                    tree=tree,
                )
            else:
                vocab = UnitTokenizer.fit(
                    sample_texts,
                    vocab_size=vocab_size,
                    max_unique_chunks=250_000,
                    max_piece_bytes=18,
                )
        else:
            chars: set[str] = set(SPECIAL_TOKENS) | {"\n"}
            for src_path in [path] + [ep for ep, _ in extra_files]:
                if not src_path.exists():
                    continue
                with open(src_path, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        if r.get("text"):
                            chars.update(r["text"])
            vocab = CharVocab(sorted(chars))

    bucket_ids: dict[str, list[int]] = {}
    bucket_masks: dict[str, list[int]] = {}
    childes_docs: list[list[dict]] = []

    _stream_jsonl_docs(
        path,
        vocab,
        reverse=reverse,
        split_childes=split_childes,
        bucket_ids=bucket_ids,
        bucket_masks=bucket_masks,
        childes_docs=childes_docs,
    )
    seen_sources = set(bucket_ids.keys()) | ({"childes"} if childes_docs else set())
    for ep, esrc in extra_files:
        if esrc in seen_sources or not ep.exists():
            continue
        _stream_jsonl_docs(
            ep,
            vocab,
            reverse=reverse,
            split_childes=False,
            bucket_ids=bucket_ids,
            bucket_masks=bucket_masks,
            childes_docs=childes_docs,
            skip_sources=seen_sources,
        )
        seen_sources.add(esrc)

    if childes_docs:
        mid = len(childes_docs) // 2
        for bname, dlist in (("childes_early", childes_docs[:mid]), ("childes_late", childes_docs[mid:])):
            bi, bm = [], []
            for d in dlist:
                i_d, m_d = _encode_doc(d, "childes", vocab, reverse=reverse)
                bi.extend(i_d)
                bm.extend(m_d)
            if bi:
                bucket_ids[bname] = bi
                bucket_masks[bname] = bm

    tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for bname, ids_list in bucket_ids.items():
        if ids_list:
            tensors[bname] = (
                torch.tensor(ids_list, dtype=torch.int32),
                torch.tensor(bucket_masks[bname], dtype=torch.bool),
            )
    return vocab, tensors


def sample_weighted_batch(
    buckets: dict[str, tuple[torch.Tensor, torch.Tensor]],
    weights: dict[str, float],
    batch_size: int,
    ctx: int,
    rng: random.Random,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Counter]:
    """Sample a mixed batch strictly according to explicit stage `weights` (independent of raw bucket size)."""
    names = [k for k in weights if k in buckets and len(buckets[k][0]) > ctx + 1 and weights[k] > 0]
    probs = [weights[k] for k in names]
    chosen = rng.choices(names, weights=probs, k=batch_size)
    counts = Counter(chosen)
    offs = torch.arange(ctx + 1)
    xs, ms = [], []
    for bname, cnt in counts.items():
        ids, mask = buckets[bname]
        hi = len(ids) - ctx - 1
        ix = torch.randint(0, hi, (cnt,), generator=gen)
        idx_mat = ix[:, None] + offs
        xs.append(ids[idx_mat].long())
        ms.append(mask[idx_mat])
    x = torch.cat(xs, dim=0).to(device)
    m = torch.cat(ms, dim=0).to(device)
    return x, m, counts


def allocate_stage_steps(stages: list[dict], total_steps: int) -> list[int]:
    """Convert `steps_frac` into positive integer step counts summing to `total_steps`."""
    raw = [max(1, round(total_steps * float(st["steps_frac"]))) for st in stages]
    diff = total_steps - sum(raw)
    if raw:
        raw[-1] = max(1, raw[-1] + diff)
    return raw


def run_curriculum(args: argparse.Namespace) -> None:
    plan = json.loads((ROOT / args.curriculum).read_text(encoding="utf-8"))
    stages = plan["stages"]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / args.data_dir
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    tree_obj: GrowingUnitTree | None = None
    if getattr(args, "tree", ""):
        tp = _resolve_root_path(args.tree)
        if tp.exists():
            tree_obj = GrowingUnitTree.load(tp)
            print(f"Loaded GrowingUnitTree from {tp}", flush=True)

    pre_tok: UnitTokenizer | MinimalSubstitutionTokenizer | CharVocab | None = None
    default_tok_name = "dynamic_unit_tokenizer.json" if args.tokenizer == "dynamic_unit" else "unit_tokenizer.json"
    tok_p = _resolve_root_path(args.tokenizer_path) if args.tokenizer_path else (data_dir / default_tok_name)
    if args.tokenizer == "dynamic_unit" and tok_p.exists():
        print(f"Loading pre-trained MinimalSubstitutionTokenizer from {tok_p}", flush=True)
        pre_tok = MinimalSubstitutionTokenizer.load(tok_p)
    elif args.tokenizer == "unit" and tok_p.exists():
        print(f"Loading pre-trained UnitTokenizer from {tok_p}", flush=True)
        pre_tok = UnitTokenizer.load(tok_p)

    if args.buckets_cache:
        bcache_p = _resolve_root_path(args.buckets_cache)
    elif args.tokenizer == "dynamic_unit":
        bcache_p = data_dir / f"buckets_dyn{args.vocab_size}.pt"
    elif args.tokenizer == "unit":
        bcache_p = data_dir / f"buckets_unit{args.vocab_size}.pt"
    else:
        bcache_p = None
    if bcache_p is not None and bcache_p.exists() and not args.prepare_only and pre_tok is not None and not args.reverse:
        print(f"Loading pre-tokenized buckets from {bcache_p}...", flush=True)
        blob = torch.load(bcache_p, map_location="cpu", weights_only=True)
        vocab = pre_tok
        train_buckets = blob["train_buckets"]
        val_buckets = blob["val_buckets"]
        print(f"Loaded {len(train_buckets)} train buckets in {time.time() - t0:.1f}s", flush=True)
    else:
        vocab, train_buckets = build_curriculum_buckets(
            data_dir / "corpus.jsonl",
            vocab=pre_tok,
            split_childes=True,
            reverse=args.reverse,
            tokenizer_mode=args.tokenizer,
            vocab_size=args.vocab_size,
            tree=tree_obj,
        )
        if isinstance(vocab, (UnitTokenizer, MinimalSubstitutionTokenizer)) and not tok_p.exists():
            vocab.save(tok_p)
            print(f"Saved newly fitted {type(vocab).__name__} (vocab={len(vocab)}) to {tok_p}", flush=True)
        _, val_buckets = build_curriculum_buckets(
            data_dir / "heldout.jsonl",
            vocab=vocab,
            split_childes=False,
            reverse=args.reverse,
            tokenizer_mode=args.tokenizer,
            vocab_size=args.vocab_size,
            tree=tree_obj,
        )
        print(f"Tokenized {data_dir.name} ({args.tokenizer}, vocab={len(vocab)}) in {time.time() - t0:.1f}s; train buckets={len(train_buckets)}", flush=True)
        if bcache_p is not None and (args.prepare_only or args.buckets_cache):
            bcache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train_buckets": train_buckets, "val_buckets": val_buckets}, bcache_p)
            print(f"Saved pre-tokenized buckets cache to {bcache_p} ({bcache_p.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        if args.prepare_only:
            return

    if args.model_type == "protomind":
        model = ProtoMindLM(len(vocab), d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                            ctx=args.ctx, dropout=args.dropout).to(dev)
    else:
        model = CharLM(len(vocab), d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                       ctx=args.ctx, dropout=args.dropout).to(dev)
    if args.init_from:
        init_ckpt = Path(args.init_from)
        if not init_ckpt.is_absolute():
            init_ckpt = ROOT / init_ckpt
        model.load_state_dict(torch.load(init_ckpt / "model.pt", map_location=dev, weights_only=True))
        print(f"Initialized weights from {init_ckpt}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))

    stage_steps = allocate_stage_steps(stages, args.steps)
    use_bf16 = args.bf16 and dev.type == "cuda"

    @torch.no_grad()
    def eval_sources() -> dict[str, float]:
        model.eval()
        vg = torch.Generator().manual_seed(7)
        vrng = random.Random(7)
        res = {}
        for sname in sorted(val_buckets):
            ids, msk = val_buckets[sname]
            if len(ids) <= args.ctx + 1 or msk.sum().item() == 0:
                continue
            losses = []
            for _ in range(12):
                bx, bm, _ = sample_weighted_batch({sname: (ids, msk)}, {sname: 1.0}, min(24, args.batch),
                                                  args.ctx, vrng, vg, dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    losses.append(model.loss(bx, bm).item())
            res[sname] = round(sum(losses) / len(losses), 4)
        model.train()
        return res

    cfg = {**model.config(), "model_type": args.model_type, "tokenizer": args.tokenizer}
    info = {
        "mode": "curriculum",
        "model_type": args.model_type,
        "tokenizer": args.tokenizer,
        "data_dir": str(args.data_dir),
        "curriculum": args.curriculum,
        "reverse": args.reverse,
        "vocab": len(vocab),
        "params": sum(p.numel() for p in model.parameters()),
        "config": cfg,
        "steps": args.steps,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "stages": [],
    }
    if isinstance(vocab, MinimalSubstitutionTokenizer):
        vocab.save(out / "dynamic_unit_tokenizer.json")
    elif isinstance(vocab, UnitTokenizer):
        vocab.save(out / "unit_tokenizer.json")
    else:
        (out / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
    (out / "model_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    global_step = 0
    best_final_val = float("inf")
    t_blk = time.time()
    model.train()
    for s_idx, (st, n_st) in enumerate(zip(stages, stage_steps)):
        st_counts: Counter = Counter()
        st_log: list[dict] = []
        lr_base = args.lr * float(st.get("lr_mult", 1.0))
        is_last = s_idx == len(stages) - 1
        for local_s in range(n_st):
            warmup = min(1.0, (global_step + 1) / 300)
            decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, local_s / max(1, n_st))))
            cur_lr = lr_base * warmup * (0.15 + 0.85 * decay)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            for _ in range(args.grad_accum):
                bx, bm, c = sample_weighted_batch(train_buckets, st["weights"], args.batch, args.ctx, rng, gen, dev)
                st_counts.update(c)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = model.loss(bx, bm) / float(args.grad_accum)
                loss.backward()
                loss_val += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            global_step += 1
            if global_step % 1000 == 0:
                info.setdefault("sec_per_1000", []).append(round(time.time() - t_blk, 1))
                t_blk = time.time()
            if global_step % args.eval_every == 0 or local_s + 1 == n_st:
                vals = eval_sources()
                w_map = {"childes_early": "childes", "childes_late": "childes"}
                w_num = sum(w * vals.get(w_map.get(k, k), 0.0) for k, w in st["weights"].items() if w_map.get(k, k) in vals)
                w_den = sum(w for k, w in st["weights"].items() if w_map.get(k, k) in vals)
                w_val = round(w_num / max(1e-9, w_den), 4)
                st_log.append({"global_step": global_step, "train": round(loss_val, 4), "stage_val": w_val, "val_by_source": vals})
                print(f"[{st['name']}] step {global_step}/{args.steps} train={loss_val:.3f} val={w_val:.3f} {time.time() - t0:.0f}s", flush=True)
                if is_last and w_val < best_final_val:
                    best_final_val = w_val
                    torch.save(model.state_dict(), out / "model.pt")
        torch.save(model.state_dict(), out / f"stage_{st['name']}.pt")
        tot_samples = max(1, sum(st_counts.values()))
        info["stages"].append({
            "name": st["name"],
            "steps": n_st,
            "target_weights": st["weights"],
            "empirical_shares": {k: round(v / tot_samples, 4) for k, v in sorted(st_counts.items())},
            "log": st_log,
        })

    if not (out / "model.pt").exists():
        torch.save(model.state_dict(), out / "model.pt")
    info["sec"] = round(time.time() - t0, 1)
    (out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE curriculum", info["sec"], "sec; params", info["params"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=0)
    ap.add_argument("--curriculum", default="", help="path to curriculum JSON")
    ap.add_argument("--init-from", default="", help="optional pretrained Stage 2 model directory")
    ap.add_argument("--data-dir", default="data_jpn_llm_g3")
    ap.add_argument("--tokenizer", default="char", choices=["char", "unit", "dynamic_unit"])
    ap.add_argument("--tokenizer-path", default="")
    ap.add_argument("--tree", default="", help="optional GrowingUnitTree JSON for dynamic_unit fitting")
    ap.add_argument("--buckets-cache", default="")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--model-type", default="char_lm", choices=["char_lm", "protomind"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--write-cache", action="store_true")
    ap.add_argument("--sources", default="all", choices=sorted(SOURCE_SETS))
    ap.add_argument("--order", default="dev", choices=["dev", "mixed"])
    ap.add_argument("--read-frac", type=float, default=0.75)
    args = ap.parse_args()

    if args.curriculum:
        run_curriculum(args)
        return
    if not args.write_cache and args.chars <= 0:
        ap.error("--chars is required unless --curriculum or --write-cache is set")

    cache = cache_path(args.sources, args.order)
    if args.order == "dev":
        get_lines = lambda: dev_lines(DATA / "corpus.jsonl", sources=args.sources)
    else:
        get_lines = lambda: pool_lines(DATA / "corpus.jsonl", seed=20261126, sources=args.sources)
    if args.write_cache:
        cache.write_text("\n".join(get_lines()), encoding="utf-8")
        (CACHE / "val.txt").write_text(val_text(), encoding="utf-8")
        return

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    allines = cache.read_text(encoding="utf-8").split("\n") if cache.exists() else get_lines()
    vocab = CharVocab(list(set("".join(allines))) + ["\n"])
    lines = take(allines, args.chars)
    rev = (lambda t: "\n".join(l[::-1] for l in t.split("\n"))) if args.reverse else (lambda t: t)
    text = rev("\n".join(lines)) + "\n"
    data = torch.tensor(vocab.encode(text), dtype=torch.long)
    vdata = torch.tensor(vocab.encode(rev(val_text())), dtype=torch.long)
    model = CharLM(len(vocab), d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                   ctx=args.ctx, dropout=args.dropout).to(dev)
    ctx = model.ctx
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))
    g = torch.Generator().manual_seed(args.seed)
    offs = torch.arange(ctx + 1)

    def batch(src: torch.Tensor, n: int, gen: torch.Generator, upto: int | None = None) -> torch.Tensor:
        hi = max(ctx + 2, min(len(src), upto or len(src))) - ctx - 1
        ix = torch.randint(0, hi, (n,), generator=gen)
        return src[ix[:, None] + offs].to(dev)

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        vg = torch.Generator().manual_seed(7)
        ls = [model.loss(batch(vdata, 64, vg)).item() for _ in range(20)]
        model.train()
        return sum(ls) / len(ls)

    info = {"sources": args.sources, "order": args.order, "read_frac": args.read_frac, "reverse": args.reverse,
            "chars_requested": args.chars, "chars": len(text), "lines": len(lines), "vocab": len(vocab),
            "params": sum(p.numel() for p in model.parameters()), "steps": args.steps, "batch": args.batch, "ctx": ctx,
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "log": []}
    best, t0, t_blk = float("inf"), time.time(), time.time()
    model.train()
    for s in range(args.steps):
        for pg in opt.param_groups:
            pg["lr"] = args.lr * sched(s)
        upto = int(len(data) * min(1.0, (s + 1) / (args.read_frac * args.steps))) if args.order == "dev" else None
        loss = model.loss(batch(data, args.batch, g, upto))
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
