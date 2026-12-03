"""Prepare deduplicated, decontaminated open pretraining binary shards (`uint16`).

Design principles (AGENTS.md & docs/principles.md):
- Strictly language-agnostic quality filtering (Unicode general categories + line duplication)
  so Japanese, English, and arbitrary Unicode corpora use one uniform pipeline.
- Pre-training decontamination against `heldout.jsonl` and live evaluation probe strings
  via NFKC-normalized exact substring + 32-char rolling shingle matching (Gemini-style).
- Parallel HuggingFace streaming + atomic `uint16` `.bin` shard & `open_manifest.json` output
  with SHA256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.char_lm import DOC_SEP, TURN_A, TURN_B  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402


OPEN_DATASET_PRESETS: dict[str, dict] = {
    "fw2_edu_ja": {
        "repo": "hotchpotch/fineweb-2-edu-japanese",
        "subset": None,
        "split": "train",
        "text_field": "text",
        "score_field": "score",
        "parquet_prefixes": ("data/train-",),
    },
    "fw2_web_ja": {
        "repo": "HuggingFaceFW/fineweb-2",
        "subset": "jpn_Jpan",
        "split": "train",
        "text_field": "text",
        "score_field": None,
        "parquet_prefixes": ("data/jpn_Jpan/train/",),
    },
    "fw_edu_en": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "score_field": "score",
        "parquet_prefixes": ("sample/10BT/",),
    },
    "wiki_ja": {
        "repo": "wikimedia/wikipedia",
        "subset": "20231101.ja",
        "split": "train",
        "text_field": "text",
        "score_field": None,
        "parquet_prefixes": ("20231101.ja/train-",),
    },
    "wiki_en": {
        "repo": "wikimedia/wikipedia",
        "subset": "20231101.en",
        "split": "train",
        "text_field": "text",
        "score_field": None,
        "parquet_prefixes": ("20231101.en/train-",),
    },
    "soda_en": {
        "repo": "allenai/soda",
        "subset": None,
        "split": "train",
        "dialogue_field": "dialogue",
        "score_field": None,
        "parquet_prefixes": ("train.parquet",),
    },
}

_MARKER_TOKENS = ("<DOC>", "<TURN_A>", "<TURN_B>", "<PAD>", "<BOS>", "<EOS>")


def normalize_for_match(text: str) -> str:
    """Language-agnostic text normalization (NFKC + casefold/lower + collapse whitespace)."""
    s = unicodedata.normalize("NFKC", text).lower()
    for tok in _MARKER_TOKENS:
        s = s.replace(tok.lower(), " ")
    return " ".join(s.split())


class Decontaminator:
    """Language-agnostic n-gram shingle + short-probe contamination detector."""

    def __init__(self, shingle_len: int = 32, anchor_len: int = 12, min_short_len: int = 8) -> None:
        if shingle_len < 16:
            raise ValueError("shingle_len must be >= 16")
        if anchor_len >= shingle_len:
            raise ValueError("anchor_len must be < shingle_len")
        self.shingle_len = int(shingle_len)
        self.anchor_len = int(anchor_len)
        self.stride = self.shingle_len - self.anchor_len - 4  # guarantees >= 1 full anchor per match
        self.min_short_len = int(min_short_len)
        self.shingles: set[bytes] = set()
        self.anchors: set[str] = set()
        self.short_exact: list[str] = []
        self._short_seen: set[str] = set()
        self._short_re: re.Pattern[str] | None = None

    def add_text(self, text: str, *, allow_short_exact: bool = True) -> None:
        norm = normalize_for_match(text)
        if len(norm) < self.min_short_len:
            return
        if len(norm) < self.shingle_len:
            if allow_short_exact and norm not in self._short_seen:
                self._short_seen.add(norm)
                self.short_exact.append(norm)
                self._short_re = None
            return
        L = len(norm)
        sl = self.shingle_len
        al = self.anchor_len
        for i in range(0, L - sl + 1):
            sh = norm[i : i + sl]
            digest = hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest()
            self.shingles.add(digest)
            self.anchors.add(sh[:al])
        # Ensure tail anchors covering the final shingle are indexed too
        for j in range(max(0, L - sl), L - al + 1):
            self.anchors.add(norm[j : j + al])

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        shingle_len: int = 32,
        anchor_len: int = 12,
        min_short_len: int = 8,
        allow_short_exact: bool = True,
    ) -> "Decontaminator":
        dec = cls(shingle_len=shingle_len, anchor_len=anchor_len, min_short_len=min_short_len)
        for t in texts:
            if t:
                dec.add_text(t, allow_short_exact=allow_short_exact)
        return dec

    @classmethod
    def from_paths(
        cls,
        heldout_jsonl: Path | None = None,
        extra_probe_files: Iterable[Path] = (),
        *,
        shingle_len: int = 32,
    ) -> "Decontaminator":
        dec = cls(shingle_len=shingle_len)
        if heldout_jsonl is not None and heldout_jsonl.exists():
            with heldout_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text", "")
                    if txt:
                        dec.add_text(txt, allow_short_exact=False)
        for pf in extra_probe_files:
            if pf.exists():
                raw = pf.read_text(encoding="utf-8")
                # Capture natural-language quoted string probes (>= 8 chars), skipping code/flag identifiers
                for m in re.finditer(r'["\']([^"\'\n]{8,})["\']', raw):
                    cand = m.group(1)
                    if (
                        not cand.startswith(("--", "runs/", "data_", "http"))
                        and "_" not in cand
                        and "/" not in cand
                        and (" " in cand or any(ord(c) > 127 for c in cand))
                    ):
                        dec.add_text(cand, allow_short_exact=True)
        return dec

    def is_contaminated(self, text: str) -> bool:
        norm = normalize_for_match(text)
        n = len(norm)
        if n < self.min_short_len:
            return False
        if self.short_exact:
            if self._short_re is None:
                pat = "|".join(re.escape(s) for s in sorted(self.short_exact, key=len, reverse=True))
                self._short_re = re.compile(pat)
            if self._short_re.search(norm) is not None:
                return True
        if not self.shingles or n < self.shingle_len:
            return False
        sl = self.shingle_len
        al = self.anchor_len
        step = max(1, self.stride)
        for j in range(0, n - al + 1, step):
            if norm[j : j + al] not in self.anchors:
                continue
            lo = max(0, j - (sl - al))
            hi = min(n - sl + 1, j + 1)
            for k in range(lo, hi):
                digest = hashlib.blake2b(norm[k : k + sl].encode("utf-8"), digest_size=8).digest()
                if digest in self.shingles:
                    return True
        return False


def passes_quality_filter(
    text: str,
    *,
    min_chars: int = 120,
    max_chars: int = 80000,
    max_line_dup_ratio: float = 0.35,
    max_symbol_ratio: float = 0.25,
    max_digit_ratio: float = 0.25,
    min_letter_ratio: float = 0.55,
    max_single_char_ratio: float = 0.35,
) -> bool:
    """Strictly language-agnostic quality filter using Unicode General Categories."""
    s = unicodedata.normalize("NFKC", text).strip()
    n = len(s)
    if n < min_chars or n > max_chars:
        return False

    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 4:
        dup_ratio = (len(lines) - len(set(lines))) / len(lines)
        if dup_ratio > max_line_dup_ratio:
            return False
    if len(lines) >= 8:
        short_lines = sum(1 for ln in lines if len(ln) < 12)
        if short_lines / len(lines) > 0.70:
            return False

    n_nonws = 0
    n_letters = 0
    n_digits = 0
    n_symbols = 0
    char_counts: Counter[str] = Counter()
    for ch in s:
        if ch.isspace():
            continue
        n_nonws += 1
        char_counts[ch] += 1
        cat = unicodedata.category(ch)
        if cat[0] == "L":
            n_letters += 1
        elif cat[0] == "N":
            n_digits += 1
        elif cat[0] == "S":
            n_symbols += 1

    if n_nonws < min_chars * 0.6:
        return False
    if (n_letters / n_nonws) < min_letter_ratio:
        return False
    if n_digits / n_nonws > max_digit_ratio:
        return False
    if n_symbols / n_nonws > max_symbol_ratio:
        return False
    most_common_freq = char_counts.most_common(1)[0][1]
    if n_nonws >= 40 and (most_common_freq / n_nonws) > max_single_char_ratio:
        return False
    return True


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


_ENC_CTX: dict[str, object] = {}


def _init_encode_worker(tok: MinimalSubstitutionTokenizer, dec: Decontaminator | None, min_chars: int) -> None:
    _ENC_CTX["tok"] = tok
    _ENC_CTX["dec"] = dec
    _ENC_CTX["min_chars"] = int(min_chars)


def _encode_text_chunk(texts: list[str]) -> tuple[list[list[int]], int, int, int]:
    tok: MinimalSubstitutionTokenizer = _ENC_CTX["tok"]  # type: ignore[assignment]
    dec: Decontaminator | None = _ENC_CTX["dec"]  # type: ignore[assignment]
    min_chars: int = _ENC_CTX["min_chars"]  # type: ignore[assignment]
    doc_sep_id = int(tok.stoi[DOC_SEP])
    out_ids: list[list[int]] = []
    seen = 0
    rej_q = 0
    rej_dec = 0
    for text in texts:
        seen += 1
        if not passes_quality_filter(text, min_chars=min_chars):
            rej_q += 1
            continue
        if dec is not None and dec.is_contaminated(text):
            rej_dec += 1
            continue
        ids = tok.encode(text)
        if len(ids) < 8:
            rej_q += 1
            continue
        ids.append(doc_sep_id)
        out_ids.append(ids)
    return out_ids, seen, rej_q, rej_dec


def build_shard_from_iter(
    texts: Iterable[str],
    tokenizer: MinimalSubstitutionTokenizer,
    out_dir: Path,
    source_name: str,
    *,
    target_train_tokens: int,
    target_val_tokens: int,
    decontaminator: Decontaminator | None = None,
    min_chars: int = 120,
    val_every_docs: int = 200,
    log_every_docs: int = 25000,
    encode_workers: int = 0,
) -> dict:
    """Filter, decontaminate, tokenize, and stream docs into `<source>_train.bin` / `<source>_val.bin` (`uint16`)."""
    vocab_size = len(tokenizer)
    if vocab_size > 65535:
        raise ValueError(f"uint16 shards require vocab <= 65535, got {vocab_size}")
    if DOC_SEP not in tokenizer.stoi:
        raise ValueError(f"Tokenizer missing {DOC_SEP}")
    doc_sep_id = int(tokenizer.stoi[DOC_SEP])

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"{source_name}_train.bin"
    val_path = out_dir / f"{source_name}_val.bin"

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_toks = 0
    val_toks = 0
    train_docs = 0
    val_docs = 0
    seen_docs = 0
    accepted_docs = 0
    rejected_quality = 0
    rejected_decontam = 0
    last_log_milestone = 0
    t0 = time.time()

    def _emit_doc(ids: list[int], f_tr, f_va) -> None:
        nonlocal train_toks, val_toks, train_docs, val_docs, accepted_docs
        accepted_docs += 1
        go_val = (val_toks < target_val_tokens) and (
            (accepted_docs % max(2, val_every_docs) == 0) or (train_toks >= target_train_tokens)
        )
        if go_val:
            val_buf.extend(ids)
            val_toks += len(ids)
            val_docs += 1
            if len(val_buf) >= 262_144:
                np.asarray(val_buf, dtype=np.uint16).tofile(f_va)
                val_buf.clear()
        elif train_toks < target_train_tokens:
            train_buf.extend(ids)
            train_toks += len(ids)
            train_docs += 1
            if len(train_buf) >= 1_048_576:
                np.asarray(train_buf, dtype=np.uint16).tofile(f_tr)
                train_buf.clear()

    def _maybe_log() -> None:
        nonlocal last_log_milestone
        if log_every_docs > 0 and seen_docs // log_every_docs > last_log_milestone:
            last_log_milestone = seen_docs // log_every_docs
            print(
                f"[open-prep:{source_name}] seen={seen_docs:,} "
                f"train={train_toks:,}/{target_train_tokens:,} val={val_toks:,}/{target_val_tokens:,} "
                f"rej_q={rejected_quality:,} rej_dec={rejected_decontam:,} "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )

    with train_path.open("wb") as f_tr, val_path.open("wb") as f_va:
        if int(encode_workers) <= 1:
            for text in texts:
                if train_toks >= target_train_tokens and val_toks >= target_val_tokens:
                    break
                seen_docs += 1
                if not passes_quality_filter(text, min_chars=min_chars):
                    rejected_quality += 1
                    _maybe_log()
                    continue
                if decontaminator is not None and decontaminator.is_contaminated(text):
                    rejected_decontam += 1
                    _maybe_log()
                    continue

                ids = tokenizer.encode(text)
                if len(ids) < 8:
                    rejected_quality += 1
                    _maybe_log()
                    continue
                ids.append(doc_sep_id)
                _emit_doc(ids, f_tr, f_va)
                _maybe_log()
        else:
            n_enc = int(encode_workers)
            max_inflight = max(2, 2 * n_enc)
            chunk_size = 512
            with ProcessPoolExecutor(
                max_workers=n_enc,
                initializer=_init_encode_worker,
                initargs=(tokenizer, decontaminator, min_chars),
            ) as ex:
                it = iter(texts)
                inflight = []

                def _next_chunk() -> list[str]:
                    buf: list[str] = []
                    for _ in range(chunk_size):
                        try:
                            buf.append(next(it))
                        except StopIteration:
                            break
                    return buf

                exhausted = False
                while len(inflight) < max_inflight and not exhausted:
                    ch = _next_chunk()
                    if not ch:
                        exhausted = True
                        break
                    inflight.append(ex.submit(_encode_text_chunk, ch))

                while inflight:
                    fut = inflight.pop(0)
                    out_ids, ch_seen, ch_rq, ch_rdec = fut.result()
                    seen_docs += ch_seen
                    rejected_quality += ch_rq
                    rejected_decontam += ch_rdec
                    for ids in out_ids:
                        if train_toks >= target_train_tokens and val_toks >= target_val_tokens:
                            break
                        _emit_doc(ids, f_tr, f_va)
                    _maybe_log()
                    if train_toks >= target_train_tokens and val_toks >= target_val_tokens:
                        break
                    while len(inflight) < max_inflight and not exhausted:
                        ch = _next_chunk()
                        if not ch:
                            exhausted = True
                            break
                        inflight.append(ex.submit(_encode_text_chunk, ch))

        if train_buf:
            np.asarray(train_buf, dtype=np.uint16).tofile(f_tr)
        if val_buf:
            np.asarray(val_buf, dtype=np.uint16).tofile(f_va)

    return {
        "source": source_name,
        "train_file": train_path.name,
        "val_file": val_path.name,
        "train_tokens": int(train_toks),
        "val_tokens": int(val_toks),
        "train_docs": int(train_docs),
        "val_docs": int(val_docs),
        "seen_docs": int(seen_docs),
        "filtered_quality": int(rejected_quality),
        "filtered_decontam": int(rejected_decontam),
        "train_sha256": _file_sha256(train_path),
        "val_sha256": _file_sha256(val_path),
        "sec": round(time.time() - t0, 1),
    }


def format_dialogue_turns(turns: Iterable[str]) -> str | None:
    """Format multi-turn conversation list using language-independent speaker markers."""
    clean = [str(t).strip() for t in turns if isinstance(t, str) and t.strip()]
    if len(clean) < 2:
        return None
    return "\n".join(f"{TURN_A if i % 2 == 0 else TURN_B}{t}" for i, t in enumerate(clean))


def _extract_text_from_row(row: dict, preset: dict, min_score: float | None = None) -> str | None:
    sf = preset.get("score_field")
    if min_score is not None and sf and sf in row:
        val = row[sf]
        if val is not None and float(val) < float(min_score):
            return None
    df = preset.get("dialogue_field")
    if df:
        dlg = row.get(df)
        return format_dialogue_turns(dlg) if isinstance(dlg, list) else None
    tf = preset.get("text_field", "text")
    txt = row.get(tf)
    return txt if isinstance(txt, str) and txt else None


def partition_items_by_mod(items: Iterable, split_mod: int = 1, split_rem: int = 0) -> Iterable:
    """Deterministic disjoint modulo slice helper for streaming datasets."""
    mod = int(split_mod)
    rem = int(split_rem)
    if mod < 1 or not (0 <= rem < mod):
        raise ValueError(f"Expected split_mod >= 1 and 0 <= split_rem < split_mod, got {mod}/{rem}")
    if mod == 1:
        yield from items
        return
    for idx, item in enumerate(items):
        if idx % mod == rem:
            yield item


def _list_preset_parquet_files(preset: dict) -> list[str]:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(preset["repo"])
    prefixes = tuple(preset.get("parquet_prefixes") or ())
    files = []
    for sib in getattr(info, "siblings", ()) or ():
        rf = getattr(sib, "rfilename", "")
        if not rf.endswith(".parquet"):
            continue
        if prefixes and not any(rf.startswith(p) for p in prefixes):
            continue
        files.append(rf)
    return sorted(files)


def _stream_hf_texts(
    preset: dict,
    min_score: float | None = None,
    split_mod: int = 1,
    split_rem: int = 0,
) -> Iterable[str]:
    from datasets import load_dataset  # lazy import so tests without HF streaming remain offline

    kwargs = {"split": preset["split"], "streaming": True}
    if preset.get("subset"):
        ds = load_dataset(preset["repo"], preset["subset"], **kwargs)
    else:
        ds = load_dataset(preset["repo"], **kwargs)

    for row in partition_items_by_mod(ds, split_mod=split_mod, split_rem=split_rem):
        txt = _extract_text_from_row(row, preset, min_score=min_score)
        if txt:
            yield txt


def _iter_parquet_or_hf_texts(
    preset: dict,
    *,
    min_score: float | None = None,
    split_mod: int = 1,
    split_rem: int = 0,
) -> Iterable[str]:
    """Stream directly from disjoint HF Parquet shards (deleting each finished shard) with HF fallback."""
    mod = int(split_mod)
    rem = int(split_rem)
    if mod < 1 or not (0 <= rem < mod):
        raise ValueError(f"Invalid split_mod={mod}, split_rem={rem}")

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        pq_files = _list_preset_parquet_files(preset)
    except Exception:
        pq_files = []

    if not pq_files:
        yield from _stream_hf_texts(preset, min_score=min_score, split_mod=mod, split_rem=rem)
        return

    if mod > 1 and len(pq_files) >= max(2, 2 * mod):
        selected = pq_files[rem::mod]
        row_filter = False
    else:
        selected = pq_files
        row_filter = mod > 1

    field_name = preset.get("dialogue_field") or preset.get("text_field", "text")
    cols = [field_name]
    sf = preset.get("score_field")
    if min_score is not None and sf and sf not in cols:
        cols.append(sf)

    tmp_pq_dir = Path(tempfile.mkdtemp(prefix="pm_open_pq_"))
    row_idx = 0
    try:
        for rel_f in selected:
            local_f = Path(
                hf_hub_download(
                    repo_id=preset["repo"],
                    repo_type="dataset",
                    filename=rel_f,
                    local_dir=str(tmp_pq_dir),
                )
            )
            try:
                pf = pq.ParquetFile(local_f)
                avail_cols = [c for c in cols if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=1024, columns=avail_cols or None):
                    for row in batch.to_pylist():
                        if row_filter:
                            keep = (row_idx % mod) == rem
                            row_idx += 1
                            if not keep:
                                continue
                        txt = _extract_text_from_row(row, preset, min_score=min_score)
                        if txt:
                            yield txt
            finally:
                local_f.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_pq_dir, ignore_errors=True)


def _worker_prepare_source(task: dict) -> dict:
    tok = MinimalSubstitutionTokenizer.load(Path(task["tokenizer"]))
    dec = Decontaminator.from_paths(
        Path(task["heldout"]) if task["heldout"] else None,
        [Path(p) for p in task["probe_files"]],
        shingle_len=task["shingle_len"],
    )
    preset = OPEN_DATASET_PRESETS[task["source"]]
    text_iter = _iter_parquet_or_hf_texts(
        preset,
        min_score=task["min_score"],
        split_mod=int(task.get("split_mod", 1)),
        split_rem=int(task.get("split_rem", 0)),
    )
    meta = build_shard_from_iter(
        text_iter,
        tok,
        Path(task["out_dir"]),
        task["source"],
        target_train_tokens=task["train_tokens"],
        target_val_tokens=task["val_tokens"],
        decontaminator=dec,
        min_chars=task["min_chars"],
        encode_workers=int(task.get("encode_workers", 0)),
    )
    meta["repo"] = preset["repo"]
    meta["subset"] = preset.get("subset")
    meta["split_mod"] = int(task.get("split_mod", 1))
    meta["split_rem"] = int(task.get("split_rem", 0))
    return meta


def parse_source_specs(specs: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for sp in specs:
        if "=" not in sp:
            raise ValueError(f"Expected <source>=<train_tokens>, got {sp!r}")
        name, cnt_s = sp.split("=", 1)
        name = name.strip()
        if name not in OPEN_DATASET_PRESETS:
            raise ValueError(f"Unknown source {name!r}; known: {list(OPEN_DATASET_PRESETS.keys())}")
        tok_n = int(float(cnt_s.strip()))
        if tok_n <= 0:
            raise ValueError(f"Token target must be > 0, got {tok_n}")
        out.append((name, tok_n))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare open pretraining shards (uint16)")
    ap.add_argument(
        "--sources",
        nargs="+",
        default=["fw2_edu_ja=350000000", "fw2_web_ja=200000000", "fw_edu_en=150000000"],
        help="List of <source>=<target_train_tokens>",
    )
    ap.add_argument("--val-ratio", type=float, default=0.004)
    ap.add_argument("--min-val-tokens", type=int, default=131072)
    ap.add_argument("--tokenizer", default="data_jpn_v2/dynamic_unit_tokenizer_v5_32k.json")
    ap.add_argument("--heldout", default="data_jpn_v2/heldout.jsonl")
    ap.add_argument("--probe-file", action="append", default=["analysis/eval_unified_protomind.py", "analysis/measure_coherence_deepseek.py"])
    ap.add_argument("--out-dir", default="data_open_v1")
    ap.add_argument("--shingle-len", type=int, default=32)
    ap.add_argument("--min-chars", type=int, default=120)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--split-mod", type=int, default=1)
    ap.add_argument("--split-rem", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--encode-workers", type=int, default=0)
    args = ap.parse_args()

    if args.split_mod < 1 or not (0 <= args.split_rem < args.split_mod):
        raise ValueError(f"Expected split_mod >= 1 and 0 <= split_rem < split_mod, got {args.split_mod}/{args.split_rem}")

    parsed = parse_source_specs(args.sources)
    tok_path = ROOT / args.tokenizer
    heldout_path = ROOT / args.heldout if args.heldout else None
    probe_paths = [str(ROOT / p) for p in args.probe_file]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for name, tr_tok in parsed:
        va_tok = max(int(args.min_val_tokens), int(tr_tok * float(args.val_ratio)))
        tasks.append({
            "source": name,
            "train_tokens": tr_tok,
            "val_tokens": va_tok,
            "tokenizer": str(tok_path),
            "heldout": str(heldout_path) if heldout_path else "",
            "probe_files": probe_paths,
            "out_dir": str(out_dir),
            "shingle_len": int(args.shingle_len),
            "min_chars": int(args.min_chars),
            "min_score": args.min_score,
            "split_mod": int(args.split_mod),
            "split_rem": int(args.split_rem),
            "encode_workers": int(args.encode_workers) if int(args.workers) == 1 else 0,
        })

    results: list[dict] = []
    workers = min(max(1, int(args.workers)), len(tasks))
    if workers == 1:
        for t in tasks:
            results.append(_worker_prepare_source(t))
    else:
        # When parallelizing across sources AND encode_workers > 0, split encode_workers cleanly across tasks or run sequentially per source
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_worker_prepare_source, tasks):
                results.append(res)

    manifest = {
        "format": "uint16_bin_v1",
        "tokenizer": str(args.tokenizer),
        "heldout_decontam": str(args.heldout),
        "shingle_len": int(args.shingle_len),
        "split_mod": int(args.split_mod),
        "split_rem": int(args.split_rem),
        "sources": {r["source"]: r for r in results},
    }
    man_path = out_dir / "open_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", man_path, flush=True)


if __name__ == "__main__":
    main()
