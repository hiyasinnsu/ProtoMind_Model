"""Self-learned lossless byte-level BPE UnitTokenizer (no external tokenizer/vocabulary).

Design constraints (docs/principles.md #2, #3, #5, #8, AGENTS.md):
- Language-agnostic: learns purely from corpus byte/subword statistics (no borrowed BPE/WordPiece/SentencePiece).
- Strictly lossless & reversible (`decode(encode(s)) == s`) on Japanese, English, and arbitrary UTF-8 strings.
- Never drops unknown characters because IDs 4..259 cover every raw UTF-8 byte (0x00..0xFF).
- Splits whitespace and punctuation boundaries only to avoid cross-clause spurious merges, while encoding
  spaces and newlines faithfully inside the same token stream.
"""

from __future__ import annotations

import base64
import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

from models.char_lm import DOC_SEP, TURN_A, TURN_B

PAD_TOKEN = "<pad>"
UNIT_SPECIAL_TOKENS = [PAD_TOKEN, TURN_A, TURN_B, DOC_SEP]


@lru_cache(maxsize=16384)
def _char_chunk_class(ch: str) -> int:
    """Classify a Unicode character as whitespace (0), punctuation (1), or content (2)."""
    if ch.isspace():
        return 0
    if unicodedata.category(ch).startswith("P"):
        return 1
    return 2


def _iter_chunks(text: str) -> Iterator[str]:
    """Yield contiguous runs of whitespace, Unicode punctuation, or content without language-specific rules."""
    if not text:
        return
    start = 0
    cur_cls = _char_chunk_class(text[0])
    for idx in range(1, len(text)):
        nxt_cls = _char_chunk_class(text[idx])
        if nxt_cls != cur_cls:
            yield text[start:idx]
            start = idx
            cur_cls = nxt_cls
    yield text[start:]


_SPECIAL_RE = re.compile(
    "(" + "|".join(re.escape(tok) for tok in (TURN_A, TURN_B, DOC_SEP, PAD_TOKEN)) + ")"
)


def _format_tok_str(b: bytes) -> str:
    try:
        s = b.decode("utf-8")
        if s == "\n":
            return "\\n"
        return s
    except UnicodeDecodeError:
        return "<0x" + b.hex() + ">"


class UnitTokenizer:
    """Lossless byte-level BPE tokenizer grown strictly from raw corpus text."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.special_tokens: list[str] = list(special_tokens or UNIT_SPECIAL_TOKENS)
        self.n_special = len(self.special_tokens)
        self.byte_offset = self.n_special
        self.merges: list[tuple[int, int]] = [tuple(m) for m in (merges or [])]  # type: ignore[misc]

        self.token_bytes: list[bytes] = []
        self.itos: list[str] = []
        for sp in self.special_tokens:
            self.token_bytes.append(b"")
            self.itos.append(sp)
        for b in range(256):
            raw = bytes([b])
            self.token_bytes.append(raw)
            self.itos.append(_format_tok_str(raw))

        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.pair_to_id: dict[tuple[int, int], int] = {}
        for idx, (a, b) in enumerate(self.merges):
            new_id = len(self.token_bytes)
            merged_b = self.token_bytes[a] + self.token_bytes[b]
            self.token_bytes.append(merged_b)
            self.itos.append(_format_tok_str(merged_b))
            self.merge_ranks[(a, b)] = idx
            self.pair_to_id[(a, b)] = new_id

        self.stoi: dict[str, int] = {}
        for idx, s in enumerate(self.itos):
            if s not in self.stoi:
                self.stoi[s] = idx
        self.special_to_id: dict[str, int] = {sp: i for i, sp in enumerate(self.special_tokens)}
        self._chunk_cache: dict[str, list[int]] = {}
        # Precompute byte-sequences that are already complete single tokens (e.g. merged UTF-8 chars)
        self._str_to_id: dict[str, int] = {}
        for idx in range(self.byte_offset + 256, len(self.token_bytes)):
            try:
                s = self.token_bytes[idx].decode("utf-8")
                if s not in self._str_to_id:
                    self._str_to_id[s] = idx
            except UnicodeDecodeError:
                pass

    def __len__(self) -> int:
        return len(self.token_bytes)

    def _bpe_chunk(self, chunk: str) -> list[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        direct = self._str_to_id.get(chunk)
        if direct is not None:
            res = [direct]
            self._chunk_cache[chunk] = res
            return res
        raw = chunk.encode("utf-8")
        if not raw:
            return []
        ids = [self.byte_offset + b for b in raw]
        ranks = self.merge_ranks
        p2i = self.pair_to_id
        # Merge intra-char UTF-8 byte runs first when chunk is long so loop length drops ~3x on CJK
        if len(raw) >= 12:
            fast_ids: list[int] = []
            s2i = self._str_to_id
            boff = self.byte_offset
            ok = True
            for ch in chunk:
                tid = s2i.get(ch)
                if tid is not None:
                    fast_ids.append(tid)
                else:
                    cb = ch.encode("utf-8")
                    if len(cb) == 1:
                        fast_ids.append(boff + cb[0])
                    else:
                        ok = False
                        break
            if ok:
                ids = fast_ids
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                p = (ids[i], ids[i + 1])
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            new_id = p2i[best_pair]
            merged: list[int] = []
            i = 0
            n = len(ids)
            a, b = best_pair
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        if len(self._chunk_cache) > 500_000:
            self._chunk_cache.clear()
        self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        parts = _SPECIAL_RE.split(text)
        for part in parts:
            if not part:
                continue
            sp_id = self.special_to_id.get(part)
            if sp_id is not None:
                out.append(sp_id)
                continue
            for chunk in _iter_chunks(part):
                out.extend(self._bpe_chunk(chunk))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        buf = bytearray()
        out_parts: list[str] = []
        for idx in ids:
            if idx < 0 or idx >= len(self.token_bytes):
                continue
            if idx < self.n_special:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                tok = self.special_tokens[idx]
                if tok != PAD_TOKEN:
                    out_parts.append(tok)
            else:
                buf.extend(self.token_bytes[idx])
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def tokenize_units(self, text: str) -> list[str]:
        """Segment `text` into valid UTF-8 string units matching learned subwords (`''.join(units) == text`)."""
        ids = self.encode(text)
        units: list[str] = []
        pending = bytearray()
        for idx in ids:
            if idx < self.n_special:
                if pending:
                    units.append(pending.decode("utf-8", errors="replace"))
                    pending.clear()
                tok = self.special_tokens[idx]
                if tok != PAD_TOKEN:
                    units.append(tok)
                continue
            pending.extend(self.token_bytes[idx])
            try:
                s = pending.decode("utf-8")
                units.append(s)
                pending.clear()
            except UnicodeDecodeError:
                # Hold incomplete UTF-8 lead bytes until trailing byte token completes valid char
                continue
        if pending:
            units.append(pending.decode("utf-8", errors="replace"))
        return units

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 8192,
        min_freq: int = 2,
        max_unique_chunks: int = 250_000,
        max_piece_bytes: int = 18,
    ) -> UnitTokenizer:
        """Train byte-level BPE merges from scratch: Phase 1 codepoint completion + Phase 2 subword BPE."""
        chunk_freq: Counter[str] = Counter()
        char_freq: Counter[str] = Counter()
        for txt in texts:
            if not txt:
                continue
            for ch in txt:
                if ord(ch) >= 0x80:
                    char_freq[ch] += 1
            for c in _iter_chunks(txt):
                if not c.isspace() and len(c) <= 64:
                    chunk_freq[c] += 1

        n_special = len(UNIT_SPECIAL_TOKENS)
        byte_offset = n_special
        next_id = byte_offset + 256
        n_merges_target = max(0, vocab_size - next_id)
        tb: list[bytes] = [b""] * n_special + [bytes([b]) for b in range(256)]
        bytes_to_id: dict[bytes, int] = {bytes([b]): byte_offset + b for b in range(256)}
        merges: list[tuple[int, int]] = []

        # Phase 1 (language-agnostic): complete frequent multi-byte UTF-8 codepoints (incl. `\u3000`)
        max_char_merges = n_merges_target // 3
        for ch, cfreq in char_freq.most_common():
            if cfreq < min_freq or len(merges) >= max_char_merges:
                break
            raw = ch.encode("utf-8")
            if len(raw) < 2 or (max_piece_bytes > 0 and len(raw) > max_piece_bytes):
                continue
            needed = 0
            cur = raw[:1]
            for i in range(1, len(raw)):
                cur = cur + raw[i:i + 1]
                if cur not in bytes_to_id:
                    needed += 1
            if len(merges) + needed > max_char_merges:
                continue
            cur = raw[:1]
            for i in range(1, len(raw)):
                nxt = raw[i:i + 1]
                comb = cur + nxt
                if comb not in bytes_to_id:
                    a, b_id = bytes_to_id[cur], bytes_to_id[nxt]
                    merges.append((a, b_id))
                    tb.append(comb)
                    bytes_to_id[comb] = next_id
                    next_id += 1
                cur = comb

        # Phase 2: multi-char subword BPE over pre-completed codepoint units
        top_chunks = chunk_freq.most_common(max_unique_chunks)
        words: list[list[int]] = []
        freqs: list[int] = []
        for ch_str, freq in top_chunks:
            seq: list[int] = []
            for ch in ch_str:
                cb = ch.encode("utf-8")
                tid = bytes_to_id.get(cb)
                if tid is not None:
                    seq.append(tid)
                else:
                    seq.extend(byte_offset + b for b in cb)
            if len(seq) >= 2:
                words.append(seq)
                freqs.append(freq)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for w_idx, (seq, fr) in enumerate(zip(words, freqs)):
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] += fr
                pair_words[p].add(w_idx)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, p)
            for p, cnt in pair_counts.items()
            if cnt >= min_freq and (max_piece_bytes <= 0 or len(tb[p[0]]) + len(tb[p[1]]) <= max_piece_bytes)
        ]
        heapq.heapify(heap)

        while len(merges) < n_merges_target and heap:
            neg_cnt, pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(pair, 0)
            if cur_cnt < min_freq or cur_cnt != -neg_cnt:
                continue
            a, b = pair
            if max_piece_bytes > 0 and len(tb[a]) + len(tb[b]) > max_piece_bytes:
                pair_counts.pop(pair, None)
                pair_words.pop(pair, None)
                continue

            new_id = next_id
            next_id += 1
            merges.append(pair)
            tb.append(tb[a] + tb[b])

            affected = list(pair_words.get(pair, ()))
            changed_pairs: set[tuple[int, int]] = set()
            for w_idx in affected:
                seq = words[w_idx]
                fr = freqs[w_idx]
                if len(seq) < 2:
                    continue
                # Quick skip if pair no longer adjacent
                has_p = False
                for i in range(len(seq) - 1):
                    if seq[i] == a and seq[i + 1] == b:
                        has_p = True
                        break
                if not has_p:
                    continue

                # Subtract old pairs for this word
                for i in range(len(seq) - 1):
                    op = (seq[i], seq[i + 1])
                    pair_counts[op] -= fr
                    pair_words[op].discard(w_idx)
                    changed_pairs.add(op)

                # Merge pair occurrences left-to-right
                new_seq: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                words[w_idx] = new_seq

                # Add new pairs for this word
                for i in range(len(new_seq) - 1):
                    np_pair = (new_seq[i], new_seq[i + 1])
                    pair_counts[np_pair] += fr
                    pair_words[np_pair].add(w_idx)
                    changed_pairs.add(np_pair)

            pair_counts.pop(pair, None)
            pair_words.pop(pair, None)
            for cp in changed_pairs:
                c = pair_counts.get(cp, 0)
                if c >= min_freq and (max_piece_bytes <= 0 or len(tb[cp[0]]) + len(tb[cp[1]]) <= max_piece_bytes):
                    heapq.heappush(heap, (-c, cp))

        return cls(merges=merges, special_tokens=UNIT_SPECIAL_TOKENS)

    def to_dict(self) -> dict:
        return {
            "type": "unit_bpe_v1",
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
            "vocab_size": len(self),
        }

    @classmethod
    def from_dict(cls, d: dict) -> UnitTokenizer:
        return cls(
            merges=[(int(a), int(b)) for a, b in d.get("merges", [])],
            special_tokens=list(d.get("special_tokens", UNIT_SPECIAL_TOKENS)),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> UnitTokenizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
